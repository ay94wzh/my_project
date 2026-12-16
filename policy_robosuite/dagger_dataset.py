"""Datasets for DAgger fine-tuning and the offline Pose-Jitter baseline.

Three datasets are provided:

- :class:`DaggerEpisodicDataset` reads expert-correction segments from
  ``dagger_buffer`` HDF5 files and reproduces the deployment observation:
  RGB rendered from the **true** camera pose, Plücker raymap computed from the
  stored **noisy** pose/intrinsics.
- :class:`PoseJitterEpisodicDataset` (Baseline 2) fine-tunes on the original
  demonstrations with fresh L2 camera-pose noise applied to the Plücker input.
- :class:`MixedEpisodicDataset` samples 50/50 (by item) from an original
  ``EpisodicDataset`` and a DAgger dataset.

All datasets return the same dict keys as ``utils.EpisodicDataset`` so the
existing SmolVLA training call works unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import einops
import numpy as np
import torch
import torchvision.transforms as T
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from cam_embedding import PluckerEmbedder
from dagger_buffer import SegmentRecord, read_all_buffers
from pose_noise import sample_pose_noise
from utils import EpisodicDataset, RandomCrop, RGBJitter

IMAGE_SIZE = 256


def make_transform(kind: str, image_size: int = IMAGE_SIZE):
    if kind == "id":
        return T.Resize(image_size)
    if kind == "crop":
        return RandomCrop(
            min_side=int(image_size * 0.8),
            max_side=image_size,
            output_size=image_size,
        )
    if kind == "crop_jitter":
        return T.Compose(
            [
                RandomCrop(
                    min_side=int(image_size * 0.8),
                    max_side=image_size,
                    output_size=image_size,
                ),
                RGBJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            ]
        )
    raise ValueError(f"invalid transform {kind!r}")


def _set_camera_pose(env, cam_to_world: np.ndarray) -> None:
    cam_id = env.sim.model.camera_name2id("agentview")
    env.sim.model.cam_pos[cam_id] = np.asarray(cam_to_world, dtype=np.float64)[:3, 3]
    quat = Rotation.from_matrix(
        np.asarray(cam_to_world, dtype=np.float64)[:3, :3]
    ).as_quat()  # xyzw
    env.sim.model.cam_quat[cam_id] = [quat[3], quat[0], quat[1], quat[2]]


def build_image_tensor(
    env,
    T_true: np.ndarray,
    T_hat: np.ndarray,
    K_hat: np.ndarray,
    plucker_embedder: Optional[PluckerEmbedder],
    transform: Optional[Any] = None,
    image_size: int = IMAGE_SIZE,
    device: str = "cuda",
) -> torch.Tensor:
    """Render RGB at ``T_true[v]`` and Plücker at ``T_hat[v]/K_hat[v]``.

    Returns a ``[V, C, H, W]`` tensor (C=9 when Plücker is enabled).
    """
    true_stack = np.asarray(T_true, dtype=np.float64)
    noisy_stack = np.asarray(T_hat, dtype=np.float64)
    k_stack = np.asarray(K_hat, dtype=np.float64)
    if true_stack.ndim == 2:
        true_stack = true_stack[None, ...]
        noisy_stack = noisy_stack[None, ...]
        k_stack = k_stack[None, ...]
    views = true_stack.shape[0]
    if noisy_stack.shape[0] != views or k_stack.shape[0] != views:
        raise ValueError("T_true/T_hat/K_hat view counts differ")

    images: List[torch.Tensor] = []
    for v in range(views):
        _set_camera_pose(env, true_stack[v])
        env.sim.forward()
        rgb = env.sim.render(
            camera_name="agentview",
            height=image_size,
            width=image_size,
            depth=False,
        )
        rgb = np.flipud(rgb).copy()
        rgb_tensor = einops.rearrange(
            torch.from_numpy(rgb).float() / 255.0, "h w c -> c h w"
        )
        if plucker_embedder is not None:
            K_t = (
                torch.from_numpy(k_stack[v].astype(np.float32))
                .unsqueeze(0)
                .to(device)
            )
            T_t = (
                torch.from_numpy(noisy_stack[v].astype(np.float32))
                .unsqueeze(0)
                .to(device)
            )
            with torch.no_grad():
                plucker = plucker_embedder(K_t, T_t)["plucker"][0].cpu()
            plucker_tensor = einops.rearrange(plucker, "h w c -> c h w")
        else:
            plucker_tensor = torch.zeros(
                6, rgb_tensor.shape[1], rgb_tensor.shape[2]
            )
        # Concatenate on CPU (both tensors are CPU) then move to the target
        # device; this matches the evaluator and avoids device splits.
        img = torch.cat([rgb_tensor, plucker_tensor], dim=0).to(device)
        if transform is not None:
            img = transform(img)
        images.append(img)
    return torch.stack(images, dim=0)


def stats_to_numpy(stats: Dict[str, Any]) -> Dict[str, np.ndarray]:
    return {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}


def _normalize_qpos(states: np.ndarray, t: int, norm_stats, prob_drop: float):
    robot_qpos = np.asarray(states[t][:7], dtype=np.float32)
    if np.random.rand() < prob_drop:
        robot_qpos = np.zeros_like(robot_qpos)
    return (robot_qpos - norm_stats["state_mean"]) / norm_stats["state_std"]


def _normalize_and_pad_actions(
    actions: np.ndarray,
    start_ts: int,
    norm_stats,
    max_seq_length: int,
):
    actions_seq = np.asarray(actions[start_ts:], dtype=np.float32)
    padded = np.zeros((max_seq_length, actions.shape[1]), dtype=np.float32)
    seq_len = min(len(actions_seq), max_seq_length)
    padded[:seq_len] = actions_seq[:seq_len]
    is_pad = np.zeros(max_seq_length, dtype=np.bool_)
    is_pad[seq_len:] = True
    normalized = (padded - norm_stats["action_mean"]) / norm_stats["action_std"]
    return normalized, is_pad


def _cam_extrinsics(
    T_hat: np.ndarray, use_cam_pose: bool, device: str = "cuda"
) -> torch.Tensor:
    if use_cam_pose:
        stack = np.asarray(T_hat, dtype=np.float32)
        if stack.ndim == 2:
            stack = stack[None, ...]
        entries = []
        for i in range(2):
            entries.append(
                torch.from_numpy(stack[i]).float().to(device)
                if i < stack.shape[0]
                else torch.zeros(4, 4, device=device)
            )
        return torch.stack(entries, dim=0)
    return torch.zeros(2, 4, 4, device=device)


class DaggerEpisodicDataset(Dataset):
    """Expert-correction segments with stored deployment camera geometry."""

    def __init__(
        self,
        buffer_paths: Sequence[str],
        norm_stats: Dict[str, np.ndarray],
        args,
        env,
        max_seq_length: Optional[int] = None,
        transform: Optional[str] = None,
        max_first_delta_pos_m: Optional[float] = None,
        max_action_z: Optional[float] = None,
    ):
        self.records: List[SegmentRecord] = read_all_buffers(buffer_paths)
        if max_first_delta_pos_m is not None:
            kept = [
                r
                for r in self.records
                if float(np.linalg.norm(r.actions[0, :3])) <= max_first_delta_pos_m
            ]
            dropped = len(self.records) - len(kept)
            print(
                f"[dagger dataset] dropped {dropped} segments with "
                f"first |delta_pos| > {max_first_delta_pos_m} m"
            )
            self.records = kept
        if not self.records:
            raise ValueError("no DAgger segments available for training")
        self.args = args
        self.env = env
        self.norm_stats = norm_stats
        self.max_action_z = (
            None if max_action_z is None else float(max_action_z)
        )
        self.num_cameras = int(getattr(args, "num_side_cam", 1))
        for r in self.records:
            if r.T_true.shape[0] != self.num_cameras:
                raise ValueError(
                    f"segment has {r.T_true.shape[0]} views, args.num_side_cam="
                    f"{self.num_cameras}"
                )
        lengths = [len(r.actions) for r in self.records]
        self.max_seq_length = (
            max(lengths) if max_seq_length is None else int(max_seq_length)
        )
        self.transform = make_transform(
            transform or getattr(args, "transform", "crop"), IMAGE_SIZE
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.plucker_embedder = (
            PluckerEmbedder(img_size=IMAGE_SIZE, device=self.device)
            if getattr(args, "use_plucker", True)
            else None
        )
        self.prob_drop_proprio = float(
            getattr(args, "prob_drop_proprio", 1.0)
        )
        self.use_cam_pose = bool(getattr(args, "use_cam_pose", False))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        record = self.records[int(index)]
        start_ts = int(np.random.randint(len(record.actions)))
        self.env.sim.set_state_from_flattened(record.states[start_ts])
        self.env.sim.forward()

        image = build_image_tensor(
            self.env,
            record.T_true,
            record.T_hat,
            record.K_hat,
            self.plucker_embedder,
            self.transform,
            IMAGE_SIZE,
            device=self.device,
        )
        qpos = _normalize_qpos(
            record.states, start_ts, self.norm_stats, self.prob_drop_proprio
        )
        actions, is_pad = _normalize_and_pad_actions(
            record.actions, start_ts, self.norm_stats, self.max_seq_length
        )
        if self.max_action_z is not None:
            actions = np.clip(
                actions, -self.max_action_z, self.max_action_z
            )
        return {
            "image": image,
            "qpos": torch.from_numpy(qpos).float().to(self.device),
            "actions": torch.from_numpy(actions).float().to(self.device),
            "is_pad": torch.from_numpy(is_pad).to(self.device),
            "cam_extrinsics": _cam_extrinsics(
                record.T_hat, self.use_cam_pose, self.device
            ),
        }


class PoseJitterEpisodicDataset(EpisodicDataset):
    """Baseline 2: original demos with fresh L2 pose noise on Plücker."""

    def __init__(
        self,
        demo_indices,
        norm_stats,
        args,
        camera_poses_file=None,
        level: str = "L2",
        noise_master_seed: int = 0,
        seed: int = 0,
        max_seq_length=None,
        transform: str = "id",
        env=None,
    ):
        super().__init__(
            demo_indices,
            norm_stats,
            args,
            camera_poses_file=camera_poses_file,
            max_seq_length=max_seq_length,
            transform=transform,
            env=env,
        )
        self.level = str(level)
        self.noise_master_seed = int(noise_master_seed)
        self._rng = np.random.default_rng(int(seed))
        self.intrinsics = self._get_camera_intrinsics()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def __getitem__(self, demo_idx: int) -> Dict[str, torch.Tensor]:
        demo_length = self.demo_lengths[demo_idx]
        states = self.demo_states[demo_idx]
        actions = self.demo_actions[demo_idx]
        start_ts = int(np.random.randint(demo_length))
        self.env.sim.set_state_from_flattened(states[start_ts])
        self.env.sim.forward()

        if not self.args.default_cam:
            start = self.args.m * demo_idx
            end = start + self.args.n
            window = np.arange(start, end, dtype=np.int64)
            chosen = np.random.choice(
                window, size=self.args.num_side_cam, replace=False
            )
            pose_set = [self.camera_poses[i] for i in chosen.tolist()]
        else:
            pose_set = [None] * self.args.num_side_cam

        T_true, T_hat, K_hat = [], [], []
        for view_index, cam_pose_raw in enumerate(pose_set):
            if cam_pose_raw is None:
                raise ValueError("pose-jitter dataset requires explicit poses")
            T_true_np = np.asarray(cam_pose_raw, dtype=np.float64)
            sample = sample_pose_noise(
                T_true_np,
                self.intrinsics,
                self.level,
                master_seed=self.noise_master_seed,
                episode_seed=int(self._rng.integers(0, 2**31 - 1)),
                view_index=view_index,
                pose_index=int(chosen[view_index]),
            )
            T_true.append(T_true_np)
            T_hat.append(sample.T_hat)
            K_hat.append(sample.K_hat)

        image = build_image_tensor(
            self.env,
            np.stack(T_true),
            np.stack(T_hat),
            np.stack(K_hat),
            self.plucker_embedder,
            self.transforms,
            IMAGE_SIZE,
            device=self.device,
        )
        qpos = _normalize_qpos(
            states, start_ts, self.norm_stats, self.args.prob_drop_proprio
        )
        actions_np, is_pad = _normalize_and_pad_actions(
            actions, start_ts, self.norm_stats, self.max_seq_length
        )
        return {
            "image": image,
            "qpos": torch.from_numpy(qpos).float().to(self.device),
            "actions": torch.from_numpy(actions_np).float().to(self.device),
            "is_pad": torch.from_numpy(is_pad).to(self.device),
            "cam_extrinsics": _cam_extrinsics(
                np.stack(T_hat), self.args.use_cam_pose, self.device
            ),
        }


class MixedEpisodicDataset(Dataset):
    """Sample original and DAgger items with probability ``mix_ratio``."""

    def __init__(
        self,
        original: Dataset,
        dagger: Dataset,
        mix_ratio: float = 0.5,
        seed: int = 0,
    ):
        if not 0.0 <= mix_ratio <= 1.0:
            raise ValueError("mix_ratio must be in [0,1]")
        if len(original) == 0 or len(dagger) == 0:
            raise ValueError("both datasets must be non-empty")
        self.original = original
        self.dagger = dagger
        self.mix_ratio = float(mix_ratio)
        self._rng = np.random.default_rng(int(seed))
        self.source_counts = [0, 0]
        self.max_seq_length = getattr(original, "max_seq_length", None)
        if self.max_seq_length is None:
            self.max_seq_length = getattr(dagger, "max_seq_length", None)

    def __len__(self) -> int:
        return len(self.original) + len(self.dagger)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        if self._rng.random() < self.mix_ratio:
            source = 1
            idx = int(self._rng.integers(len(self.dagger)))
            item = self.dagger[idx]
        else:
            source = 0
            idx = int(self._rng.integers(len(self.original)))
            item = self.original[idx]
        self.source_counts[source] += 1
        return item

    def close(self) -> None:
        env = getattr(self.original, "env", None)
        if env is not None:
            self.original.env = None
            if getattr(self.dagger, "env", None) is not None:
                self.dagger.env = None
            env.close()


def build_datasets(
    args,
    norm_stats: Dict[str, np.ndarray],
    env,
    dagger_buffers: Sequence[str],
    *,
    mode: str = "dagger",
    mix_ratio: float = 0.5,
    seed: int = 0,
    max_first_delta_pos_m: Optional[float] = None,
    max_action_z: Optional[float] = None,
):
    """Build the fine-tuning dataset.

    ``mode="dagger"``: 50/50 original + DAgger segments.
    ``mode="pose_jitter"``: original demos with fresh L2 noise (Baseline 2).
    """
    if mode not in ("dagger", "pose_jitter"):
        raise ValueError(f"invalid mode {mode!r}")
    original = EpisodicDataset(
        list(range(int(args.num_episodes))),
        norm_stats,
        args,
        camera_poses_file=args.train_poses_file,
        transform=getattr(args, "transform", "crop"),
        env=env,
    )

    if mode == "pose_jitter":
        max_len = original.max_seq_length
        # The temporary ``original`` only provides max_seq_length; detach its
        # env so EpisodicDataset.__del__ does not close the shared env while
        # the pose-jitter dataset is still alive.
        original.env = None
        dataset = PoseJitterEpisodicDataset(
            list(range(int(args.num_episodes))),
            norm_stats,
            args,
            camera_poses_file=args.train_poses_file,
            level=getattr(args, "pose_jitter_level", "L2"),
            noise_master_seed=int(getattr(args, "seed", 0)),
            seed=int(getattr(args, "seed", 0)),
            max_seq_length=max_len,
            transform=getattr(args, "transform", "crop"),
            env=env,
        )
        dataset.max_seq_length = max_len
        return dataset

    if not dagger_buffers:
        raise ValueError("mode=dagger requires at least one buffer")
    dagger = DaggerEpisodicDataset(
        dagger_buffers,
        norm_stats,
        args,
        env=env,
        max_seq_length=original.max_seq_length,
        transform=getattr(args, "transform", "crop"),
        max_first_delta_pos_m=max_first_delta_pos_m,
        max_action_z=max_action_z,
    )
    max_len = max(original.max_seq_length, dagger.max_seq_length)
    original.max_seq_length = max_len
    dagger.max_seq_length = max_len
    mixed = MixedEpisodicDataset(original, dagger, mix_ratio=mix_ratio, seed=seed)
    mixed.max_seq_length = max_len
    return mixed
