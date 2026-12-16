"""Gate 1 Baseline 1 noisy-camera-pose evaluation.

This module deliberately lives in a new file and subclasses the existing
``Evaluator``.  It does not modify ``eval.py``/``train.py``/``utils.py`` or
``models/smolvla.py``, because Gate 0 resumes every 7.5 h and re-imports them.

Key property: images/videos are always rendered from the TRUE camera pose;
only the Plücker raymap (and optional ``cam_extrinsics`` input) uses the
noisy ``T_hat``/``K_hat``.

Run from the repository root:

    python policy_robosuite/eval_noisy_pose.py --help
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import random
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import einops
import h5py
import numpy as np
import torch
import robosuite as suite
from robosuite.wrappers.action_wrapper import wrap_env_action_space

from eval import Evaluator, to_mp4
from models.smolvla import SmolVLAPolicyWrapper
from pose_noise import (
    FAILURE_CATEGORIES,
    FAILURE_THRESHOLDS,
    LEVELS,
    classify_failure,
    derive_flow_seed,
    pose_noise_sample_to_record,
    sample_pose_noise,
    wilson_interval,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = os.environ.get(
    "CAM_POSE_EVAL_OUTPUT",
    str(REPO_ROOT.parent / "cam_pose_results" / "gate1_noisy_pose"),
)


# ---------------------------------------------------------------------------
# Evaluator with true rendering / noisy Plücker
# ---------------------------------------------------------------------------


class NoisyPoseEvaluator(Evaluator):
    """Evaluator that renders the true view but feeds noisy camera geometry."""

    def __init__(self, env, norm_stats, dataset_path, args):
        super().__init__(
            env=env,
            norm_stats=norm_stats,
            dataset_path=dataset_path,
            args=args,
        )
        self._active_noise_samples: Optional[List[Any]] = None

    def _image_to_tensor(
        self,
        cam_img: np.ndarray,
        cam_pose_raw: Any,
        view_index: int = 0,
    ) -> torch.Tensor:
        rgb_tensor = einops.rearrange(
            torch.from_numpy(cam_img).float() / 255.0, "h w c -> c h w"
        )
        if self.args.use_plucker and cam_pose_raw is not None:
            if self._active_noise_samples is not None:
                sample = self._active_noise_samples[view_index]
                T_hat = np.asarray(sample.T_hat, dtype=np.float64)
                K_hat = np.asarray(sample.K_hat, dtype=np.float64)
                if not np.allclose(
                    np.asarray(cam_pose_raw, dtype=np.float64),
                    sample.T_true,
                    atol=1e-5,
                ):
                    raise AssertionError(
                        "Rendering pose does not match T_true for view "
                        f"{view_index}; refusing to mix true render / noisy embed."
                    )
            else:
                T_hat = np.asarray(cam_pose_raw, dtype=np.float64)
                K_hat = np.asarray(self.intrinsics, dtype=np.float64)

            intrinsics_tensor = (
                torch.from_numpy(K_hat.astype(np.float32)).unsqueeze(0).cuda()
            )
            cam_to_world_tensor = (
                torch.from_numpy(T_hat.astype(np.float32)).unsqueeze(0).cuda()
            )
            with torch.no_grad():
                plucker_data = self.plucker_embedder(
                    intrinsics_tensor, cam_to_world_tensor
                )
                plucker_tensor = einops.rearrange(
                    plucker_data["plucker"][0].cpu(), "h w c -> c h w"
                )
        else:
            plucker_tensor = torch.zeros(
                6, rgb_tensor.shape[1], rgb_tensor.shape[2]
            )
        return torch.cat([rgb_tensor, plucker_tensor], dim=0)

    def _episode_pose_set(self, pose_name: str, episode_num: int) -> List[Any]:
        poses_list = self.camera_poses_by_name[pose_name]
        if self.num_side_cam == 1:
            return [poses_list[episode_num]]
        return [poses_list[2 * episode_num], poses_list[2 * episode_num + 1]]

    def _init_state_hash(self) -> Optional[str]:
        try:
            state = np.concatenate(
                [self.env.sim.data.qpos, self.env.sim.data.qvel]
            ).astype(np.float64)
            return hashlib.sha1(state.tobytes()).hexdigest()[:16]
        except Exception:
            return None

    def evaluate(
        self,
        policy,
        save_path: str,
        video_prefix: str,
        pose_name: str,
        init_state=None,
        episode_num: int = 0,
        noise_samples: Optional[List[Any]] = None,
        flow_master_seed: int = 0,
        save_video: bool = False,
    ) -> Dict[str, Any]:
        """Run one episode with true rendering and noisy Plücker inputs."""

        if self.args.default_cam:
            raise ValueError(
                "Noisy-pose evaluation requires default_cam=False "
                "(default camera has no explicit pose to perturb)."
            )
        if not self.args.use_plucker:
            raise ValueError(
                "Noisy-pose evaluation requires use_plucker=True; "
                "otherwise there is no Plücker channel to perturb."
            )

        np.random.seed(episode_num)
        start_time = time.time()

        if init_state is not None:
            self.env.reset()
            self.env.sim.set_state_from_flattened(init_state)
        else:
            self.env.reset()
        if self.action_space in ("eef_delta", "joint_delta"):
            self.env.set_init_action()

        pose_set = self._episode_pose_set(pose_name, episode_num)
        if noise_samples is None:
            noise_samples = [None] * len(pose_set)
        if len(noise_samples) != len(pose_set):
            raise ValueError(
                f"noise_samples length {len(noise_samples)} != pose_set length {len(pose_set)}"
            )
        self._active_noise_samples = list(noise_samples)

        # Telemetry initialisation; failures degrade to ``unknown`` rather than
        # crashing the episode.
        telemetry_available = True
        table_z = None
        cube_body_id = None
        object_z_start = None
        try:
            table_z = float(self.env.model.mujoco_arena.table_offset[2])
            cube_body_id = self.env.cube_body_id
            object_z_start = float(self.env.sim.data.body_xpos[cube_body_id][2])
        except Exception:
            telemetry_available = False

        object_z_max = object_z_start
        object_z_final = object_z_start
        max_lift_height_m = -float("inf") if object_z_start is not None else None
        min_eef_cube_dist_m = float("inf")
        grasped_any = False
        lifted_any = False
        first_grasp_step = None
        first_lift_step = None
        success_step = None
        init_state_sha1_16 = self._init_state_hash()

        camera_frames: List[np.ndarray] = []
        success_labels: List[bool] = []
        rewards: List[float] = []
        success: List[bool] = []
        done = False
        step = 0
        has_succeeded = False
        replan_idx = 0

        try:
            while not done and step < self.max_steps:
                flow_seed = derive_flow_seed(
                    flow_master_seed, episode_num, replan_idx
                )

                per_cam_images = [
                    self._render_cam_image(p) for p in pose_set
                ]
                camera_frame = (
                    per_cam_images[0]
                    if len(per_cam_images) == 1
                    else np.concatenate(per_cam_images, axis=1)
                )
                camera_frames.append(camera_frame)
                success_labels.append(has_succeeded)

                per_cam_tensors = [
                    self._image_to_tensor(img, p, view_index=i)
                    for i, (img, p) in enumerate(zip(per_cam_images, pose_set))
                ]
                image_tensor = (
                    torch.stack(per_cam_tensors, dim=0).unsqueeze(0).cuda()
                )

                if self.args.use_cam_pose and not self.args.default_cam:
                    per_cam_T = []
                    for i in range(2):
                        if i < len(pose_set) and pose_set[i] is not None:
                            if noise_samples[i] is not None:
                                T_pose = np.asarray(
                                    noise_samples[i].T_hat, dtype=np.float32
                                )
                            else:
                                T_pose = np.asarray(
                                    pose_set[i], dtype=np.float32
                                )
                            per_cam_T.append(
                                torch.from_numpy(T_pose).float().cuda()
                            )
                        else:
                            per_cam_T.append(
                                torch.zeros(4, 4, device="cuda")
                            )
                    cam_extrinsics = (
                        torch.stack(per_cam_T, dim=0).unsqueeze(0)
                    )
                else:
                    cam_extrinsics = torch.zeros(
                        1, 2, 4, 4, device="cuda"
                    )

                state_vector = self.env.sim.data.qpos[:7]
                if np.random.rand() < self.args.prob_drop_proprio:
                    state_vector = np.zeros_like(state_vector)
                normalized_state = (
                    state_vector - self.norm_stats["state_mean"].cpu().numpy()
                ) / self.norm_stats["state_std"].cpu().numpy()
                state_tensor = einops.rearrange(
                    torch.tensor(
                        normalized_state, device="cuda"
                    ).float(),
                    "d -> 1 d",
                )

                with torch.no_grad(), (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if self.args.use_fp16
                    else nullcontext()
                ):
                    with torch.random.fork_rng(
                        devices=[torch.cuda.current_device()]
                    ):
                        torch.manual_seed(flow_seed)
                        torch.cuda.manual_seed_all(flow_seed)
                        action_chunk = policy(
                            {
                                "qpos": state_tensor,
                                "image": image_tensor,
                                "cam_extrinsics": cam_extrinsics,
                            }
                        )
                action_chunk = (
                    action_chunk[0].float().cpu().numpy()
                    * self.norm_stats["action_std"].cpu().numpy()
                    + self.norm_stats["action_mean"].cpu().numpy()
                )

                for i in range(action_chunk.shape[0]):
                    if done or step >= self.max_steps:
                        break

                    _, reward, done, _ = self.env.step(action_chunk[i])
                    current_success = reward == 1
                    has_succeeded = has_succeeded or current_success
                    rewards.append(float(reward))
                    success.append(bool(current_success))
                    step += 1

                    if current_success and success_step is None:
                        success_step = step

                    if telemetry_available:
                        try:
                            obj_z = float(
                                self.env.sim.data.body_xpos[cube_body_id][2]
                            )
                            lift_h = obj_z - table_z
                            object_z_final = obj_z
                            if object_z_max is None or obj_z > object_z_max:
                                object_z_max = obj_z
                            if max_lift_height_m is None:
                                max_lift_height_m = lift_h
                            else:
                                max_lift_height_m = max(
                                    max_lift_height_m, lift_h
                                )

                            grasped = bool(
                                self.env._check_grasp(
                                    gripper=self.env.robots[0].gripper,
                                    object_geoms=self.env.cube,
                                )
                            )
                            dist = float(
                                self.env._gripper_to_target(
                                    gripper=self.env.robots[0].gripper,
                                    target=self.env.cube.root_body,
                                    target_type="body",
                                    return_distance=True,
                                )
                            )
                            min_eef_cube_dist_m = min(
                                min_eef_cube_dist_m, dist
                            )
                            grasped_any = grasped_any or grasped
                            if grasped and first_grasp_step is None:
                                first_grasp_step = step
                            if (
                                lift_h
                                >= FAILURE_THRESHOLDS[
                                    "success_lift_margin_m"
                                ]
                            ):
                                lifted_any = True
                                if first_lift_step is None:
                                    first_lift_step = step
                        except Exception:
                            telemetry_available = False

                    if save_video and i < action_chunk.shape[0] - 1:
                        per_cam_images = [
                            self._render_cam_image(p) for p in pose_set
                        ]
                        camera_frame = (
                            per_cam_images[0]
                            if len(per_cam_images) == 1
                            else np.concatenate(per_cam_images, axis=1)
                        )
                        camera_frames.append(camera_frame)
                        success_labels.append(has_succeeded)

                replan_idx += 1
        finally:
            self._active_noise_samples = None

        final_success = any(success)
        timed_out = bool(step >= self.max_steps and not done)

        if max_lift_height_m is not None and not np.isfinite(max_lift_height_m):
            max_lift_height_m = None
        if min_eef_cube_dist_m == float("inf"):
            min_eef_cube_dist_m = None

        failure_mode = classify_failure(
            success=final_success,
            grasped_any=grasped_any if telemetry_available else None,
            max_lift_height_m=max_lift_height_m,
            min_eef_cube_dist_m=min_eef_cube_dist_m,
            timed_out=timed_out,
            telemetry_available=telemetry_available,
        )

        self.success_by_seed[episode_num] = bool(final_success)

        video_path = None
        video_error = None
        if save_video:
            try:
                os.makedirs(save_path, exist_ok=True)
                video_path = os.path.join(
                    save_path,
                    f"{video_prefix}_{pose_name}_success_{final_success}.mp4",
                )
                to_mp4(video_path, camera_frames, success_list=success_labels)
            except Exception as exc:  # video failure must not fail the episode
                video_error = repr(exc)
                video_path = None

        return {
            "success": bool(final_success),
            "steps": int(step),
            "replans": int(replan_idx),
            "rewards": rewards,
            "total_reward": float(sum(rewards)),
            "first_success_step": success_step,
            "failure_mode": failure_mode,
            "object_z_start": object_z_start,
            "object_z_max": object_z_max,
            "object_z_final": object_z_final,
            "table_z": table_z,
            "max_lift_height_m": max_lift_height_m,
            "min_eef_cube_dist_m": min_eef_cube_dist_m,
            "grasped_any": bool(grasped_any),
            "lifted_any": bool(lifted_any),
            "first_grasp_step": first_grasp_step,
            "first_lift_step": first_lift_step,
            "success_step": success_step,
            "init_state_sha1_16": init_state_sha1_16,
            "telemetry_available": bool(telemetry_available),
            "video_path": video_path,
            "video_error": video_error,
            "wall_time_s": float(time.time() - start_time),
        }


# ---------------------------------------------------------------------------
# Standalone runner helpers
# ---------------------------------------------------------------------------


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2, allow_nan=False, default=_json_default)
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gate 1 Baseline 1 noisy-camera-pose evaluation"
    )
    parser.add_argument("--ckpt", required=True, help="checkpoint path")
    parser.add_argument("--config_json", default=None)
    parser.add_argument("--stats_json", default=None)
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--camera_poses_dir", default=None)
    parser.add_argument(
        "--test_poses_file", default="test_cameras.json"
    )
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--levels", nargs="+", default=list(LEVELS), choices=list(LEVELS)
    )
    parser.add_argument("--num_seeds", type=int, default=50)
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--noise_seed", type=int, default=0)
    parser.add_argument(
        "--eval_max_steps", type=int, default=None,
        help="override eval episode length (default: config.json)",
    )
    parser.add_argument(
        "--eval_save_n_video", type=int, default=10,
        help="save the first N seeds per level as MP4",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--aggregate_only", action="store_true")
    parser.add_argument("--no_parity", action="store_true")
    parser.add_argument("--renderer_check_every", type=int, default=10)
    return parser.parse_args(argv)


def _build_eval_args(config: Dict[str, Any], cli: argparse.Namespace) -> SimpleNamespace:
    args = SimpleNamespace(**config)
    ckpt_dir = Path(cli.ckpt).expanduser().resolve().parent
    args.ckpt_dir = str(ckpt_dir)

    if cli.dataset_path:
        args.dataset_path = cli.dataset_path
    if not getattr(args, "dataset_path", None):
        raise ValueError("config.json has no dataset_path")
    # Fall back to a local demo path if the recorded absolute path is absent.
    if not Path(args.dataset_path).exists():
        candidate = (
            REPO_ROOT
            / "policy_robosuite"
            / "demos"
            / Path(args.dataset_path).name
        )
        if candidate.exists():
            args.dataset_path = str(candidate)

    if cli.camera_poses_dir:
        args.camera_poses_dir = cli.camera_poses_dir
    poses_dir = getattr(args, "camera_poses_dir", None)
    if not poses_dir or not Path(poses_dir).exists():
        args.camera_poses_dir = str(
            REPO_ROOT / "policy_robosuite" / "camera_poses"
        )

    args.pose_files = [os.path.basename(cli.test_poses_file)]
    args.eval_max_steps = (
        cli.eval_max_steps
        if cli.eval_max_steps is not None
        else getattr(args, "eval_max_steps", 150)
    )
    args.eval_save_n_video = int(cli.eval_save_n_video)
    args.default_cam = False
    args.use_plucker = bool(getattr(args, "use_plucker", False))
    args.action_dim = 8 if "joint" in args.dataset_path else 7

    defaults = {
        "num_side_cam": 1,
        "chunk_size": 30,
        "obs_dim": 7,
        "use_cam_pose": False,
        "prob_drop_proprio": 1.0,
        "use_fp16": True,
        "freeze_vision_encoder": False,
        "train_expert_only": False,
        "original": False,
    }
    for name, default in defaults.items():
        if not hasattr(args, name):
            setattr(args, name, default)
    return args


def _build_env(args: SimpleNamespace):
    with h5py.File(args.dataset_path, "r") as f:
        env_args_raw = f["data"].attrs["env_args"]
        action_space = f["data"].attrs["action_space"]
    if isinstance(action_space, bytes):
        action_space = action_space.decode("utf-8")
    env_config = json.loads(env_args_raw)
    env_name = env_config["env_name"]
    env_kwargs = dict(env_config["env_kwargs"])
    env_kwargs.update(
        {
            "has_renderer": False,
            "has_offscreen_renderer": True,
            "use_camera_obs": False,
            "camera_heights": 256,
            "camera_widths": 256,
        }
    )
    if getattr(args, "original", False) and "Rand" in env_name:
        env_kwargs["original"] = True
    env = suite.make(
        env_name=env_name, camera_names=["agentview"], **env_kwargs
    )
    if action_space in ("eef_delta", "joint_delta"):
        env = wrap_env_action_space(env, action_space)
    env.reset()
    import OpenGL.GL as gl

    return env, action_space, gl


def _load_policy(
    args: SimpleNamespace, ckpt_path: Path
) -> Tuple[SmolVLAPolicyWrapper, Dict[str, Any]]:
    policy = SmolVLAPolicyWrapper(args).cuda()
    ckpt = torch.load(
        str(ckpt_path), map_location="cpu", weights_only=False
    )
    state = ckpt.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise RuntimeError(f"checkpoint {ckpt_path} has no model_state_dict")
    if all(k.startswith("module.") for k in state):
        state = {k[len("module.") :]: v for k, v in state.items()}
    policy.load_state_dict(state, strict=True)
    policy.eval()
    return policy, ckpt


def _pose_set_for_seed(
    evaluator: NoisyPoseEvaluator, pose_name: str, seed: int
) -> List[Any]:
    poses = evaluator.camera_poses_by_name[pose_name]
    if evaluator.num_side_cam == 1:
        return [poses[seed]]
    return [poses[2 * seed], poses[2 * seed + 1]]


def _make_noise_samples(
    pose_set: Sequence[Any],
    K: np.ndarray,
    level: str,
    master_seed: int,
    seed: int,
) -> List[Any]:
    samples = []
    for view_index, T in enumerate(pose_set):
        pose_index = (
            seed
            if len(pose_set) == 1
            else 2 * seed + view_index
        )
        samples.append(
            sample_pose_noise(
                T,
                K,
                level,
                master_seed=master_seed,
                episode_seed=seed,
                view_index=view_index,
                pose_index=pose_index,
            )
        )
    return samples


def _read_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    records: Dict[Tuple[str, int], Dict[str, Any]] = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            key = (str(record["level"]), int(record["seed"]))
            records[key] = record
    return list(records.values())


def _fresh_output(output_dir: Path) -> None:
    for name in (
        "records.jsonl",
        "summary.json",
        "summary.csv",
        "records.csv",
        "run_config.json",
    ):
        p = output_dir / name
        if p.exists():
            p.unlink()
    for dirname in ("by_level", "videos"):
        p = output_dir / dirname
        if p.exists():
            shutil.rmtree(p)


def _aggregate(
    records: Sequence[Dict[str, Any]],
    levels: Sequence[str],
    output_dir: Path,
    meta: Dict[str, Any],
    ckpt_info: Dict[str, Any],
    pose_name: str,
    no_parity: bool,
) -> Dict[str, Any]:
    by_level: Dict[str, List[Dict[str, Any]]] = {
        level: [
            r for r in records if str(r.get("level")) == level
        ]
        for level in levels
    }
    level_summary: Dict[str, Any] = {}
    success_rates: Dict[str, float] = {}

    for level in levels:
        recs = by_level[level]
        recs.sort(key=lambda r: int(r["seed"]))
        n = len(recs)
        succ = sum(1 for r in recs if r.get("success"))
        rate = float(succ / n) if n else 0.0
        lo, hi = wilson_interval(succ, n)
        failure_counts = {cat: 0 for cat in FAILURE_CATEGORIES}
        for r in recs:
            mode = str(r.get("failure_mode", "unknown"))
            failure_counts[mode] = failure_counts.get(mode, 0) + 1
        success_by_seed = {
            str(int(r["seed"])): bool(r["success"]) for r in recs
        }
        level_dir = output_dir / "by_level" / level
        level_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(level_dir / "success_by_seed.json", success_by_seed)
        _write_json_atomic(
            level_dir / "episodes.json",
            {"level": level, "episodes": recs},
        )
        level_summary[level] = {
            "success_rate": rate,
            "num_success": succ,
            "num_episodes": n,
            "wilson_ci": [lo, hi],
            "failure_mode_counts": failure_counts,
            "success_by_seed": success_by_seed,
            "relative_drop_vs_L0": None,
        }
        success_rates[level] = rate

    l0_rate = success_rates.get("L0", 0.0)
    for level in levels:
        if l0_rate > 0.0:
            level_summary[level]["relative_drop_vs_L0"] = float(
                (l0_rate - success_rates[level]) / l0_rate
            )

    parity = None
    if not no_parity and "L0" in level_summary and ckpt_info.get("epoch") is not None:
        parity_path = (
            Path(ckpt_info["dir"])
            / f"eval_epoch_{int(ckpt_info['epoch'])}_{pose_name}"
            / "success_by_seed.json"
        )
        if parity_path.exists():
            try:
                train = {
                    int(k): bool(v)
                    for k, v in json.loads(parity_path.read_text()).items()
                }
                ours = {
                    int(k): bool(v)
                    for k, v in level_summary["L0"][
                        "success_by_seed"
                    ].items()
                }
                common = sorted(set(train) & set(ours))
                if common:
                    a = np.array([ours[i] for i in common], dtype=bool)
                    b = np.array([train[i] for i in common], dtype=bool)
                    parity = {
                        "path": str(parity_path),
                        "n": len(common),
                        "gate1_success_rate": float(a.mean()),
                        "train_success_rate": float(b.mean()),
                        "diff": float(a.mean() - b.mean()),
                        "agreement": float((a == b).mean()),
                    }
            except Exception as exc:
                parity = {"path": str(parity_path), "error": repr(exc)}

    summary = {
        "schema_version": 1,
        "meta": meta,
        "levels": level_summary,
        "l0_parity": parity,
    }
    _write_json_atomic(output_dir / "summary.json", summary)

    with (output_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "level",
                "success_rate",
                "num_success",
                "num_episodes",
                "ci_low",
                "ci_high",
                "relative_drop_vs_L0",
            ]
        )
        for level in levels:
            s = level_summary[level]
            writer.writerow(
                [
                    level,
                    f"{s['success_rate']:.6f}",
                    s["num_success"],
                    s["num_episodes"],
                    f"{s['wilson_ci'][0]:.6f}",
                    f"{s['wilson_ci'][1]:.6f}",
                    ""
                    if s["relative_drop_vs_L0"] is None
                    else f"{s['relative_drop_vs_L0']:.6f}",
                ]
            )

    with (output_dir / "records.csv").open("w", newline="") as f:
        fields = [
            "level",
            "seed",
            "success",
            "steps",
            "replans",
            "failure_mode",
            "max_lift_height_m",
            "min_eef_cube_dist_m",
            "total_reward",
            "first_success_step",
            "video_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record in sorted(
            records, key=lambda r: (str(r["level"]), int(r["seed"]))
        ):
            writer.writerow({k: record.get(k) for k in fields})

    return summary


def _validate_smoke(records: Sequence[Dict[str, Any]]) -> None:
    recs = [r for r in records if "noise" in r]
    if len(recs) != 2:
        raise RuntimeError(f"smoke expected 2 records, got {len(recs)}")
    l0 = next((r for r in recs if r["level"] == "L0"), None)
    l3 = next((r for r in recs if r["level"] == "L3"), None)
    if l0 is None or l3 is None:
        raise RuntimeError("smoke records must contain L0 and L3")
    n0 = l0["noise"][0]
    n3 = l3["noise"][0]
    if not np.allclose(np.asarray(n0["T_hat"]), np.asarray(n0["T_true"])):
        raise RuntimeError("smoke L0 T_hat != T_true")
    if not np.allclose(np.asarray(n0["K_hat"]), np.asarray(n0["K_true"])):
        raise RuntimeError("smoke L0 K_hat != K_true")
    if n0["focal_scale"] != 1.0:
        raise RuntimeError("smoke L0 focal_scale != 1.0")
    if np.allclose(np.asarray(n3["T_hat"]), np.asarray(n3["T_true"])):
        raise RuntimeError("smoke L3 T_hat == T_true")
    if not (0.85 <= float(n3["focal_scale"]) <= 1.15):
        raise RuntimeError("smoke L3 focal_scale out of range")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = _parse_args(argv)
    if cli.smoke:
        cli.levels = ["L0", "L3"]
        cli.num_seeds = 1
        cli.seed_start = 0
        cli.fresh = True
        cli.eval_save_n_video = 1
        out = Path(cli.output_dir).expanduser().resolve()
        if out.name != "smoke":
            cli.output_dir = str(out / "smoke")

    output_dir = Path(cli.output_dir).expanduser().resolve()
    if output_dir == REPO_ROOT or REPO_ROOT in output_dir.parents:
        raise SystemExit(
            f"output_dir {output_dir} is inside the repo; choose a path outside the repository"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"

    lock_fd = (output_dir / ".eval.lock").open("w")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another eval is already running in {output_dir}")

    try:
        if cli.fresh:
            _fresh_output(output_dir)

        if cli.aggregate_only:
            records = _read_records(records_path)
            if not records:
                raise SystemExit(f"no records found at {records_path}")
            config_path = (
                Path(cli.config_json)
                if cli.config_json
                else Path(cli.ckpt).resolve().parent / "config.json"
            )
            ckpt_path = Path(cli.ckpt).expanduser().resolve()
            ckpt_info = {
                "path": str(ckpt_path),
                "dir": str(ckpt_path.parent),
                "epoch": None,
                "size": ckpt_path.stat().st_size if ckpt_path.exists() else None,
                "sha256": None,
            }
            meta = {
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "checkpoint": ckpt_info,
                "levels": cli.levels,
                "num_seeds": cli.num_seeds,
                "seed_start": cli.seed_start,
                "noise_seed": cli.noise_seed,
                "pose_name": os.path.splitext(
                    os.path.basename(cli.test_poses_file)
                )[0],
            }
            _aggregate(
                records,
                cli.levels,
                output_dir,
                meta,
                ckpt_info,
                meta["pose_name"],
                cli.no_parity,
            )
            print(f"aggregated {len(records)} records in {output_dir}")
            return 0

        ckpt_path = Path(cli.ckpt).expanduser().resolve()
        if not ckpt_path.exists():
            raise SystemExit(f"checkpoint not found: {ckpt_path}")
        ckpt_dir = ckpt_path.parent
        config_path = (
            Path(cli.config_json)
            if cli.config_json
            else ckpt_dir / "config.json"
        )
        stats_path = (
            Path(cli.stats_json)
            if cli.stats_json
            else ckpt_dir / "dataset_stats.json"
        )
        if not config_path.exists():
            raise SystemExit(f"config not found: {config_path}")
        if not stats_path.exists():
            raise SystemExit(f"stats not found: {stats_path}")

        config = _load_json(config_path)
        stats = _load_json(stats_path)
        args = _build_eval_args(config, cli)
        pose_name = os.path.splitext(
            os.path.basename(cli.test_poses_file)
        )[0]
        pose_path = Path(args.camera_poses_dir) / os.path.basename(
            cli.test_poses_file
        )
        if not pose_path.exists():
            raise SystemExit(f"pose file not found: {pose_path}")
        if not Path(args.dataset_path).exists():
            raise SystemExit(f"dataset not found: {args.dataset_path}")
        if not args.use_plucker:
            raise SystemExit("checkpoint/config has use_plucker=False")
        if args.default_cam:
            raise SystemExit("Gate 1 requires default_cam=False")
        if args.num_side_cam not in (1, 2):
            raise SystemExit("num_side_cam must be 1 or 2")
        if torch.cuda.device_count() != 1:
            raise SystemExit(
                f"expected exactly 1 visible CUDA device, got {torch.cuda.device_count()}"
            )

        random.seed(cli.noise_seed)
        np.random.seed(cli.noise_seed)
        torch.manual_seed(cli.noise_seed)
        torch.cuda.manual_seed_all(cli.noise_seed)

        env, action_space, gl = _build_env(args)
        evaluator = NoisyPoseEvaluator(
            env=env,
            norm_stats=stats,
            dataset_path=args.dataset_path,
            args=args,
        )
        policy, ckpt = _load_policy(args, ckpt_path)
        ckpt_epoch = int(ckpt.get("epoch", -1))
        del ckpt
        torch.cuda.empty_cache()

        ckpt_info = {
            "path": str(ckpt_path),
            "dir": str(ckpt_path.parent),
            "epoch": ckpt_epoch,
            "size": ckpt_path.stat().st_size,
            "sha256": _sha256_file(ckpt_path),
        }
        run_config = {
            "schema_version": 1,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "hostname": os.uname().nodename,
            "args": vars(cli),
            "eval_args": {
                k: v for k, v in vars(args).items() if not k.startswith("_")
            },
            "checkpoint": ckpt_info,
            "config_json": {
                "path": str(config_path),
                "sha256": _sha256_file(config_path),
            },
            "stats_json": {
                "path": str(stats_path),
                "sha256": _sha256_file(stats_path),
            },
            "source_sha256": {
                "pose_noise.py": _sha256_file(
                    REPO_ROOT / "policy_robosuite" / "pose_noise.py"
                ),
                "eval_noisy_pose.py": _sha256_file(Path(__file__)),
                "eval.py": _sha256_file(
                    REPO_ROOT / "policy_robosuite" / "eval.py"
                ),
                "models/smolvla.py": _sha256_file(
                    REPO_ROOT / "policy_robosuite" / "models" / "smolvla.py"
                ),
            },
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "noise_thresholds": dict(FAILURE_THRESHOLDS),
        }
        existing = _read_records(records_path)
        old_run_config_path = output_dir / "run_config.json"
        if cli.resume and existing and old_run_config_path.exists():
            try:
                old_run_config = _load_json(old_run_config_path)
            except Exception:
                old_run_config = {}
            old_sha = (old_run_config.get("checkpoint") or {}).get("sha256")
            if old_sha and old_sha != ckpt_info["sha256"]:
                raise SystemExit(
                    "cannot --resume: checkpoint SHA-256 differs from the "
                    "existing run_config.json"
                )
            old_noise_seed = (old_run_config.get("args") or {}).get(
                "noise_seed"
            )
            if old_noise_seed is not None and int(old_noise_seed) != int(
                cli.noise_seed
            ):
                raise SystemExit(
                    "cannot --resume: noise_seed differs from the existing "
                    "run_config.json"
                )
        if existing and not cli.resume:
            raise SystemExit(
                f"{records_path} already has {len(existing)} records; "
                "use --resume or --fresh"
            )
        _write_json_atomic(output_dir / "run_config.json", run_config)
        completed = {
            (str(r["level"]), int(r["seed"])) for r in existing
        }
        records: List[Dict[str, Any]] = list(existing)

        total = len(cli.levels) * cli.num_seeds
        done_count = sum(
            1
            for level in cli.levels
            for seed in range(
                cli.seed_start, cli.seed_start + cli.num_seeds
            )
            if (level, seed) in completed
        )
        print(
            f"Gate 1 eval: {len(cli.levels)} levels x {cli.num_seeds} seeds "
            f"({done_count} already done), output={output_dir}"
        )

        for level in cli.levels:
            for seed in range(
                cli.seed_start, cli.seed_start + cli.num_seeds
            ):
                if (level, seed) in completed:
                    continue
                pose_set = _pose_set_for_seed(evaluator, pose_name, seed)
                noise_samples = _make_noise_samples(
                    pose_set,
                    evaluator.intrinsics,
                    level,
                    cli.noise_seed,
                    seed,
                )
                save_video = seed < cli.eval_save_n_video
                video_dir = output_dir / "videos" / level
                video_prefix = f"{level}_seed_{seed:03d}"

                record = evaluator.evaluate(
                    policy=policy,
                    save_path=str(video_dir),
                    video_prefix=video_prefix,
                    pose_name=pose_name,
                    episode_num=seed,
                    noise_samples=noise_samples,
                    flow_master_seed=cli.noise_seed,
                    save_video=save_video,
                )
                record.update(
                    {
                        "level": level,
                        "seed": int(seed),
                        "pose_name": pose_name,
                        "noise": [
                            pose_noise_sample_to_record(s)
                            for s in noise_samples
                        ],
                    }
                )
                with records_path.open("a") as f:
                    f.write(
                        json.dumps(
                            record, allow_nan=False, default=_json_default
                        )
                        + "\n"
                    )
                    f.flush()
                    os.fsync(f.fileno())
                records.append(record)
                print(
                    f"[{level} {seed:03d}] success={record['success']} "
                    f"steps={record['steps']} failure={record['failure_mode']} "
                    f"({record['wall_time_s']:.1f}s)"
                )

                if (
                    cli.renderer_check_every > 0
                    and (len(records) % cli.renderer_check_every == 0)
                ):
                    try:
                        if (
                            gl.GL_FRAMEBUFFER_COMPLETE
                            != gl.glCheckFramebufferStatus(
                                gl.GL_FRAMEBUFFER
                            )
                        ):
                            print("renderer fault detected; resetting env")
                            env.reset()
                    except Exception:
                        pass

        meta = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "hostname": os.uname().nodename,
            "checkpoint": ckpt_info,
            "config_json": str(config_path),
            "stats_json": str(stats_path),
            "levels": cli.levels,
            "num_seeds": cli.num_seeds,
            "seed_start": cli.seed_start,
            "noise_seed": cli.noise_seed,
            "pose_name": pose_name,
            "eval_save_n_video": cli.eval_save_n_video,
            "failure_thresholds": dict(FAILURE_THRESHOLDS),
        }
        summary = _aggregate(
            records,
            cli.levels,
            output_dir,
            meta,
            ckpt_info,
            pose_name,
            cli.no_parity,
        )
        print("summary:")
        for level in cli.levels:
            s = summary["levels"][level]
            print(
                f"  {level}: {s['num_success']}/{s['num_episodes']} "
                f"= {s['success_rate']:.3f} "
                f"CI={s['wilson_ci'][0]:.3f}-{s['wilson_ci'][1]:.3f} "
                f"failures={s['failure_mode_counts']}"
            )
        if cli.smoke:
            _validate_smoke(records)
            print("smoke OK")
        return 0
    finally:
        try:
            env.close()  # type: ignore[name-defined]
        except Exception:
            pass
        lock_fd.close()


if __name__ == "__main__":
    sys.exit(main())
