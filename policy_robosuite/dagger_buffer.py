"""Incremental HDF5 buffer for DAgger expert-correction segments.

The existing training loader (``utils.EpisodicDataset``) reads ``states`` and
``actions`` from ``data/demo_i`` and renders images on the fly.  DAgger data
needs the *deployment-style* observation: RGB rendered from the true camera
pose and the Plücker raymap computed from the noisy pose/intrinsics.  Since
the injected noise is fixed for a whole episode, each segment stores the
episode geometry once (``T_true``, ``T_hat``, ``K_true``, ``K_hat``) instead
of images.

Schema
------
``/`` attrs: ``schema_version``, ``env_args`` (JSON str), ``action_space``,
``total``, ``method``, ``round``, ``dataset_path``.

``/data/demo_<i>/``:
- ``states``      float64 ``[T, S]`` (flattened MuJoCo state *before* step)
- ``actions``     float32 ``[T, 7]`` (raw expert ``eef_delta``)
- ``success_flags`` int8   ``[T]``
- ``T_true``/``T_hat`` float64 ``[V, 4, 4]``
- ``K_true``/``K_hat`` float64 ``[V, 3, 3]``
- group attr ``metadata_json`` plus scalar attrs.

Importing this module requires only numpy/h5py, so it is CPU-testable.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import h5py
import numpy as np

from pose_noise import _validate_camera_pose, _validate_intrinsics

BUFFER_SCHEMA_VERSION = 1


def _as_pose_stack(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f"{name} must have shape [V,4,4], got {arr.shape}")
    out = np.stack(
        [_validate_camera_pose(arr[i], name=f"{name}[{i}]") for i in range(arr.shape[0])]
    )
    return out


def _as_intrinsics_stack(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[1:] != (3, 3):
        raise ValueError(f"{name} must have shape [V,3,3], got {arr.shape}")
    out = np.stack(
        [_validate_intrinsics(arr[i], name=f"{name}[{i}]") for i in range(arr.shape[0])]
    )
    return out


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


@dataclass
class SegmentRecord:
    states: np.ndarray
    actions: np.ndarray
    success_flags: np.ndarray
    T_true: np.ndarray
    T_hat: np.ndarray
    K_true: np.ndarray
    K_hat: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "SegmentRecord":
        states = np.asarray(self.states, dtype=np.float64)
        actions = np.asarray(self.actions, dtype=np.float64)
        if states.ndim != 2 or states.shape[0] == 0:
            raise ValueError(f"states must be non-empty [T,S], got {states.shape}")
        if actions.shape != (states.shape[0], 7):
            raise ValueError(
                f"actions must be [T,7] with T={states.shape[0]}, got {actions.shape}"
            )
        if not np.all(np.isfinite(states)) or not np.all(np.isfinite(actions)):
            raise ValueError("non-finite states/actions")
        flags = np.asarray(self.success_flags, dtype=np.int8).reshape(-1)
        if flags.shape[0] != states.shape[0]:
            raise ValueError(
                f"success_flags length {flags.shape[0]} != T {states.shape[0]}"
            )
        self.states = states
        self.actions = actions
        self.success_flags = flags
        self.T_true = _as_pose_stack(self.T_true, "T_true")
        self.T_hat = _as_pose_stack(self.T_hat, "T_hat")
        self.K_true = _as_intrinsics_stack(self.K_true, "K_true")
        self.K_hat = _as_intrinsics_stack(self.K_hat, "K_hat")
        n_views = self.T_true.shape[0]
        for name in ("T_hat", "K_true", "K_hat"):
            if getattr(self, name).shape[0] != n_views:
                raise ValueError(f"{name} view count differs from T_true")
        self.metadata = _jsonable(self.metadata or {})
        return self

    @property
    def num_steps(self) -> int:
        return int(self.states.shape[0])

    def summary(self) -> Dict[str, Any]:
        first = self.actions[0] if self.num_steps else np.zeros(7)
        return {
            **{k: v for k, v in self.metadata.items()},
            "num_steps": self.num_steps,
            "first_action_pos_norm": float(np.linalg.norm(first[:3])),
            "first_action_ori_norm": float(np.linalg.norm(first[3:6])),
            "first_action_gripper": float(first[6]),
            "success": bool(self.metadata.get("episode_success", False)),
        }


def trim_takeover_prefix(
    segment: Dict[str, Any],
    drop: int,
    anchor0: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """Return a copy of an expert segment with the first ``drop`` frames removed.

    ``segment`` uses the ``run_expert_segment`` schema (``states``, ``actions``,
    ``success_flags``, ``num_steps``).  When ``anchor0`` (the absolute command
    before the first executed action) is available, the absolute command for
    the first *kept* action is recomputed; dropping frames without this
    correction would leave ``starting_abs_action`` pointing at a frame that is
    no longer stored.

    Returns ``None`` if nothing remains after trimming.
    """
    n_exec = int(segment["num_steps"])
    drop = min(max(0, int(drop)), n_exec)
    if drop >= n_exec:
        return None
    actions = np.asarray(segment["actions"], dtype=np.float64)
    states = np.asarray(segment["states"], dtype=np.float64)
    flags = np.asarray(segment["success_flags"], dtype=np.int8)
    starting_abs = None
    if anchor0 is not None:
        anchor0 = np.asarray(anchor0, dtype=np.float64)
        if drop > 0:
            starting_abs = np.concatenate(
                [
                    anchor0 + actions[: drop + 1].sum(axis=0)[:6],
                    [actions[drop][6]],
                ]
            )
        else:
            starting_abs = np.concatenate(
                [anchor0 + actions[0][:6], [actions[0][6]]]
            )
    return {
        "states": states[drop:],
        "actions": actions[drop:],
        "success_flags": flags[drop:],
        "starting_abs_action": starting_abs,
        "num_steps": n_exec - drop,
    }


def flush_segments(
    buffer: "DaggerBufferWriter",
    segments: Sequence[Dict[str, Any]],
    *,
    success: bool,
    level: str,
    seed: int,
    method: str,
    noise_master_seed: int,
    pose_ctx: Any,
    only_successful_episodes: bool,
    expert_steps_requested: int,
    expert_steps_total: int,
    episode_steps: int,
) -> Dict[str, int]:
    """Flush in-memory episode segments to the HDF5 buffer.

    Segments are collected during the episode and only written after it ends,
    so ``only_successful_episodes`` can drop the whole episode atomically.
    Returns the number of written segments / expert steps (the rollout summary
    still reports the total executed interventions separately).
    """
    result = {"written_segments": 0, "written_expert_steps": 0}
    if only_successful_episodes and not success:
        return result
    for seg_index, seg in enumerate(segments):
        metadata = {
            "level": level,
            "seed": int(seed),
            "episode_index": int(seed),
            "segment_index": int(seg_index),
            "method": method,
            "noise_master_seed": int(noise_master_seed),
            "pose_indices": list(getattr(pose_ctx, "pose_indices", [])),
            "view_indices": list(getattr(pose_ctx, "view_indices", [])),
            "trigger_step": int(seg["trigger_step"]),
            "trigger_reason": seg["reason"],
            "takeover_start_step": int(seg["takeover_start_step"]),
            "episode_success": bool(success),
            "episode_steps": int(episode_steps),
            "expert_budget_requested": int(expert_steps_requested),
            "expert_budget_executed": int(expert_steps_total),
        }
        if seg.get("starting_abs_action") is not None:
            metadata["starting_abs_action"] = seg["starting_abs_action"]
        buffer.append(
            states=seg["states"],
            actions=seg["actions"],
            T_true=pose_ctx.T_true,
            T_hat=pose_ctx.T_hat,
            K_true=pose_ctx.K_true,
            K_hat=pose_ctx.K_hat,
            success_flags=seg["success_flags"],
            metadata=metadata,
        )
        result["written_segments"] += 1
        result["written_expert_steps"] += int(len(seg["actions"]))
    return result


def read_env_metadata(dataset_path: Path) -> tuple[Dict[str, Any], str]:
    """Read ``env_args`` / ``action_space`` from an existing demo HDF5."""
    with h5py.File(str(dataset_path), "r") as f:
        env_args_raw = f["data"].attrs["env_args"]
        action_space = f["data"].attrs["action_space"]
    if isinstance(action_space, bytes):
        action_space = action_space.decode("utf-8")
    env_args = json.loads(env_args_raw) if isinstance(env_args_raw, str) else json.loads(
        env_args_raw.decode("utf-8")
    )
    if action_space != "eef_delta":
        raise ValueError(f"expected eef_delta dataset, got {action_space}")
    return env_args, action_space


class DaggerBufferWriter:
    """Append-only HDF5 writer; supports cumulative rounds."""

    def __init__(
        self,
        path: os.PathLike | str,
        env_args: Dict[str, Any],
        action_space: str = "eef_delta",
        *,
        method: str = "uncertainty",
        round_index: int = 0,
        dataset_path: Optional[str] = None,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(str(self.path), "a")
        data = self._file.require_group("data")
        attrs = data.attrs
        attrs["schema_version"] = BUFFER_SCHEMA_VERSION
        attrs["env_args"] = json.dumps(env_args)
        attrs["action_space"] = str(action_space)
        if "total" not in attrs:
            attrs["total"] = 0
        attrs["method"] = str(method)
        attrs["round"] = int(round_index)
        attrs["dataset_path"] = str(dataset_path or "")
        if "created_at" not in attrs:
            attrs["created_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._data = data
        self._demo_count = int(attrs["total"])

    @property
    def demo_count(self) -> int:
        return self._demo_count

    def append(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        T_true: np.ndarray,
        T_hat: np.ndarray,
        K_true: np.ndarray,
        K_hat: np.ndarray,
        success_flags: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        record = SegmentRecord(
            states=states,
            actions=actions,
            success_flags=(
                np.zeros(len(actions), dtype=np.int8)
                if success_flags is None
                else success_flags
            ),
            T_true=T_true,
            T_hat=T_hat,
            K_true=K_true,
            K_hat=K_hat,
            metadata=metadata or {},
        ).validate()

        key = f"demo_{self._demo_count}"
        group = self._data.create_group(key)
        group.create_dataset("states", data=record.states, dtype=np.float64)
        group.create_dataset("actions", data=record.actions, dtype=np.float32)
        group.create_dataset(
            "success_flags", data=record.success_flags, dtype=np.int8
        )
        group.create_dataset("T_true", data=record.T_true, dtype=np.float64)
        group.create_dataset("T_hat", data=record.T_hat, dtype=np.float64)
        group.create_dataset("K_true", data=record.K_true, dtype=np.float64)
        group.create_dataset("K_hat", data=record.K_hat, dtype=np.float64)
        group.create_dataset(
            "rewards", data=np.zeros(record.num_steps, dtype=np.float32)
        )
        group.create_dataset(
            "dones", data=np.zeros(record.num_steps, dtype=np.int8)
        )
        group.attrs["metadata_json"] = json.dumps(record.metadata)
        for key_name, value in record.metadata.items():
            if isinstance(value, (str, int, float, bool)) and value is not None:
                group.attrs[key_name] = value
        self._demo_count += 1
        self._data.attrs["total"] = self._demo_count
        self._file.flush()
        return key

    append_demo = append

    def close(self) -> None:
        try:
            self._file.flush()
        finally:
            self._file.close()

    def __enter__(self) -> "DaggerBufferWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class DaggerBufferReader:
    """Read segments back for the DAgger dataset."""

    def __init__(self, path: os.PathLike | str):
        self.path = Path(path)
        self._file = h5py.File(str(self.path), "r")
        self._data = self._file["data"]
        self._keys = sorted(
            (k for k in self._data.keys() if k.startswith("demo_")),
            key=lambda k: int(k.split("_")[-1]),
        )

    def __len__(self) -> int:
        return len(self._keys)

    def metadata(self) -> Dict[str, Any]:
        attrs = dict(self._data.attrs)
        out = {}
        for k, v in attrs.items():
            if isinstance(v, bytes):
                v = v.decode("utf-8")
            out[k] = v
        if "env_args" in out and isinstance(out["env_args"], str):
            try:
                out["env_args"] = json.loads(out["env_args"])
            except json.JSONDecodeError:
                pass
        return out

    def load(self, index: int) -> SegmentRecord:
        group = self._data[self._keys[int(index)]]
        metadata = {}
        if "metadata_json" in group.attrs:
            raw = group.attrs["metadata_json"]
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            metadata = json.loads(raw)
        record = SegmentRecord(
            states=np.asarray(group["states"][:], dtype=np.float64),
            actions=np.asarray(group["actions"][:], dtype=np.float64),
            success_flags=np.asarray(group["success_flags"][:], dtype=np.int8),
            T_true=np.asarray(group["T_true"][:], dtype=np.float64),
            T_hat=np.asarray(group["T_hat"][:], dtype=np.float64),
            K_true=np.asarray(group["K_true"][:], dtype=np.float64),
            K_hat=np.asarray(group["K_hat"][:], dtype=np.float64),
            metadata=metadata,
        )
        return record.validate()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "DaggerBufferReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def read_all_buffers(paths: Sequence[os.PathLike | str]) -> List[SegmentRecord]:
    records: List[SegmentRecord] = []
    for path in paths:
        with DaggerBufferReader(path) as reader:
            records.extend(reader.load(i) for i in range(len(reader)))
    return records


def read_buffer_metadata(path: os.PathLike | str) -> Dict[str, Any]:
    with DaggerBufferReader(path) as reader:
        return reader.metadata()


# Backwards-friendly alias for the planned class name.
DaggerBuffer = DaggerBufferWriter
