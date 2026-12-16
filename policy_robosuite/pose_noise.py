"""Camera pose / intrinsic noise utilities for Gate 1 evaluation.

Conventions
-----------
- Camera poses are 4x4 ``T_c2w`` matrices in the repository/robosuite camera
  frame (x=right, y=up, z=-forward).  Do not convert to OpenCV convention;
  ``PluckerEmbedder`` already handles the robosuite sign convention.
- Noise is right-composed: ``T_hat = T_c2w @ dT``.  The translation part of
  ``dT`` is expressed in the camera-local frame, so the perturbed camera
  center is ``t_hat = t + R_true @ dt_cam``.
- Intrinsic noise scales only the focal lengths ``fx``/``fy``; the principal
  point is left unchanged.
- Noise RNG is independent of the global ``numpy.random`` stream, which is
  used by robosuite for scene layout.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

SCHEMA_VERSION = 1
LEVELS = ("L0", "L1", "L2", "L3")


@dataclass(frozen=True)
class NoisePreset:
    """Noise amplitude for one level."""

    name: str
    pos_jitter_m: float
    rot_jitter_deg: float
    focal_scale_min: float = 1.0
    focal_scale_max: float = 1.0

    @property
    def is_identity(self) -> bool:
        return (
            self.pos_jitter_m == 0.0
            and self.rot_jitter_deg == 0.0
            and self.focal_scale_min == 1.0
            and self.focal_scale_max == 1.0
        )


#: L0-L3 presets from ``Project Design Plan.md`` section 3.2.
PRESETS: Dict[str, NoisePreset] = {
    "L0": NoisePreset("L0", 0.0, 0.0, 1.0, 1.0),
    "L1": NoisePreset("L1", 0.01, 2.0, 1.0, 1.0),
    "L2": NoisePreset("L2", 0.03, 5.0, 1.0, 1.0),
    "L3": NoisePreset("L3", 0.05, 10.0, 0.85, 1.15),
}


def get_preset(level: str) -> NoisePreset:
    key = str(level).upper()
    if key not in PRESETS:
        raise ValueError(f"Unknown noise level {level!r}; expected one of {LEVELS}")
    return PRESETS[key]


@dataclass(frozen=True)
class CanonicalNoiseDraw:
    """One unit-scale draw reused (and scaled) across L0-L3."""

    translation_unit: Tuple[float, float, float]
    rotation_unit: Tuple[float, float, float]
    focal_unit: float


@dataclass(frozen=True)
class PoseNoiseSample:
    """A single realized camera perturbation."""

    level: str
    master_seed: int
    episode_seed: int
    view_index: int
    pose_index: Optional[int]
    preset: NoisePreset
    delta_translation_m: np.ndarray
    delta_rot_euler_xyz_deg: np.ndarray
    focal_scale: float
    T_true: np.ndarray
    T_hat: np.ndarray
    K_true: np.ndarray
    K_hat: np.ndarray


#: Thresholds used by ``classify_failure``.  They are intentionally a single
#: module-level constant so that L0-L3 and every later method share exactly
#: the same failure-classification criteria.
FAILURE_THRESHOLDS: Dict[str, float] = {
    # Lift/environment success: cube_z > table_z + 0.04 m.
    "success_lift_margin_m": 0.04,
    # If the end effector never gets within this distance, classify the
    # episode as "missed_object" rather than "never_grasped".
    "missed_object_distance_m": 0.05,
}

FAILURE_CATEGORIES = (
    "success",
    "timeout",
    "missed_object",
    "never_grasped",
    "grasp_slip",
    "unknown",
)


def _validate_camera_pose(T: Any, *, name: str = "T_c2w", atol: float = 1e-5) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"{name} must have shape (4,4), got {T.shape}")
    if not np.allclose(T[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=atol):
        raise ValueError(f"{name} bottom row must be [0,0,0,1], got {T[3]}")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3, dtype=np.float64), atol=atol):
        raise ValueError(f"{name} rotation is not orthonormal")
    if not np.isclose(np.linalg.det(R), 1.0, atol=atol):
        raise ValueError(f"{name} rotation determinant must be +1")
    return T


def _validate_intrinsics(K: Any, *, name: str = "K", atol: float = 1e-6) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"{name} must have shape (3,3), got {K.shape}")
    if not np.allclose(K[2], np.array([0.0, 0.0, 1.0]), atol=atol):
        raise ValueError(f"{name} bottom row must be [0,0,1], got {K[2]}")
    if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
        raise ValueError(f"{name} focal lengths must be positive")
    return K


def canonical_noise_rng(
    master_seed: int,
    episode_seed: int,
    view_index: int = 0,
) -> np.random.Generator:
    """Return the deterministic generator for one (episode, view).

    The level is deliberately not part of the seed: L1/L2/L3 reuse the same
    canonical unit draw, scaled by their respective amplitudes.  This gives a
    nested dose-response perturbation while preserving the marginal uniform
    distributions specified in the plan.
    """

    parts = [int(master_seed), int(episode_seed), int(view_index)]
    if any(p < 0 for p in parts):
        raise ValueError("noise seed components must be non-negative")
    return np.random.default_rng(np.random.SeedSequence(parts))


def draw_canonical_noise(rng: np.random.Generator) -> CanonicalNoiseDraw:
    translation_unit = rng.uniform(-1.0, 1.0, size=3)
    rotation_unit = rng.uniform(-1.0, 1.0, size=3)
    focal_unit = float(rng.uniform(0.0, 1.0))
    return CanonicalNoiseDraw(
        translation_unit=tuple(float(v) for v in translation_unit),
        rotation_unit=tuple(float(v) for v in rotation_unit),
        focal_unit=focal_unit,
    )


def preset_delta(
    preset: NoisePreset,
    draw: CanonicalNoiseDraw,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Scale a canonical unit draw to the amplitudes of ``preset``."""

    delta_translation_m = np.asarray(draw.translation_unit, dtype=np.float64) * preset.pos_jitter_m
    delta_rot_euler_xyz_deg = np.asarray(draw.rotation_unit, dtype=np.float64) * preset.rot_jitter_deg
    if preset.focal_scale_min == preset.focal_scale_max:
        focal_scale = float(preset.focal_scale_min)
    else:
        focal_scale = float(
            preset.focal_scale_min
            + draw.focal_unit * (preset.focal_scale_max - preset.focal_scale_min)
        )
    return delta_translation_m, delta_rot_euler_xyz_deg, focal_scale


def compose_right(
    T_c2w: Any,
    delta_translation_m: Any,
    delta_rot_euler_xyz_deg: Any,
) -> np.ndarray:
    """Return ``T_c2w @ dT`` for a camera-local perturbation."""

    T = _validate_camera_pose(T_c2w)
    dt = np.asarray(delta_translation_m, dtype=np.float64).reshape(3)
    angles = np.asarray(delta_rot_euler_xyz_deg, dtype=np.float64).reshape(3)

    dT = np.eye(4, dtype=np.float64)
    dT[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    dT[:3, 3] = dt
    return T @ dT


def scale_focal(
    K: Any,
    focal_scale: float,
    *,
    scale_principal_point: bool = False,
) -> np.ndarray:
    """Scale ``fx``/``fy`` only; keep the principal point fixed by default."""

    K_arr = _validate_intrinsics(K)
    s = float(focal_scale)
    if s <= 0.0:
        raise ValueError(f"focal_scale must be positive, got {focal_scale}")
    K_hat = K_arr.copy()
    K_hat[0, 0] *= s
    K_hat[1, 1] *= s
    if scale_principal_point:
        K_hat[0, 2] *= s
        K_hat[1, 2] *= s
    return K_hat


def sample_pose_noise(
    T_c2w: Any,
    K: Any,
    preset: NoisePreset | str,
    *,
    master_seed: int,
    episode_seed: int,
    view_index: int = 0,
    pose_index: Optional[int] = None,
) -> PoseNoiseSample:
    """Sample one camera perturbation for an episode/view."""

    preset_obj = get_preset(preset) if isinstance(preset, str) else preset
    T = _validate_camera_pose(T_c2w)
    K_arr = _validate_intrinsics(K)

    if preset_obj.is_identity:
        return PoseNoiseSample(
            level=preset_obj.name,
            master_seed=int(master_seed),
            episode_seed=int(episode_seed),
            view_index=int(view_index),
            pose_index=None if pose_index is None else int(pose_index),
            preset=preset_obj,
            delta_translation_m=np.zeros(3, dtype=np.float64),
            delta_rot_euler_xyz_deg=np.zeros(3, dtype=np.float64),
            focal_scale=1.0,
            T_true=T.copy(),
            T_hat=T.copy(),
            K_true=K_arr.copy(),
            K_hat=K_arr.copy(),
        )

    rng = canonical_noise_rng(master_seed, episode_seed, view_index)
    draw = draw_canonical_noise(rng)
    delta_translation_m, delta_rot_euler_xyz_deg, focal_scale = preset_delta(preset_obj, draw)

    T_hat = compose_right(T, delta_translation_m, delta_rot_euler_xyz_deg)
    K_hat = scale_focal(K_arr, focal_scale)

    return PoseNoiseSample(
        level=preset_obj.name,
        master_seed=int(master_seed),
        episode_seed=int(episode_seed),
        view_index=int(view_index),
        pose_index=None if pose_index is None else int(pose_index),
        preset=preset_obj,
        delta_translation_m=delta_translation_m,
        delta_rot_euler_xyz_deg=delta_rot_euler_xyz_deg,
        focal_scale=focal_scale,
        T_true=T.copy(),
        T_hat=T_hat,
        K_true=K_arr.copy(),
        K_hat=K_hat,
    )


def pose_noise_sample_to_record(sample: PoseNoiseSample) -> Dict[str, Any]:
    """Convert a sample to a JSON-safe record (no numpy scalars)."""

    return {
        "schema_version": SCHEMA_VERSION,
        "level": sample.level,
        "master_seed": int(sample.master_seed),
        "episode_seed": int(sample.episode_seed),
        "view_index": int(sample.view_index),
        "pose_index": None if sample.pose_index is None else int(sample.pose_index),
        "preset": {
            "name": sample.preset.name,
            "pos_jitter_m": float(sample.preset.pos_jitter_m),
            "rot_jitter_deg": float(sample.preset.rot_jitter_deg),
            "focal_scale_min": float(sample.preset.focal_scale_min),
            "focal_scale_max": float(sample.preset.focal_scale_max),
        },
        "delta_translation_m": np.asarray(sample.delta_translation_m).tolist(),
        "delta_rot_euler_xyz_deg": np.asarray(sample.delta_rot_euler_xyz_deg).tolist(),
        "focal_scale": float(sample.focal_scale),
        "T_true": np.asarray(sample.T_true).tolist(),
        "T_hat": np.asarray(sample.T_hat).tolist(),
        "K_true": np.asarray(sample.K_true).tolist(),
        "K_hat": np.asarray(sample.K_hat).tolist(),
    }


def derive_flow_seed(master_seed: int, episode_seed: int, replan_index: int) -> int:
    """Deterministic Torch seed for flow-matching sampling at one replan.

    The level and method are deliberately excluded so that the same
    ``(master_seed, episode_seed, replan_index)`` gets the same noise draw
    across L0-L3 and across methods.
    """

    payload = f"{int(master_seed)}:{int(episode_seed)}:{int(replan_index)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion."""

    if n <= 0:
        return (0.0, 1.0)
    successes = int(successes)
    n = int(n)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def classify_failure(
    *,
    success: bool,
    grasped_any: Optional[bool],
    max_lift_height_m: Optional[float],
    min_eef_cube_dist_m: Optional[float],
    timed_out: bool,
    telemetry_available: bool = True,
    thresholds: Optional[Mapping[str, float]] = None,
) -> str:
    """Classify a failed episode using the shared ``FAILURE_THRESHOLDS``.

    Categories are intentionally coarse and are shared by L0-L3 and all later
    methods.  Raw telemetry is stored separately in the episode record.
    """

    th = dict(FAILURE_THRESHOLDS if thresholds is None else thresholds)
    if success:
        return "success"
    if not telemetry_available or grasped_any is None:
        return "unknown"

    if not grasped_any:
        if min_eef_cube_dist_m is None:
            return "timeout" if timed_out else "unknown"
        if min_eef_cube_dist_m > th["missed_object_distance_m"]:
            return "missed_object"
        return "never_grasped"

    # Grasped at least once but did not succeed: slipped out of the gripper,
    # or was held without reaching the lift margin.  ``max_lift_height_m`` is
    # retained in the episode record for finer analysis.
    return "grasp_slip"


__all__ = [
    "SCHEMA_VERSION",
    "LEVELS",
    "NoisePreset",
    "PRESETS",
    "get_preset",
    "CanonicalNoiseDraw",
    "PoseNoiseSample",
    "FAILURE_THRESHOLDS",
    "FAILURE_CATEGORIES",
    "canonical_noise_rng",
    "draw_canonical_noise",
    "preset_delta",
    "compose_right",
    "scale_focal",
    "sample_pose_noise",
    "pose_noise_sample_to_record",
    "derive_flow_seed",
    "wilson_interval",
    "classify_failure",
]
