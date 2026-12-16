"""CPU-only tests for Gate 1 camera pose/intrinsic noise utilities.

Run from the repository root:

    python -m pytest -q -p no:cacheprovider tests/test_pose_noise.py
    # or
    python tests/test_pose_noise.py

No robosuite, MuJoCo, GPU, or demo data is required.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "policy_robosuite"))

import pose_noise as pn  # noqa: E402
from cam_embedding import PluckerEmbedder  # noqa: E402


def _make_pose(rng: np.random.Generator) -> np.ndarray:
    angles = rng.uniform(-60.0, 60.0, size=3)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    T[:3, 3] = rng.uniform(-0.5, 0.5, size=3)
    return T


def _make_K() -> np.ndarray:
    return np.array(
        [[256.0, 0.0, 128.0], [0.0, 256.0, 128.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def test_presets_and_l0_identity() -> None:
    assert pn.LEVELS == ("L0", "L1", "L2", "L3")
    assert pn.get_preset("L0").is_identity
    assert not pn.get_preset("L1").is_identity

    rng = np.random.default_rng(0)
    T = _make_pose(rng)
    K = _make_K()
    sample = pn.sample_pose_noise(
        T, K, "L0", master_seed=7, episode_seed=3, view_index=0, pose_index=3
    )
    assert sample.level == "L0"
    assert np.array_equal(sample.T_hat, sample.T_true)
    assert np.array_equal(sample.K_hat, sample.K_true)
    assert np.array_equal(sample.delta_translation_m, np.zeros(3))
    assert np.array_equal(sample.delta_rot_euler_xyz_deg, np.zeros(3))
    assert sample.focal_scale == 1.0


def test_se3_legality_and_bounds() -> None:
    K = _make_K()
    rng = np.random.default_rng(1)
    for level, preset in pn.PRESETS.items():
        for seed in range(10):
            T = _make_pose(np.random.default_rng(100 + seed))
            sample = pn.sample_pose_noise(
                T, K, level, master_seed=11, episode_seed=seed, view_index=0
            )
            T_hat = sample.T_hat
            assert T_hat.shape == (4, 4)
            assert np.allclose(T_hat[3], [0.0, 0.0, 0.0, 1.0])
            R = T_hat[:3, :3]
            assert np.allclose(R.T @ R, np.eye(3), atol=1e-8)
            assert abs(np.linalg.det(R) - 1.0) < 1e-8
            assert np.all(np.abs(sample.delta_translation_m) <= preset.pos_jitter_m + 1e-12)
            assert np.all(np.abs(sample.delta_rot_euler_xyz_deg) <= preset.rot_jitter_deg + 1e-12)
            assert preset.focal_scale_min - 1e-12 <= sample.focal_scale <= preset.focal_scale_max + 1e-12


def test_right_composition_translation_formula() -> None:
    rng = np.random.default_rng(2)
    T = _make_pose(rng)
    K = _make_K()
    sample = pn.sample_pose_noise(
        T, K, "L2", master_seed=3, episode_seed=4, view_index=0
    )
    R_delta = Rotation.from_euler(
        "xyz", sample.delta_rot_euler_xyz_deg, degrees=True
    ).as_matrix()
    assert np.allclose(sample.T_hat[:3, :3], T[:3, :3] @ R_delta, atol=1e-10)
    expected_t = T[:3, 3] + T[:3, :3] @ sample.delta_translation_m
    assert np.allclose(sample.T_hat[:3, 3], expected_t, atol=1e-10)

    # Even with zero rotation, a camera-local translation is rotated into the
    # world frame by R_true: t_hat = t + R_true @ dt.
    dt = np.array([0.01, -0.02, 0.03])
    T_hat = pn.compose_right(T, dt, np.zeros(3))
    assert np.allclose(T_hat[:3, 3], T[:3, 3] + T[:3, :3] @ dt, atol=1e-12)
    assert np.allclose(T_hat[:3, :3], T[:3, :3], atol=1e-12)


def test_nested_canonical_draws_across_levels() -> None:
    rng = np.random.default_rng(5)
    T = _make_pose(rng)
    K = _make_K()
    kwargs = dict(master_seed=123, episode_seed=9, view_index=0)
    s1 = pn.sample_pose_noise(T, K, "L1", **kwargs)
    s2 = pn.sample_pose_noise(T, K, "L2", **kwargs)
    s3 = pn.sample_pose_noise(T, K, "L3", **kwargs)

    assert np.allclose(s1.delta_translation_m, s3.delta_translation_m * (0.01 / 0.05))
    assert np.allclose(s2.delta_translation_m, s3.delta_translation_m * (0.03 / 0.05))
    assert np.allclose(s1.delta_rot_euler_xyz_deg, s3.delta_rot_euler_xyz_deg * (2.0 / 10.0))
    assert np.allclose(s2.delta_rot_euler_xyz_deg, s3.delta_rot_euler_xyz_deg * (5.0 / 10.0))
    assert s1.focal_scale == 1.0
    assert s2.focal_scale == 1.0
    assert 0.85 <= s3.focal_scale <= 1.15


def test_focal_scaling_keeps_principal_point() -> None:
    K = _make_K()
    K_hat = pn.scale_focal(K, 1.1)
    assert np.isclose(K_hat[0, 0], K[0, 0] * 1.1)
    assert np.isclose(K_hat[1, 1], K[1, 1] * 1.1)
    assert K_hat[0, 2] == K[0, 2]
    assert K_hat[1, 2] == K[1, 2]
    assert K_hat[2, 2] == 1.0

    K_pp = pn.scale_focal(K, 1.1, scale_principal_point=True)
    assert np.isclose(K_pp[0, 2], K[0, 2] * 1.1)
    assert np.isclose(K_pp[1, 2], K[1, 2] * 1.1)


def test_determinism_and_global_rng_independence() -> None:
    rng = np.random.default_rng(7)
    T = _make_pose(rng)
    K = _make_K()
    kwargs = dict(master_seed=42, episode_seed=5, view_index=0)
    a = pn.sample_pose_noise(T, K, "L3", **kwargs)
    np.random.seed(999)
    np.random.rand(100)
    b = pn.sample_pose_noise(T, K, "L3", **kwargs)
    assert np.allclose(a.T_hat, b.T_hat)
    assert np.allclose(a.K_hat, b.K_hat)
    assert np.allclose(a.delta_translation_m, b.delta_translation_m)
    assert np.allclose(a.delta_rot_euler_xyz_deg, b.delta_rot_euler_xyz_deg)
    assert a.focal_scale == b.focal_scale

    c = pn.sample_pose_noise(T, K, "L3", master_seed=43, episode_seed=5, view_index=0)
    assert not np.allclose(a.T_hat, c.T_hat)


def test_flow_seed_pairing() -> None:
    a = pn.derive_flow_seed(0, 3, 5)
    b = pn.derive_flow_seed(0, 3, 5)
    c = pn.derive_flow_seed(0, 3, 6)
    assert a == b
    assert a != c
    assert 0 <= a < (1 << 63)


def test_plucker_clean_vs_noisy() -> None:
    rng = np.random.default_rng(11)
    T = _make_pose(rng)
    K = _make_K()
    embedder = PluckerEmbedder(img_size=256, device="cpu")

    def embed(T_mat: np.ndarray, K_mat: np.ndarray) -> dict:
        K_t = torch.from_numpy(K_mat.astype(np.float32)).unsqueeze(0)
        T_t = torch.from_numpy(T_mat.astype(np.float32)).unsqueeze(0)
        return embedder(K_t, T_t)

    clean = embed(T, K)["plucker"]
    assert clean.shape == (1, 256, 256, 6)
    assert torch.isfinite(clean).all()

    l0 = pn.sample_pose_noise(T, K, "L0", master_seed=1, episode_seed=2)
    out0 = embed(l0.T_hat, l0.K_hat)["plucker"]
    assert torch.allclose(clean, out0, atol=0.0)

    l3 = pn.sample_pose_noise(T, K, "L3", master_seed=1, episode_seed=2)
    out3 = embed(l3.T_hat, l3.K_hat)
    assert not torch.allclose(out0, out3["plucker"], atol=1e-5)
    assert torch.isfinite(out3["plucker"]).all()
    origins = out3["origins"]
    assert torch.allclose(
        origins[0, 0, 0], torch.from_numpy(l3.T_hat[:3, 3].astype(np.float32)), atol=1e-5
    )
    norms = torch.linalg.norm(out3["viewdirs"], dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    cross = torch.cross(out3["origins"], out3["viewdirs"], dim=-1)
    assert torch.allclose(out3["plucker"][..., :3], cross, atol=1e-5)


def test_json_record_serialization() -> None:
    rng = np.random.default_rng(13)
    T = _make_pose(rng)
    K = _make_K()
    sample = pn.sample_pose_noise(T, K, "L3", master_seed=2, episode_seed=3)
    record = pn.pose_noise_sample_to_record(sample)
    text = json.dumps(record, allow_nan=False)
    loaded = json.loads(text)
    assert loaded["level"] == "L3"
    assert isinstance(loaded["T_true"], list)
    assert len(loaded["T_true"]) == 4
    assert loaded["preset"]["name"] == "L3"
    assert "delta_translation_m" in loaded and "K_hat" in loaded


def test_failure_classifier() -> None:
    assert pn.classify_failure(
        success=True,
        grasped_any=None,
        max_lift_height_m=None,
        min_eef_cube_dist_m=None,
        timed_out=False,
        telemetry_available=False,
    ) == "success"
    assert pn.classify_failure(
        success=False,
        grasped_any=None,
        max_lift_height_m=None,
        min_eef_cube_dist_m=None,
        timed_out=False,
        telemetry_available=False,
    ) == "unknown"
    assert pn.classify_failure(
        success=False,
        grasped_any=False,
        max_lift_height_m=0.0,
        min_eef_cube_dist_m=0.1,
        timed_out=True,
    ) == "missed_object"
    assert pn.classify_failure(
        success=False,
        grasped_any=False,
        max_lift_height_m=0.0,
        min_eef_cube_dist_m=0.01,
        timed_out=True,
    ) == "never_grasped"
    assert pn.classify_failure(
        success=False,
        grasped_any=True,
        max_lift_height_m=0.05,
        min_eef_cube_dist_m=0.01,
        timed_out=False,
    ) == "grasp_slip"
    assert pn.classify_failure(
        success=False,
        grasped_any=False,
        max_lift_height_m=None,
        min_eef_cube_dist_m=None,
        timed_out=True,
    ) == "timeout"


def test_test_cameras_pose_file() -> None:
    path = REPO_ROOT / "policy_robosuite" / "camera_poses" / "test_cameras.json"
    with path.open() as f:
        data = json.load(f)
    poses = data["poses"]
    assert len(poses) >= 50
    for item in poses[:50]:
        # The committed test_cameras.json is a flat list of 4x4 matrices:
        # one camera pose per entry (two adjacent entries per seed for 2-cam).
        T = np.asarray(item, dtype=np.float64)
        assert T.shape == (4, 4)
        assert np.allclose(T[3], [0.0, 0.0, 0.0, 1.0])
        R = T[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-4)
        assert abs(np.linalg.det(R) - 1.0) < 1e-4


def test_wilson_interval() -> None:
    low, high = pn.wilson_interval(0, 50)
    assert low == 0.0 and 0.0 < high < 0.1
    low, high = pn.wilson_interval(50, 50)
    assert 0.9 < low < 1.0 and high == 1.0
    low, high = pn.wilson_interval(25, 50)
    assert low < 0.5 < high
    assert pn.wilson_interval(0, 0) == (0.0, 1.0)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all pose-noise tests passed")
