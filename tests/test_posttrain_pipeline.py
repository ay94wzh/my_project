"""CPU-only tests for Day 3: expert takeover + uncertainty trigger.

Run from the repository root::

    python -m pytest -q -p no:cacheprovider tests/test_posttrain_pipeline.py

No robosuite, MuJoCo, GPU, checkpoint, or demo data is required; robosuite is
imported lazily by ``expert_wrapper`` and is monkeypatched in the takeover
tests.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "policy_robosuite"))

import expert_wrapper as ew  # noqa: E402
import uncertainty_trigger as ut  # noqa: E402


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _obs(
    cube_z: float = 0.82,
    table_z: float = 0.80,
    grasped: bool = False,
    env_success: bool = False,
    gripper_sum: float = 0.08,
    distance: float = 0.20,
) -> ew.TakeoverObservation:
    return ew.TakeoverObservation(
        cube_pos=np.array([0.10, 0.0, cube_z], dtype=np.float64),
        table_z=table_z,
        eef_pos=np.array([0.10, 0.0, 0.90], dtype=np.float64),
        eef_aa=np.zeros(3, dtype=np.float64),
        gripper_qpos_sum=gripper_sum,
        grasped=grasped,
        env_success=env_success,
        cube_distance=distance,
    )


class FakeController:
    def __init__(self, abs_action: np.ndarray):
        self.abs_action = np.asarray(abs_action, dtype=np.float64)
        self.current_phase = 0
        self.phase_start_step = 0
        self.success_detected = False
        self.success_start_step = 0
        self.done = False
        self.freeze_pos = None
        self.freeze_ori_mat = None
        self.calls = []

    def get_real_time_action(self, step_num):
        self.calls.append(int(step_num))
        return self.abs_action.copy()


class FakeEnv:
    def __init__(self, last_abs_pose):
        self._asw_last_abs_pose = np.asarray(last_abs_pose, dtype=np.float64)
        self.sim = types.SimpleNamespace(forward=lambda: None)
        self.steps = []
        self.success = False

    def step(self, delta):
        delta = np.asarray(delta, dtype=np.float64)
        self._asw_last_abs_pose = self._asw_last_abs_pose + delta[:6]
        self.steps.append(delta.copy())
        return None, 0.0, False, {}

    def _check_success(self):
        return bool(self.success)


def _patch_takeover_io(monkeypatch, observation=None, measured=None):
    monkeypatch.setattr(
        ew,
        "observe_takeover_state",
        lambda env, eef_site_name=ew.EEF_SITE_NAME: observation or _obs(),
    )
    monkeypatch.setattr(
        ew,
        "measured_eef_pose",
        lambda env, eef_site_name=ew.EEF_SITE_NAME: (
            np.zeros(6, dtype=np.float64) if measured is None else measured
        ),
    )


# --------------------------------------------------------------------------- #
# Expert wrapper: pure action conversion
# --------------------------------------------------------------------------- #


def test_planner_abs_to_delta_exact():
    abs_action = np.array([0.1, -0.2, 0.3, 0.01, 0.02, -0.03, 1.0])
    last = np.array([0.05, -0.1, 0.2, 0.0, 0.01, -0.01])
    delta = ew.planner_action_to_delta(abs_action, last)
    assert delta.shape == (7,)
    assert np.array_equal(delta[:6], abs_action[:6] - last)
    assert delta[6] == 1.0
    assert np.allclose(last + delta[:6], abs_action[:6])


def test_asw_reconstruction_equals_planner_abs():
    abs_action = np.array([0.1, -0.2, 0.3, 0.01, 0.02, -0.03, -1.0])
    last = np.array([0.05, -0.1, 0.2, 0.0, 0.01, -0.01])
    delta = ew.planner_action_to_delta(abs_action, last)
    reconstructed = last + delta[:6]
    assert np.allclose(reconstructed, abs_action[:6], atol=1e-15)
    assert delta[6] == -1.0


def test_reconstruct_last_abs_pose_matches_generator_semantics():
    rng = np.random.default_rng(0)
    site0 = rng.normal(size=6)
    actions = rng.normal(size=(8, 7))
    starting_abs_action = site0 + actions[0, :6]
    for t in range(actions.shape[0]):
        expected = site0 + actions[:t, :6].sum(axis=0)
        got = ew.reconstruct_last_abs_pose(site0, actions, t)
        assert np.allclose(got, expected, atol=1e-15)

    t = 4
    got = ew.reconstruct_last_abs_pose(site0, actions, t)
    alt = starting_abs_action + actions[1:t, :6].sum(axis=0)
    assert np.allclose(got, alt, atol=1e-15)
    naive = starting_abs_action + actions[:t, :6].sum(axis=0)
    assert np.allclose(naive - got, actions[0, :6], atol=1e-15)


def test_reconstruct_last_abs_pose_validation():
    with pytest.raises(ValueError):
        ew.reconstruct_last_abs_pose(np.zeros(5), np.zeros((3, 7)), 0)
    with pytest.raises(ValueError):
        ew.reconstruct_last_abs_pose(np.zeros(6), np.zeros((3, 7)), 4)


# --------------------------------------------------------------------------- #
# Expert wrapper: phase inference
# --------------------------------------------------------------------------- #


def test_infer_phase_env_success():
    decision = ew.infer_takeover_phase(_obs(env_success=True))
    assert decision.phase == 5
    assert decision.done is True
    assert decision.success_detected is True
    assert decision.reason == "env_success"


def test_infer_phase_grasped_lifts():
    decision = ew.infer_takeover_phase(
        _obs(grasped=True, cube_z=0.82, table_z=0.80)
    )
    assert decision.phase == 4
    assert decision.done is False
    assert decision.success_detected is False
    assert decision.reason == "grasped_lift"


def test_infer_phase_grasped_high():
    decision = ew.infer_takeover_phase(
        _obs(grasped=True, cube_z=1.05, table_z=0.80)
    )
    assert decision.phase == 4
    assert decision.success_detected is True
    assert decision.reason == "grasped_high"


def test_infer_phase_ungrasped_restarts():
    decision = ew.infer_takeover_phase(
        _obs(grasped=False, gripper_sum=0.08, distance=0.20)
    )
    assert decision.phase == 0
    assert decision.reason == "ungrasped_reapproach"


def test_infer_phase_closed_but_ungrasped_restarts():
    # Closed gripper near the cube but no contact: must re-approach, not lift.
    decision = ew.infer_takeover_phase(
        _obs(grasped=False, gripper_sum=0.04, distance=0.02)
    )
    assert decision.phase == 0
    assert decision.reason == "ungrasped_reapproach"


def test_infer_phase_not_recoverable():
    decision = ew.infer_takeover_phase(
        _obs(grasped=False, cube_z=0.70, table_z=0.80)
    )
    assert decision.recoverable is False
    assert decision.phase == 0


# --------------------------------------------------------------------------- #
# Expert wrapper: takeover class
# --------------------------------------------------------------------------- #


def test_expert_takeover_uses_env_last_abs_pose(monkeypatch):
    last = np.array([0.10, 0.20, 0.30, 0.01, 0.02, 0.03])
    abs_action = np.array([0.12, 0.20, 0.30, 0.01, 0.02, 0.03, 1.0])
    env = FakeEnv(last)
    fake = FakeController(abs_action)
    _patch_takeover_io(monkeypatch)
    tk = ew.ExpertTakeover(
        env,
        controller=fake,
        phase_decision=ew.PhaseDecision(0, False, False, True, "test"),
    )
    delta = tk.act()
    assert np.allclose(delta[:6], abs_action[:6] - last)
    assert delta[6] == 1.0
    assert tk.step == 1
    env.step(delta)
    assert np.allclose(env._asw_last_abs_pose, abs_action[:6])
    assert fake.calls == [0]


def test_expert_takeover_rejects_bad_last_abs(monkeypatch):
    env = FakeEnv(np.zeros(6))
    fake = FakeController(np.zeros(7))
    _patch_takeover_io(monkeypatch)
    with pytest.raises(ValueError):
        ew.ExpertTakeover(
            env,
            last_abs_pose=np.zeros(5),
            controller=fake,
            phase_decision=ew.PhaseDecision(0, False, False, True, "test"),
        )


def test_expert_takeover_rejects_unwrapped_env(monkeypatch):
    _patch_takeover_io(monkeypatch)
    with pytest.raises(ValueError):
        ew.ExpertTakeover(object(), controller=FakeController(np.zeros(7)))


def test_check_delta_cap():
    measured = np.zeros(6)
    last = measured + np.array([0.05, 0, 0, 0, 0, 0])
    planner_abs = np.concatenate(
        [measured + np.array([0.02, 0, 0, 0.10, 0, 0]), [1.0]]
    )
    report = ew.check_delta_cap(planner_abs, last, measured)
    assert report["pos_ok"] is True
    assert report["ori_ok"] is True
    assert report["reconstruction_error"] <= 1e-12
    assert np.isclose(report["pos_bound"], 0.02 + 0.05 + 1e-6)
    assert np.isclose(report["ori_bound"], 0.10 + 0.0 + 1e-6)

    oversized = np.concatenate(
        [measured + np.array([0.05, 0, 0, 0, 0, 0]), [1.0]]
    )
    bad = ew.check_delta_cap(oversized, measured, measured)
    assert bad["pos_ok"] is False
    assert bad["reconstruction_error"] <= 1e-12


# --------------------------------------------------------------------------- #
# Trigger: noise / sigma
# --------------------------------------------------------------------------- #


def test_probe_noise_determinism_and_rng_isolation():
    before = torch.get_rng_state().clone()
    a = ut.make_probe_noise(4, 5, 7, seed=123)
    after = torch.get_rng_state().clone()
    b = ut.make_probe_noise(4, 5, 7, seed=123)
    c = ut.make_probe_noise(4, 5, 7, seed=124)
    assert torch.equal(before, after)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
    assert a.shape == (4, 5, 7)
    assert torch.isfinite(a).all()


def test_sigma_known_value():
    m, k, d = 4, 3, 7
    s = 0.5
    sign = np.array([1.0, -1.0, 1.0, -1.0])[:, None]
    chunks = np.zeros((m, k, d))
    chunks[:, :, 0] = s * sign
    chunks[:, :, 1] = s * sign
    chunks[:, :, 2] = s * sign
    chunks[:, :, 3] = 2 * s * sign
    chunks[:, :, 4] = 2 * s * sign
    chunks[:, :, 5] = 2 * s * sign
    chunks[:, :, 6] = 0.0
    stats = ut.compute_sigma(chunks, horizon=k)
    assert np.isclose(stats.sigma_pos, s)
    assert np.isclose(stats.sigma_ori, 2 * s)
    assert np.isclose(stats.sigma_grip, 0.0)
    assert np.isclose(stats.sigma_6d, np.sqrt(2.5) * s)
    assert np.isclose(stats.sigma_all, np.sqrt(15.0 / 7.0) * s)


def test_sigma_uses_first_k_steps():
    m, k, d = 4, 3, 7
    sign = np.array([1.0, -1.0, 1.0, -1.0])[:, None]
    chunks = np.zeros((m, k, d))
    chunks[:, 2, :3] = 0.5 * sign
    assert ut.compute_sigma(chunks, horizon=2).sigma_6d == 0.0
    assert ut.compute_sigma(chunks, horizon=3).sigma_6d > 0.0


def test_sigma_validation():
    with pytest.raises(ValueError):
        ut.compute_sigma(np.zeros((1, 3, 7)), horizon=2)
    with pytest.raises(ValueError):
        ut.compute_sigma(np.zeros((4, 0, 7)), horizon=2)
    with pytest.raises(ValueError):
        ut.compute_sigma(np.zeros((4, 3, 7)), horizon=0)


# --------------------------------------------------------------------------- #
# Trigger: stall / decisions / threshold
# --------------------------------------------------------------------------- #


def test_stall_detector_improving_no_trigger():
    det = ut.ProgressStallDetector(window=40, min_progress=0.01)
    for i in range(41):
        det.observe(i * 0.001)
    assert det.stalled is False
    assert det.displacement is not None and det.displacement > 0.01


def test_stall_detector_flat_triggers():
    det = ut.ProgressStallDetector(window=40, min_progress=0.01)
    for _ in range(41):
        det.observe(0.0)
    assert det.stalled is True


def test_stall_detector_slow_drift_triggers():
    det = ut.ProgressStallDetector(window=40, min_progress=0.01)
    for i in range(41):
        det.observe(i * 0.0002)
    assert det.stalled is True


def test_stall_detector_exact_boundary_not_stalled():
    det = ut.ProgressStallDetector(window=40, min_progress=0.01)
    for i in range(41):
        det.observe(i * 0.00025)  # 40 * 0.00025 = 0.01 exactly
    assert det.displacement == pytest.approx(0.01)
    assert det.stalled is False


def test_stall_detector_insufficient_history_and_reset():
    det = ut.ProgressStallDetector(window=40, min_progress=0.01)
    for _ in range(10):
        det.observe(0.0)
    assert det.stalled is False
    det.reset()
    assert det.stalled is False


def test_stall_disabled_after_success():
    det = ut.ProgressStallDetector(window=40, min_progress=0.01)
    for _ in range(41):
        det.observe(0.0)
    assert det.stalled is True
    det.note_success()
    assert det.stalled is False
    det.observe(0.0)
    assert det.stalled is False


def _cfg(**overrides) -> ut.TriggerConfig:
    base = dict(
        num_samples=4,
        action_horizon=8,
        sigma_metric="sigma_6d",
        tau_sigma=0.5,
        stall_window=40,
        stall_min_progress_m=0.01,
        use_stall=False,
        warmup_steps=10,
        cooldown_steps=5,
    )
    base.update(overrides)
    return ut.TriggerConfig(**base)


def test_trigger_threshold_logic():
    trig = ut.UncertaintyTrigger(_cfg())
    assert trig.decide(0.6, step=20).triggered is True
    assert trig.decide(0.6, step=20).reason == "sigma"
    assert trig.decide(0.4, step=20).triggered is False
    assert trig.decide(0.6, step=0).suppressed is True
    assert trig.decide(0.6, step=20, expert_active=True).suppressed is True
    trig.note_intervention(20)
    assert trig.decide(0.6, step=22).suppressed is True
    assert trig.decide(0.6, step=26).triggered is True


def test_trigger_tau_none_disables_sigma():
    trig = ut.UncertaintyTrigger(_cfg(tau_sigma=None))
    decision = trig.decide(100.0, step=20)
    assert decision.triggered is False
    assert decision.reason == "none"


def test_trigger_stall_signal():
    trig = ut.UncertaintyTrigger(_cfg(tau_sigma=None, use_stall=True))
    for _ in range(41):
        trig.observe_progress(0.0)
    decision = trig.decide(0.0, step=50)
    assert decision.triggered is True
    assert decision.reason == "stall"
    assert decision.stall is True


def test_select_threshold_separable():
    sigmas = [0.1, 0.2, 0.3, 0.8, 0.9, 1.0]
    labels = [0, 0, 0, 1, 1, 1]
    result = ut.select_threshold(sigmas, labels)
    assert result["j_stat"] == pytest.approx(1.0)
    assert result["tpr"] == pytest.approx(1.0)
    assert result["fpr"] == pytest.approx(0.0)
    assert result["auc"] == pytest.approx(1.0)
    assert 0.3 < result["tau"] <= 0.8
    assert result["provisional"] is False


def test_select_threshold_one_class_is_provisional():
    result = ut.select_threshold([0.1, 0.2, 0.3], [0, 0, 0])
    assert result["provisional"] is True
    assert result["tau"] is not None
    assert result["j_stat"] is None


def test_select_threshold_direction():
    result = ut.select_threshold(
        [0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1], higher_is_positive=False
    )
    assert result["j_stat"] == pytest.approx(1.0)
    assert result["auc"] == pytest.approx(1.0)


def test_trigger_config_json_roundtrip():
    cfg = _cfg()
    data = cfg.to_dict()
    restored = ut.TriggerConfig.from_dict(data)
    assert restored == cfg
    payload = {
        "config": data,
        "threshold": ut.select_threshold([0.1, 0.9], [0, 1]),
    }
    text = json.dumps(payload, allow_nan=False)
    assert "tau" in text


# --------------------------------------------------------------------------- #
# FlowProbeSampler with a stub policy
# --------------------------------------------------------------------------- #


class _StubModel:
    def __init__(self, act_dim: int):
        self.act_dim = act_dim
        self.last_noise = None
        self.calls = 0

    def sample_actions(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        noise=None,
    ):
        self.calls += 1
        self.last_noise = noise.detach().clone()
        return noise[:, :, : self.act_dim] + 1.0


class _StubSmol:
    def __init__(self, chunk: int = 4, act_dim: int = 3):
        self.config = types.SimpleNamespace(
            chunk_size=chunk, max_action_dim=act_dim
        )
        self.model = _StubModel(act_dim)

    def prepare_images(self, batch):
        img = batch["img"]
        return [img], [torch.ones(img.shape[0], dtype=torch.bool)]

    def prepare_state(self, batch):
        return batch["state"]

    def prepare_language(self, batch):
        return (
            torch.zeros((1, 2), dtype=torch.long),
            torch.ones((1, 2), dtype=torch.bool),
        )


class _StubPolicy:
    def __init__(self, chunk: int = 4, act_dim: int = 3):
        self.policy = _StubSmol(chunk=chunk, act_dim=act_dim)

    def _make_batch(self, data):
        return {"img": data["image"], "state": data["qpos"]}


def test_flow_probe_sampler_stub():
    policy = _StubPolicy(chunk=4, act_dim=3)
    sampler = ut.FlowProbeSampler(
        policy,
        action_mean=[0.0, 0.0, 0.0],
        action_std=[1.0, 1.0, 1.0],
        num_samples=4,
    )
    data = {
        "image": torch.zeros(1, 1, 3, 4, 4),
        "qpos": torch.zeros(1, 3),
    }
    out1 = sampler.sample(data, seed=7)
    out2 = sampler.sample(data, seed=7)
    out3 = sampler.sample(data, seed=8)
    assert out1.normalized.shape == (4, 4, 3)
    assert out1.physical.shape == (4, 4, 3)
    assert np.allclose(out1.normalized, out2.normalized)
    assert not np.allclose(out1.normalized, out3.normalized)
    expected_noise = ut.make_probe_noise(4, 4, 3, seed=8)  # last call used seed 8
    assert torch.equal(policy.policy.model.last_noise, expected_noise)
    assert np.allclose(out1.physical, out1.normalized)  # mean 0 / std 1


def test_flow_probe_sampler_validation():
    policy = _StubPolicy()
    with pytest.raises(ValueError):
        ut.FlowProbeSampler(
            policy, [0.0, 0.0], [1.0, 1.0], num_samples=1
        )  # num_samples < 2
    with pytest.raises(ValueError):
        ut.FlowProbeSampler(
            policy, [0.0, 0.0], [1.0, 1.0, 1.0], num_samples=4
        )  # shape mismatch
