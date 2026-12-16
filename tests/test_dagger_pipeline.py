"""CPU-only tests for the Day 4-5 DAgger pipeline building blocks.

Run from the repository root::

    python -m pytest -q -p no:cacheprovider tests/test_dagger_pipeline.py
"""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "policy_robosuite"))

import dagger_buffer as db  # noqa: E402
import dagger_dataset as dd  # noqa: E402
import expert_wrapper as ew  # noqa: E402
import finetune_utils as fu  # noqa: E402
import uncertainty_trigger as ut  # noqa: E402
from collect_gate2_results import mcnemar_exact, paired_mcnemar  # noqa: E402


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #


def _geometry(V: int = 1):
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [0.1, -0.2, 1.0]
    K = np.array([[256.0, 0.0, 128.0], [0.0, 256.0, 128.0], [0.0, 0.0, 1.0]])
    return (
        np.stack([T] * V),
        np.stack([T] * V),
        np.stack([K] * V),
        np.stack([K] * V),
    )


def _append_segment(buffer, T_steps: int = 5, V: int = 1, metadata=None):
    rng = np.random.default_rng(0)
    states = rng.normal(size=(T_steps, 58))
    actions = rng.normal(size=(T_steps, 7))
    T_true, T_hat, K_true, K_hat = _geometry(V)
    return buffer.append(
        states=states,
        actions=actions,
        T_true=T_true,
        T_hat=T_hat,
        K_true=K_true,
        K_hat=K_hat,
        success_flags=np.zeros(T_steps, dtype=np.int8),
        metadata=metadata or {"level": "L2", "seed": 3},
    )


class _FakeSimModel:
    def __init__(self):
        self.cam_pos = np.zeros((1, 3), dtype=np.float64)
        self.cam_quat = np.zeros((1, 4), dtype=np.float64)

    def camera_name2id(self, name):
        return 0


class _FakeSim:
    def __init__(self):
        self.model = _FakeSimModel()
        self.state = None

    def set_state_from_flattened(self, state):
        self.state = np.asarray(state)

    def forward(self):
        pass

    def render(self, **kwargs):
        h = int(kwargs.get("height", 256))
        w = int(kwargs.get("width", 256))
        return np.zeros((h, w, 3), dtype=np.uint8)


class _FakeEnv:
    def __init__(self):
        self.sim = _FakeSim()
        self.closed = 0

    def close(self):
        self.closed += 1


class _StubDataset(torch.utils.data.Dataset):
    def __init__(self, name: str, n: int, env=None):
        self.name = name
        self.n = int(n)
        self.max_seq_length = 10
        self.env = env

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return {"source": self.name, "idx": int(index)}


# --------------------------------------------------------------------------- #
# Buffer
# --------------------------------------------------------------------------- #


def test_buffer_roundtrip_and_attrs(tmp_path):
    path = tmp_path / "buf.hdf5"
    env_args = {"env_name": "LiftRand", "env_kwargs": {}}
    with db.DaggerBufferWriter(
        path, env_args, "eef_delta", method="uncertainty", round_index=1
    ) as writer:
        k0 = _append_segment(writer, T_steps=5)
        k1 = _append_segment(writer, T_steps=4)
        assert k0 == "demo_0" and k1 == "demo_1"
        assert writer.demo_count == 2

    meta = db.read_buffer_metadata(path)
    assert meta["action_space"] == "eef_delta"
    assert meta["env_args"]["env_name"] == "LiftRand"
    assert meta["total"] == 2

    records = db.read_all_buffers([path])
    assert len(records) == 2
    assert records[0].states.shape == (5, 58)
    assert records[0].actions.shape == (5, 7)
    assert records[0].T_true.shape == (1, 4, 4)
    assert records[0].K_hat.shape == (1, 3, 3)
    assert records[0].metadata["level"] == "L2"
    assert records[1].num_steps == 4


def test_buffer_rejects_invalid_geometry(tmp_path):
    bad_rot = np.eye(4)
    bad_rot[:3, :3] *= 2.0
    bad_K = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError):
        db.SegmentRecord(
            states=np.zeros((2, 58)),
            actions=np.zeros((2, 7)),
            success_flags=np.zeros(2),
            T_true=bad_rot,
            T_hat=np.eye(4),
            K_true=np.eye(3),
            K_hat=np.eye(3),
        ).validate()
    with pytest.raises(ValueError):
        db.SegmentRecord(
            states=np.zeros((2, 58)),
            actions=np.zeros((2, 7)),
            success_flags=np.zeros(2),
            T_true=np.eye(4),
            T_hat=np.eye(4),
            K_true=bad_K,
            K_hat=np.eye(3),
        ).validate()


# --------------------------------------------------------------------------- #
# Mixed dataset / Dagger dataset
# --------------------------------------------------------------------------- #


def test_trim_takeover_prefix_drops_frames_and_fixes_abs_action():
    # Non-uniform actions so an off-by-one sum is detectable.
    actions = np.stack(
        [np.full(7, (t + 1) * 0.01) for t in range(5)]
    )
    segment = {
        "num_steps": 5,
        "states": np.arange(5 * 58, dtype=np.float64).reshape(5, 58),
        "actions": actions,
        "success_flags": np.zeros(5, dtype=np.int8),
    }
    anchor0 = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0])
    out = db.trim_takeover_prefix(segment, 3, anchor0)
    assert out["num_steps"] == 2
    assert out["states"].shape == (2, 58)
    assert out["actions"].shape == (2, 7)
    np.testing.assert_allclose(out["states"][0], segment["states"][3])
    # starting_abs_old = anchor0 + actions[0]; new first frame is old index 3:
    # starting_abs_new = starting_abs_old + actions[1] + actions[2] + actions[3]
    #                  = anchor0 + 0.01 + 0.02 + 0.03 + 0.04 = anchor0 + 0.10
    np.testing.assert_allclose(
        out["starting_abs_action"][:6], anchor0 + 0.10
    )
    assert out["starting_abs_action"][6] == pytest.approx(0.04)
    assert db.trim_takeover_prefix(segment, 5, anchor0) is None
    assert db.trim_takeover_prefix(segment, 9, anchor0) is None


def test_flush_segments_only_successful_episodes(tmp_path):
    path = tmp_path / "flush.hdf5"
    T_true, T_hat, K_true, K_hat = _geometry(1)
    pose_ctx = types.SimpleNamespace(
        pose_indices=[0],
        view_indices=[0],
        T_true=T_true,
        T_hat=T_hat,
        K_true=K_true,
        K_hat=K_hat,
    )
    segment = {
        "states": np.zeros((4, 58)),
        "actions": np.ones((4, 7)) * 0.01,
        "success_flags": np.zeros(4, dtype=np.int8),
        "reason": "stall",
        "trigger_step": 10,
        "takeover_start_step": 10,
        "starting_abs_action": np.zeros(7),
    }
    kwargs = dict(
        level="L2",
        seed=0,
        method="uncertainty",
        noise_master_seed=0,
        pose_ctx=pose_ctx,
        expert_steps_requested=4,
        expert_steps_total=4,
        episode_steps=20,
    )
    with db.DaggerBufferWriter(path, {"env_name": "LiftRand"}, "eef_delta") as w:
        failed = db.flush_segments(
            w, [segment], success=False, only_successful_episodes=True, **kwargs
        )
        assert failed == {"written_segments": 0, "written_expert_steps": 0}
        assert w.demo_count == 0

        ok = db.flush_segments(
            w, [segment], success=True, only_successful_episodes=True, **kwargs
        )
        assert ok == {"written_segments": 1, "written_expert_steps": 4}
        assert w.demo_count == 1

    with db.DaggerBufferReader(path) as r:
        assert len(r) == 1
        rec = r.load(0)
        assert rec.actions.shape == (4, 7)
        assert rec.metadata["episode_success"] is True
        assert rec.metadata["trigger_reason"] == "stall"


def test_mixed_dataset_ratio_and_length():
    original = _StubDataset("orig", 200)
    dagger = _StubDataset("dagger", 50)
    mixed = dd.MixedEpisodicDataset(original, dagger, mix_ratio=0.5, seed=7)
    assert len(mixed) == 250
    counts = [0, 0]
    seen = []
    rng = np.random.default_rng(0)
    for _ in range(4000):
        item = mixed[int(rng.integers(0, len(mixed)))]
        counts[0 if item["source"] == "orig" else 1] += 1
        seen.append(item)
    ratio = counts[1] / sum(counts)
    assert abs(ratio - 0.5) < 0.03

    # v3 uses orig_ratio=0.75 -> P(dagger)=0.25; verify arbitrary weights.
    mixed25 = dd.MixedEpisodicDataset(original, dagger, mix_ratio=0.25, seed=11)
    counts25 = [0, 0]
    for _ in range(4000):
        item = mixed25[int(rng.integers(0, len(mixed25)))]
        counts25[0 if item["source"] == "orig" else 1] += 1
    assert abs(counts25[1] / sum(counts25) - 0.25) < 0.03

    mixed2 = dd.MixedEpisodicDataset(original, dagger, mix_ratio=0.5, seed=7)
    mixed3 = dd.MixedEpisodicDataset(original, dagger, mix_ratio=0.5, seed=7)
    assert mixed2[0] == mixed3[0]
    assert mixed2[1] == mixed3[1]


def test_mixed_dataset_rejects_empty():
    with pytest.raises(ValueError):
        dd.MixedEpisodicDataset(_StubDataset("a", 0), _StubDataset("b", 3))


def test_mixed_dataset_close_once():
    env = _FakeEnv()
    original = _StubDataset("orig", 3, env=env)
    dagger = _StubDataset("dagger", 3, env=env)
    mixed = dd.MixedEpisodicDataset(original, dagger, seed=0)
    mixed.close()
    assert env.closed == 1
    assert original.env is None and dagger.env is None


def test_dagger_episodic_dataset_getitem_cpu(tmp_path):
    path = tmp_path / "buf.hdf5"
    with db.DaggerBufferWriter(path, {"env_name": "LiftRand"}, "eef_delta") as w:
        _append_segment(w, T_steps=5)
    args = types.SimpleNamespace(
        use_plucker=False,
        num_side_cam=1,
        transform="id",
        prob_drop_proprio=0.0,
        use_cam_pose=False,
        num_episodes=1,
        m=1,
        n=3,
        default_cam=False,
    )
    norm_stats = {
        "state_mean": np.zeros(7, dtype=np.float32),
        "state_std": np.ones(7, dtype=np.float32),
        "action_mean": np.zeros(7, dtype=np.float32),
        "action_std": np.ones(7, dtype=np.float32),
    }
    dataset = dd.DaggerEpisodicDataset(
        [str(path)], norm_stats, args, _FakeEnv(), transform="id"
    )
    item = dataset[0]
    assert item["image"].shape == (1, 9, 256, 256)
    assert item["qpos"].shape == (7,)
    assert item["actions"].shape == (5, 7)
    assert item["is_pad"].shape == (5,)
    assert item["cam_extrinsics"].shape == (2, 4, 4)


def test_dagger_dataset_max_action_z_clips(tmp_path):
    path = tmp_path / "buf_clip.hdf5"
    T_true, T_hat, K_true, K_hat = _geometry(1)
    actions = np.zeros((1, 7), dtype=np.float64)
    actions[0, 5] = 200.0  # >100 sigma with unit action_std
    with db.DaggerBufferWriter(path, {"env_name": "LiftRand"}, "eef_delta") as w:
        w.append(
            states=np.zeros((1, 58)),
            actions=actions,
            T_true=T_true,
            T_hat=T_hat,
            K_true=K_true,
            K_hat=K_hat,
        )
    args = types.SimpleNamespace(
        use_plucker=False,
        num_side_cam=1,
        transform="id",
        prob_drop_proprio=0.0,
        use_cam_pose=False,
        num_episodes=1,
        m=1,
        n=3,
        default_cam=False,
    )
    norm_stats = {
        "state_mean": np.zeros(7, dtype=np.float32),
        "state_std": np.ones(7, dtype=np.float32),
        "action_mean": np.zeros(7, dtype=np.float32),
        "action_std": np.ones(7, dtype=np.float32),
    }
    dataset = dd.DaggerEpisodicDataset(
        [str(path)],
        norm_stats,
        args,
        _FakeEnv(),
        transform="id",
        max_action_z=5.0,
    )
    actions = dataset[0]["actions"].detach().cpu().numpy()
    assert np.max(np.abs(actions)) == pytest.approx(5.0)
    assert np.max(np.abs(actions)) <= 5.0 + 1e-6


# --------------------------------------------------------------------------- #
# Expert segments / trigger schedule / finetune helpers
# --------------------------------------------------------------------------- #


class _FakeTakeover:
    instances = 0

    def __init__(self, env, last_abs_pose=None, start_step=0):
        _FakeTakeover.instances += 1
        self.env = env
        self.calls = 0
        self.done = False

    def act(self):
        self.calls += 1
        return np.full(7, 0.01)


class _FakeRolloutEnv:
    def __init__(self):
        self._asw_last_abs_pose = np.zeros(6)
        self.sim = types.SimpleNamespace(
            get_state=lambda: types.SimpleNamespace(flatten=lambda: np.arange(58.0))
        )
        self.steps = []
        self.success = False
        self.set_init_action_called = False

    def step(self, action):
        self.steps.append(np.asarray(action).copy())
        self._asw_last_abs_pose = self._asw_last_abs_pose + np.asarray(action)[:6]
        if len(self.steps) >= 2:
            self.success = True
        return None, 0.0, False, {}

    def _check_success(self):
        return bool(self.success)

    def set_init_action(self):
        self.set_init_action_called = True


def test_run_expert_segment_records_prestep_state_and_stops():
    env = _FakeRolloutEnv()
    _FakeTakeover.instances = 0
    seg = ew.run_expert_segment(
        env, max_steps=10, start_step=0, takeover_factory=_FakeTakeover
    )
    assert seg["num_steps"] == 2
    assert seg["success"] is True
    assert seg["states"].shape == (2, 58)
    assert seg["actions"].shape == (2, 7)
    assert len(env.steps) == 2
    assert env.set_init_action_called is False
    assert _FakeTakeover.instances == 1


def test_run_expert_segment_on_step_callback_is_prestep():
    env = _FakeRolloutEnv()
    calls = []

    def _on_step(index, callback_env, takeover):
        calls.append((index, len(callback_env.steps), takeover.calls))

    seg = ew.run_expert_segment(
        env,
        max_steps=10,
        start_step=0,
        takeover_factory=_FakeTakeover,
        on_step=_on_step,
    )
    assert seg["num_steps"] == 2
    # Callback runs once per recorded action, before env.step, after act().
    assert calls == [(0, 0, 1), (1, 1, 2)]


def test_random_trigger_probability():
    assert ut.random_trigger_probability(0, 10) == 0.0
    assert ut.random_trigger_probability(5, 10) == 0.5
    assert ut.random_trigger_probability(20, 10) == 1.0
    assert ut.random_trigger_probability(2, 0) == 0.0


def test_stall_trigger_only_for_uncertainty():
    # The random-trigger ablation must not silently become random + stall.
    assert ut.stall_trigger_enabled("uncertainty") is True
    assert ut.stall_trigger_enabled("random") is False


def test_trainable_parameters_filter():
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    model[0].weight.requires_grad = False
    model[0].bias.requires_grad = False
    params = fu.trainable_parameters(model)
    assert len(params) == 2  # second linear weight+bias
    with pytest.raises(RuntimeError):
        model.requires_grad_(False)
        fu.trainable_parameters(model)


def test_freeze_frontend_keeps_only_action_expert_trainable():
    class DummyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.vlm_with_expert = torch.nn.Module()
            vx = self.model.vlm_with_expert
            vx.plucker_encoder = torch.nn.Linear(6, 8)
            vx.plucker_out_proj = torch.nn.Linear(8, 8)
            vx.vision_fusion_proj = torch.nn.Linear(16, 8)
            vx.lm_expert = torch.nn.Linear(8, 7)

    policy = DummyPolicy()
    info = fu.freeze_frontend(policy)
    assert info["frontend_tensors"] == 6  # 3 modules x (weight + bias)
    trainable = [n for n, p in policy.named_parameters() if p.requires_grad]
    assert trainable == [
        "model.vlm_with_expert.lm_expert.weight",
        "model.vlm_with_expert.lm_expert.bias",
    ]
    assert len(fu.trainable_parameters(policy)) == 2


def test_write_eval_metadata_and_checkpoint(tmp_path):
    config = {
        "dataset_path": "/x/liftrand_eef_delta.hdf5",
        "use_plucker": True,
        "action_dim": 7,
    }
    stats = {
        "state_mean": [0.0] * 7,
        "state_std": [1.0] * 7,
        "action_mean": [0.0] * 7,
        "action_std": [1.0] * 7,
    }
    fu.write_eval_metadata(tmp_path, config, stats)
    assert (tmp_path / "config.json").exists()
    assert (tmp_path / "dataset_stats.json").exists()
    loaded = json.loads((tmp_path / "config.json").read_text())
    assert "lift" in loaded["dataset_path"]
    assert loaded["use_plucker"] is True

    class _Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

    policy = _Dummy()
    path = fu.save_finetune_checkpoint(
        tmp_path, policy, step=3, loss=0.1, config=config, stats=stats
    )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == 3
    assert "model_state_dict" in ckpt
    assert (tmp_path / "config.json").exists()


def test_load_model_state_strict(tmp_path):
    class _Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

    policy = _Dummy()
    path = tmp_path / "ckpt.pth"
    torch.save({"model_state_dict": policy.state_dict()}, path)
    policy2 = _Dummy()
    policy2.linear.weight.data.zero_()
    fu.load_model_state(policy2, path)
    assert torch.allclose(policy.linear.weight, policy2.linear.weight)


# --------------------------------------------------------------------------- #
# Gate-2 math
# --------------------------------------------------------------------------- #


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 0) == pytest.approx(2 / 32)
    assert mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert mcnemar_exact(3, 3) == pytest.approx(1.0)


def test_paired_mcnemar_counts():
    a = {0: True, 1: True, 2: False, 3: False}
    b = {0: True, 1: False, 2: True, 3: False}
    out = paired_mcnemar(a, b)
    assert out["n"] == 4
    assert out["both"] == 1
    assert out["only_a"] == 1
    assert out["only_b"] == 1
    assert out["neither"] == 1
    assert 0.0 <= out["p_value"] <= 1.0
