"""CPU-only tests for Gate 3 (T6) residual SAC building blocks.

Run from the repository root::

    python -m pytest -q -p no:cacheprovider tests/test_residual_sac.py

The tests cover the verification items from the T6 spec:

* residual action bound ``|Delta a| <= epsilon`` for deterministic and sampled
  actions;
* gradient flow into the residual actor / critic only, with a frozen base
  module left untouched;
* SAC update finiteness (no NaN/inf), auto-alpha updates and target soft
  updates;
* replay-buffer ring semantics and transition shapes;
* residual de-normalization and checkpoint round-tripping.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "policy_robosuite"))

from residual_sac import (  # noqa: E402
    DEFAULT_EPSILON,
    FEATURE_SOURCES,
    ReplayBuffer,
    ResidualActor,
    SACAgent,
    TwinQCritic,
    apply_residual,
    count_trainable_parameters,
    denormalize_action,
    feature_dim,
    freeze_module,
    load_residual_checkpoint,
    normalize_action,
    normalize_state,
    residual_warmup_scale,
    save_residual_checkpoint,
)

Z_DIM = 16
STATE_DIM = 7
ACTION_DIM = 7
HIDDEN = 32


def _agent(**overrides) -> SACAgent:
    kwargs = dict(
        z_dim=Z_DIM,
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        hidden_dim=HIDDEN,
        epsilon=DEFAULT_EPSILON,
        actor_lr=1e-3,
        critic_lr=1e-3,
        alpha_lr=1e-3,
        gamma=0.99,
        tau=0.5,
        init_alpha=0.2,
        device="cpu",
    )
    kwargs.update(overrides)
    return SACAgent(**kwargs)


def _inputs(batch: int = 4, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(batch, Z_DIM, generator=gen)
    state = torch.randn(batch, STATE_DIM, generator=gen)
    a_base = torch.randn(batch, ACTION_DIM, generator=gen)
    return z, state, a_base


def _batch(batch: int = 16, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    return {
        "z": torch.randn(batch, Z_DIM, generator=gen),
        "state": torch.randn(batch, STATE_DIM, generator=gen),
        "a_base": torch.randn(batch, ACTION_DIM, generator=gen),
        "residual": (torch.rand(batch, ACTION_DIM, generator=gen) * 2 - 1)
        * DEFAULT_EPSILON,
        "reward": torch.randn(batch, 1, generator=gen),
        "z_next": torch.randn(batch, Z_DIM, generator=gen),
        "state_next": torch.randn(batch, STATE_DIM, generator=gen),
        "a_base_next": torch.randn(batch, ACTION_DIM, generator=gen),
        "done": (torch.rand(batch, 1, generator=gen) < 0.2).float(),
    }


# --------------------------------------------------------------------------- #
# Networks / bounds
# --------------------------------------------------------------------------- #


def test_actor_residual_bound_and_shapes():
    actor = ResidualActor(Z_DIM, STATE_DIM, ACTION_DIM, HIDDEN, epsilon=0.15)
    z, state, a_base = _inputs(batch=8)
    deterministic = actor.deterministic(z, state, a_base)
    residual, log_prob, mean, log_std = actor.sample(z, state, a_base)

    assert deterministic.shape == (8, ACTION_DIM)
    assert residual.shape == (8, ACTION_DIM)
    assert mean.shape == (8, ACTION_DIM)
    assert log_std.shape == (8, ACTION_DIM)
    assert log_prob.shape == (8,)
    # The contract used by the reward / env code: |Delta a| <= epsilon.
    assert deterministic.abs().max().item() <= 0.15 + 1e-6
    assert residual.abs().max().item() <= 0.15 + 1e-6
    assert torch.isfinite(log_prob).all()
    assert torch.isfinite(log_std).all()


def test_actor_rejects_nonpositive_epsilon():
    with pytest.raises(ValueError):
        ResidualActor(Z_DIM, STATE_DIM, ACTION_DIM, HIDDEN, epsilon=0.0)


def test_actor_cold_start_is_exactly_base_policy():
    """T7 C2: mean head zero-init and low initial log-std."""
    torch.manual_seed(0)
    actor = ResidualActor(Z_DIM, STATE_DIM, ACTION_DIM, HIDDEN)
    z, state, a_base = _inputs(batch=8)
    deterministic = actor.deterministic(z, state, a_base)
    assert deterministic.abs().max().item() < 1e-3
    _, log_std = actor.forward(z, state, a_base)
    expected = math.log(0.1)
    assert torch.allclose(
        log_std, torch.full_like(log_std, expected), atol=1e-6
    )
    # And the sampled residual is small at step 0 (std 0.1, not 1.0).
    residual, _, _, _ = actor.sample(z, state, a_base)
    assert residual.abs().max().item() <= DEFAULT_EPSILON * math.tanh(0.6) + 1e-6


def test_residual_warmup_schedule():
    assert residual_warmup_scale(0, 5000) == pytest.approx(0.0)
    assert residual_warmup_scale(2500, 5000) == pytest.approx(0.5)
    assert residual_warmup_scale(5000, 5000) == pytest.approx(1.0)
    assert residual_warmup_scale(6000, 5000) == pytest.approx(1.0)
    assert residual_warmup_scale(0, 0) == pytest.approx(1.0)

    agent = _agent(init_alpha=0.05, max_alpha=0.3, residual_warmup_steps=10)
    assert agent.behavior_scale == pytest.approx(0.0)
    assert agent.effective_epsilon == pytest.approx(0.0)
    agent.update_steps = 5
    assert agent.behavior_scale == pytest.approx(0.5)
    assert agent.effective_epsilon == pytest.approx(DEFAULT_EPSILON * 0.5)
    agent.update_steps = 10
    assert agent.behavior_scale == pytest.approx(1.0)
    assert agent.effective_epsilon == pytest.approx(DEFAULT_EPSILON)


def test_alpha_is_clamped_to_max_alpha():
    torch.manual_seed(0)
    agent = _agent(init_alpha=0.05, max_alpha=0.3, residual_warmup_steps=0)
    batch = _batch()
    for _ in range(50):
        agent.update(batch)
    assert float(agent.alpha.detach()) <= 0.3 + 1e-6
    assert float(agent.log_alpha.detach()) <= math.log(0.3) + 1e-6
    assert agent.update_steps == 50


def test_actor_gradients_flow():
    actor = ResidualActor(Z_DIM, STATE_DIM, ACTION_DIM, HIDDEN)
    z, state, a_base = _inputs()
    residual, log_prob, _, _ = actor.sample(z, state, a_base)
    loss = residual.pow(2).mean() + log_prob.mean()
    loss.backward()
    grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum().item() > 0 for g in grads)


def test_critic_shapes_and_gradients():
    critic = TwinQCritic(Z_DIM, STATE_DIM, ACTION_DIM, HIDDEN)
    z, state, a_base = _inputs(batch=5)
    residual = torch.zeros(5, ACTION_DIM)
    q1, q2 = critic(z, state, a_base, residual)
    assert q1.shape == (5, 1) and q2.shape == (5, 1)
    (q1.mean() + q2.mean()).backward()
    grads = [p.grad for p in critic.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


# --------------------------------------------------------------------------- #
# SAC agent
# --------------------------------------------------------------------------- #


def test_agent_act_is_bounded_and_deterministic():
    agent = _agent()
    z, state, a_base = _inputs(batch=3)
    act_a = agent.act(z.numpy(), state.numpy(), a_base.numpy(), deterministic=True)
    act_b = agent.act(z, state, a_base, deterministic=True)
    assert act_a.shape == (3, ACTION_DIM)
    assert act_a.abs().max().item() <= agent.epsilon + 1e-6
    assert torch.allclose(act_a, act_b)
    sampled = agent.act(z, state, a_base, deterministic=False)
    assert sampled.abs().max().item() <= agent.epsilon + 1e-6


def test_sac_update_is_finite_and_alpha_moves():
    torch.manual_seed(0)
    agent = _agent()
    batch = _batch()
    alpha_before = agent.log_alpha.detach().clone()
    metrics = None
    for _ in range(3):
        metrics = agent.update(batch)
    assert metrics is not None
    for key, value in metrics.items():
        assert math.isfinite(value), f"{key} is not finite: {value}"
    assert not torch.allclose(alpha_before, agent.log_alpha.detach())
    # Critic target is a Polyak average, so it must differ from the online
    # critic after updates.
    assert any(
        not torch.allclose(a, b)
        for a, b in zip(agent.critic.parameters(), agent.critic_target.parameters())
    )


def test_soft_update_moves_target_towards_critic():
    agent = _agent()
    with torch.no_grad():
        for p in agent.critic.parameters():
            p.fill_(1.0)
        for p in agent.critic_target.parameters():
            p.fill_(0.0)
    agent.soft_update(tau=0.5)
    for target in agent.critic_target.parameters():
        assert torch.allclose(target, torch.full_like(target, 0.5))


def test_frozen_base_params_are_untouched_by_update():
    base = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8), nn.ReLU())
    assert freeze_module(base) == 4  # 2 Linear + 2 LayerNorm tensors
    assert count_trainable_parameters(base) == 0
    before = [p.detach().clone() for p in base.parameters()]

    agent = _agent()
    actor_before = [p.detach().clone() for p in agent.actor.parameters()]
    critic_before = [p.detach().clone() for p in agent.critic.parameters()]
    agent.update(_batch())
    after = [p.detach().clone() for p in base.parameters()]

    assert all(torch.allclose(a, b) for a, b in zip(before, after))
    assert all(p.grad is None for p in base.parameters())
    # The residual nets were optimized; the frozen base was not.
    assert any(
        not torch.allclose(a, b)
        for a, b in zip(actor_before, agent.actor.parameters())
    )
    assert any(
        not torch.allclose(a, b)
        for a, b in zip(critic_before, agent.critic.parameters())
    )


# --------------------------------------------------------------------------- #
# Replay buffer
# --------------------------------------------------------------------------- #


def test_replay_buffer_ring_and_sample_shapes():
    buffer = ReplayBuffer(capacity=4, z_dim=Z_DIM, state_dim=STATE_DIM, action_dim=ACTION_DIM)
    for i in range(6):
        buffer.add(
            z=np.full(Z_DIM, i, dtype=np.float32),
            state=np.zeros(STATE_DIM, dtype=np.float32),
            a_base=np.zeros(ACTION_DIM, dtype=np.float32),
            residual=np.zeros(ACTION_DIM, dtype=np.float32),
            reward=float(i),
            z_next=np.full(Z_DIM, i + 100, dtype=np.float32),
            state_next=np.zeros(STATE_DIM, dtype=np.float32),
            a_base_next=np.zeros(ACTION_DIM, dtype=np.float32),
            done=0.0,
        )
    assert len(buffer) == 4
    batch = buffer.sample(8)
    assert batch["z"].shape == (8, Z_DIM)
    assert batch["state"].shape == (8, STATE_DIM)
    assert batch["a_base"].shape == (8, ACTION_DIM)
    assert batch["residual"].shape == (8, ACTION_DIM)
    assert batch["reward"].shape == (8, 1)
    assert batch["done"].shape == (8, 1)
    # Capacity 4 means only the last four transitions (2..5) survive.
    assert set(batch["z"][:, 0].tolist()).issubset({2.0, 3.0, 4.0, 5.0})


def test_replay_buffer_rejects_empty_sampling_and_bad_dims():
    buffer = ReplayBuffer(capacity=2, z_dim=Z_DIM, state_dim=STATE_DIM, action_dim=ACTION_DIM)
    with pytest.raises(RuntimeError):
        buffer.sample(1)
    with pytest.raises(ValueError):
        buffer.add(
            z=np.zeros(Z_DIM + 1, dtype=np.float32),
            state=np.zeros(STATE_DIM, dtype=np.float32),
            a_base=np.zeros(ACTION_DIM, dtype=np.float32),
            residual=np.zeros(ACTION_DIM, dtype=np.float32),
            reward=0.0,
            z_next=np.zeros(Z_DIM, dtype=np.float32),
            state_next=np.zeros(STATE_DIM, dtype=np.float32),
            a_base_next=np.zeros(ACTION_DIM, dtype=np.float32),
            done=0.0,
        )


# --------------------------------------------------------------------------- #
# Normalization / residual application
# --------------------------------------------------------------------------- #


def test_apply_residual_formula_and_zero_noop():
    action_mean = np.array([0.001, -0.002, 0.0, 0.0, 0.0, 0.0, -0.2])
    action_std = np.array([0.002, 0.002, 0.005, 0.03, 0.058, 0.003, 0.98])
    a_base_norm = np.linspace(-1.0, 1.0, ACTION_DIM)
    residual_norm = np.full(ACTION_DIM, 0.1)
    expected = (
        a_base_norm * action_std
        + action_mean
        + residual_norm * action_std
    )
    out = apply_residual(a_base_norm, residual_norm, action_mean, action_std)
    assert np.allclose(out, expected, atol=1e-6)
    base_only = apply_residual(
        a_base_norm, np.zeros(ACTION_DIM), action_mean, action_std
    )
    assert np.allclose(
        base_only, a_base_norm * action_std + action_mean, atol=1e-6
    )


def test_normalize_denormalize_roundtrip():
    mean = np.arange(ACTION_DIM, dtype=np.float64) * 0.1
    std = np.linspace(0.01, 0.5, ACTION_DIM)
    raw = np.linspace(-0.5, 0.5, ACTION_DIM)
    norm = normalize_action(raw, mean, std)
    back = denormalize_action(norm, mean, std)
    assert np.allclose(back, raw, atol=1e-6)

    state_mean = np.arange(STATE_DIM, dtype=np.float64)
    state_std = np.linspace(0.2, 1.5, STATE_DIM)
    state = np.linspace(-1.0, 1.0, STATE_DIM)
    assert np.allclose(
        normalize_state(state, state_mean, state_std) * state_std + state_mean,
        state,
        atol=1e-6,
    )


# --------------------------------------------------------------------------- #
# Checkpointing / feature metadata
# --------------------------------------------------------------------------- #


def _checkpoint_config() -> dict:
    return {
        "z_dim": Z_DIM,
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "hidden_dim": HIDDEN,
        "epsilon": DEFAULT_EPSILON,
        "init_alpha": 0.05,
        "max_alpha": 0.3,
        "residual_warmup_steps": 5000,
        "feature_source": "z_vision_raw",
        "action_mean": np.zeros(ACTION_DIM).tolist(),
        "action_std": np.ones(ACTION_DIM).tolist(),
        "state_mean": np.zeros(STATE_DIM).tolist(),
        "state_std": np.ones(STATE_DIM).tolist(),
        "base_ckpt": "/data/zihan/my_project/base/epoch_30000.pth",
        "base_config": {"use_plucker": True},
        "base_stats": {},
    }


def test_checkpoint_roundtrip(tmp_path):
    agent = _agent()
    path = save_residual_checkpoint(
        tmp_path / "residual.pth", agent, _checkpoint_config(), step=10, episode=2
    )
    loaded, cfg, raw = load_residual_checkpoint(path, device="cpu")
    assert raw["kind"] == "residual_sac"
    assert cfg["z_dim"] == Z_DIM
    assert cfg["epsilon"] == pytest.approx(DEFAULT_EPSILON)
    z, state, a_base = _inputs()
    assert torch.allclose(
        agent.actor.deterministic(z, state, a_base),
        loaded.actor.deterministic(z, state, a_base),
    )


def test_feature_dim_mapping():
    assert feature_dim("z_vision_raw") == 768
    assert feature_dim("z_multimodal") == 960
    assert set(FEATURE_SOURCES) == {"z_vision_raw", "z_multimodal"}
    with pytest.raises(ValueError):
        feature_dim("unknown")
