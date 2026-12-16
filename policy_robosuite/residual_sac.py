"""Gate 3 (T6): Residual SAC on top of a frozen SmolVLA base policy.

The frozen ``SmolVLAPolicyWrapper`` is queried once per replan (every
``chunk_size`` environment steps) to produce an action chunk and a compact
visual feature ``z_t``.  A small residual actor runs at **every** environment
step and outputs a bounded correction in the *normalized* action space::

    a_t = a_base + epsilon * tanh(Delta a_t),   epsilon = 0.15

Because the environment consumes physical ``eef_delta`` actions, the residual
is de-normalized with the dataset ``action_std`` before being added to the
base action.  The actor and the twin-Q critic consume ``(z_t, s_t, a_base)``
where ``s_t`` is the real (normalized) robot proprioception; note that the
base policy itself still sees the zeroed proprio it was trained with.

Feature choice follows ``results/gate3/feature_probe.json`` (T4): the probe
selected ``z_vision_raw`` (mean-pooled SigLIP features before Plücker fusion,
dim 768) because both candidates missed the R^2 >= 0.70 / MAE <= 3 cm bar.
``z_multimodal`` is kept as an option for future probes.

Eval compatibility
------------------
``eval_noisy_pose.py`` is read-only per the Gate 2/3 guardrails.  Its
``NoisyPoseEvaluator`` calls a policy once per chunk and then steps the
environment internally, so it cannot deliver per-step proprioception to the
residual actor.  This module therefore subclasses ``NoisyPoseEvaluator`` with
``ResidualNoisyPoseEvaluator``, which reuses the identical true-render /
noisy-Plucker helpers and noise samples but runs the residual at every step.
``residual_sac.py eval`` writes the same ``summary.json`` schema as
``eval_noisy_pose.py`` (L0-L3 x 50 paired seeds by default), so the Gate 2/3
aggregation scripts keep working.

Training defaults follow the T6 spec: reward-mode ``potential_shaped`` with a
``naive_dense`` ablation, auto-alpha SAC, UTD 2, critic LayerNorm, and 50
base-policy warmup episodes (residual fixed to zero, no gradient updates).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = REPO_ROOT / "policy_robosuite"
if str(POLICY_DIR) not in sys.path:
    sys.path.insert(0, str(POLICY_DIR))

#: T4 feature probe results (``results/gate3/feature_probe.json``).
FEATURE_SOURCES: Dict[str, int] = {
    "z_vision_raw": 768,
    "z_multimodal": 960,
}
DEFAULT_FEATURE_SOURCE = "z_vision_raw"
DEFAULT_EPSILON = 0.15
DEFAULT_HIDDEN_DIM = 256
DEFAULT_CHUNK_SIZE = 30
DEFAULT_ACTION_DIM = 7
DEFAULT_STATE_DIM = 7

LEVEL_MIX = ("L0", "L2", "L3")
LEVEL_MIX_PROBS = (0.2, 0.4, 0.4)

SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def feature_dim(feature_source: str) -> int:
    """Return the frozen feature dimension for a T4 feature source."""
    try:
        return FEATURE_SOURCES[str(feature_source)]
    except KeyError as exc:
        raise ValueError(
            f"unknown feature_source {feature_source!r}; "
            f"expected one of {sorted(FEATURE_SOURCES)}"
        ) from exc


def freeze_module(module: nn.Module) -> int:
    """Freeze every parameter of ``module`` and put it in eval mode.

    Returns the number of frozen parameter tensors.  The frozen base policy is
    never touched by the residual optimizers; this helper makes that explicit
    and is covered by ``tests/test_residual_sac.py``.
    """
    frozen = 0
    for param in module.parameters():
        if param.requires_grad:
            frozen += 1
        param.requires_grad_(False)
    module.eval()
    return frozen


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(int(p.numel()) for p in module.parameters() if p.requires_grad)


def normalize_state(state: Any, state_mean: Any, state_std: Any) -> np.ndarray:
    state = np.asarray(state, dtype=np.float64).reshape(-1)
    mean = np.asarray(state_mean, dtype=np.float64).reshape(-1)
    std = np.asarray(state_std, dtype=np.float64).reshape(-1)
    if state.shape != mean.shape or state.shape != std.shape:
        raise ValueError(
            f"state shape {state.shape} does not match mean/std "
            f"{mean.shape}/{std.shape}"
        )
    return ((state - mean) / std).astype(np.float32)


def normalize_action(action: Any, action_mean: Any, action_std: Any) -> np.ndarray:
    action = np.asarray(action, dtype=np.float64).reshape(-1)
    mean = np.asarray(action_mean, dtype=np.float64).reshape(-1)
    std = np.asarray(action_std, dtype=np.float64).reshape(-1)
    if action.shape != mean.shape or action.shape != std.shape:
        raise ValueError(
            f"action shape {action.shape} does not match mean/std "
            f"{mean.shape}/{std.shape}"
        )
    return ((action - mean) / std).astype(np.float32)


def denormalize_action(action_norm: Any, action_mean: Any, action_std: Any) -> np.ndarray:
    action_norm = np.asarray(action_norm, dtype=np.float64).reshape(-1)
    mean = np.asarray(action_mean, dtype=np.float64).reshape(-1)
    std = np.asarray(action_std, dtype=np.float64).reshape(-1)
    if action_norm.shape != mean.shape or action_norm.shape != std.shape:
        raise ValueError(
            f"normalized action shape {action_norm.shape} does not match "
            f"mean/std {mean.shape}/{std.shape}"
        )
    return (action_norm * std + mean).astype(np.float32)


def apply_residual(
    a_base_norm: Any,
    residual_norm: Any,
    action_mean: Any,
    action_std: Any,
) -> np.ndarray:
    """Return the physical action ``a_base + residual``.

    ``residual_norm`` is the actor output in normalized action units and is
    assumed to already satisfy ``|residual_norm| <= epsilon``.
    """
    base_phys = denormalize_action(a_base_norm, action_mean, action_std)
    residual_phys = np.asarray(residual_norm, dtype=np.float64).reshape(-1) * np.asarray(
        action_std, dtype=np.float64
    ).reshape(-1)
    return (base_phys + residual_phys).astype(np.float32)


def _as_2d(value: Any, dim: int, device: torch.device) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32, device=device)
    if tensor.ndim == 1:
        tensor = tensor.reshape(1, -1)
    if tensor.ndim != 2 or tensor.shape[-1] != int(dim):
        raise ValueError(f"expected [B, {dim}] tensor, got {tuple(tensor.shape)}")
    return tensor


def _soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.mul_(1.0 - tau)
            target_param.data.add_(tau * source_param.data)


def residual_warmup_scale(step: int, warmup_steps: int) -> float:
    """Linear 0 -> 1 residual-amplitude schedule for exploration.

    ``step`` is a gradient-update counter.  With ``warmup_steps <= 0`` the
    scale is immediately 1.0.  The effective exploration bound is
    ``epsilon * residual_warmup_scale(step, warmup_steps)``.
    """
    if int(warmup_steps) <= 0:
        return 1.0
    return float(
        min(1.0, max(0.0, float(step) / float(warmup_steps)))
    )


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------


def _build_mlp_body(in_dim: int, hidden_dim: int, n_layers: int) -> nn.Sequential:
    """Hidden layers of an ``n_layers`` MLP (no output head)."""
    if n_layers < 2:
        raise ValueError("n_layers must be >= 2")
    layers: List[nn.Module] = []
    width = int(in_dim)
    for _ in range(n_layers - 1):
        layers.extend(
            [
                nn.Linear(width, int(hidden_dim)),
                nn.LayerNorm(int(hidden_dim)),
                nn.SiLU(),
            ]
        )
        width = int(hidden_dim)
    return nn.Sequential(*layers)


def _build_trunk(in_dim: int, hidden_dim: int, out_dim: int, n_layers: int) -> nn.Sequential:
    """Three-layer (by default) MLP with LayerNorm after every hidden layer."""
    body = _build_mlp_body(in_dim, hidden_dim, n_layers)
    return nn.Sequential(body, nn.Linear(int(hidden_dim), int(out_dim)))


class ResidualActor(nn.Module):
    """Bounded residual actor ``epsilon * tanh(Delta a | z, s, a_base)``.

    The actor predicts a tanh-squashed Gaussian over the *pre-tanh* residual
    ``u`` and returns ``epsilon * tanh(u)``.  Every action dimension is
    therefore bounded by ``epsilon`` in normalized action units, which maps to
    ``epsilon * action_std[d]`` in physical units.

    Cold-start safety (T7 pre-flight C2): ``mean_head`` is zero-initialized so
    the deterministic policy is exactly the frozen base policy at step 0, and
    ``log_std_head`` starts at ``log(0.1)`` so exploration noise is small
    instead of immediately saturating the ``+/- epsilon`` bounds.
    """

    def __init__(
        self,
        z_dim: int,
        state_dim: int = DEFAULT_STATE_DIM,
        action_dim: int = DEFAULT_ACTION_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        epsilon: float = DEFAULT_EPSILON,
        n_layers: int = 3,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
        init_log_std: float = math.log(0.1),
    ) -> None:
        super().__init__()
        if epsilon <= 0.0:
            raise ValueError(f"epsilon must be > 0, got {epsilon}")
        self.z_dim = int(z_dim)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.epsilon = float(epsilon)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.init_log_std = float(init_log_std)

        self.trunk = _build_mlp_body(
            self.z_dim + self.state_dim + self.action_dim,
            self.hidden_dim,
            int(n_layers),
        )
        self.mean_head = nn.Linear(self.hidden_dim, self.action_dim)
        self.log_std_head = nn.Linear(self.hidden_dim, self.action_dim)
        # Exact cold start: deterministic residual == 0, exploration std == 0.1.
        with torch.no_grad():
            self.mean_head.weight.zero_()
            self.mean_head.bias.zero_()
            self.log_std_head.weight.zero_()
            self.log_std_head.bias.fill_(self.init_log_std)

    def forward(
        self, z: torch.Tensor, state: torch.Tensor, a_base: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        features = torch.cat([z, state, a_base], dim=-1)
        hidden = self.trunk(features)
        mean = self.mean_head(hidden)
        log_std = torch.clamp(self.log_std_head(hidden), self.log_std_min, self.log_std_max)
        return mean, log_std

    def deterministic(
        self, z: torch.Tensor, state: torch.Tensor, a_base: torch.Tensor
    ) -> torch.Tensor:
        mean, _ = self.forward(z, state, a_base)
        return self.epsilon * torch.tanh(mean)

    def sample(
        self, z: torch.Tensor, state: torch.Tensor, a_base: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(z, state, a_base)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        u = normal.rsample()
        tanh_u = torch.tanh(u)
        residual = self.epsilon * tanh_u
        # Change of variables for the tanh squash.
        log_prob = normal.log_prob(u) - torch.log(
            self.epsilon * (1.0 - tanh_u.pow(2)) + 1e-8
        )
        return residual, log_prob.sum(dim=-1), mean, log_std


class QNetwork(nn.Module):
    def __init__(
        self,
        z_dim: int,
        state_dim: int,
        action_dim: int,
        hidden_dim: int,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.net = _build_trunk(
            int(z_dim) + int(state_dim) + int(action_dim) + int(action_dim),
            int(hidden_dim),
            1,
            int(n_layers),
        )

    def forward(
        self,
        z: torch.Tensor,
        state: torch.Tensor,
        a_base: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        return self.net(torch.cat([z, state, a_base, residual], dim=-1))


class TwinQCritic(nn.Module):
    """Twin Q critic with LayerNorm, taking ``(z, s, a_base, residual)``."""

    def __init__(
        self,
        z_dim: int,
        state_dim: int = DEFAULT_STATE_DIM,
        action_dim: int = DEFAULT_ACTION_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.q1 = QNetwork(z_dim, state_dim, action_dim, hidden_dim, n_layers)
        self.q2 = QNetwork(z_dim, state_dim, action_dim, hidden_dim, n_layers)

    def forward(
        self,
        z: torch.Tensor,
        state: torch.Tensor,
        a_base: torch.Tensor,
        residual: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.q1(z, state, a_base, residual), self.q2(z, state, a_base, residual)


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------


class ReplayBuffer:
    """Ring buffer for ``(z, s, a_base, residual, r, z', s', a_base', done)``.

    Visual features are cached at chunk boundaries, exactly as in the online
    loop; within a chunk ``z' == z``.  Storing them avoids re-running the VLM
    during every SAC update.
    """

    _KEYS = (
        "z",
        "state",
        "a_base",
        "residual",
        "reward",
        "z_next",
        "state_next",
        "a_base_next",
        "done",
    )

    def __init__(
        self,
        capacity: int,
        z_dim: int,
        state_dim: int = DEFAULT_STATE_DIM,
        action_dim: int = DEFAULT_ACTION_DIM,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.z_dim = int(z_dim)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.ptr = 0
        self.size = 0
        self.z = np.zeros((capacity, self.z_dim), dtype=np.float32)
        self.state = np.zeros((capacity, self.state_dim), dtype=np.float32)
        self.a_base = np.zeros((capacity, self.action_dim), dtype=np.float32)
        self.residual = np.zeros((capacity, self.action_dim), dtype=np.float32)
        self.reward = np.zeros((capacity, 1), dtype=np.float32)
        self.z_next = np.zeros((capacity, self.z_dim), dtype=np.float32)
        self.state_next = np.zeros((capacity, self.state_dim), dtype=np.float32)
        self.a_base_next = np.zeros((capacity, self.action_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)

    def __len__(self) -> int:
        return int(self.size)

    def add(
        self,
        *,
        z: Any,
        state: Any,
        a_base: Any,
        residual: Any,
        reward: float,
        z_next: Any,
        state_next: Any,
        a_base_next: Any,
        done: float,
    ) -> None:
        idx = self.ptr
        self.z[idx] = np.asarray(z, dtype=np.float32).reshape(-1)
        self.state[idx] = np.asarray(state, dtype=np.float32).reshape(-1)
        self.a_base[idx] = np.asarray(a_base, dtype=np.float32).reshape(-1)
        self.residual[idx] = np.asarray(residual, dtype=np.float32).reshape(-1)
        self.reward[idx, 0] = float(reward)
        self.z_next[idx] = np.asarray(z_next, dtype=np.float32).reshape(-1)
        self.state_next[idx] = np.asarray(state_next, dtype=np.float32).reshape(-1)
        self.a_base_next[idx] = np.asarray(a_base_next, dtype=np.float32).reshape(-1)
        self.done[idx, 0] = float(done)
        if (
            np.asarray(z).size != self.z_dim
            or np.asarray(state).size != self.state_dim
            or np.asarray(a_base).size != self.action_dim
        ):
            raise ValueError("transition dimensions do not match buffer dimensions")
        self.ptr = (idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: Any = "cpu") -> Dict[str, torch.Tensor]:
        if self.size == 0:
            raise RuntimeError("cannot sample from an empty replay buffer")
        indices = np.random.randint(0, self.size, size=int(batch_size))
        return {
            key: torch.as_tensor(getattr(self, key)[indices], dtype=torch.float32, device=device)
            for key in self._KEYS
        }


# ---------------------------------------------------------------------------
# SAC agent
# ---------------------------------------------------------------------------


class SACAgent(nn.Module):
    """Twin-Q SAC with automatic entropy tuning for the bounded residual."""

    def __init__(
        self,
        z_dim: int,
        state_dim: int = DEFAULT_STATE_DIM,
        action_dim: int = DEFAULT_ACTION_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        epsilon: float = DEFAULT_EPSILON,
        n_layers: int = 3,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        init_alpha: float = 0.05,
        max_alpha: float = 0.3,
        residual_warmup_steps: int = 5000,
        target_entropy: Optional[float] = None,
        device: Any = "cpu",
    ) -> None:
        super().__init__()
        if max_alpha <= 0.0:
            raise ValueError(f"max_alpha must be > 0, got {max_alpha}")
        if residual_warmup_steps < 0:
            raise ValueError("residual_warmup_steps must be >= 0")
        self.z_dim = int(z_dim)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.epsilon = float(epsilon)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.init_alpha = float(init_alpha)
        self.max_alpha = float(max_alpha)
        self.residual_warmup_steps = int(residual_warmup_steps)
        self.update_steps = 0
        self.device = torch.device(device)

        self.actor = ResidualActor(
            z_dim=self.z_dim,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
            epsilon=epsilon,
            n_layers=n_layers,
        ).to(self.device)
        self.critic = TwinQCritic(
            z_dim=self.z_dim,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
        ).to(self.device)
        self.critic_target = TwinQCritic(
            z_dim=self.z_dim,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
        ).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for param in self.critic_target.parameters():
            param.requires_grad_(False)
        self.critic_target.eval()

        self.target_entropy = (
            float(-self.action_dim)
            if target_entropy is None
            else float(target_entropy)
        )
        self.log_alpha = nn.Parameter(
            torch.tensor(
                math.log(min(float(init_alpha), float(max_alpha))),
                dtype=torch.float32,
                device=self.device,
            )
        )
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=float(actor_lr))
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=float(critic_lr))
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=float(alpha_lr))

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @property
    def behavior_scale(self) -> float:
        """Exploration residual scale (0 -> 1 over the warmup updates)."""
        return residual_warmup_scale(self.update_steps, self.residual_warmup_steps)

    @property
    def effective_epsilon(self) -> float:
        return float(self.epsilon) * self.behavior_scale

    def act(
        self,
        z: Any,
        state: Any,
        a_base: Any,
        deterministic: bool = False,
    ) -> torch.Tensor:
        z_t = _as_2d(z, self.z_dim, self.device)
        s_t = _as_2d(state, self.state_dim, self.device)
        ab_t = _as_2d(a_base, self.action_dim, self.device)
        with torch.no_grad():
            if deterministic:
                # Evaluation always uses the full deterministic policy.
                return self.actor.deterministic(z_t, s_t, ab_t)
            residual, _, _, _ = self.actor.sample(z_t, s_t, ab_t)
        # Only behavior exploration is ramped; SAC's actor/critic updates keep
        # the full epsilon so the learned target does not shrink permanently.
        return residual * self.behavior_scale

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        z = batch["z"].to(self.device)
        state = batch["state"].to(self.device)
        a_base = batch["a_base"].to(self.device)
        residual = batch["residual"].to(self.device)
        reward = batch["reward"].to(self.device)
        z_next = batch["z_next"].to(self.device)
        state_next = batch["state_next"].to(self.device)
        a_base_next = batch["a_base_next"].to(self.device)
        done = batch["done"].to(self.device)

        # --- critic update ---
        with torch.no_grad():
            next_residual, next_log_prob, _, _ = self.actor.sample(
                z_next, state_next, a_base_next
            )
            q1_next, q2_next = self.critic_target(
                z_next, state_next, a_base_next, next_residual
            )
            next_q = torch.min(q1_next, q2_next) - self.alpha.detach() * next_log_prob.unsqueeze(-1)
            target_q = reward + self.gamma * (1.0 - done) * next_q

        q1, q2 = self.critic(z, state, a_base, residual)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_optim.step()

        # --- actor update (critic gradients from this pass are discarded) ---
        new_residual, log_prob, _, _ = self.actor.sample(z, state, a_base)
        q1_pi, q2_pi = self.critic(z, state, a_base, new_residual)
        q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (self.alpha.detach() * log_prob.unsqueeze(-1) - q_pi).mean()
        self.actor_optim.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_optim.step()
        self.critic_optim.zero_grad(set_to_none=True)

        # --- temperature update ---
        alpha_loss = -(
            self.log_alpha * (log_prob.detach() + self.target_entropy)
        ).mean()
        self.alpha_optim.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optim.step()
        with torch.no_grad():
            self.log_alpha.clamp_(
                min=math.log(1e-4), max=math.log(self.max_alpha)
            )

        _soft_update(self.critic_target, self.critic, self.tau)
        self.update_steps += 1

        return {
            "critic_loss": float(critic_loss.detach().cpu()),
            "actor_loss": float(actor_loss.detach().cpu()),
            "alpha_loss": float(alpha_loss.detach().cpu()),
            "alpha": float(self.alpha.detach().cpu()),
            "q_mean": float(q_pi.detach().mean().cpu()),
            "q1_mean": float(q1.detach().mean().cpu()),
            "residual_norm": float(new_residual.detach().norm(dim=-1).mean().cpu()),
            "log_prob": float(log_prob.detach().mean().cpu()),
            "behavior_scale": float(self.behavior_scale),
            "effective_epsilon": float(self.effective_epsilon),
            "update_steps": int(self.update_steps),
        }

    def soft_update(self, tau: Optional[float] = None) -> None:
        _soft_update(self.critic_target, self.critic, self.tau if tau is None else tau)


# ---------------------------------------------------------------------------
# Frozen base-policy feature / chunk extraction
# ---------------------------------------------------------------------------


def _autocast_context(use_fp16: bool):
    if use_fp16 and torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def extract_vision_feature(
    policy: nn.Module,
    data: Dict[str, torch.Tensor],
    use_fp16: bool = True,
) -> torch.Tensor:
    """Mean-pooled raw SigLIP feature (``z_vision_raw``, dim 768).

    Mirrors the validated T4 probe: ``prepare_images`` returns the 9-channel
    RGB+Plucker tensor, and only the RGB channels are fed to SigLIP, exactly as
    in ``SmolVLMWithExpertModel.embed_image``.
    """
    sp = policy.policy
    batch = policy._make_batch(data)
    images, _ = sp.prepare_images(batch)
    vision_model = sp.model.vlm_with_expert.get_vlm_model().vision_model
    vision_dtype = next(vision_model.parameters()).dtype

    with torch.no_grad(), _autocast_context(use_fp16):
        rgb = torch.cat([img[:, :3] for img in images], dim=0)
        rgb_512 = F.interpolate(rgb, size=(512, 512), mode="bilinear", align_corners=False)
        hidden = vision_model(
            pixel_values=rgb_512.to(dtype=vision_dtype),
            patch_attention_mask=None,
        ).last_hidden_state
        # Pool over patch tokens and camera views.
        return hidden.float().mean(dim=1).mean(dim=0, keepdim=True)


def extract_multimodal_feature(
    policy: nn.Module,
    data: Dict[str, torch.Tensor],
    use_fp16: bool = True,
) -> torch.Tensor:
    """Mean-pooled post-VLM / pre-action-expert feature (``z_multimodal``)."""
    sp = policy.policy
    batch = policy._make_batch(data)
    images, img_masks = sp.prepare_images(batch)
    state = sp.prepare_state(batch)
    lang_tokens, lang_masks = sp.prepare_language(batch)
    model = sp.model
    vlm = model.vlm_with_expert

    with torch.no_grad(), _autocast_context(use_fp16):
        prefix_embs, prefix_pad_masks, _ = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        bsize, seq_len = prefix_pad_masks.shape
        causal = torch.tril(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=prefix_pad_masks.device)
        )
        att = causal[None, :, :].expand(bsize, -1, -1)
        att = att & (prefix_pad_masks[:, None, :] & prefix_pad_masks[:, :, None])
        position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        outputs, _ = vlm.forward(
            attention_mask=att,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=False,
            fill_kv_cache=False,
        )
        hidden = outputs[0].float()
        mask = prefix_pad_masks.to(hidden.dtype).unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    return pooled


class BasePolicyRunner:
    """Run the frozen base policy at replan boundaries and cache its features."""

    def __init__(
        self,
        policy: nn.Module,
        action_mean: Any,
        action_std: Any,
        *,
        feature_source: str = DEFAULT_FEATURE_SOURCE,
        use_fp16: bool = True,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> None:
        self.policy = policy
        self.action_mean = np.asarray(action_mean, dtype=np.float64).reshape(-1)
        self.action_std = np.asarray(action_std, dtype=np.float64).reshape(-1)
        self.feature_source = str(feature_source)
        self.z_dim = feature_dim(self.feature_source)
        self.use_fp16 = bool(use_fp16)
        self.chunk_size = int(chunk_size)
        if freeze_module(self.policy) == 0:
            # Not an error: the caller may have frozen it already.  Verify it.
            if any(p.requires_grad for p in self.policy.parameters()):
                raise RuntimeError("base policy is not frozen")
        self.policy.eval()

    def _feature(self, data: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.feature_source == "z_vision_raw":
            return extract_vision_feature(self.policy, data, self.use_fp16)
        if self.feature_source == "z_multimodal":
            return extract_multimodal_feature(self.policy, data, self.use_fp16)
        raise ValueError(f"unknown feature source {self.feature_source!r}")

    def run(self, data: Dict[str, torch.Tensor], flow_seed: Optional[int] = None) -> Dict[str, Any]:
        """Return ``{z, chunk_norm, chunk_phys}`` for one observation.

        ``flow_seed`` fixes the flow-matching noise exactly as the Gate 1/2
        evaluators do.  When ``None`` the caller controls the global RNG.
        """
        z = self._feature(data)
        with torch.no_grad(), _autocast_context(self.use_fp16):
            if flow_seed is not None:
                devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(int(flow_seed))
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(int(flow_seed))
                    chunk = self.policy(data)
            else:
                chunk = self.policy(data)
        chunk_norm = chunk[0].float().cpu().numpy()
        chunk_norm = chunk_norm[: self.chunk_size, : self.action_std.shape[0]]
        chunk_phys = chunk_norm * self.action_std[None, :] + self.action_mean[None, :]
        return {
            "z": z[0].detach().float().cpu().numpy(),
            "chunk_norm": chunk_norm.astype(np.float32),
            "chunk_phys": chunk_phys.astype(np.float32),
        }


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def save_residual_checkpoint(
    path: os.PathLike | str,
    agent: SACAgent,
    config: Dict[str, Any],
    *,
    step: int = 0,
    episode: int = 0,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "residual_sac",
        "actor_state_dict": agent.actor.state_dict(),
        "critic_state_dict": agent.critic.state_dict(),
        "critic_target_state_dict": agent.critic_target.state_dict(),
        "log_alpha": float(agent.log_alpha.detach().cpu()),
        "update_steps": int(agent.update_steps),
        "behavior_scale": float(agent.behavior_scale),
        "effective_epsilon": float(agent.effective_epsilon),
        "config": _jsonable(config),
        "step": int(step),
        "episode": int(episode),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if extra:
        payload["extra"] = _jsonable(extra)
    torch.save(payload, str(out))
    return out


def load_residual_checkpoint(
    path: os.PathLike | str, device: Any = "cpu"
) -> Tuple[SACAgent, Dict[str, Any], Dict[str, Any]]:
    """Load a residual checkpoint and rebuild the agent.

    Returns ``(agent, config, raw_payload)``.  ``config`` contains the frozen
    base checkpoint path, its config/stats, feature source and residual bound.
    """
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if ckpt.get("kind") != "residual_sac":
        raise ValueError(f"{path} is not a residual_sac checkpoint")
    cfg = dict(ckpt["config"])
    agent = SACAgent(
        z_dim=int(cfg["z_dim"]),
        state_dim=int(cfg.get("state_dim", DEFAULT_STATE_DIM)),
        action_dim=int(cfg.get("action_dim", DEFAULT_ACTION_DIM)),
        hidden_dim=int(cfg.get("hidden_dim", DEFAULT_HIDDEN_DIM)),
        epsilon=float(cfg.get("epsilon", DEFAULT_EPSILON)),
        init_alpha=float(cfg.get("init_alpha", 0.05)),
        max_alpha=float(cfg.get("max_alpha", 0.3)),
        residual_warmup_steps=int(cfg.get("residual_warmup_steps", 5000)),
        device=device,
    )
    agent.actor.load_state_dict(ckpt["actor_state_dict"])
    agent.critic.load_state_dict(ckpt["critic_state_dict"])
    agent.critic_target.load_state_dict(ckpt["critic_target_state_dict"])
    agent.update_steps = int(ckpt.get("update_steps", 0))
    with torch.no_grad():
        agent.log_alpha.fill_(float(ckpt.get("log_alpha", math.log(0.05))))
    agent.eval()
    return agent, cfg, ckpt


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def _build_base_eval_args(
    base_ckpt: Path,
    config: Dict[str, Any],
    stats: Dict[str, Any],
    *,
    dataset_path: Optional[str],
    camera_poses_dir: Optional[str],
    train_poses_file: str,
    eval_max_steps: Optional[int],
):
    """Lazily build the Gate 1 eval args without importing robosuite early."""
    from eval_noisy_pose import _build_eval_args

    cli = SimpleNamespace(
        ckpt=str(base_ckpt),
        config_json=str(base_ckpt.parent / "config.json"),
        stats_json=str(base_ckpt.parent / "dataset_stats.json"),
        dataset_path=dataset_path,
        camera_poses_dir=camera_poses_dir,
        test_poses_file=train_poses_file,
        eval_max_steps=eval_max_steps,
        eval_save_n_video=0,
    )
    return _build_eval_args(config, cli)


def _reward_for(
    mode: str,
    gamma: float,
    *,
    alpha: float,
    beta: float,
    success_bonus: float,
    lambda_lift: float,
    lambda_act: float,
):
    from reward_shaping import make_reward

    if mode == "potential_shaped":
        return make_reward(
            mode,
            alpha=float(alpha),
            gamma=float(gamma),
            lambda_lift=float(lambda_lift),
            lambda_act=float(lambda_act),
            success_bonus=float(success_bonus),
        )
    if mode == "naive_dense":
        return make_reward(
            mode,
            alpha=float(alpha),
            beta=float(beta),
            success_bonus=float(success_bonus),
        )
    raise ValueError(f"unknown reward mode {mode!r}")


def _select_level(rng: np.random.Generator, levels: Sequence[str], probs: Sequence[float]) -> str:
    return str(levels[int(rng.choice(len(levels), p=np.asarray(probs, dtype=np.float64)))])


def train(args: argparse.Namespace) -> Dict[str, Any]:
    from dagger_loop import build_inputs, choose_train_pose
    from eval_noisy_pose import NoisyPoseEvaluator, _build_env, _load_json, _load_policy
    from pose_noise import derive_flow_seed
    from reward_shaping import lift_state_from_env

    base_ckpt = Path(args.base_ckpt).expanduser().resolve()
    if not base_ckpt.exists():
        raise SystemExit(f"base checkpoint not found: {base_ckpt}")
    config_path = Path(args.config_json) if args.config_json else base_ckpt.parent / "config.json"
    stats_path = Path(args.stats_json) if args.stats_json else base_ckpt.parent / "dataset_stats.json"
    config = _load_json(config_path)
    stats = _load_json(stats_path)

    eval_args = _build_base_eval_args(
        base_ckpt,
        config,
        stats,
        dataset_path=args.dataset_path,
        camera_poses_dir=args.camera_poses_dir,
        train_poses_file=args.train_poses_file,
        eval_max_steps=args.eval_max_steps,
    )
    eval_args.noise_seed = int(args.noise_seed)
    eval_args.num_episodes = int(getattr(eval_args, "num_episodes", 200))
    eval_args.m = int(getattr(eval_args, "m", 1))
    eval_args.n = int(getattr(eval_args, "n", 3))
    eval_args.eval_max_steps = int(
        args.eval_max_steps
        if args.eval_max_steps is not None
        else getattr(eval_args, "eval_max_steps", 150)
    )
    if not bool(getattr(eval_args, "use_plucker", False)):
        raise SystemExit("base config has use_plucker=False")
    if bool(getattr(eval_args, "default_cam", False)):
        raise SystemExit("residual SAC requires default_cam=False")

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise SystemExit(
            f"expected exactly 1 visible CUDA device, got {torch.cuda.device_count()}"
        )

    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    env, _action_space, _gl = _build_env(eval_args)
    evaluator = NoisyPoseEvaluator(
        env=env,
        norm_stats=stats,
        dataset_path=eval_args.dataset_path,
        args=eval_args,
    )
    base_policy, _base_ckpt_payload = _load_policy(eval_args, base_ckpt)
    base_policy.to(device)
    freeze_module(base_policy)

    action_mean = np.asarray(stats["action_mean"], dtype=np.float64).reshape(-1)
    action_std = np.asarray(stats["action_std"], dtype=np.float64).reshape(-1)
    state_mean = np.asarray(stats["state_mean"], dtype=np.float64).reshape(-1)
    state_std = np.asarray(stats["state_std"], dtype=np.float64).reshape(-1)
    action_dim = int(action_mean.shape[0])
    state_dim = int(state_mean.shape[0])

    z_dim = int(args.z_dim) if args.z_dim is not None else feature_dim(args.feature_source)
    if z_dim != feature_dim(args.feature_source):
        raise SystemExit(
            f"--z_dim={z_dim} does not match feature_source "
            f"{args.feature_source} ({feature_dim(args.feature_source)})"
        )

    runner = BasePolicyRunner(
        base_policy,
        action_mean,
        action_std,
        feature_source=args.feature_source,
        use_fp16=bool(getattr(eval_args, "use_fp16", True)),
        chunk_size=int(eval_args.chunk_size),
    )
    agent = SACAgent(
        z_dim=z_dim,
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=int(args.hidden_dim),
        epsilon=float(args.epsilon),
        n_layers=int(args.n_layers),
        actor_lr=float(args.actor_lr),
        critic_lr=float(args.critic_lr),
        alpha_lr=float(args.alpha_lr),
        gamma=float(args.gamma),
        tau=float(args.tau),
        init_alpha=float(args.init_alpha),
        max_alpha=float(args.max_alpha),
        residual_warmup_steps=int(args.residual_warmup_steps),
        device=device,
    )
    buffer = ReplayBuffer(
        capacity=int(args.capacity),
        z_dim=z_dim,
        state_dim=state_dim,
        action_dim=action_dim,
    )
    reward_fn = _reward_for(
        args.reward_mode,
        float(args.gamma),
        alpha=float(args.reward_alpha),
        beta=float(args.reward_beta),
        success_bonus=float(args.reward_success_bonus),
        lambda_lift=float(args.reward_lambda_lift),
        lambda_act=float(args.reward_lambda_act),
    )

    pose_path = Path(eval_args.camera_poses_dir) / args.train_poses_file
    with open(pose_path, "r", encoding="utf-8") as f:
        train_poses = json.load(f)["poses"]

    levels = list(args.train_levels)
    probs = np.asarray(args.level_probs, dtype=np.float64)
    if len(levels) != len(probs):
        raise SystemExit("--train_levels and --level_probs must have the same length")
    if np.any(probs < 0) or probs.sum() <= 0:
        raise SystemExit("--level_probs must be non-negative and sum > 0")
    probs = probs / probs.sum()

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_config = _jsonable(
        {
            "z_dim": z_dim,
            "state_dim": state_dim,
            "action_dim": action_dim,
            "hidden_dim": int(args.hidden_dim),
            "n_layers": int(args.n_layers),
            "epsilon": float(args.epsilon),
            "init_alpha": float(args.init_alpha),
            "max_alpha": float(args.max_alpha),
            "residual_warmup_steps": int(args.residual_warmup_steps),
            "feature_source": args.feature_source,
            "gamma": float(args.gamma),
            "tau": float(args.tau),
            "reward_mode": args.reward_mode,
            "action_mean": action_mean.tolist(),
            "action_std": action_std.tolist(),
            "state_mean": state_mean.tolist(),
            "state_std": state_std.tolist(),
            "base_ckpt": str(base_ckpt),
            "base_config": _jsonable(config),
            "base_stats": _jsonable(stats),
            "chunk_size": int(eval_args.chunk_size),
            "noise_seed": int(args.noise_seed),
            "train_levels": list(levels),
            "level_probs": probs.tolist(),
        }
    )

    wandb_run = None
    if args.wandb_mode != "disabled":
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            mode=args.wandb_mode,
            config={**vars(args), "z_dim": z_dim, "state_dim": state_dim},
        )

    rng = np.random.default_rng(int(args.seed))
    max_env_steps = int(args.max_env_steps)
    max_ep_steps = int(eval_args.eval_max_steps)
    episode = 0
    global_steps = 0
    episode_summaries: List[Dict[str, Any]] = []
    recent_updates: Dict[str, float] = {}
    saved_step_checkpoints: set[int] = set()
    start_time = time.time()

    print(
        f"[residual_sac] base={base_ckpt} feature={args.feature_source} "
        f"z_dim={z_dim} reward={args.reward_mode} epsilon={args.epsilon} "
        f"device={device} buffer={args.capacity} utd={args.utd}"
    )

    while global_steps < max_env_steps and (
        args.episodes is None or episode < int(args.episodes)
    ):
        level = _select_level(rng, levels, probs)
        pose_ctx = choose_train_pose(
            args=eval_args,
            train_poses=train_poses,
            intrinsics=evaluator.intrinsics,
            level=level,
            episode_seed=episode,
            noise_master_seed=int(args.noise_seed),
            rng=rng,
        )
        env.reset()
        if evaluator.action_space in ("eef_delta", "joint_delta"):
            env.set_init_action()

        warmup = episode < int(args.warmup_episodes)
        prev_state = lift_state_from_env(env)
        chunk_norm: Optional[np.ndarray] = None
        chunk_phys: Optional[np.ndarray] = None
        z: Optional[np.ndarray] = None
        chunk_idx = 0
        replan_idx = 0
        pending: Optional[Dict[str, Any]] = None
        step = 0
        episode_reward = 0.0
        residual_norms: List[float] = []
        success = False
        last_update: Dict[str, float] = {}

        while step < max_ep_steps and global_steps < max_env_steps:
            if chunk_norm is None or chunk_idx >= chunk_norm.shape[0]:
                data = build_inputs(
                    evaluator, env, pose_ctx, evaluator.norm_stats, eval_args
                )
                out = runner.run(
                    data,
                    flow_seed=derive_flow_seed(
                        int(args.noise_seed), episode, replan_idx
                    ),
                )
                new_z = out["z"]
                new_chunk_norm = out["chunk_norm"]
                new_chunk_phys = out["chunk_phys"]
                current_s_norm = normalize_state(
                    np.asarray(env.sim.data.qpos[:state_dim], dtype=np.float64),
                    state_mean,
                    state_std,
                )
                if pending is not None:
                    pending.update(
                        z_next=new_z,
                        state_next=current_s_norm,
                        a_base_next=new_chunk_norm[0],
                        done=0.0,
                    )
                    buffer.add(**pending)
                    pending = None
                z = new_z
                chunk_norm = new_chunk_norm
                chunk_phys = new_chunk_phys
                chunk_idx = 0
                replan_idx += 1

            s_norm = normalize_state(
                np.asarray(env.sim.data.qpos[:state_dim], dtype=np.float64),
                state_mean,
                state_std,
            )
            a_base_norm = chunk_norm[chunk_idx]
            a_base_phys = chunk_phys[chunk_idx]

            if warmup or args.zero_residual:
                residual_norm = np.zeros(action_dim, dtype=np.float32)
            else:
                residual_norm = (
                    agent.act(z, s_norm, a_base_norm, deterministic=False)[0]
                    .detach()
                    .float()
                    .cpu()
                    .numpy()
                )
            action_phys = a_base_phys + residual_norm * action_std
            _, reward, done, _ = env.step(action_phys)

            curr_state = lift_state_from_env(env)
            step_reward, _metrics = reward_fn.compute(
                prev_state,
                action_phys,
                residual_norm * action_std,
                curr_state,
            )
            success = bool(success or reward == 1 or curr_state.get("success", False))
            next_s_norm = normalize_state(
                np.asarray(env.sim.data.qpos[:state_dim], dtype=np.float64),
                state_mean,
                state_std,
            )
            episode_done = bool(done) or success

            is_last_in_chunk = (chunk_idx + 1) >= chunk_norm.shape[0]
            transition = {
                "z": z,
                "state": s_norm,
                "a_base": a_base_norm,
                "residual": residual_norm,
                "reward": float(step_reward),
                "z_next": z,
                "state_next": next_s_norm,
                "a_base_next": (
                    chunk_norm[chunk_idx + 1] if not is_last_in_chunk else a_base_norm
                ),
                "done": 0.0,
            }
            if is_last_in_chunk or episode_done:
                if pending is not None:
                    buffer.add(**pending)
                pending = transition
            else:
                buffer.add(**transition)

            if episode_done:
                if pending is not None:
                    pending.update(done=1.0)
                    buffer.add(**pending)
                    pending = None

            episode_reward += float(step_reward)
            residual_norms.append(float(np.linalg.norm(residual_norm)))
            prev_state = curr_state
            step += 1
            global_steps += 1
            chunk_idx += 1

            if (
                not warmup
                and len(buffer) >= int(args.batch_size)
            ):
                for _ in range(int(args.utd)):
                    last_update = agent.update(
                        buffer.sample(int(args.batch_size), device=device)
                    )
                if last_update:
                    recent_updates = last_update

            save_every_steps = int(args.save_every_steps)
            if (
                save_every_steps > 0
                and global_steps % save_every_steps == 0
                and global_steps not in saved_step_checkpoints
            ):
                step_path = save_residual_checkpoint(
                    out_dir / f"ckpt_step_{global_steps}.pth",
                    agent,
                    base_config,
                    step=global_steps,
                    episode=episode,
                    extra={"last_update": last_update},
                )
                saved_step_checkpoints.add(global_steps)
                print(f"[residual_sac] saved step checkpoint {step_path}")

            if episode_done:
                break

        if pending is not None:
            # Episode hit the horizon mid-chunk: flush with a terminal next state.
            pending.update(done=1.0)
            buffer.add(**pending)
            pending = None

        summary = {
            "episode": int(episode),
            "level": level,
            "success": bool(success),
            "steps": int(step),
            "env_steps": int(global_steps),
            "reward": float(episode_reward),
            "mean_residual_norm": float(np.mean(residual_norms)) if residual_norms else 0.0,
            "buffer_size": int(len(buffer)),
            "warmup": bool(warmup),
            "behavior_scale": float(agent.behavior_scale),
            "effective_epsilon": float(agent.effective_epsilon),
            "elapsed_s": float(time.time() - start_time),
            **({f"update_{k}": v for k, v in recent_updates.items()}),
        }
        episode_summaries.append(summary)
        print(
            f"[residual_sac] ep={episode} level={level} success={success} "
            f"steps={step} reward={episode_reward:.3f} "
            f"res_norm={summary['mean_residual_norm']:.4f} "
            f"buffer={len(buffer)} alpha={recent_updates.get('alpha', float('nan')):.3f} "
            f"q={recent_updates.get('q_mean', float('nan')):.3f}"
        )
        if wandb_run is not None:
            wandb_run.log(summary, step=global_steps)
        episode += 1
        if int(args.save_every_episodes) > 0 and episode % int(args.save_every_episodes) == 0:
            save_residual_checkpoint(
                out_dir / "residual_sac.pth",
                agent,
                base_config,
                step=global_steps,
                episode=episode,
                extra={"last_episode": summary, "updates": recent_updates},
            )

    checkpoint_path = save_residual_checkpoint(
        out_dir / "residual_sac.pth",
        agent,
        base_config,
        step=global_steps,
        episode=episode,
        extra={"last_episode": episode_summaries[-1] if episode_summaries else None},
    )
    with (out_dir / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_version": SCHEMA_VERSION,
                "kind": "residual_sac_train",
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "args": _jsonable(vars(args)),
                "config": base_config,
                "episodes": episode_summaries,
                "env_steps": int(global_steps),
                "episodes_run": int(episode),
                "wall_time_s": float(time.time() - start_time),
                "checkpoint": str(checkpoint_path),
                "final_update": recent_updates,
            },
            f,
            indent=2,
        )

    env.close()
    if wandb_run is not None:
        wandb_run.finish()
    print(f"[residual_sac] training done -> {checkpoint_path} ({global_steps} env steps)")
    return {"checkpoint": str(checkpoint_path), "env_steps": global_steps}


# ---------------------------------------------------------------------------
# Evaluation: per-step residual on the Gate 1 protocol
# ---------------------------------------------------------------------------


def _make_eval_pose_context(pose_set: Sequence[Any], noise_samples: Sequence[Any]):
    from dagger_loop import PoseContext

    T_true = np.stack([np.asarray(T, dtype=np.float64) for T in pose_set])
    samples = list(noise_samples)
    T_hat = []
    K_true = []
    K_hat = []
    for pose, sample in zip(pose_set, samples):
        if sample is None:
            T_hat.append(np.asarray(pose, dtype=np.float64))
            K_true.append(None)
            K_hat.append(None)
        else:
            T_hat.append(np.asarray(sample.T_hat, dtype=np.float64))
            K_true.append(np.asarray(sample.K_true, dtype=np.float64))
            K_hat.append(np.asarray(sample.K_hat, dtype=np.float64))
    return PoseContext(
        T_true=T_true,
        T_hat=np.stack(T_hat),
        K_true=np.stack([k for k in K_true if k is not None])
        if all(k is not None for k in K_true)
        else None,
        K_hat=np.stack([k for k in K_hat if k is not None])
        if all(k is not None for k in K_hat)
        else None,
        pose_indices=[getattr(s, "pose_index", i) or i for i, s in enumerate(samples)],
        view_indices=list(range(len(pose_set))),
        samples=samples,
    )


class ResidualNoisyPoseEvaluator:
    """Per-step residual evaluation with the Gate 1 render/noise protocol.

    This is a mixin-style helper rather than a subclass so the evaluator can be
    constructed from an existing ``NoisyPoseEvaluator`` without re-importing
    robosuite at module import time.
    """

    def __init__(
        self,
        evaluator: Any,
        *,
        actor: nn.Module,
        runner: BasePolicyRunner,
        action_mean: Any,
        action_std: Any,
        state_mean: Any,
        state_std: Any,
        residual_scale: float = 1.0,
        device: Any = "cuda",
    ) -> None:
        self.evaluator = evaluator
        self.actor = actor.to(device).eval()
        self.runner = runner
        self.action_mean = np.asarray(action_mean, dtype=np.float64).reshape(-1)
        self.action_std = np.asarray(action_std, dtype=np.float64).reshape(-1)
        self.state_mean = np.asarray(state_mean, dtype=np.float64).reshape(-1)
        self.state_std = np.asarray(state_std, dtype=np.float64).reshape(-1)
        self.residual_scale = float(residual_scale)
        self.device = torch.device(device)
        self.z_dim = feature_dim(runner.feature_source)

    @torch.no_grad()
    def residual(self, z: Any, state_norm: Any, a_base_norm: Any) -> np.ndarray:
        z_t = torch.as_tensor(
            np.asarray(z, dtype=np.float32), dtype=torch.float32, device=self.device
        ).reshape(1, -1)
        s_t = torch.as_tensor(
            np.asarray(state_norm, dtype=np.float32), dtype=torch.float32, device=self.device
        ).reshape(1, -1)
        ab_t = torch.as_tensor(
            np.asarray(a_base_norm, dtype=np.float32), dtype=torch.float32, device=self.device
        ).reshape(1, -1)
        residual = self.actor.deterministic(z_t, s_t, ab_t)
        return (residual[0].float().cpu().numpy() * self.residual_scale).astype(np.float32)

    def evaluate(
        self,
        save_path: str,
        video_prefix: str,
        pose_name: str,
        init_state: Any = None,
        episode_num: int = 0,
        noise_samples: Optional[Sequence[Any]] = None,
        flow_master_seed: int = 0,
        save_video: bool = False,
    ) -> Dict[str, Any]:
        from dagger_loop import build_inputs
        from eval import to_mp4
        from pose_noise import (
            FAILURE_THRESHOLDS,
            classify_failure,
            derive_flow_seed,
        )

        ev = self.evaluator
        args = ev.args
        if bool(getattr(args, "default_cam", False)):
            raise ValueError("residual evaluation requires default_cam=False")
        if not bool(getattr(args, "use_plucker", False)):
            raise ValueError("residual evaluation requires use_plucker=True")

        np.random.seed(int(episode_num))
        start_time = time.time()

        if init_state is not None:
            ev.env.reset()
            ev.env.sim.set_state_from_flattened(init_state)
        else:
            ev.env.reset()
        if ev.action_space in ("eef_delta", "joint_delta"):
            ev.env.set_init_action()

        pose_set = ev._episode_pose_set(pose_name, int(episode_num))
        if noise_samples is None:
            noise_samples = [None] * len(pose_set)
        if len(noise_samples) != len(pose_set):
            raise ValueError(
                f"noise_samples length {len(noise_samples)} != pose_set length {len(pose_set)}"
            )
        ev._active_noise_samples = list(noise_samples)
        pose_ctx = _make_eval_pose_context(pose_set, noise_samples)

        telemetry_available = True
        table_z = None
        cube_body_id = None
        object_z_start = None
        try:
            table_z = float(ev.env.model.mujoco_arena.table_offset[2])
            cube_body_id = ev.env.cube_body_id
            object_z_start = float(ev.env.sim.data.body_xpos[cube_body_id][2])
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

        camera_frames: List[np.ndarray] = []
        success_labels: List[bool] = []
        rewards: List[float] = []
        success: List[bool] = []
        residual_norms: List[float] = []
        done = False
        step = 0
        has_succeeded = False
        replan_idx = 0
        max_steps = int(ev.max_steps)

        try:
            while not done and step < max_steps:
                data = build_inputs(ev, ev.env, pose_ctx, ev.norm_stats, args)
                out = self.runner.run(
                    data,
                    flow_seed=derive_flow_seed(
                        int(flow_master_seed), int(episode_num), replan_idx
                    ),
                )
                z = out["z"]
                chunk_norm = out["chunk_norm"]
                chunk_phys = out["chunk_phys"]
                replan_idx += 1

                if save_video:
                    per_cam_images = [ev._render_cam_image(p) for p in pose_set]
                    camera_frame = (
                        per_cam_images[0]
                        if len(per_cam_images) == 1
                        else np.concatenate(per_cam_images, axis=1)
                    )
                    camera_frames.append(camera_frame)
                    success_labels.append(has_succeeded)

                for i in range(chunk_norm.shape[0]):
                    if done or step >= max_steps:
                        break
                    s_norm = normalize_state(
                        np.asarray(ev.env.sim.data.qpos[: self.state_mean.shape[0]], dtype=np.float64),
                        self.state_mean,
                        self.state_std,
                    )
                    residual_norm = self.residual(z, s_norm, chunk_norm[i])
                    action_phys = chunk_phys[i] + residual_norm * self.action_std
                    _, reward, done, _ = ev.env.step(action_phys)
                    residual_norms.append(float(np.linalg.norm(residual_norm)))

                    current_success = reward == 1
                    has_succeeded = bool(has_succeeded or current_success)
                    rewards.append(float(reward))
                    success.append(bool(current_success))
                    step += 1

                    if current_success and success_step is None:
                        success_step = step

                    if telemetry_available:
                        try:
                            obj_z = float(ev.env.sim.data.body_xpos[cube_body_id][2])
                            lift_h = obj_z - table_z
                            object_z_final = obj_z
                            if object_z_max is None or obj_z > object_z_max:
                                object_z_max = obj_z
                            if max_lift_height_m is None:
                                max_lift_height_m = lift_h
                            else:
                                max_lift_height_m = max(max_lift_height_m, lift_h)
                            grasped = bool(
                                ev.env._check_grasp(
                                    gripper=ev.env.robots[0].gripper,
                                    object_geoms=ev.env.cube,
                                )
                            )
                            dist = float(
                                ev.env._gripper_to_target(
                                    gripper=ev.env.robots[0].gripper,
                                    target=ev.env.cube.root_body,
                                    target_type="body",
                                    return_distance=True,
                                )
                            )
                            min_eef_cube_dist_m = min(min_eef_cube_dist_m, dist)
                            grasped_any = grasped_any or grasped
                            if grasped and first_grasp_step is None:
                                first_grasp_step = step
                            if lift_h >= FAILURE_THRESHOLDS["success_lift_margin_m"]:
                                lifted_any = True
                                if first_lift_step is None:
                                    first_lift_step = step
                        except Exception:
                            telemetry_available = False

                    if save_video and i < chunk_norm.shape[0] - 1:
                        per_cam_images = [ev._render_cam_image(p) for p in pose_set]
                        camera_frame = (
                            per_cam_images[0]
                            if len(per_cam_images) == 1
                            else np.concatenate(per_cam_images, axis=1)
                        )
                        camera_frames.append(camera_frame)
                        success_labels.append(has_succeeded)
        finally:
            ev._active_noise_samples = None

        final_success = any(success)
        timed_out = bool(step >= max_steps and not done)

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

        ev.success_by_seed[int(episode_num)] = bool(final_success)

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
            "telemetry_available": bool(telemetry_available),
            "mean_residual_norm": float(np.mean(residual_norms)) if residual_norms else 0.0,
            "video_path": video_path,
            "video_error": video_error,
            "wall_time_s": float(time.time() - start_time),
        }


def evaluate(argv: argparse.Namespace) -> Dict[str, Any]:
    """Evaluate a residual checkpoint on the Gate 1 paired-seed protocol."""
    from eval_noisy_pose import (
        NoisyPoseEvaluator,
        _aggregate,
        _fresh_output,
        _load_json,
        _load_policy,
        _make_noise_samples,
        _pose_set_for_seed,
        _read_records,
        _sha256_file,
        _write_json_atomic,
    )
    from pose_noise import pose_noise_sample_to_record

    ckpt_path = Path(argv.ckpt).expanduser().resolve()
    if not ckpt_path.exists():
        raise SystemExit(f"residual checkpoint not found: {ckpt_path}")
    agent, cfg, _payload = load_residual_checkpoint(
        ckpt_path, device=argv.device
    )
    base_ckpt = Path(cfg["base_ckpt"]).expanduser().resolve()
    if not base_ckpt.exists():
        raise SystemExit(f"base checkpoint recorded in residual ckpt is missing: {base_ckpt}")
    base_config = dict(cfg["base_config"])
    base_stats = dict(cfg["base_stats"])

    eval_args = _build_base_eval_args(
        base_ckpt,
        base_config,
        base_stats,
        dataset_path=argv.dataset_path,
        camera_poses_dir=argv.camera_poses_dir,
        train_poses_file=argv.test_poses_file,
        eval_max_steps=argv.eval_max_steps,
    )
    eval_args.noise_seed = int(argv.noise_seed)
    eval_args.eval_save_n_video = int(argv.eval_save_n_video)
    eval_args = SimpleNamespace(**vars(eval_args))
    eval_args.num_episodes = int(getattr(eval_args, "num_episodes", 200))
    eval_args.m = int(getattr(eval_args, "m", 1))
    eval_args.n = int(getattr(eval_args, "n", 3))
    eval_args.eval_max_steps = int(
        argv.eval_max_steps
        if argv.eval_max_steps is not None
        else getattr(eval_args, "eval_max_steps", 150)
    )

    if not bool(getattr(eval_args, "use_plucker", False)):
        raise SystemExit("base config has use_plucker=False")
    if bool(getattr(eval_args, "default_cam", False)):
        raise SystemExit("residual eval requires default_cam=False")
    if torch.cuda.device_count() != 1:
        raise SystemExit(
            f"expected exactly 1 visible CUDA device, got {torch.cuda.device_count()}"
        )

    pose_name = os.path.splitext(os.path.basename(argv.test_poses_file))[0]
    output_dir = Path(argv.output_dir).expanduser().resolve()
    if output_dir == REPO_ROOT or REPO_ROOT in output_dir.parents:
        raise SystemExit(f"output_dir {output_dir} is inside the repo; choose a path outside the repository")
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"

    if argv.fresh:
        _fresh_output(output_dir)
    existing = _read_records(records_path)
    if existing and not argv.resume:
        raise SystemExit(
            f"{records_path} already has {len(existing)} records; use --resume or --fresh"
        )
    completed = {(str(r["level"]), int(r["seed"])) for r in existing}
    records: List[Dict[str, Any]] = list(existing)

    np.random.seed(int(argv.noise_seed))
    torch.manual_seed(int(argv.noise_seed))
    torch.cuda.manual_seed_all(int(argv.noise_seed))

    from eval_noisy_pose import _build_env  # lazy; imports robosuite

    env, _action_space, _gl = _build_env(eval_args)
    evaluator = NoisyPoseEvaluator(
        env=env,
        norm_stats=base_stats,
        dataset_path=eval_args.dataset_path,
        args=eval_args,
    )
    base_policy, _ = _load_policy(eval_args, base_ckpt)
    base_policy.to(argv.device)
    freeze_module(base_policy)

    action_mean = np.asarray(cfg["action_mean"], dtype=np.float64).reshape(-1)
    action_std = np.asarray(cfg["action_std"], dtype=np.float64).reshape(-1)
    state_mean = np.asarray(cfg["state_mean"], dtype=np.float64).reshape(-1)
    state_std = np.asarray(cfg["state_std"], dtype=np.float64).reshape(-1)
    runner = BasePolicyRunner(
        base_policy,
        action_mean,
        action_std,
        feature_source=cfg.get("feature_source", DEFAULT_FEATURE_SOURCE),
        use_fp16=bool(getattr(eval_args, "use_fp16", True)),
        chunk_size=int(cfg.get("chunk_size", getattr(eval_args, "chunk_size", DEFAULT_CHUNK_SIZE))),
    )
    residual_eval = ResidualNoisyPoseEvaluator(
        evaluator,
        actor=agent.actor,
        runner=runner,
        action_mean=action_mean,
        action_std=action_std,
        state_mean=state_mean,
        state_std=state_std,
        residual_scale=float(argv.residual_scale),
        device=argv.device,
    )

    ckpt_info = {
        "path": str(ckpt_path),
        "dir": str(ckpt_path.parent),
        "epoch": None,
        "size": ckpt_path.stat().st_size,
        "sha256": _sha256_file(ckpt_path),
        "base_ckpt": str(base_ckpt),
    }
    run_config = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hostname": os.uname().nodename,
        "args": _jsonable(vars(argv)),
        "config": _jsonable(cfg),
        "checkpoint": ckpt_info,
        "eval_deterministic": True,
    }
    _write_json_atomic(output_dir / "run_config.json", run_config)

    total = len(argv.levels) * int(argv.num_seeds)
    print("eval_deterministic=True (ResidualActor.deterministic mean, no exploration noise)")
    print(
        f"Residual SAC eval: {len(argv.levels)} levels x {argv.num_seeds} seeds "
        f"({len(completed)}/{total} already done) -> {output_dir}"
    )

    for level in argv.levels:
        for seed in range(int(argv.seed_start), int(argv.seed_start) + int(argv.num_seeds)):
            if (level, seed) in completed:
                continue
            pose_set = _pose_set_for_seed(evaluator, pose_name, seed)
            noise_samples = _make_noise_samples(
                pose_set,
                evaluator.intrinsics,
                level,
                int(argv.noise_seed),
                seed,
            )
            save_video = seed < int(argv.eval_save_n_video)
            record = residual_eval.evaluate(
                save_path=str(output_dir / "videos" / level),
                video_prefix=f"{level}_seed_{seed:03d}",
                pose_name=pose_name,
                episode_num=seed,
                noise_samples=noise_samples,
                flow_master_seed=int(argv.noise_seed),
                save_video=save_video,
            )
            record.update(
                {
                    "level": level,
                    "seed": int(seed),
                    "pose_name": pose_name,
                    "residual_scale": float(argv.residual_scale),
                    "noise": [pose_noise_sample_to_record(s) for s in noise_samples],
                }
            )
            with records_path.open("a") as f:
                f.write(json.dumps(record, allow_nan=False, default=_jsonable) + "\n")
                f.flush()
                os.fsync(f.fileno())
            records.append(record)
            print(
                f"[{level} {seed:03d}] success={record['success']} "
                f"steps={record['steps']} failure={record['failure_mode']} "
                f"res_norm={record['mean_residual_norm']:.4f} "
                f"({record['wall_time_s']:.1f}s)"
            )

    meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hostname": os.uname().nodename,
        "checkpoint": ckpt_info,
        "config": _jsonable(cfg),
        "levels": list(argv.levels),
        "num_seeds": int(argv.num_seeds),
        "seed_start": int(argv.seed_start),
        "noise_seed": int(argv.noise_seed),
        "pose_name": pose_name,
        "residual_scale": float(argv.residual_scale),
    }
    summary = _aggregate(
        records,
        list(argv.levels),
        output_dir,
        meta,
        ckpt_info,
        pose_name,
        True,
    )
    print("summary:")
    for level in argv.levels:
        s = summary["levels"][level]
        print(
            f"  {level}: {s['num_success']}/{s['num_episodes']} "
            f"= {s['success_rate']:.3f} "
            f"CI={s['wilson_ci'][0]:.3f}-{s['wilson_ci'][1]:.3f} "
            f"failures={s['failure_mode_counts']}"
        )
    env.close()
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _add_common_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--camera_poses_dir", default=None)
    parser.add_argument("--eval_max_steps", type=int, default=None)
    parser.add_argument("--noise_seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="online residual SAC training")
    train_p.add_argument("--base_ckpt", required=True)
    train_p.add_argument("--config_json", default=None)
    train_p.add_argument("--stats_json", default=None)
    train_p.add_argument("--train_poses_file", default="train_cameras.json")
    train_p.add_argument("--output_dir", required=True)
    train_p.add_argument(
        "--reward_mode", choices=["potential_shaped", "naive_dense"], default="potential_shaped"
    )
    train_p.add_argument(
        "--feature_source", choices=sorted(FEATURE_SOURCES), default=DEFAULT_FEATURE_SOURCE
    )
    train_p.add_argument("--z_dim", type=int, default=None)
    train_p.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON)
    train_p.add_argument("--hidden_dim", type=int, default=DEFAULT_HIDDEN_DIM)
    train_p.add_argument("--n_layers", type=int, default=3)
    train_p.add_argument("--actor_lr", type=float, default=3e-4)
    train_p.add_argument("--critic_lr", type=float, default=3e-4)
    train_p.add_argument("--alpha_lr", type=float, default=3e-4)
    train_p.add_argument("--init_alpha", type=float, default=0.05)
    train_p.add_argument("--max_alpha", type=float, default=0.3,
                         help="hard cap on auto-alpha (prevents exploration blow-up)")
    train_p.add_argument("--residual_warmup_steps", type=int, default=5000,
                         help="linear residual exploration 0->epsilon over this many updates")
    train_p.add_argument("--gamma", type=float, default=0.99)
    train_p.add_argument("--tau", type=float, default=0.005)
    train_p.add_argument("--reward_alpha", type=float, default=1.0)
    train_p.add_argument("--reward_beta", type=float, default=1.0)
    train_p.add_argument("--reward_success_bonus", type=float, default=10.0)
    train_p.add_argument("--reward_lambda_lift", type=float, default=1.0)
    train_p.add_argument("--reward_lambda_act", type=float, default=0.1)
    train_p.add_argument("--batch_size", type=int, default=256)
    train_p.add_argument("--utd", type=int, default=2)
    train_p.add_argument("--capacity", type=int, default=200_000)
    train_p.add_argument("--max_env_steps", type=int, default=50_000)
    train_p.add_argument("--episodes", type=int, default=None)
    train_p.add_argument("--warmup_episodes", type=int, default=50)
    train_p.add_argument("--train_levels", nargs="+", default=list(LEVEL_MIX))
    train_p.add_argument("--level_probs", nargs="+", type=float, default=list(LEVEL_MIX_PROBS))
    train_p.add_argument("--seed", type=int, default=0)
    train_p.add_argument("--save_every_episodes", type=int, default=10)
    train_p.add_argument("--save_every_steps", type=int, default=0,
                         help="save ckpt_step_<N>.pth every N env steps (0 = off)")
    train_p.add_argument("--zero_residual", action="store_true", help="disable exploration (debug)")
    train_p.add_argument("--wandb_project", default="test")
    train_p.add_argument("--run_name", default="residual_sac")
    train_p.add_argument(
        "--wandb_mode", choices=["online", "offline", "disabled"], default="disabled"
    )
    train_p.add_argument("--smoke", action="store_true")
    _add_common_eval_args(train_p)

    eval_p = sub.add_parser("eval", help="L0-L3 paired-seed evaluation")
    eval_p.add_argument("--ckpt", required=True)
    eval_p.add_argument("--output_dir", required=True)
    eval_p.add_argument(
        "--levels", nargs="+", default=["L0", "L1", "L2", "L3"], choices=["L0", "L1", "L2", "L3"]
    )
    eval_p.add_argument("--num_seeds", type=int, default=50)
    eval_p.add_argument("--seed_start", type=int, default=0)
    eval_p.add_argument("--eval_save_n_video", type=int, default=10)
    eval_p.add_argument("--test_poses_file", default="test_cameras.json")
    eval_p.add_argument("--residual_scale", type=float, default=1.0,
                        help="0.0 reproduces the frozen base policy")
    eval_p.add_argument("--fresh", action="store_true")
    eval_p.add_argument("--resume", action="store_true")
    _add_common_eval_args(eval_p)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.command == "train":
        if args.smoke:
            args.max_env_steps = min(int(args.max_env_steps), 240)
            args.episodes = min(int(args.episodes), 3) if args.episodes else 3
            args.warmup_episodes = min(int(args.warmup_episodes), 6)
            args.batch_size = min(int(args.batch_size), 32)
            args.utd = min(int(args.utd), 1)
            args.hidden_dim = min(int(args.hidden_dim), 64)
            args.capacity = min(int(args.capacity), 5000)
            args.save_every_episodes = min(int(args.save_every_episodes), 1)
            args.train_levels = ["L0", "L2", "L3"]
            args.level_probs = [0.2, 0.4, 0.4]
        train(args)
        return 0
    if args.command == "eval":
        evaluate(args)
        return 0
    raise SystemExit(f"unknown command {args.command!r}")


if __name__ == "__main__":
    sys.exit(main())
