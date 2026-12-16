"""Process rewards for Gate 3 residual SAC on RoboSuite ``Lift``.

Two calculators share the interface::

    compute(prev_state, action, delta_action, curr_state, info)
        -> (reward: float, metrics: dict)

``prev_state`` / ``curr_state`` are mappings with at least::

    eef_pos   : array-like (3,), end-effector site position (world frame)
    obj_pos   : array-like (3,), object body position (world frame)
    obj_z     : float, object height (defaults to obj_pos[2])
    grasped   : bool, gripper-object contact
    success   : bool, task success flag

``action`` is the full action sent to the environment and ``delta_action`` is
the residual correction (``a_t - a_base``); the action penalty uses the
residual.  ``info`` is an optional per-step dict.

``naive_dense`` intentionally keeps the classic hovering exploit (distance
reward every step), while ``potential_shaped`` is a potential-based shaping
term whose summed reward along a closed, no-progress trajectory is <= 0 when
``gamma == 1``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Tuple

import numpy as np

_EPS = 1e-8


def _pos(state: Mapping[str, Any], key: str) -> np.ndarray:
    value = np.asarray(state[key], dtype=np.float64).reshape(-1)
    if value.shape[0] < 3:
        raise ValueError(f"{key} must have at least 3 components, got {value.shape}")
    return value[:3]


def _distance(state: Mapping[str, Any]) -> float:
    return float(np.linalg.norm(_pos(state, "eef_pos") - _pos(state, "obj_pos")))


def _obj_z(state: Mapping[str, Any]) -> float:
    if "obj_z" in state and state["obj_z"] is not None:
        return float(state["obj_z"])
    return float(_pos(state, "obj_pos")[2])


def _flag(state: Mapping[str, Any], key: str) -> bool:
    return bool(state.get(key, False))


def _action_norm(delta_action: Any) -> float:
    if delta_action is None:
        return 0.0
    return float(np.linalg.norm(np.asarray(delta_action, dtype=np.float64)))


class NaiveDenseReward:
    """Anti-pattern baseline: dense distance + grasp + success.

    ``r = -alpha * ||p_eef - p_obj|| + beta * I[grasp] + R_success * I[success]``

    Hovering near the object without finishing the task yields positive
    per-step reward, which is the intended Reward Hacking demonstration.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        success_bonus: float = 10.0,
    ) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.success_bonus = float(success_bonus)

    def compute(
        self,
        prev_state: Mapping[str, Any],
        action: Any,
        delta_action: Any,
        curr_state: Mapping[str, Any],
        info: Dict[str, Any] | None = None,
    ) -> Tuple[float, Dict[str, Any]]:
        distance = _distance(curr_state)
        grasped = _flag(curr_state, "grasped")
        success = _flag(curr_state, "success")
        reward = (
            -self.alpha * distance
            + self.beta * float(grasped)
            + self.success_bonus * float(success)
        )
        metrics = {
            "reward": reward,
            "distance_m": distance,
            "distance_penalty": -self.alpha * distance,
            "grasp_bonus": self.beta * float(grasped),
            "success_bonus": self.success_bonus * float(success),
            "grasped": grasped,
            "success": success,
            "action_norm": _action_norm(action),
            "residual_norm": _action_norm(delta_action),
        }
        return reward, metrics


class PotentialShapedReward:
    """Potential-based shaping plus lift and residual-action terms.

    ``Phi(s) = -alpha * ||p_eef - p_obj||``

    ``r = gamma * Phi(s') - Phi(s)
          + lambda_lift * max(0, z_obj' - z_obj)
          - lambda_act * ||delta_action||^2
          + R_success * I[success]``

    With ``gamma == 1`` the potential term telescopes, so a closed trajectory
    that returns to the same state has zero cumulative shaping reward; a
    stationary hover with a residual action can only accumulate the negative
    action penalty.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        gamma: float = 0.99,
        lambda_lift: float = 1.0,
        lambda_act: float = 0.1,
        success_bonus: float = 10.0,
    ) -> None:
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.lambda_lift = float(lambda_lift)
        self.lambda_act = float(lambda_act)
        self.success_bonus = float(success_bonus)

    def potential(self, state: Mapping[str, Any]) -> float:
        return -self.alpha * _distance(state)

    def compute(
        self,
        prev_state: Mapping[str, Any],
        action: Any,
        delta_action: Any,
        curr_state: Mapping[str, Any],
        info: Dict[str, Any] | None = None,
    ) -> Tuple[float, Dict[str, Any]]:
        phi_prev = self.potential(prev_state)
        phi_curr = self.potential(curr_state)
        shaping = self.gamma * phi_curr - phi_prev
        lift_delta = max(0.0, _obj_z(curr_state) - _obj_z(prev_state))
        lift_term = self.lambda_lift * lift_delta
        residual_norm = _action_norm(delta_action)
        action_penalty = -self.lambda_act * residual_norm * residual_norm
        success = _flag(curr_state, "success")
        success_term = self.success_bonus * float(success)
        reward = shaping + lift_term + action_penalty + success_term
        metrics = {
            "reward": reward,
            "phi_prev": phi_prev,
            "phi_curr": phi_curr,
            "shaping": shaping,
            "lift_delta_m": lift_delta,
            "lift_term": lift_term,
            "residual_norm": residual_norm,
            "action_penalty": action_penalty,
            "success_bonus": success_term,
            "grasped": _flag(curr_state, "grasped"),
            "success": success,
            "action_norm": _action_norm(action),
        }
        return reward, metrics


def make_reward(mode: str, **kwargs: Any):
    """Factory used by ``residual_sac.py``."""
    if mode == "naive_dense":
        return NaiveDenseReward(**kwargs)
    if mode == "potential_shaped":
        return PotentialShapedReward(**kwargs)
    raise ValueError(f"unknown reward mode {mode!r}")


def lift_state_from_env(env, eef_site_name: str = "gripper0_right_grip_site") -> Dict[str, Any]:
    """Build the canonical state mapping from a RoboSuite Lift env.

    Kept dependency-light: importing this module does not import robosuite.
    """
    site_id = env.sim.model.site_name2id(eef_site_name)
    eef_pos = np.asarray(env.sim.data.site_xpos[site_id], dtype=np.float64).copy()
    obj_pos = np.asarray(
        env.sim.data.body_xpos[env.cube_body_id], dtype=np.float64
    ).copy()
    try:
        grasped = bool(
            env._check_grasp(gripper=env.robots[0].gripper, object_geoms=env.cube)
        )
    except Exception:
        grasped = False
    try:
        success = bool(env._check_success())
    except Exception:
        success = False
    return {
        "eef_pos": eef_pos,
        "obj_pos": obj_pos,
        "obj_z": float(obj_pos[2]),
        "grasped": grasped,
        "success": success,
    }
