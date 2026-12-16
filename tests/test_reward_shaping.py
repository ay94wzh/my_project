"""CPU-only tests for Gate 3 process rewards (T5)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "policy_robosuite"))

from reward_shaping import (  # noqa: E402
    NaiveDenseReward,
    PotentialShapedReward,
    make_reward,
)


def _state(eef=(0.0, 0.0, 1.0), obj=(0.1, 0.0, 1.0), grasped=False, success=False):
    obj = np.asarray(obj, dtype=np.float64)
    return {
        "eef_pos": np.asarray(eef, dtype=np.float64),
        "obj_pos": obj,
        "obj_z": float(obj[2]),
        "grasped": grasped,
        "success": success,
    }


def test_naive_dense_hovering_exploit():
    reward = NaiveDenseReward(alpha=1.0, beta=1.0, success_bonus=10.0)
    # Grasp the cube but never lift or finish: hovering still farms +0.9/step.
    held = _state(eef=(0.0, 0.0, 1.0), obj=(0.1, 0.0, 1.0), grasped=True)
    value, metrics = reward.compute(held, np.zeros(7), np.zeros(7), held)
    assert value == pytest.approx(0.9)
    assert metrics["distance_m"] == pytest.approx(0.1)
    assert metrics["grasped"] is True
    assert metrics["success"] is False
    total = sum(
        reward.compute(held, np.zeros(7), np.zeros(7), held)[0]
        for _ in range(100)
    )
    assert total > 0
    # Even without a grasp, staying close beats retreating (the dense
    # distance term itself rewards hovering near the object).
    near = _state(eef=(0.0, 0.0, 1.0), obj=(0.1, 0.0, 1.0))
    far = _state(eef=(0.0, 0.0, 1.0), obj=(1.0, 0.0, 1.0))
    r_near, _ = reward.compute(near, np.zeros(7), np.zeros(7), near)
    r_far, _ = reward.compute(far, np.zeros(7), np.zeros(7), far)
    assert r_near > r_far


def test_potential_shaped_no_progress_trajectory_is_non_positive():
    reward = PotentialShapedReward(gamma=1.0, lambda_lift=1.0, lambda_act=0.0)
    state = _state(eef=(0.0, 0.0, 1.0), obj=(0.1, 0.0, 1.0))
    total = 0.0
    for _ in range(100):
        value, _ = reward.compute(state, np.zeros(7), np.zeros(7), state)
        total += value
    assert total <= 1e-9


def test_potential_shaped_residual_action_only_penalises_hover():
    reward = PotentialShapedReward(gamma=1.0, lambda_act=0.5)
    state = _state(eef=(0.0, 0.0, 1.0), obj=(0.1, 0.0, 1.0))
    value, metrics = reward.compute(
        state, np.zeros(7), np.full(7, 0.2), state
    )
    assert value < 0
    assert metrics["action_penalty"] < 0
    assert metrics["shaping"] == pytest.approx(0.0)


def test_potential_shaped_positive_on_lift_and_success():
    reward = PotentialShapedReward(
        gamma=1.0, lambda_lift=2.0, lambda_act=0.0, success_bonus=5.0
    )
    prev = _state(eef=(0.0, 0.0, 1.0), obj=(0.1, 0.0, 1.0), grasped=True)
    curr = _state(
        eef=(0.0, 0.0, 1.1), obj=(0.1, 0.0, 1.08), grasped=True, success=True
    )
    value, metrics = reward.compute(prev, np.zeros(7), np.zeros(7), curr)
    assert metrics["lift_delta_m"] == pytest.approx(0.08)
    assert metrics["success_bonus"] == pytest.approx(5.0)
    assert value > 0


def test_action_penalty_monotonic():
    reward = PotentialShapedReward(lambda_act=1.0, lambda_lift=0.0)
    state = _state()
    small, _ = reward.compute(state, None, np.zeros(7), state)
    medium, _ = reward.compute(state, None, np.ones(7) * 0.5, state)
    large, _ = reward.compute(state, None, np.ones(7) * 2.0, state)
    assert small > medium > large


def test_make_reward_factory():
    assert isinstance(make_reward("naive_dense"), NaiveDenseReward)
    assert isinstance(make_reward("potential_shaped"), PotentialShapedReward)
    with pytest.raises(ValueError):
        make_reward("unknown")
