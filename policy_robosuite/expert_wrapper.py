"""Scripted-expert takeover wrapper for LiftRand.

This module wraps ``LiftAbsMotionPlanningController`` from
``script_robosuite_demos/mp_lift_abs.py`` so that the motion planner can take
over at an arbitrary intermediate state and emit actions in the dataset's
``eef_delta`` action space.

Action-space convention
-----------------------
The dataset stores **command-space** deltas::

    eef_delta[t] = abs_cmd[t] - abs_cmd[t-1]

where ``abs_cmd[-1]`` is the measured EEF site pose at the first state and
``abs_cmd[t]`` are the planner's absolute OSC commands.  The environment is
wrapped with ``robosuite.wrappers.action_wrapper.wrap_env_action_space(...,
"eef_delta")``; that wrapper accumulates deltas onto
``env._asw_last_abs_pose`` and sends the result to the underlying absolute
controller.  Therefore the expert wrapper must emit::

    delta[:6] = planner_abs[:6] - env._asw_last_abs_pose
    delta[6]  = gripper

and must *not* subtract the measured EEF pose.

Importing this module is lightweight: ``robosuite`` and the motion planner are
imported lazily, so the pure helpers below are usable from CPU-only tests.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = REPO_ROOT / "script_robosuite_demos"
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

EEF_SITE_NAME = "gripper0_right_grip_site"
PLANNER_POS_STEP_M = 0.02
PLANNER_ORI_STEP_RAD = 0.10
PLANNER_SUCCESS_MARGIN_M = 0.22
PLANNER_LIFT_TARGET_M = 0.30
ENV_SUCCESS_MARGIN_M = 0.04
# Panda finger positions: ~0.04 total when open, ~0.040 when closed around the
# cube in this dataset.  The absolute sum is ~0.08 open / ~0.04 closed, hence
# the 0.06 split.
GRIPPER_CLOSED_QPOS_SUM = 0.06
GRASP_DISTANCE_M = 0.05


def _planner_class():
    """Lazily import the motion planner (requires robosuite/mujoco)."""
    from mp_lift_abs import LiftAbsMotionPlanningController

    return LiftAbsMotionPlanningController


def _robosuite_transform():
    import robosuite.utils.transform_utils as T

    return T


def create_planner(env):
    """Create a fresh ``LiftAbsMotionPlanningController`` for ``env``."""
    return _planner_class()(env)


def measured_eef_pose(env, eef_site_name: str = EEF_SITE_NAME) -> np.ndarray:
    """Return the measured EEF site pose as ``[pos(3), axis_angle(3)]``.

    Uses the robosuite convention (``quat2axisangle(mat2quat(R))``), matching
    ``wrap_env_action_space.set_init_action``.
    """
    T = _robosuite_transform()
    site_id = env.sim.model.site_name2id(eef_site_name)
    pos = np.asarray(env.sim.data.site_xpos[site_id], dtype=np.float64).copy()
    rot = np.asarray(env.sim.data.site_xmat[site_id], dtype=np.float64).reshape(3, 3)
    aa = np.asarray(T.quat2axisangle(T.mat2quat(rot)), dtype=np.float64)
    return np.concatenate([pos, aa])


def planner_action_to_delta(
    planner_abs_action: np.ndarray, last_abs_pose: np.ndarray
) -> np.ndarray:
    """Convert an absolute OSC action to a dataset-space ``eef_delta`` action.

    Parameters
    ----------
    planner_abs_action:
        ``[pos(3), axis_angle(3), gripper]`` absolute world-frame command.
    last_abs_pose:
        ``[pos(3), axis_angle(3)]`` last absolute command, i.e.
        ``env._asw_last_abs_pose``.
    """
    abs_action = np.asarray(planner_abs_action, dtype=np.float64).reshape(-1)
    last = np.asarray(last_abs_pose, dtype=np.float64).reshape(-1)
    if abs_action.shape != (7,):
        raise ValueError(f"planner action must have shape (7,), got {abs_action.shape}")
    if last.shape != (6,):
        raise ValueError(f"last_abs_pose must have shape (6,), got {last.shape}")
    if not np.all(np.isfinite(abs_action)) or not np.all(np.isfinite(last)):
        raise ValueError("non-finite planner action or last_abs_pose")
    return np.concatenate([abs_action[:6] - last, abs_action[6:7]])


def check_delta_cap(
    planner_abs_action: np.ndarray,
    last_abs_pose: np.ndarray,
    measured_pose: np.ndarray,
) -> Dict[str, Any]:
    """Check the emitted delta against the planner's speed caps.

    The planner caps ``planner_abs - measured_pose`` at 0.02 m / 0.10 rad per
    step (axis-angle vector norm).  The emitted delta also contains the
    tracking-error term ``measured_pose - last_abs_pose``::

        delta = (planner_abs - measured) + (measured - last_abs)

    so the safe bound is::

        ||delta_pos|| <= 0.02 + ||measured_pos - last_abs_pos|| + eps
        ||delta_ori|| <= 0.10 + ||measured_ori - last_abs_ori|| + eps

    The reconstructed absolute command ``last_abs + delta`` must equal the
    planner's absolute command; no normalizer/clipping is involved at runtime
    (the env receives absolute commands; z-score is affine and does not clip).
    """
    delta = planner_action_to_delta(planner_abs_action, last_abs_pose)
    planner_abs = np.asarray(planner_abs_action, dtype=np.float64).reshape(-1)
    last = np.asarray(last_abs_pose, dtype=np.float64).reshape(-1)
    measured = np.asarray(measured_pose, dtype=np.float64).reshape(-1)
    if measured.shape != (6,):
        raise ValueError(f"measured pose must have shape (6,), got {measured.shape}")
    pos_bound = PLANNER_POS_STEP_M + float(
        np.linalg.norm(measured[:3] - last[:3])
    ) + 1e-6
    ori_bound = PLANNER_ORI_STEP_RAD + float(
        np.linalg.norm(measured[3:6] - last[3:6])
    ) + 1e-6
    pos_norm = float(np.linalg.norm(delta[:3]))
    ori_norm = float(np.linalg.norm(delta[3:6]))
    reconstructed = last + delta[:6]
    return {
        "delta": delta,
        "pos_delta_norm": pos_norm,
        "pos_bound": pos_bound,
        "pos_ok": bool(pos_norm <= pos_bound),
        "ori_delta_norm": ori_norm,
        "ori_bound": ori_bound,
        "ori_ok": bool(ori_norm <= ori_bound),
        "reconstruction_error": float(
            np.max(np.abs(reconstructed - planner_abs[:6]))
        ),
        "last_abs_vs_measured_pos": float(
            np.linalg.norm(last[:3] - measured[:3])
        ),
    }


def reconstruct_last_abs_pose(
    site0: np.ndarray, actions: np.ndarray, t: int
) -> np.ndarray:
    """Reconstruct the last absolute command before environment step ``t``.

    ``site0`` is the measured EEF site pose at ``states[0]`` (the dataset's
    initial ``prev_abs_pose``) and ``actions`` are the recorded raw
    ``eef_delta`` actions.  At ``t=0`` the anchor is ``site0`` itself; for
    ``t>=1`` it is ``site0 + sum(actions[:t, :6])``.

    Note
    ----
    ``starting_abs_action`` stored in the demo HDF5 is the planner's absolute
    command at ``t=0``, *not* the measured pose.  Consequently
    ``starting_abs_action + actions[:t, :6].sum(0)`` is off by exactly
    ``actions[0, :6]``; use this function instead.
    """
    site = np.asarray(site0, dtype=np.float64).reshape(-1)
    acts = np.asarray(actions, dtype=np.float64)
    if site.shape != (6,):
        raise ValueError(f"site0 must have shape (6,), got {site.shape}")
    if acts.ndim != 2 or acts.shape[1] < 6:
        raise ValueError(f"actions must have shape (T,>=6), got {acts.shape}")
    if t < 0 or t > acts.shape[0]:
        raise ValueError(f"t must be in [0, {acts.shape[0]}], got {t}")
    return site + acts[:t, :6].sum(axis=0)


@dataclass(frozen=True)
class TakeoverObservation:
    cube_pos: np.ndarray
    table_z: float
    eef_pos: np.ndarray
    eef_aa: np.ndarray
    gripper_qpos_sum: float
    grasped: bool
    env_success: bool
    cube_distance: float

    @property
    def cube_z(self) -> float:
        return float(self.cube_pos[2])

    @property
    def gripper_closed(self) -> bool:
        return bool(self.gripper_qpos_sum < GRIPPER_CLOSED_QPOS_SUM)


@dataclass(frozen=True)
class PhaseDecision:
    phase: int
    done: bool
    success_detected: bool
    recoverable: bool
    reason: str


def observe_takeover_state(
    env, eef_site_name: str = EEF_SITE_NAME
) -> TakeoverObservation:
    """Read the state needed to infer a takeover phase."""
    if not hasattr(env, "cube_body_id") or not hasattr(env, "cube"):
        raise NotImplementedError(
            "LiftExpertWrapper only supports LiftRand-style envs "
            "(missing env.cube_body_id / env.cube)"
        )
    # Ensure site_xpos/site_xmat match the current qpos.
    env.sim.forward()
    cube_body_id = env.cube_body_id
    cube_pos = np.asarray(env.sim.data.body_xpos[cube_body_id], dtype=np.float64).copy()
    table_z = float(env.table_offset[2])
    site_id = env.sim.model.site_name2id(eef_site_name)
    eef_pos = np.asarray(env.sim.data.site_xpos[site_id], dtype=np.float64).copy()
    T = _robosuite_transform()
    rot = np.asarray(env.sim.data.site_xmat[site_id], dtype=np.float64).reshape(3, 3)
    eef_aa = np.asarray(T.quat2axisangle(T.mat2quat(rot)), dtype=np.float64)

    obs_dict = env._get_observations()
    gripper_qpos = np.asarray(obs_dict["robot0_gripper_qpos"], dtype=np.float64)
    gripper_qpos_sum = float(np.abs(gripper_qpos).sum())

    grasped = bool(
        env._check_grasp(gripper=env.robots[0].gripper, object_geoms=env.cube)
    )
    env_success = bool(env._check_success())
    try:
        cube_distance = float(
            env._gripper_to_target(
                gripper=env.robots[0].gripper,
                target=env.cube.root_body,
                target_type="body",
                return_distance=True,
            )
        )
    except Exception:
        cube_distance = float(np.linalg.norm(eef_pos - cube_pos))

    return TakeoverObservation(
        cube_pos=cube_pos,
        table_z=table_z,
        eef_pos=eef_pos,
        eef_aa=eef_aa,
        gripper_qpos_sum=gripper_qpos_sum,
        grasped=grasped,
        env_success=env_success,
        cube_distance=cube_distance,
    )


def infer_takeover_phase(obs: TakeoverObservation) -> PhaseDecision:
    """Infer a safe starting phase for the motion planner.

    Only phases 0 (approach), 4 (grasped -> lift), and 5 (already successful)
    are used.  Restarting at phase 0 deliberately opens the gripper and
    re-approaches; this handles missed grasps / drift / knocked objects.
    """
    recoverable = bool(obs.cube_z > obs.table_z - 0.01)
    if obs.env_success:
        return PhaseDecision(
            phase=5,
            done=True,
            success_detected=True,
            recoverable=recoverable,
            reason="env_success",
        )

    # Only trust the physical contact check.  A closed gripper near the cube
    # but without contact (e.g. the policy closed on air or the cube slipped)
    # must fall back to phase 0, which opens the gripper and re-approaches.
    # The earlier "closed + near" heuristic was tested and caused lift
    # attempts on ungrasped cubes (failed takeover cases).
    grasped = bool(obs.grasped)
    if grasped:
        success_detected = bool(
            obs.cube_z > obs.table_z + PLANNER_SUCCESS_MARGIN_M
        )
        return PhaseDecision(
            phase=4,
            done=False,
            success_detected=success_detected,
            recoverable=recoverable,
            reason="grasped_lift" if not success_detected else "grasped_high",
        )

    return PhaseDecision(
        phase=0,
        done=False,
        success_detected=False,
        recoverable=recoverable,
        reason="ungrasped_reapproach",
    )


def run_expert_segment(
    env,
    max_steps: int,
    start_step: int,
    takeover_factory=None,
    on_step=None,
) -> Dict[str, Any]:
    """Run an expert takeover segment and record pre-step states/actions.

    Returns a dict with ``states [T,S]``, ``actions [T,7]``,
    ``success_flags [T]`` and ``success``.  The environment anchor
    ``env._asw_last_abs_pose`` is left at the last expert command; do not call
    ``set_init_action()`` before handing control back to the policy.

    ``on_step(index, env, takeover)`` is an optional callback invoked *before*
    each expert ``env.step`` (used by the demo-video renderer to capture the
    pre-action frame and phase).
    """
    factory = ExpertTakeover if takeover_factory is None else takeover_factory
    takeover = factory(
        env, last_abs_pose=env._asw_last_abs_pose, start_step=start_step
    )

    states: List[np.ndarray] = []
    actions: List[np.ndarray] = []
    success_flags: List[bool] = []
    success = bool(env._check_success())
    for _ in range(int(max_steps)):
        if success:
            break
        state = np.asarray(env.sim.get_state().flatten(), dtype=np.float64).copy()
        action = np.asarray(takeover.act(), dtype=np.float64)
        states.append(state)
        actions.append(action)
        if on_step is not None:
            on_step(len(states) - 1, env, takeover)
        _, reward, _, _ = env.step(action)
        success = bool(success or reward == 1 or env._check_success())
        success_flags.append(success)
        if takeover.done:
            break
    return {
        "states": np.asarray(states, dtype=np.float64).reshape(-1, len(states[0]))
        if states
        else np.zeros((0, 0), dtype=np.float64),
        "actions": np.asarray(actions, dtype=np.float64).reshape(-1, 7)
        if actions
        else np.zeros((0, 7), dtype=np.float64),
        "success_flags": np.asarray(success_flags, dtype=np.int8),
        "success": bool(success),
        "num_steps": len(states),
    }


class ExpertTakeover:
    """One takeover episode driven by the scripted motion planner."""

    def __init__(
        self,
        env,
        *,
        last_abs_pose: Optional[np.ndarray] = None,
        start_step: int = 0,
        controller: Optional[Any] = None,
        phase_decision: Optional[PhaseDecision] = None,
        eef_site_name: str = EEF_SITE_NAME,
    ):
        if not hasattr(env, "_asw_last_abs_pose"):
            raise ValueError(
                "env must be wrapped with wrap_env_action_space(..., 'eef_delta')"
            )
        self.env = env
        self.eef_site_name = eef_site_name
        self.start_step = int(start_step)

        # Resolve the absolute-command anchor.  Do not silently use the
        # measured pose as the anchor; if neither is available, set it from
        # the measured pose via set_init_action().
        if last_abs_pose is None:
            last = env._asw_last_abs_pose
            if last is None:
                if not hasattr(env, "set_init_action"):
                    raise ValueError(
                        "last_abs_pose is None and env has no set_init_action()"
                    )
                env.set_init_action()
                last = env._asw_last_abs_pose
            last_abs_pose = last
        last_abs_pose = np.asarray(last_abs_pose, dtype=np.float64).reshape(-1)
        if last_abs_pose.shape != (6,) or not np.all(np.isfinite(last_abs_pose)):
            raise ValueError(
                f"last_abs_pose must be a finite (6,) vector, got {last_abs_pose}"
            )
        self.last_abs_pose = last_abs_pose.copy()
        env._asw_last_abs_pose = self.last_abs_pose.copy()

        env.sim.forward()
        self.observation = observe_takeover_state(env, eef_site_name)
        self.decision = (
            phase_decision
            if phase_decision is not None
            else infer_takeover_phase(self.observation)
        )

        self.controller = (
            controller if controller is not None else create_planner(env)
        )
        c = self.controller
        c.current_phase = self.decision.phase
        c.phase_start_step = self.start_step
        c.success_detected = self.decision.success_detected
        c.success_start_step = self.start_step
        c.done = self.decision.done
        # Freeze poses (phases 2/3) are latched by the controller itself when
        # it transitions from phase 1; takeover never starts in 2/3.

        self._step = 0
        self.last_debug: dict[str, Any] = {}

    @property
    def done(self) -> bool:
        return bool(self.controller.done)

    @property
    def step(self) -> int:
        return self._step

    @property
    def phase(self) -> int:
        return int(self.controller.current_phase)

    def act(self) -> np.ndarray:
        """Compute the next raw ``eef_delta`` action (7-dim)."""
        c = self.controller
        abs_action = np.asarray(
            c.get_real_time_action(self.start_step + self._step),
            dtype=np.float64,
        )
        last_abs = np.asarray(
            self.env._asw_last_abs_pose, dtype=np.float64
        ).copy()
        delta = planner_action_to_delta(abs_action, last_abs)
        measured = measured_eef_pose(self.env, self.eef_site_name)
        self.last_debug = {
            "planner_abs": abs_action.copy(),
            "last_abs": last_abs,
            "measured_eef": measured,
            "delta": delta.copy(),
            "phase": int(c.current_phase),
            "controller_done": bool(c.done),
        }
        self._step += 1
        return delta

    def run(
        self,
        max_steps: int = 250,
        stop_on_success: bool = True,
        on_step: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Step the environment until success/done/max_steps.

        ``on_step`` is an optional callback ``(step_idx, delta, env)``.
        """
        success = bool(self.env._check_success())
        steps = 0
        if self.decision.done or success:
            return {
                "success": success,
                "steps": steps,
                "phase": self.phase,
                "done": True,
                "decision": self.decision,
            }
        for i in range(int(max_steps)):
            delta = self.act()
            _, _, _, _ = self.env.step(delta)
            steps = i + 1
            if on_step is not None:
                on_step(steps, delta, self.env)
            success = bool(self.env._check_success())
            if stop_on_success and success:
                break
            if self.controller.done:
                break
        return {
            "success": success,
            "steps": steps,
            "phase": self.phase,
            "done": bool(self.controller.done),
            "decision": self.decision,
        }
