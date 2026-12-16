"""Day 3 expert validation: reset success, replay alignment, takeover recovery.

All modes are CPU-only (no camera rendering, no GPU) so they can run while
Gate 0/Gate 1 use the GPUs.

Modes
-----
``reset``
    Run the scripted expert from ``env.reset()`` for N episodes; report the
    success rate (gate: > 90%).
``replay``
    Shadow replay: for each demo state ``states[t]``, restore the state, set
    ``env._asw_last_abs_pose`` to the reconstructed last absolute command, and
    compare the planner's ``eef_delta`` with the recorded HDF5 action.  The
    environment is *not* stepped; this isolates action-convention alignment
    from MuJoCo contact/warm-start drift.
``takeover``
    Restore demo states at several fractions, hand control to the expert, and
    run the episode to completion.  ``eligible`` excludes states that were
    already successful before takeover.
``perturbed``
    Like ``takeover`` but deliberately creates tracking-error / physical
    perturbation cases (VLA pushed into the table, missed grasp, drift).  The
    first three expert deltas are printed and checked against the planner's
    speed caps:
        ||delta_pos|| <= 0.02 + ||measured_eef_pos - last_abs_pos|| + eps
        ||delta_ori|| <= 0.10 + ||measured_eef_aa  - last_abs_aa || + eps
    The reconstructed absolute command ``last_abs + delta`` must equal the
    planner's absolute command (no clipping / normalizer distortion).

Run from the repository root, e.g.::

    CUDA_VISIBLE_DEVICES= python policy_robosuite/validate_expert.py --mode all

No W&B, no git mutations.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import robosuite as suite
from robosuite.wrappers.action_wrapper import wrap_env_action_space

from expert_wrapper import (
    ExpertTakeover,
    check_delta_cap,
    create_planner,
    infer_takeover_phase,
    measured_eef_pose,
    observe_takeover_state,
    planner_action_to_delta,
    reconstruct_last_abs_pose,
)
from pose_noise import wilson_interval

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = REPO_ROOT / "policy_robosuite" / "demos" / "liftrand_eef_delta.hdf5"
DEFAULT_OUTPUT = os.environ.get(
    "CAM_POSE_VALIDATE_EXPERT_OUTPUT",
    str(REPO_ROOT.parent / "cam_pose_results" / "day3_expert"),
)
TAKEOVER_FRACTIONS = (0.15, 0.30, 0.45, 0.60)


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value)}")


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default, allow_nan=False)
    os.replace(tmp, path)


def _git_rev() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _reset_controller_goal(env) -> None:
    """Reset OSC goals to the current pose (robosuite API varies by version)."""
    robot = env.robots[0]
    ctrl = getattr(robot, "composite_controller", None)
    if ctrl is not None and hasattr(ctrl, "reset"):
        ctrl.reset()
        return
    ctrl = getattr(robot, "controller", None)
    if ctrl is not None and hasattr(ctrl, "reset_goal"):
        ctrl.reset_goal()


def load_env_config(dataset_path: Path) -> Tuple[str, str, Dict[str, Any]]:
    with h5py.File(str(dataset_path), "r") as f:
        env_args_raw = f["data"].attrs["env_args"]
        action_space = f["data"].attrs["action_space"]
    if isinstance(action_space, bytes):
        action_space = action_space.decode("utf-8")
    env_config = json.loads(env_args_raw)
    return env_config["env_name"], action_space, dict(env_config["env_kwargs"])


def build_env(dataset_path: Path):
    env_name, action_space, env_kwargs = load_env_config(dataset_path)
    if action_space != "eef_delta":
        raise SystemExit(f"expected eef_delta dataset, got {action_space}")
    env_kwargs.update(
        {
            "has_renderer": False,
            "has_offscreen_renderer": False,
            "use_camera_obs": False,
            "camera_depths": False,
        }
    )
    env = suite.make(env_name=env_name, **env_kwargs)
    # hard_reset=True reloads meshes every reset and hits the known EMFILE
    # failure after ~9 episodes; the sim model stays valid for all episodes.
    env.hard_reset = False
    env = wrap_env_action_space(env, action_space)
    env.reset()
    return env, env_name, action_space


def _demo_names(f, limit: Optional[int] = None) -> List[str]:
    names = sorted(k for k in f["data"].keys() if k.startswith("demo"))
    return names if limit is None else names[:limit]


def _load_demo(f, name: str):
    g = f["data"][name]
    return (
        np.asarray(g["actions"][:], dtype=np.float64),
        np.asarray(g["states"][:], dtype=np.float64),
        np.asarray(g["starting_abs_action"][:], dtype=np.float64),
    )


def _set_state(env, state: np.ndarray, reset_goal: bool = True) -> None:
    env.sim.set_state_from_flattened(np.asarray(state, dtype=np.float64))
    env.sim.forward()
    if reset_goal:
        _reset_controller_goal(env)


def _dataset_action_stats(f, names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    actions = np.concatenate([f["data"][n]["actions"][:] for n in names], axis=0)
    mean = actions.mean(axis=0)
    std = np.maximum(actions.std(axis=0), 1e-6)
    return mean.astype(np.float64), std.astype(np.float64)


def _state_sha1(state: np.ndarray) -> str:
    import hashlib

    return hashlib.sha1(np.asarray(state, dtype=np.float64).tobytes()).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #


def run_reset(env, args) -> Dict[str, Any]:
    records = []
    for ep in range(args.num_reset_episodes):
        np.random.seed(args.seed + ep)
        env.reset()
        env.set_init_action()
        takeover = ExpertTakeover(env)
        result = takeover.run(max_steps=args.max_steps, stop_on_success=True)
        success = bool(env._check_success())
        records.append(
            {
                "episode": ep,
                "seed": int(args.seed + ep),
                "success": success,
                "steps": int(result["steps"]),
                "phase": int(result["phase"]),
                "done": bool(result["done"]),
                "decision": result["decision"].__dict__,
            }
        )
        print(
            f"[reset] episode {ep + 1}/{args.num_reset_episodes}: "
            f"{'SUCCESS' if success else 'FAIL'} steps={result['steps']}"
        )
    n = len(records)
    successes = sum(r["success"] for r in records)
    rate = successes / n if n else 0.0
    low, high = wilson_interval(successes, n) if n else (0.0, 0.0)
    passed = bool(rate > 0.90)
    return {
        "mode": "reset",
        "records": records,
        "summary": {
            "num_episodes": n,
            "num_success": successes,
            "success_rate": rate,
            "wilson_95": [low, high],
        },
        "criteria": {"success_rate_gt_0.90": passed},
        "pass": passed,
    }


def run_replay(env, f, names: Sequence[str], args) -> Dict[str, Any]:
    records = []
    all_pos, all_ori, all_grip = [], [], []
    for name in names:
        actions, states, starting = _load_demo(f, name)
        env.reset()
        _set_state(env, states[0], reset_goal=False)
        site0 = measured_eef_pose(env)
        identity_err = float(np.max(np.abs(site0 - (starting[:6] - actions[0, :6]))))

        controller = create_planner(env)
        pos_diffs, ori_diffs, grip_diffs = [], [], []
        for t in range(actions.shape[0]):
            _set_state(env, states[t], reset_goal=False)
            anchor = reconstruct_last_abs_pose(site0, actions, t)
            env._asw_last_abs_pose = anchor.copy()
            abs_action = np.asarray(
                controller.get_real_time_action(t), dtype=np.float64
            )
            delta = planner_action_to_delta(abs_action, anchor)
            diff = np.abs(delta - actions[t])
            pos_diffs.append(float(np.max(diff[:3])))
            ori_diffs.append(float(np.max(diff[3:6])))
            grip_diffs.append(float(np.max(diff[6:])))
        rec = {
            "demo": name,
            "num_steps": int(actions.shape[0]),
            "identity_site0_vs_starting_minus_action0_max": identity_err,
            "max_pos_diff": float(np.max(pos_diffs)),
            "max_ori_diff": float(np.max(ori_diffs)),
            "max_gripper_diff": float(np.max(grip_diffs)),
        }
        records.append(rec)
        all_pos.extend(pos_diffs)
        all_ori.extend(ori_diffs)
        all_grip.extend(grip_diffs)
        print(
            f"[replay] {name}: pos={rec['max_pos_diff']:.2e} "
            f"ori={rec['max_ori_diff']:.2e} grip={rec['max_gripper_diff']:.2e}"
        )

    summary = {
        "num_demos": len(records),
        "max_pos_diff": float(np.max(all_pos)) if all_pos else None,
        "max_ori_diff": float(np.max(all_ori)) if all_ori else None,
        "max_gripper_diff": float(np.max(all_grip)) if all_grip else None,
        "p95_pos_diff": float(np.percentile(all_pos, 95)) if all_pos else None,
        "p95_ori_diff": float(np.percentile(all_ori, 95)) if all_ori else None,
        "identity_max_error": float(
            max(r["identity_site0_vs_starting_minus_action0_max"] for r in records)
        )
        if records
        else None,
    }
    identity_tol = 1e-5
    passed = bool(
        summary["max_pos_diff"] is not None
        and summary["max_pos_diff"] <= args.replay_pos_tol
        and summary["max_ori_diff"] <= args.replay_ori_tol
        and summary["max_gripper_diff"] <= 1e-9
        and summary["identity_max_error"] <= identity_tol
    )
    return {
        "mode": "replay",
        "records": records,
        "summary": summary,
        "criteria": {
            f"max_pos_diff_le_{args.replay_pos_tol}": bool(
                summary["max_pos_diff"] is not None
                and summary["max_pos_diff"] <= args.replay_pos_tol
            ),
            f"max_ori_diff_le_{args.replay_ori_tol}": bool(
                summary["max_ori_diff"] is not None
                and summary["max_ori_diff"] <= args.replay_ori_tol
            ),
            "gripper_exact": bool(
                summary["max_gripper_diff"] is not None
                and summary["max_gripper_diff"] <= 1e-9
            ),
            f"identity_site0_le_{identity_tol}": bool(
                summary["identity_max_error"] is not None
                and summary["identity_max_error"] <= identity_tol
            ),
        },
        "pass": passed,
    }


def _takeover_case(env, name, actions, states, site0, t0, args) -> Dict[str, Any]:
    _set_state(env, states[t0], reset_goal=True)
    env.set_init_action()
    last_abs = reconstruct_last_abs_pose(site0, actions, t0)
    pre_success = bool(env._check_success())
    decision = infer_takeover_phase(observe_takeover_state(env))
    takeover = ExpertTakeover(
        env,
        last_abs_pose=last_abs,
        start_step=int(t0),
        phase_decision=decision,
    )
    result = takeover.run(max_steps=args.max_steps, stop_on_success=True)
    success = bool(env._check_success())
    return {
        "demo": name,
        "t0": int(t0),
        "fraction": float(t0 / max(1, actions.shape[0] - 1)),
        "pre_success": pre_success,
        "eligible": not pre_success,
        "success": success,
        "steps": int(result["steps"]),
        "phase": int(result["phase"]),
        "decision": decision.__dict__,
    }


def run_takeover(env, f, names: Sequence[str], args) -> Dict[str, Any]:
    records = []
    for name in names:
        actions, states, _ = _load_demo(f, name)
        env.reset()
        _set_state(env, states[0], reset_goal=False)
        site0 = measured_eef_pose(env)
        for frac in args.takeover_fractions:
            t0 = int(round(frac * (actions.shape[0] - 1)))
            t0 = max(1, min(t0, actions.shape[0] - 2))
            rec = _takeover_case(env, name, actions, states, site0, t0, args)
            records.append(rec)
            print(
                f"[takeover] {name} t={t0} frac={frac:.2f} "
                f"eligible={rec['eligible']} phase={rec['phase']} "
                f"{'SUCCESS' if rec['success'] else 'FAIL'} steps={rec['steps']}"
            )
    eligible = [r for r in records if r["eligible"]]
    n_elig = len(eligible)
    n_elig_success = sum(r["success"] for r in eligible)
    rate = n_elig_success / n_elig if n_elig else 0.0
    low, high = wilson_interval(n_elig_success, n_elig) if n_elig else (0.0, 0.0)
    passed = bool(rate > 0.90)
    return {
        "mode": "takeover",
        "records": records,
        "summary": {
            "num_cases": len(records),
            "num_eligible": n_elig,
            "num_eligible_success": n_elig_success,
            "eligible_success_rate": rate,
            "eligible_wilson_95": [low, high],
            "num_already_success": len(records) - n_elig,
        },
        "criteria": {"eligible_success_rate_gt_0.90": passed},
        "pass": passed,
    }


def _perturb_last_abs(rng: np.random.Generator, last_abs: np.ndarray) -> np.ndarray:
    out = last_abs.copy()
    out[:3] += rng.uniform(-0.10, 0.10, size=3)
    out[2] -= rng.uniform(0.05, 0.12)  # simulate pushing into the table
    out[3:6] += rng.uniform(-0.25, 0.25, size=3)
    return out


def _perturb_state(rng: np.random.Generator, state: np.ndarray) -> np.ndarray:
    out = state.copy()
    out[0:7] += rng.normal(0.0, 0.01, size=7)  # arm joints (rad)
    out[7:9] += rng.normal(0.0, 0.003, size=2)  # gripper joints
    out[9:11] += rng.uniform(-0.02, 0.02, size=2)  # cube xy
    return out


def _bound_check(
    debug: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    report = check_delta_cap(
        debug["planner_abs"], debug["last_abs"], debug["measured_eef"]
    )
    report.pop("delta", None)
    return report


def run_perturbed(env, f, names: Sequence[str], args) -> Dict[str, Any]:
    stats_mean, stats_std = _dataset_action_stats(f, names)
    records = []
    rng = np.random.default_rng(args.seed)
    for i in range(args.num_perturbed_cases):
        name = names[i % len(names)]
        actions, states, _ = _load_demo(f, name)
        env.reset()
        _set_state(env, states[0], reset_goal=False)
        site0 = measured_eef_pose(env)

        frac = float(rng.uniform(0.25, 0.65))
        t0 = int(round(frac * (actions.shape[0] - 1)))
        t0 = max(1, min(t0, actions.shape[0] - 2))
        true_last_abs = reconstruct_last_abs_pose(site0, actions, t0)
        mode = "tracking" if i % 2 == 0 else "physical"

        if mode == "tracking":
            _set_state(env, states[t0], reset_goal=True)
            last_abs = _perturb_last_abs(rng, true_last_abs)
        else:
            perturbed = _perturb_state(rng, states[t0])
            _set_state(env, perturbed, reset_goal=True)
            last_abs = true_last_abs.copy()

        env.set_init_action()
        env._asw_last_abs_pose = last_abs.copy()
        pre_success = bool(env._check_success())
        decision = infer_takeover_phase(observe_takeover_state(env))
        takeover = ExpertTakeover(
            env,
            last_abs_pose=last_abs,
            start_step=int(t0),
            phase_decision=decision,
        )

        first_debug: List[Dict[str, Any]] = []
        bound_checks: List[Dict[str, Any]] = []

        def _on_step(step_idx, delta, e):
            if step_idx <= 3:
                first_debug.append(dict(takeover.last_debug))
                bound_checks.append(_bound_check(takeover.last_debug))

        result = takeover.run(
            max_steps=args.max_steps,
            stop_on_success=True,
            on_step=_on_step,
        )
        success = bool(env._check_success())

        first3 = np.stack([d["delta"] for d in first_debug]) if first_debug else np.zeros((0, 7))
        z = (
            (first3 - stats_mean[None, :]) / stats_std[None, :]
            if first3.size
            else first3
        )
        z_outlier_ratio = float(np.mean(np.abs(z) > 3.0)) if z.size else 0.0
        rec = {
            "case": i,
            "mode": mode,
            "demo": name,
            "t0": int(t0),
            "fraction": float(frac),
            "pre_success": pre_success,
            "success": success,
            "steps": int(result["steps"]),
            "phase": int(result["phase"]),
            "initial_phase": int(decision.phase),
            "initial_reason": decision.reason,
            "delta_first3": {
                "min": first3.min(axis=0).tolist() if first3.size else [],
                "max": first3.max(axis=0).tolist() if first3.size else [],
                "mean": first3.mean(axis=0).tolist() if first3.size else [],
                "l2_norm": np.linalg.norm(first3[:, :6], axis=1).tolist()
                if first3.size
                else [],
                "z_outlier_ratio_gt3": z_outlier_ratio,
            },
            "bounds": bound_checks,
            "bounds_all_ok": bool(all(b["pos_ok"] and b["ori_ok"] for b in bound_checks)),
            "reconstruction_max_error": float(
                max((b["reconstruction_error"] for b in bound_checks), default=0.0)
            ),
        }
        records.append(rec)
        max_pos_delta = (
            float(np.max(np.abs(first3[:, :3]))) if first3.size else 0.0
        )
        print(
            f"[perturbed] case {i} mode={mode} demo={name} t={t0} "
            f"phase={rec['phase']} pre_success={pre_success} "
            f"{'SUCCESS' if success else 'FAIL'} "
            f"first3_delta_max_pos={max_pos_delta:.3f} "
            f"z_outlier={z_outlier_ratio:.2f} bounds_ok={rec['bounds_all_ok']}"
        )

    n = len(records)
    successes = sum(r["success"] for r in records)
    rate = successes / n if n else 0.0
    low, high = wilson_interval(successes, n) if n else (0.0, 0.0)
    bounds_ok = all(r["bounds_all_ok"] for r in records)
    recon_ok = all(r["reconstruction_max_error"] <= 1e-9 for r in records)
    passed = bool(rate > 0.90 and bounds_ok and recon_ok)
    return {
        "mode": "perturbed",
        "records": records,
        "summary": {
            "num_cases": n,
            "num_success": successes,
            "success_rate": rate,
            "wilson_95": [low, high],
            "bounds_all_ok": bounds_ok,
            "reconstruction_max_error": float(
                max((r["reconstruction_max_error"] for r in records), default=0.0)
            ),
        },
        "criteria": {
            "success_rate_gt_0.90": bool(rate > 0.90),
            "delta_bounds_ok": bounds_ok,
            "absolute_reconstruction_ok": recon_ok,
        },
        "pass": passed,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 3 expert takeover validation")
    parser.add_argument(
        "--mode",
        choices=["reset", "replay", "takeover", "perturbed", "all"],
        default="all",
    )
    parser.add_argument("--dataset_path", default=str(DEFAULT_DATASET))
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=250)
    parser.add_argument("--num_reset_episodes", type=int, default=50)
    parser.add_argument("--num_demos", type=int, default=10)
    parser.add_argument("--num_perturbed_cases", type=int, default=20)
    parser.add_argument(
        "--takeover_fractions",
        nargs="+",
        type=float,
        default=list(TAKEOVER_FRACTIONS),
    )
    parser.add_argument("--replay_pos_tol", type=float, default=1e-6)
    parser.add_argument("--replay_ori_tol", type=float, default=5e-3)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.smoke:
        args.num_reset_episodes = min(args.num_reset_episodes, 3)
        args.num_demos = min(args.num_demos, 2)
        args.num_perturbed_cases = min(args.num_perturbed_cases, 4)
        args.takeover_fractions = list(args.takeover_fractions[:2])

    dataset = Path(args.dataset_path).expanduser().resolve()
    if not dataset.exists():
        raise SystemExit(f"dataset not found: {dataset}")
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    env, env_name, action_space = build_env(dataset)
    print(
        f"env={env_name} action_space={action_space} "
        f"hard_reset={env.hard_reset} dataset={dataset}"
    )

    results: Dict[str, Any] = {}
    modes = (
        ["reset", "replay", "takeover", "perturbed"]
        if args.mode == "all"
        else [args.mode]
    )
    try:
        with h5py.File(str(dataset), "r") as f:
            names = _demo_names(f, args.num_demos)
            for mode in modes:
                print(f"\n=== mode: {mode} ===")
                if mode == "reset":
                    res = run_reset(env, args)
                elif mode == "replay":
                    res = run_replay(env, f, names, args)
                elif mode == "takeover":
                    res = run_takeover(env, f, names, args)
                elif mode == "perturbed":
                    res = run_perturbed(env, f, names, args)
                else:  # pragma: no cover
                    raise ValueError(mode)
                res.update(
                    {
                        "schema_version": 1,
                        "generated_at": _now(),
                        "hostname": os.uname().nodename,
                        "git_rev": _git_rev(),
                        "dataset_path": str(dataset),
                        "dataset_size": dataset.stat().st_size,
                        "env_name": env_name,
                        "action_space": action_space,
                        "args": vars(args),
                    }
                )
                results[mode] = res
                _write_json(out_dir / f"{mode}.json", res)
                print(
                    f"[{mode}] pass={res['pass']} "
                    f"summary={json.dumps(res['summary'], default=_json_default)}"
                )
    finally:
        try:
            env.close()
        except Exception:
            pass

    overall_pass = all(r["pass"] for r in results.values())
    summary = {
        "schema_version": 1,
        "generated_at": _now(),
        "hostname": os.uname().nodename,
        "git_rev": _git_rev(),
        "dataset_path": str(dataset),
        "modes": list(results.keys()),
        "mode_pass": {k: bool(v["pass"]) for k, v in results.items()},
        "mode_summary": {k: v["summary"] for k, v in results.items()},
        "overall_pass": overall_pass,
        "elapsed_sec": time.time() - t_start,
        "args": vars(args),
    }
    _write_json(out_dir / "all.json", summary)
    print(
        f"\nDay 3 expert validation: {'PASS' if overall_pass else 'FAIL'} "
        f"({time.time() - t_start:.1f}s) -> {out_dir}"
    )
    for mode, passed in summary["mode_pass"].items():
        print(f"  {mode}: {'PASS' if passed else 'FAIL'}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
