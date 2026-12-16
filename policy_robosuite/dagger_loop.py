"""Uncertainty-Triggered / Random-Trigger DAgger data collection.

The online loop mirrors Gate 1's observation construction (RGB from the true
camera pose, Plücker from the noisy pose/intrinsics) but:

- samples camera views from the **training** pose windows (never test views,
  which are reserved for the final paired evaluation);
- probes the policy with M=4 action chunks at every replan;
- hands control to the scripted expert when sigma > tau (replan-level
  threshold by default) or when progress stalls;
- records each expert segment as ``(state_before_step, expert_delta)`` plus
  the episode's camera geometry into a ``dagger_buffer`` HDF5.

The random-trigger arm accepts a per-episode budget generated from the
uncertainty arm's summary, so both arms spend a comparable expert-step budget.

Run from the repository root; no W&B.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import einops
import numpy as np
import torch

from dagger_buffer import (
    DaggerBufferWriter,
    flush_segments,
    read_env_metadata,
    trim_takeover_prefix,
)
from eval_noisy_pose import (
    NoisyPoseEvaluator,
    _build_env,
    _build_eval_args,
    _json_default,
    _load_json,
    _load_policy,
    _write_json_atomic,
)
from expert_wrapper import ExpertTakeover, run_expert_segment
from pose_noise import LEVELS, derive_flow_seed, sample_pose_noise, wilson_interval
from uncertainty_trigger import (
    FlowProbeSampler,
    TriggerConfig,
    UncertaintyTrigger,
    compute_sigma,
    random_trigger_probability,
    stall_trigger_enabled,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = os.environ.get(
    "CAM_POSE_DAGGER_OUTPUT",
    str(REPO_ROOT.parent / "cam_pose_results" / "dagger_rollouts"),
)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class PoseContext:
    T_true: np.ndarray
    T_hat: np.ndarray
    K_true: np.ndarray
    K_hat: np.ndarray
    pose_indices: List[int]
    view_indices: List[int]
    samples: List[Any]


def choose_train_pose(
    *,
    args,
    train_poses: Sequence[Any],
    intrinsics: np.ndarray,
    level: str,
    episode_seed: int,
    noise_master_seed: int,
    rng: np.random.Generator,
) -> PoseContext:
    """Sample an episode's camera views from the training pose windows.

    With ``m=1, n=3, num_side_cam=1`` demo-like index ``i`` uses poses
    ``[i, i+3)`` exactly like ``EpisodicDataset``; test views are never used.
    """
    num_demos = int(getattr(args, "num_episodes", 200))
    m = int(getattr(args, "m", 1))
    n = int(getattr(args, "n", 3))
    num_side_cam = int(getattr(args, "num_side_cam", 1))
    if num_side_cam < 1:
        raise ValueError("num_side_cam must be >= 1")
    demo_like = int(rng.integers(0, max(1, num_demos)))
    start = m * demo_like
    end = min(start + n, len(train_poses))
    window = np.arange(start, end, dtype=np.int64)
    if len(window) < num_side_cam:
        window = np.arange(0, min(len(train_poses), num_side_cam), dtype=np.int64)
    chosen = rng.choice(window, size=num_side_cam, replace=False)

    T_true, T_hat, K_true, K_hat, samples = [], [], [], [], []
    for view_index, pose_index in enumerate(chosen.tolist()):
        T = np.asarray(train_poses[int(pose_index)], dtype=np.float64)
        sample = sample_pose_noise(
            T,
            intrinsics,
            level,
            master_seed=int(noise_master_seed),
            episode_seed=int(episode_seed),
            view_index=int(view_index),
            pose_index=int(pose_index),
        )
        samples.append(sample)
        T_true.append(T)
        T_hat.append(sample.T_hat)
        K_true.append(sample.K_true)
        K_hat.append(sample.K_hat)
    return PoseContext(
        T_true=np.stack(T_true),
        T_hat=np.stack(T_hat),
        K_true=np.stack(K_true),
        K_hat=np.stack(K_hat),
        pose_indices=[int(x) for x in chosen.tolist()],
        view_indices=list(range(num_side_cam)),
        samples=samples,
    )


def build_inputs(
    evaluator: NoisyPoseEvaluator,
    env,
    pose_ctx: PoseContext,
    norm_stats: Dict[str, Any],
    args,
) -> Dict[str, torch.Tensor]:
    evaluator._active_noise_samples = pose_ctx.samples
    per_cam_images = [evaluator._render_cam_image(p) for p in pose_ctx.T_true]
    per_cam_tensors = [
        evaluator._image_to_tensor(img, p, view_index=i)
        for i, (img, p) in enumerate(zip(per_cam_images, pose_ctx.T_true))
    ]
    image_tensor = torch.stack(per_cam_tensors, dim=0).unsqueeze(0).cuda()

    if getattr(args, "use_cam_pose", False) and not getattr(
        args, "default_cam", False
    ):
        entries = []
        for i in range(2):
            if i < len(pose_ctx.T_hat):
                entries.append(
                    torch.from_numpy(pose_ctx.T_hat[i].astype(np.float32))
                    .float()
                    .cuda()
                )
            else:
                entries.append(torch.zeros(4, 4, device="cuda"))
        cam_extrinsics = torch.stack(entries, dim=0).unsqueeze(0)
    else:
        cam_extrinsics = torch.zeros(1, 2, 4, 4, device="cuda")

    state_vector = env.sim.data.qpos[:7]
    if np.random.rand() < float(getattr(args, "prob_drop_proprio", 1.0)):
        state_vector = np.zeros_like(state_vector)
    normalized_state = (
        state_vector - norm_stats["state_mean"].cpu().numpy()
    ) / norm_stats["state_std"].cpu().numpy()
    state_tensor = einops.rearrange(
        torch.tensor(normalized_state, device="cuda").float(), "d -> 1 d"
    )
    return {
        "qpos": state_tensor,
        "image": image_tensor,
        "cam_extrinsics": cam_extrinsics,
    }


def progress_signal(env, table_z: Optional[float], cube_body_id: Optional[int]) -> float:
    """Higher-is-better progress: -distance pre-grasp, lift height post-grasp."""
    if table_z is None or cube_body_id is None:
        return 0.0
    try:
        grasped = bool(
            env._check_grasp(
                gripper=env.robots[0].gripper, object_geoms=env.cube
            )
        )
    except Exception:
        grasped = False
    try:
        obj_z = float(env.sim.data.body_xpos[cube_body_id][2])
    except Exception:
        return 0.0
    if grasped:
        return obj_z - table_z
    try:
        dist = float(
            env._gripper_to_target(
                gripper=env.robots[0].gripper,
                target=env.cube.root_body,
                target_type="body",
                return_distance=True,
            )
        )
    except Exception:
        cube_pos = np.asarray(env.sim.data.body_xpos[cube_body_id], dtype=np.float64)
        site_id = env.sim.model.site_name2id("gripper0_right_grip_site")
        eef_pos = np.asarray(env.sim.data.site_xpos[site_id], dtype=np.float64)
        dist = float(np.linalg.norm(eef_pos - cube_pos))
    return -dist


def _resolve_tau(
    calibration: Dict[str, Any], source: str, override: Optional[float]
) -> Tuple[Optional[float], Dict[str, Any]]:
    replan_tau = (calibration.get("replan_level") or {}).get("tau")
    episode_tau = (calibration.get("episode_level") or {}).get("tau")
    recommended = (calibration.get("recommended_trigger_config") or {}).get(
        "tau_sigma"
    )
    if override is not None:
        tau = float(override)
    elif source == "replan":
        tau = replan_tau if replan_tau is not None else recommended
        if tau is None:
            tau = episode_tau
    else:
        tau = episode_tau if episode_tau is not None else recommended
        if tau is None:
            tau = replan_tau
    return tau, {"replan_level_tau": replan_tau, "episode_level_tau": episode_tau}


def _load_budget(path: Optional[str]) -> Dict[str, Dict[str, int]]:
    if not path:
        return {}
    records = []
    with open(path, "r", encoding="utf-8") as f:
        first = f.read(1)
        f.seek(0)
        if first == "{":
            payload = json.load(f)
            if isinstance(payload, dict) and "episodes" in payload:
                records = payload["episodes"]
            elif isinstance(payload, dict):
                return {
                    str(k): {kk: int(vv) for kk, vv in v.items()}
                    for k, v in payload.items()
                }
        else:
            records = [json.loads(line) for line in f if line.strip()]
    budget: Dict[str, Dict[str, int]] = {}
    for rec in records:
        key = f"{rec['level']}:{int(rec['seed'])}"
        budget[key] = {
            "interventions": int(rec.get("interventions", 0)),
            "expert_steps": int(rec.get("expert_steps", 0)),
        }
    return budget


def run_episode(
    *,
    env,
    evaluator: NoisyPoseEvaluator,
    policy,
    sampler: FlowProbeSampler,
    cfg: TriggerConfig,
    method: str,
    level: str,
    seed: int,
    pose_ctx: PoseContext,
    norm_stats: Dict[str, Any],
    args,
    buffer: DaggerBufferWriter,
    output_dir: Path,
    random_budget: Optional[Dict[str, int]] = None,
    random_prob: float = 0.0,
    random_seed: int = 0,
    max_steps: Optional[int] = None,
    expert_steps: int = 32,
    execute_sample: int = 0,
    save_video: bool = False,
    drop_takeover_prefix_steps: int = 0,
    only_successful_episodes: bool = False,
    on_frame: Optional[Callable[[str, Dict[str, Any], Any], None]] = None,
) -> Dict[str, Any]:
    np.random.seed(seed)
    max_steps = int(max_steps if max_steps is not None else getattr(args, "eval_max_steps", 150))
    chunk_size = int(getattr(args, "chunk_size", 30))
    level_code = LEVELS.index(level) if level in LEVELS else 0
    rng_random = np.random.default_rng(
        [int(random_seed), int(seed), int(level_code)]
    )

    env.reset()
    if getattr(evaluator, "action_space", "eef_delta") in ("eef_delta", "joint_delta"):
        env.set_init_action()
    evaluator._active_noise_samples = pose_ctx.samples

    trigger = UncertaintyTrigger(cfg)
    try:
        table_z = float(env.model.mujoco_arena.table_offset[2])
    except Exception:
        try:
            table_z = float(env.table_offset[2])
        except Exception:
            table_z = None
    cube_body_id = getattr(env, "cube_body_id", None)

    step = 0
    replan_idx = 0
    interventions = 0
    expert_steps_total = 0
    expert_steps_requested = 0
    expert_durations: List[int] = []
    stall_triggers = 0
    max_sigma = 0.0
    success = False
    pending_segments: List[Dict[str, Any]] = []
    pending_trigger = False
    pending_reason: Optional[str] = None
    start_time = time.time()

    def _budget_steps_left() -> Optional[int]:
        if not random_budget:
            return None
        return int(random_budget.get("expert_steps", 0)) - expert_steps_total

    def _emit_frame(label: str, **meta: Any) -> None:
        if on_frame is not None:
            on_frame(label, dict(meta), env)

    def _run_segment(reason: str) -> bool:
        nonlocal step, interventions, expert_steps_total, expert_steps_requested
        max_seg = int(expert_steps)
        left = _budget_steps_left()
        if left is not None:
            max_seg = min(max_seg, max(0, left))
        if max_seg <= 0:
            return False
        anchor0 = None
        try:
            anchor0 = np.asarray(env._asw_last_abs_pose, dtype=np.float64).copy()
        except Exception:
            anchor0 = None
        segment_start_step = step
        seg = run_expert_segment(
            env,
            max_steps=max_seg,
            start_step=step,
            takeover_factory=ExpertTakeover,
            on_step=lambda idx, _env, takeover: _emit_frame(
                "expert",
                step=segment_start_step + idx,
                segment_reason=reason,
                expert_step=idx,
                expert_phase=int(getattr(takeover, "phase", -1)),
            ),
        )
        interventions += 1
        expert_steps_requested += max_seg
        n_exec = int(seg["num_steps"])
        expert_steps_total += n_exec
        if n_exec:
            expert_durations.append(n_exec)
            trimmed = trim_takeover_prefix(
                seg, int(drop_takeover_prefix_steps), anchor0
            )
            if trimmed is not None:
                pending_segments.append(
                    {
                        "states": trimmed["states"],
                        "actions": trimmed["actions"],
                        "success_flags": trimmed["success_flags"],
                        "reason": reason,
                        "trigger_step": step - n_exec,
                        "takeover_start_step": step - n_exec,
                        "starting_abs_action": trimmed["starting_abs_action"],
                    }
                )
        step += n_exec
        return bool(seg["success"])

    while step < max_steps:
        if pending_trigger:
            pending_trigger = False
            if _run_segment(pending_reason or "stall"):
                success = True
                break
            replan_idx += 1
            continue

        data = build_inputs(evaluator, env, pose_ctx, norm_stats, args)
        probe = sampler.sample(
            data, seed=derive_flow_seed(args.noise_seed, seed, replan_idx)
        )
        sigma = compute_sigma(probe.physical, cfg.action_horizon)
        max_sigma = max(max_sigma, float(sigma.metric(cfg.sigma_metric)))

        should_trigger = False
        reason = "none"
        if method == "uncertainty":
            decision = trigger.decide(sigma, step, expert_active=False)
            should_trigger = bool(decision.triggered)
            reason = decision.reason
        else:
            remaining_replans = max(
                1, int(math.ceil((max_steps - step) / max(1, chunk_size)))
            )
            if random_budget is not None:
                remaining_events = int(
                    random_budget.get("interventions", 0)
                ) - interventions
                prob = random_trigger_probability(
                    remaining_events, remaining_replans
                )
                if _budget_steps_left() is not None and _budget_steps_left() <= 0:
                    prob = 0.0
            else:
                prob = float(random_prob)
            should_trigger = bool(rng_random.random() < prob)
            reason = "random"

        if should_trigger:
            trigger.note_intervention(step)
            if _run_segment(reason):
                success = True
                break
            if step >= max_steps:
                break
            replan_idx += 1
            continue

        chunk = probe.physical[execute_sample]
        for chunk_index, row in enumerate(chunk):
            if step >= max_steps:
                break
            _emit_frame(
                "autonomous",
                step=step,
                replan_idx=replan_idx,
                chunk_index=chunk_index,
                sigma=float(sigma.metric(cfg.sigma_metric)),
            )
            _, reward, _, _ = env.step(row)
            step += 1
            if reward == 1:
                success = True
                trigger.note_success()
                break
            if stall_trigger_enabled(method) and step >= cfg.warmup_steps:
                progress = progress_signal(env, table_z, cube_body_id)
                trigger.observe_progress(progress)
                if trigger.stall_detector.stalled:
                    stall_triggers += 1
                    pending_trigger = True
                    pending_reason = "stall"
                    break
        if success:
            break
        replan_idx += 1

    if success:
        trigger.note_success()
    _emit_frame("final", step=step, success=bool(success))

    flush_info = flush_segments(
        buffer,
        pending_segments,
        success=success,
        level=level,
        seed=seed,
        method=method,
        noise_master_seed=int(args.noise_seed),
        pose_ctx=pose_ctx,
        only_successful_episodes=bool(only_successful_episodes),
        expert_steps_requested=int(expert_steps_requested),
        expert_steps_total=int(expert_steps_total),
        episode_steps=int(step),
    )

    summary = {
        "level": level,
        "seed": int(seed),
        "method": method,
        "success": bool(success),
        "steps": int(step),
        "replans": int(replan_idx),
        "interventions": int(interventions),
        "expert_steps": int(expert_steps_total),
        "expert_steps_requested": int(expert_steps_requested),
        "expert_durations": expert_durations,
        "stall_triggers": int(stall_triggers),
        "max_sigma": float(max_sigma),
        "tau_used": cfg.tau_sigma,
        "pose_indices": pose_ctx.pose_indices,
        "wall_time_s": float(time.time() - start_time),
        "written_segments": int(flush_info["written_segments"]),
        "written_expert_steps": int(flush_info["written_expert_steps"]),
    }
    print(
        f"[dagger {method}] {level} seed={seed}: success={success} "
        f"steps={step} interventions={interventions} expert_steps={expert_steps_total}"
    )
    return summary


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DAgger rollout data collection")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config_json", default=None)
    parser.add_argument("--stats_json", default=None)
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--camera_poses_dir", default=None)
    parser.add_argument("--train_poses_file", default="train_cameras.json")
    parser.add_argument("--tau_json", default=None)
    parser.add_argument("--tau_source", choices=["replan", "episode"], default="replan")
    parser.add_argument("--tau_override", type=float, default=None)
    parser.add_argument(
        "--method", choices=["uncertainty", "random"], default="uncertainty"
    )
    parser.add_argument(
        "--levels", nargs="+", default=["L2", "L3"], choices=list(LEVELS)
    )
    parser.add_argument("--num_seeds", type=int, default=50)
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--noise_seed", type=int, default=0)
    parser.add_argument("--eval_max_steps", type=int, default=None)
    parser.add_argument("--expert_steps", type=int, default=32)
    parser.add_argument("--num_samples", type=int, default=4)
    parser.add_argument("--action_horizon", type=int, default=8)
    parser.add_argument("--execute_sample", type=int, default=0)
    parser.add_argument("--buffer_path", required=True)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--budget_from", default=None)
    parser.add_argument(
        "--drop_takeover_prefix_steps",
        type=int,
        default=0,
        help="drop the first N frames of each expert segment (outlier cleaning)",
    )
    parser.add_argument(
        "--only_successful_episodes",
        action="store_true",
        help="only write correction segments from episodes that ultimately succeed",
    )
    parser.add_argument(
        "--stall_window",
        type=int,
        default=None,
        help="override TriggerConfig.stall_window (steps)",
    )
    parser.add_argument("--random_trigger_prob", type=float, default=0.0)
    parser.add_argument("--random_seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = _parse_args(argv)
    if cli.smoke:
        cli.num_seeds = min(cli.num_seeds, 1)
        cli.levels = cli.levels[:1]
        cli.eval_max_steps = cli.eval_max_steps or 40
        cli.expert_steps = min(cli.expert_steps, 4)

    ckpt_path = Path(cli.ckpt).expanduser().resolve()
    if not ckpt_path.exists():
        raise SystemExit(f"checkpoint not found: {ckpt_path}")
    ckpt_dir = ckpt_path.parent
    config_path = Path(cli.config_json) if cli.config_json else ckpt_dir / "config.json"
    stats_path = Path(cli.stats_json) if cli.stats_json else ckpt_dir / "dataset_stats.json"
    if not config_path.exists():
        raise SystemExit(f"config not found: {config_path}")
    if not stats_path.exists():
        raise SystemExit(f"stats not found: {stats_path}")
    config = _load_json(config_path)
    stats = _load_json(stats_path)

    gate1_cli = SimpleNamespace(
        ckpt=str(ckpt_path),
        config_json=str(config_path),
        stats_json=str(stats_path),
        dataset_path=cli.dataset_path,
        camera_poses_dir=cli.camera_poses_dir,
        test_poses_file="test_cameras.json",
        eval_max_steps=cli.eval_max_steps,
        eval_save_n_video=0,
    )
    args = _build_eval_args(config, gate1_cli)
    args.noise_seed = int(cli.noise_seed)
    args.num_episodes = int(getattr(args, "num_episodes", 200))
    args.m = int(getattr(args, "m", 1))
    args.n = int(getattr(args, "n", 3))
    args.eval_max_steps = int(
        cli.eval_max_steps if cli.eval_max_steps is not None else getattr(args, "eval_max_steps", 150)
    )
    if not args.use_plucker:
        raise SystemExit("checkpoint config has use_plucker=False")
    if args.default_cam:
        raise SystemExit("DAgger requires default_cam=False")
    if torch.cuda.device_count() != 1:
        raise SystemExit(
            f"expected exactly 1 visible CUDA device, got {torch.cuda.device_count()}"
        )

    calib = {}
    tau = None
    tau_info = {}
    if cli.tau_json:
        calib = _load_json(Path(cli.tau_json))
        tau, tau_info = _resolve_tau(calib, cli.tau_source, cli.tau_override)
    elif cli.tau_override is not None:
        tau, tau_info = float(cli.tau_override), {}
    cfg_dict = (
        (calib.get("recommended_trigger_config") if calib else None)
        or (calib.get("trigger_config") if calib else None)
        or {}
    )
    cfg = TriggerConfig.from_dict(cfg_dict)
    stall_window = (
        int(cli.stall_window)
        if cli.stall_window is not None
        else int(cfg.stall_window)
    )
    cfg = TriggerConfig(
        num_samples=int(cli.num_samples),
        action_horizon=int(cli.action_horizon),
        sigma_metric=cfg.sigma_metric,
        tau_sigma=tau,
        stall_window=stall_window,
        stall_min_progress_m=cfg.stall_min_progress_m,
        use_stall=cfg.use_stall,
        warmup_steps=cfg.warmup_steps,
        cooldown_steps=cfg.cooldown_steps,
    )
    if cli.method == "uncertainty" and cfg.tau_sigma is None:
        raise SystemExit(
            "uncertainty trigger needs a tau; pass --tau_json (replan-level) or --tau_override"
        )
    print(
        f"trigger: method={cli.method} tau={cfg.tau_sigma} "
        f"tau_info={tau_info} cfg={cfg.to_dict()}"
    )

    out_dir = Path(cli.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.jsonl"
    done_keys = set()
    if cli.resume and summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                done_keys.add((rec["level"], int(rec["seed"])))
        print(f"resume: {len(done_keys)} episodes already done")

    random.seed(cli.noise_seed)
    np.random.seed(cli.noise_seed)
    torch.manual_seed(cli.noise_seed)
    torch.cuda.manual_seed_all(cli.noise_seed)

    env, action_space, gl = _build_env(args)
    evaluator = NoisyPoseEvaluator(
        env=env, norm_stats=stats, dataset_path=args.dataset_path, args=args
    )
    policy, _ = _load_policy(args, ckpt_path)
    sampler = FlowProbeSampler(
        policy,
        stats["action_mean"],
        stats["action_std"],
        num_samples=cfg.num_samples,
        use_fp16=bool(getattr(args, "use_fp16", True)),
    )

    pose_path = Path(args.camera_poses_dir) / cli.train_poses_file
    with open(pose_path, "r", encoding="utf-8") as f:
        train_poses = json.load(f)["poses"]
    env_args, action_space_meta = read_env_metadata(Path(args.dataset_path))
    buffer = DaggerBufferWriter(
        cli.buffer_path,
        env_args,
        action_space_meta,
        method=cli.method,
        round_index=int(cli.round),
        dataset_path=str(args.dataset_path),
    )
    budget = _load_budget(cli.budget_from)

    summaries: List[Dict[str, Any]] = []
    start_time = time.time()
    summary_mode = "a" if (cli.resume and summary_path.exists()) else "w"
    with open(summary_path, summary_mode, encoding="utf-8") as summary_file:
        for level in cli.levels:
            for seed in range(cli.seed_start, cli.seed_start + cli.num_seeds):
                if (level, seed) in done_keys:
                    continue
                pos_rng = np.random.default_rng(
                    [
                        int(cli.noise_seed),
                        int(seed),
                        int(LEVELS.index(level) if level in LEVELS else 0),
                    ]
                )
                pose_ctx = choose_train_pose(
                    args=args,
                    train_poses=train_poses,
                    intrinsics=evaluator.intrinsics,
                    level=level,
                    episode_seed=seed,
                    noise_master_seed=cli.noise_seed,
                    rng=pos_rng,
                )
                summary = run_episode(
                    env=env,
                    evaluator=evaluator,
                    policy=policy,
                    sampler=sampler,
                    cfg=cfg,
                    method=cli.method,
                    level=level,
                    seed=seed,
                    pose_ctx=pose_ctx,
                    norm_stats=evaluator.norm_stats,
                    args=args,
                    buffer=buffer,
                    output_dir=out_dir,
                    random_budget=budget.get(f"{level}:{seed}"),
                    random_prob=float(cli.random_trigger_prob),
                    random_seed=int(cli.random_seed),
                    max_steps=args.eval_max_steps,
                    expert_steps=int(cli.expert_steps),
                    execute_sample=int(cli.execute_sample),
                    drop_takeover_prefix_steps=int(
                        cli.drop_takeover_prefix_steps
                    ),
                    only_successful_episodes=bool(
                        cli.only_successful_episodes
                    ),
                )
                summary_file.write(json.dumps(summary, default=_json_default) + "\n")
                summary_file.flush()
                os.fsync(summary_file.fileno())
                summaries.append(summary)

    buffer.close()
    env.close()

    # Aggregate (including previously completed episodes on resume).
    all_records: List[Dict[str, Any]] = []
    with open(summary_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_records.append(json.loads(line))
    by_level: Dict[str, Any] = {}
    for level in cli.levels:
        eps = [r for r in all_records if r["level"] == level]
        succ = sum(bool(r["success"]) for r in eps)
        low, high = wilson_interval(succ, len(eps)) if eps else (0.0, 0.0)
        by_level[level] = {
            "num_episodes": len(eps),
            "num_success": succ,
            "success_rate": (succ / len(eps)) if eps else None,
            "wilson_95": [low, high],
            "interventions": sum(int(r["interventions"]) for r in eps),
            "expert_steps": sum(int(r["expert_steps"]) for r in eps),
            "expert_steps_requested": sum(
                int(r["expert_steps_requested"]) for r in eps
            ),
            "stall_triggers": sum(int(r["stall_triggers"]) for r in eps),
        }
    summary_all = {
        "schema_version": 1,
        "generated_at": _now(),
        "hostname": os.uname().nodename,
        "method": cli.method,
        "round": int(cli.round),
        "levels": list(cli.levels),
        "num_seeds": cli.num_seeds,
        "seed_start": cli.seed_start,
        "noise_seed": cli.noise_seed,
        "tau": cfg.tau_sigma,
        "tau_source": cli.tau_source,
        "tau_info": tau_info,
        "trigger_config": cfg.to_dict(),
        "checkpoint": str(ckpt_path),
        "buffer": str(Path(cli.buffer_path).expanduser().resolve()),
        "buffer_demos": buffer.demo_count,
        "by_level": by_level,
        "episodes": all_records,
        "elapsed_sec": time.time() - start_time,
        "args": vars(cli),
    }
    _write_json_atomic(out_dir / "summary.json", summary_all)
    _write_json_atomic(out_dir / "run_config.json", summary_all)
    print(
        f"DAgger collection done: {cli.method} round={cli.round} -> {out_dir} "
        f"(buffer demos={buffer.demo_count})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
