"""Calibrate the uncertainty-trigger threshold tau on noisy-pose rollouts.

The rollout intentionally mirrors Gate 1's ``NoisyPoseEvaluator``: images are
rendered from the true camera pose, while the Plücker raymap uses the noisy
camera pose / intrinsics.  At every replan we draw ``M`` action chunks from
the frozen SmolVLA policy with different initial noise; sample 0 is executed
and all ``M`` samples are used to compute ``sigma``.  Episodes are labelled by
success/failure and ``select_threshold`` picks tau by maximizing Youden's J.

This is a *provisional* calibration: Day 4 DAgger should refine tau with real
intervention outcomes.

Requires one GPU (the checkpoint is loaded on CUDA).  No W&B.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

import einops
import numpy as np
import torch

from eval_noisy_pose import (
    NoisyPoseEvaluator,
    _build_env,
    _build_eval_args,
    _json_default,
    _load_json,
    _load_policy,
    _make_noise_samples,
    _parse_args as _gate1_parse_args,
    _write_json_atomic,
)
from pose_noise import LEVELS, derive_flow_seed, wilson_interval
from uncertainty_trigger import (
    FlowProbeSampler,
    TriggerConfig,
    UncertaintyTrigger,
    compute_sigma,
    select_threshold,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = os.environ.get(
    "CAM_POSE_DAY3_TRIGGER_OUTPUT",
    str(REPO_ROOT.parent / "cam_pose_results" / "day3_trigger"),
)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class TriggerCalibrationEvaluator(NoisyPoseEvaluator):
    """Noisy-pose rollout with per-replan sigma / stall telemetry."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _build_inputs(self, pose_set: Sequence[Any]):
        per_cam_images = [self._render_cam_image(p) for p in pose_set]
        per_cam_tensors = [
            self._image_to_tensor(img, p, view_index=i)
            for i, (img, p) in enumerate(zip(per_cam_images, pose_set))
        ]
        image_tensor = torch.stack(per_cam_tensors, dim=0).unsqueeze(0).cuda()

        if self.args.use_cam_pose and not self.args.default_cam:
            per_cam_T = []
            for i in range(2):
                if i < len(pose_set) and pose_set[i] is not None:
                    if self._active_noise_samples is not None:
                        T_pose = np.asarray(
                            self._active_noise_samples[i].T_hat, dtype=np.float32
                        )
                    else:
                        T_pose = np.asarray(pose_set[i], dtype=np.float32)
                    per_cam_T.append(torch.from_numpy(T_pose).float().cuda())
                else:
                    per_cam_T.append(torch.zeros(4, 4, device="cuda"))
            cam_extrinsics = torch.stack(per_cam_T, dim=0).unsqueeze(0)
        else:
            cam_extrinsics = torch.zeros(1, 2, 4, 4, device="cuda")

        state_vector = self.env.sim.data.qpos[:7]
        if np.random.rand() < self.args.prob_drop_proprio:
            state_vector = np.zeros_like(state_vector)
        normalized_state = (
            state_vector - self.norm_stats["state_mean"].cpu().numpy()
        ) / self.norm_stats["state_std"].cpu().numpy()
        state_tensor = einops.rearrange(
            torch.tensor(normalized_state, device="cuda").float(), "d -> 1 d"
        )
        return image_tensor, state_tensor, cam_extrinsics

    def evaluate_with_trigger(
        self,
        policy,
        sampler: FlowProbeSampler,
        cfg: TriggerConfig,
        *,
        level: str,
        seed: int,
        noise_master_seed: int,
        pose_name: str,
        execute_sample: int = 0,
        max_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        np.random.seed(seed)
        start_time = time.time()
        max_steps = int(max_steps if max_steps is not None else self.max_steps)

        self.env.reset()
        if self.action_space in ("eef_delta", "joint_delta"):
            self.env.set_init_action()
        pose_set = self._episode_pose_set(pose_name, seed)
        noise_samples = _make_noise_samples(
            pose_set, self.intrinsics, level, noise_master_seed, seed
        )
        self._active_noise_samples = noise_samples

        trigger = UncertaintyTrigger(cfg)
        in_triggers: List[Dict[str, Any]] = []
        replan_records: List[Dict[str, Any]] = []

        table_z = None
        cube_body_id = None
        try:
            table_z = float(self.env.model.mujoco_arena.table_offset[2])
            cube_body_id = self.env.cube_body_id
        except Exception:
            pass

        success = False
        step = 0
        replan_idx = 0
        try:
            while step < max_steps:
                image_tensor, state_tensor, cam_extrinsics = self._build_inputs(
                    pose_set
                )
                data = {
                    "qpos": state_tensor,
                    "image": image_tensor,
                    "cam_extrinsics": cam_extrinsics,
                }
                seed_i = derive_flow_seed(noise_master_seed, seed, replan_idx)
                probe = sampler.sample(data, seed=seed_i)
                sigma = compute_sigma(probe.physical, cfg.action_horizon)
                sigma_value = sigma.metric(cfg.sigma_metric)

                step_before = step
                stall_before = trigger.stall_detector.stalled
                action_chunk = probe.physical[execute_sample]
                executed = 0
                for i in range(action_chunk.shape[0]):
                    if step >= max_steps:
                        break
                    _, reward, _, _ = self.env.step(action_chunk[i])
                    step += 1
                    executed += 1
                    if reward == 1:
                        success = True
                        trigger.note_success()

                    if table_z is not None and cube_body_id is not None:
                        try:
                            grasped = bool(
                                self.env._check_grasp(
                                    gripper=self.env.robots[0].gripper,
                                    object_geoms=self.env.cube,
                                )
                            )
                            obj_z = float(
                                self.env.sim.data.body_xpos[cube_body_id][2]
                            )
                            if grasped:
                                progress = obj_z - table_z
                            else:
                                dist = float(
                                    self.env._gripper_to_target(
                                        gripper=self.env.robots[0].gripper,
                                        target=self.env.cube.root_body,
                                        target_type="body",
                                        return_distance=True,
                                    )
                                )
                                progress = -dist
                            if step >= cfg.warmup_steps:
                                trigger.observe_progress(progress)
                        except Exception:
                            pass

                    if success:
                        break
                stall_after = trigger.stall_detector.stalled
                rec = {
                    "level": level,
                    "seed": int(seed),
                    "replan_idx": int(replan_idx),
                    "step_before": int(step_before),
                    "step_after": int(step),
                    "executed_steps": int(executed),
                    "probe_seed": int(seed_i),
                    "sigma_pos": sigma.sigma_pos,
                    "sigma_ori": sigma.sigma_ori,
                    "sigma_grip": sigma.sigma_grip,
                    "sigma_6d": sigma.sigma_6d,
                    "sigma_all": sigma.sigma_all,
                    "sigma_metric_value": float(sigma_value),
                    "stall_before": bool(stall_before),
                    "stall_after": bool(stall_after),
                    "success_after_chunk": bool(success),
                }
                replan_records.append(rec)
                in_triggers.append(rec)
                replan_idx += 1
                if success:
                    break
        finally:
            self._active_noise_samples = None

        warm = [r for r in replan_records if r["step_before"] >= cfg.warmup_steps]
        sigmas = [r["sigma_metric_value"] for r in warm]
        episode = {
            "level": level,
            "seed": int(seed),
            "success": bool(success),
            "steps": int(step),
            "replans": int(replan_idx),
            "max_sigma": float(max(sigmas)) if sigmas else None,
            "mean_sigma": float(np.mean(sigmas)) if sigmas else None,
            "stall_triggered": bool(
                any(r["stall_after"] for r in replan_records)
            ),
            "wall_time_s": float(time.time() - start_time),
        }
        return {"episode": episode, "replans": replan_records}


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate uncertainty trigger tau on noisy-pose rollouts"
    )
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config_json", default=None)
    parser.add_argument("--stats_json", default=None)
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--camera_poses_dir", default=None)
    parser.add_argument("--test_poses_file", default="test_cameras.json")
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--levels", nargs="+", default=["L2", "L3"], choices=list(LEVELS)
    )
    parser.add_argument("--num_seeds", type=int, default=20)
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--noise_seed", type=int, default=0)
    parser.add_argument("--eval_max_steps", type=int, default=None)
    parser.add_argument("--num_samples", type=int, default=4)
    parser.add_argument("--action_horizon", type=int, default=8)
    parser.add_argument("--sigma_metric", default="sigma_6d")
    parser.add_argument("--stall_window", type=int, default=40)
    parser.add_argument("--stall_min_progress_m", type=float, default=0.01)
    parser.add_argument("--execute_sample", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = _parse_args(argv)
    if cli.smoke:
        cli.num_seeds = min(cli.num_seeds, 1)
        cli.levels = cli.levels[:1]
        cli.eval_max_steps = cli.eval_max_steps or 50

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
        test_poses_file=cli.test_poses_file,
        eval_max_steps=cli.eval_max_steps,
        eval_save_n_video=0,
    )
    args = _build_eval_args(config, gate1_cli)
    if not args.use_plucker:
        raise SystemExit("checkpoint/config has use_plucker=False")
    if args.default_cam:
        raise SystemExit("calibration requires default_cam=False")
    if torch.cuda.device_count() != 1:
        raise SystemExit(
            f"expected exactly 1 visible CUDA device, got {torch.cuda.device_count()}"
        )

    random.seed(cli.noise_seed)
    np.random.seed(cli.noise_seed)
    torch.manual_seed(cli.noise_seed)
    torch.cuda.manual_seed_all(cli.noise_seed)

    out_dir = Path(cli.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env, action_space, gl = _build_env(args)
    evaluator = TriggerCalibrationEvaluator(
        env=env, norm_stats=stats, dataset_path=args.dataset_path, args=args
    )
    policy, ckpt = _load_policy(args, ckpt_path)
    epoch = int(ckpt.get("epoch", -1))
    del ckpt
    torch.cuda.empty_cache()

    cfg = TriggerConfig(
        num_samples=cli.num_samples,
        action_horizon=cli.action_horizon,
        sigma_metric=cli.sigma_metric,
        tau_sigma=None,
        stall_window=cli.stall_window,
        stall_min_progress_m=cli.stall_min_progress_m,
        use_stall=True,
    )
    sampler = FlowProbeSampler(
        policy,
        stats["action_mean"],
        stats["action_std"],
        num_samples=cfg.num_samples,
        use_fp16=bool(getattr(args, "use_fp16", True)),
    )

    pose_name = os.path.splitext(os.path.basename(cli.test_poses_file))[0]
    print(
        f"calibrating: ckpt={ckpt_path} epoch={epoch} levels={cli.levels} "
        f"num_seeds={cli.num_seeds} M={cfg.num_samples} K={cfg.action_horizon} "
        f"metric={cfg.sigma_metric}"
    )

    all_episodes: List[Dict[str, Any]] = []
    all_replans: List[Dict[str, Any]] = []
    t0 = time.time()
    for level in cli.levels:
        for seed in range(cli.seed_start, cli.seed_start + cli.num_seeds):
            result = evaluator.evaluate_with_trigger(
                policy,
                sampler,
                cfg,
                level=level,
                seed=seed,
                noise_master_seed=cli.noise_seed,
                pose_name=pose_name,
                execute_sample=cli.execute_sample,
                max_steps=cli.eval_max_steps,
            )
            all_episodes.append(result["episode"])
            all_replans.extend(result["replans"])
            print(
                f"[{level} seed {seed}] success={result['episode']['success']} "
                f"steps={result['episode']['steps']} "
                f"max_sigma={result['episode']['max_sigma']} "
                f"stall={result['episode']['stall_triggered']}"
            )

    # ------------------------------------------------------------------ #
    # Calibrate tau at episode level (max sigma per episode).
    # ------------------------------------------------------------------ #
    ep_sigmas = [e["max_sigma"] for e in all_episodes]
    ep_labels = [0 if e["success"] else 1 for e in all_episodes]
    keep = [i for i, s in enumerate(ep_sigmas) if s is not None]
    ep_sigmas_k = [ep_sigmas[i] for i in keep]
    ep_labels_k = [ep_labels[i] for i in keep]
    if ep_sigmas_k:
        episode_level = select_threshold(ep_sigmas_k, ep_labels_k)
    else:
        episode_level = {
            "tau": None,
            "provisional": True,
            "reason": "no_replans_after_warmup",
            "n_pos": 0,
            "n_neg": 0,
        }

    # Replan-level calibration is a diagnostic only (labels are episode-level).
    replan_sigmas = [r["sigma_metric_value"] for r in all_replans]
    replan_labels = []
    ep_label_by_key = {(e["level"], e["seed"]): (0 if e["success"] else 1) for e in all_episodes}
    for r in all_replans:
        replan_labels.append(ep_label_by_key[(r["level"], r["seed"])])
    warm = [
        i
        for i, r in enumerate(all_replans)
        if r["step_before"] >= cfg.warmup_steps
    ]
    if warm:
        replan_level = select_threshold(
            [replan_sigmas[i] for i in warm], [replan_labels[i] for i in warm]
        )
    else:
        replan_level = {"tau": None, "provisional": True, "reason": "no_replans"}

    tau = episode_level.get("tau")
    if tau is not None:
        overall_intervention_rate = float(
            np.mean([s > tau for s in ep_sigmas_k])
        )
        replan_intervention_rate = float(
            np.mean(
                [
                    all_replans[i]["sigma_metric_value"] > tau
                    for i in warm
                ]
            )
        ) if warm else None
    else:
        overall_intervention_rate = None
        replan_intervention_rate = None

    per_level: Dict[str, Any] = {}
    for level in cli.levels:
        eps = [e for e in all_episodes if e["level"] == level]
        succ = sum(e["success"] for e in eps)
        low, high = wilson_interval(succ, len(eps)) if eps else (0.0, 0.0)
        sig = [e["max_sigma"] for e in eps if e["max_sigma"] is not None]
        per_level[level] = {
            "num_episodes": len(eps),
            "num_success": succ,
            "success_rate": succ / len(eps) if eps else None,
            "wilson_95": [low, high],
            "sigma_mean": float(np.mean(sig)) if sig else None,
            "sigma_p90": float(np.percentile(sig, 90)) if sig else None,
            "stall_rate": float(np.mean([e["stall_triggered"] for e in eps]))
            if eps
            else None,
        }

    recommended = {
        "num_samples": cfg.num_samples,
        "action_horizon": cfg.action_horizon,
        "sigma_metric": cfg.sigma_metric,
        "tau_sigma": tau,
        "stall_window": cfg.stall_window,
        "stall_min_progress_m": cfg.stall_min_progress_m,
        "use_stall": cfg.use_stall,
        "warmup_steps": cfg.warmup_steps,
        "cooldown_steps": cfg.cooldown_steps,
        "provisional": bool(episode_level.get("provisional", True)),
    }

    checkout = {
        "path": str(ckpt_path),
        "epoch": epoch,
        "size": ckpt_path.stat().st_size,
    }
    calibration = {
        "schema_version": 1,
        "generated_at": _now(),
        "hostname": os.uname().nodename,
        "checkpoint": checkout,
        "levels": list(cli.levels),
        "num_seeds": cli.num_seeds,
        "seed_start": cli.seed_start,
        "noise_seed": cli.noise_seed,
        "pose_name": pose_name,
        "execute_sample": cli.execute_sample,
        "trigger_config": cfg.to_dict(),
        "episode_level": episode_level,
        "replan_level": replan_level,
        "per_level": per_level,
        "intervention_rate_at_tau": {
            "episode": overall_intervention_rate,
            "replan": replan_intervention_rate,
        },
        "recommended_trigger_config": recommended,
        "num_episodes": len(all_episodes),
        "num_replans": len(all_replans),
        "elapsed_sec": time.time() - t0,
        "args": vars(cli),
    }

    with open(out_dir / "episodes.jsonl", "w", encoding="utf-8") as f:
        for e in all_episodes:
            f.write(json.dumps(e, default=_json_default) + "\n")
    with open(out_dir / "replans.jsonl", "w", encoding="utf-8") as f:
        for r in all_replans:
            f.write(json.dumps(r, default=_json_default) + "\n")
    _write_json_atomic(out_dir / "trigger_calibration.json", calibration)
    _write_json_atomic(out_dir / "run_config.json", calibration)

    # Small CSV for quick inspection.
    with open(out_dir / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "level",
                "seed",
                "success",
                "steps",
                "replans",
                "max_sigma",
                "mean_sigma",
                "stall_triggered",
                "wall_time_s",
            ],
        )
        writer.writeheader()
        for e in all_episodes:
            writer.writerow(e)

    print(
        f"\nCalibration done: tau={tau} provisional="
        f"{episode_level.get('provisional')} J={episode_level.get('j_stat')} "
        f"AUC={episode_level.get('auc')}"
    )
    print(f"per-level: {json.dumps(per_level, default=_json_default)}")
    print(f"results -> {out_dir}")

    try:
        env.close()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
