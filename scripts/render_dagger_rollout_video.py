#!/usr/bin/env python
"""Render an annotated DAgger rollout video (autonomous vs expert takeover).

The script replays one ``dagger_loop.run_episode`` episode with the exact same
configuration as the v3 DAgger collection (level, seed, noise seed, tau,
stall window, expert step budget), captures the true-camera RGB frame before
every environment step, and writes an MP4 with:

* a green/red banner (``AUTONOMOUS`` vs ``EXPERT INTERVENTION``);
* a colored frame border for the current phase;
* a bottom timeline showing the whole episode and marking the current step
  (green = autonomous, red = expert takeover);
* a text line with the realized camera-pose perturbation (translation,
  rotation, focal scale) and the intervention count.

Example (round 1 uses the frozen base policy)::

    CUDA_VISIBLE_DEVICES=0 python scripts/render_dagger_rollout_video.py \
        --ckpt <data_root>/table1_smolvla_lift_with_conditioning_seed_0/epoch_30000.pth \
        --tau_json <data_root>/results/day3_trigger/trigger_calibration.json \
        --tau_source episode --level L3 --seed 9 \
        --output <data_root>/results/gate2/video_expert_rescue/round1_L3_seed9.mp4

The episode is deterministic given the same checkpoint/config/noise seed, so
the rendered rollout matches the corresponding entry in
``dagger_runs/*/round_*/rollout/summary.jsonl`` (the script asserts success and
at least one intervention by default).
"""

from __future__ import annotations

import argparse
import os
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "policy_robosuite"))

from dagger_buffer import DaggerBufferWriter, read_env_metadata  # noqa: E402
from dagger_loop import (  # noqa: E402
    _resolve_tau,
    choose_train_pose,
    run_episode,
)
from eval import to_mp4  # noqa: E402
from eval_noisy_pose import (  # noqa: E402
    NoisyPoseEvaluator,
    _build_env,
    _build_eval_args,
    _load_json,
    _load_policy,
)
from pose_noise import LEVELS, pose_noise_sample_to_record  # noqa: E402
from uncertainty_trigger import FlowProbeSampler, TriggerConfig  # noqa: E402

DEFAULT_TAU = str(
    Path(os.environ.get("CAM_POSE_DATA_ROOT", "."))
    / "results"
    / "day3_trigger"
    / "trigger_calibration.json"
)
IMAGE_SIZE = 512
BANNER_TOP = 84
BANNER_BOTTOM = 48
AUTONOMOUS_COLOR = (60, 200, 96)
EXPERT_COLOR = (232, 72, 72)
FINAL_COLOR = (200, 200, 200)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config_json", default=None)
    parser.add_argument("--stats_json", default=None)
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--camera_poses_dir", default=None)
    parser.add_argument("--train_poses_file", default="train_cameras.json")
    parser.add_argument("--tau_json", default=DEFAULT_TAU)
    parser.add_argument("--tau_source", choices=["replan", "episode"], default="episode")
    parser.add_argument("--tau_override", type=float, default=None)
    parser.add_argument("--level", choices=list(LEVELS), default="L3")
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--noise_seed", type=int, default=0)
    parser.add_argument("--expert_steps", type=int, default=32)
    parser.add_argument("--num_samples", type=int, default=4)
    parser.add_argument("--action_horizon", type=int, default=8)
    parser.add_argument("--execute_sample", type=int, default=0)
    parser.add_argument("--stall_window", type=int, default=20)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--min_interventions", type=int, default=1)
    parser.add_argument("--allow_failure", action="store_true")
    parser.add_argument("--output", required=True, help="output .mp4 path")
    parser.add_argument("--output_json", default=None)
    return parser.parse_args(argv)


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


class FrameRecorder:
    """Capture the true camera view before every environment step."""

    def __init__(self, evaluator: NoisyPoseEvaluator, pose_ctx) -> None:
        self.evaluator = evaluator
        self.pose_ctx = pose_ctx
        self.frames: List[np.ndarray] = []
        self.labels: List[str] = []
        self.metas: List[Dict[str, Any]] = []
        self._intervention_index = -1

    def __call__(self, label: str, meta: Dict[str, Any], env) -> None:
        per_cam = [
            self.evaluator._render_cam_image(pose) for pose in self.pose_ctx.T_true
        ]
        frame = (
            per_cam[0]
            if len(per_cam) == 1
            else np.concatenate(per_cam, axis=1)
        )
        meta = dict(meta)
        if label == "expert":
            starts_segment = (
                not self.labels
                or self.labels[-1] != "expert"
                or int(meta.get("expert_step", 0)) == 0
            )
            if starts_segment:
                self._intervention_index += 1
            meta["intervention_index"] = int(self._intervention_index)
        else:
            meta["intervention_index"] = -1
        self.frames.append(np.asarray(frame).copy())
        self.labels.append(str(label))
        self.metas.append(meta)


def _segments_from_labels(
    labels: Sequence[str], metas: Optional[Sequence[Dict[str, Any]]] = None
) -> List[Dict[str, Any]]:
    """Group frames into autonomous/expert/final runs.

    Expert runs also split on ``intervention_index`` so back-to-back takeovers
    (no autonomous step in between) remain visibly distinct.
    """
    segments: List[Dict[str, Any]] = []
    for index, label in enumerate(labels):
        phase = "expert" if label == "expert" else ("final" if label == "final" else "autonomous")
        intervention = (
            int(metas[index].get("intervention_index", -1))
            if metas is not None and index < len(metas)
            else -1
        )
        if (
            not segments
            or segments[-1]["phase"] != phase
            or segments[-1].get("intervention_index", -1) != intervention
        ):
            segments.append(
                {
                    "phase": phase,
                    "start": index,
                    "end": index,
                    "intervention_index": intervention,
                }
            )
        else:
            segments[-1]["end"] = index
    return segments


def _noise_text(level: str, sample) -> str:
    if sample is None:
        return f"{level} camera-pose noise"
    pos_cm = float(np.linalg.norm(np.asarray(sample.delta_translation_m))) * 100.0
    rot_deg = float(np.linalg.norm(np.asarray(sample.delta_rot_euler_xyz_deg)))
    focal = float(sample.focal_scale)
    return (
        f"{level} noise: dpos={pos_cm:.1f}cm  drot={rot_deg:.1f}deg  "
        f"focal x{focal:.3f}"
    )


def _annotate_frames(
    recorder: FrameRecorder,
    *,
    level: str,
    seed: int,
    noise_text: str,
    summary: Dict[str, Any],
) -> List[np.ndarray]:
    frames = recorder.frames
    labels = recorder.labels
    metas = recorder.metas
    total = len(frames)
    if total == 0:
        raise RuntimeError("no frames were recorded")

    width = IMAGE_SIZE
    height = BANNER_TOP + IMAGE_SIZE + BANNER_BOTTOM
    font_title = _font(25, bold=True)
    font_mid = _font(15)
    font_small = _font(13)
    all_segments = _segments_from_labels(labels, metas)
    segments = [s for s in all_segments if s["phase"] != "final"]
    total_interventions = sum(1 for s in segments if s["phase"] == "expert")
    current_intervention = 0

    annotated: List[np.ndarray] = []
    for index, (frame, label, meta) in enumerate(zip(frames, labels, metas)):
        canvas = Image.new("RGB", (width, height), (18, 18, 18))
        image = Image.fromarray(np.asarray(frame, dtype=np.uint8)).resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR
        )
        canvas.paste(image, (0, BANNER_TOP))
        draw = ImageDraw.Draw(canvas)

        if label == "expert":
            current_intervention = int(meta.get("intervention_index", 0)) + 1
            title = f"EXPERT INTERVENTION {current_intervention}/{total_interventions}"
            color = EXPERT_COLOR
            detail = (
                f"trigger: {meta.get('segment_reason', '?')}  |  "
                f"expert step {int(meta.get('expert_step', 0)) + 1}  |  "
                f"env step {meta.get('step', '?')}"
            )
        elif label == "final":
            success = bool(meta.get("success", False))
            title = "SUCCESS" if success else "EPISODE END"
            color = AUTONOMOUS_COLOR if success else FINAL_COLOR
            detail = (
                f"episode finished  |  env step {meta.get('step', '?')}  |  "
                f"interventions {summary.get('interventions', 0)}"
            )
        else:
            title = "AUTONOMOUS"
            color = AUTONOMOUS_COLOR
            detail = (
                f"replan {meta.get('replan_idx', 0)}  |  "
                f"chunk step {meta.get('chunk_index', 0)}  |  "
                f"env step {meta.get('step', '?')}"
            )

        draw.rectangle([0, 0, width, BANNER_TOP], fill=(12, 12, 12))
        draw.text((12, 8), title, font=font_title, fill=color)
        draw.text((12, 42), detail, font=font_mid, fill=(232, 232, 232))
        draw.text((12, 62), noise_text, font=font_small, fill=(168, 168, 168))
        draw.text((width - 110, 8), f"seed {seed}", font=font_mid, fill=(205, 205, 205))
        draw.rectangle(
            [0, BANNER_TOP, width - 1, BANNER_TOP + IMAGE_SIZE - 1],
            outline=color,
            width=5,
        )

        # Bottom timeline: one colored segment per autonomous/expert run.
        bar_y0 = BANNER_TOP + IMAGE_SIZE + 8
        bar_y1 = bar_y0 + 12
        inner_left, inner_right = 12, width - 12
        span = max(1, total)
        for segment in segments:
            x0 = inner_left + int(segment["start"] / span * (inner_right - inner_left))
            x1 = inner_left + int((segment["end"] + 1) / span * (inner_right - inner_left))
            seg_color = EXPERT_COLOR if segment["phase"] == "expert" else AUTONOMOUS_COLOR
            draw.rectangle([x0, bar_y0, max(x0 + 1, x1), bar_y1], fill=seg_color)
            if segment["phase"] == "expert" and segment is not segments[0]:
                # White separator so back-to-back takeovers stay distinguishable.
                draw.line([x0, bar_y0 - 2, x0, bar_y1 + 2], fill=(255, 255, 255), width=2)
        marker_x = inner_left + int(index / span * (inner_right - inner_left))
        draw.line([marker_x, bar_y0 - 3, marker_x, bar_y1 + 3], fill=(255, 255, 255), width=2)
        draw.text(
            (inner_left, bar_y1 + 6),
            "green = autonomous   red = expert takeover",
            font=font_small,
            fill=(160, 160, 160),
        )
        annotated.append(np.asarray(canvas))

    return annotated


def _build_context(cli: argparse.Namespace):
    ckpt_path = Path(cli.ckpt).expanduser().resolve()
    if not ckpt_path.exists():
        raise SystemExit(f"checkpoint not found: {ckpt_path}")
    config_path = Path(cli.config_json) if cli.config_json else ckpt_path.parent / "config.json"
    stats_path = Path(cli.stats_json) if cli.stats_json else ckpt_path.parent / "dataset_stats.json"
    config = _load_json(config_path)
    stats = _load_json(stats_path)

    gate1_cli = SimpleNamespace(
        ckpt=str(ckpt_path),
        config_json=str(config_path),
        stats_json=str(stats_path),
        dataset_path=cli.dataset_path,
        camera_poses_dir=cli.camera_poses_dir,
        test_poses_file="test_cameras.json",
        eval_max_steps=cli.max_steps,
        eval_save_n_video=0,
    )
    args = _build_eval_args(config, gate1_cli)
    args.noise_seed = int(cli.noise_seed)
    args.num_episodes = int(getattr(args, "num_episodes", 200))
    args.m = int(getattr(args, "m", 1))
    args.n = int(getattr(args, "n", 3))
    args.eval_max_steps = int(
        cli.max_steps
        if cli.max_steps is not None
        else getattr(args, "eval_max_steps", 150)
    )
    if not args.use_plucker:
        raise SystemExit("checkpoint config has use_plucker=False")
    if args.default_cam:
        raise SystemExit("rollout video requires default_cam=False")
    if torch.cuda.device_count() != 1:
        raise SystemExit(
            f"expected exactly 1 visible CUDA device, got {torch.cuda.device_count()}"
        )

    tau = None
    if cli.tau_json:
        calibration = _load_json(Path(cli.tau_json))
        tau, _tau_info = _resolve_tau(calibration, cli.tau_source, cli.tau_override)
        cfg_dict = (
            (calibration.get("recommended_trigger_config") if calibration else None)
            or (calibration.get("trigger_config") if calibration else None)
            or {}
        )
    else:
        calibration = {}
        cfg_dict = {}
    if cli.tau_override is not None:
        tau = float(cli.tau_override)
    if tau is None:
        raise SystemExit("no tau resolved; pass --tau_json or --tau_override")
    base_cfg = TriggerConfig.from_dict(cfg_dict)
    stall_window = (
        int(cli.stall_window)
        if cli.stall_window is not None
        else int(base_cfg.stall_window)
    )
    cfg = TriggerConfig(
        num_samples=int(cli.num_samples),
        action_horizon=int(cli.action_horizon),
        sigma_metric=base_cfg.sigma_metric,
        tau_sigma=tau,
        stall_window=stall_window,
        stall_min_progress_m=base_cfg.stall_min_progress_m,
        use_stall=base_cfg.use_stall,
        warmup_steps=base_cfg.warmup_steps,
        cooldown_steps=base_cfg.cooldown_steps,
    )
    return ckpt_path, config, stats, args, cfg


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = _parse_args(argv)
    ckpt_path, config, stats, args, cfg = _build_context(cli)

    np.random.seed(int(cli.noise_seed))
    random.seed(int(cli.noise_seed))
    torch.manual_seed(int(cli.noise_seed))
    torch.cuda.manual_seed_all(int(cli.noise_seed))

    env, _action_space, _gl = _build_env(args)
    evaluator = NoisyPoseEvaluator(
        env=env,
        norm_stats=stats,
        dataset_path=args.dataset_path,
        args=args,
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

    pos_rng = np.random.default_rng(
        [
            int(cli.noise_seed),
            int(cli.seed),
            int(LEVELS.index(cli.level)),
        ]
    )
    pose_ctx = choose_train_pose(
        args=args,
        train_poses=train_poses,
        intrinsics=evaluator.intrinsics,
        level=cli.level,
        episode_seed=int(cli.seed),
        noise_master_seed=int(cli.noise_seed),
        rng=pos_rng,
    )

    output = Path(cli.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    buffer_path = output.with_suffix(".buffer.hdf5")
    if buffer_path.exists():
        buffer_path.unlink()
    env_args, action_space_meta = read_env_metadata(Path(args.dataset_path))
    buffer = DaggerBufferWriter(
        buffer_path,
        env_args,
        action_space_meta,
        method="video",
        round_index=0,
        dataset_path=str(args.dataset_path),
    )

    recorder = FrameRecorder(evaluator, pose_ctx)
    summary = run_episode(
        env=env,
        evaluator=evaluator,
        policy=policy,
        sampler=sampler,
        cfg=cfg,
        method="uncertainty",
        level=cli.level,
        seed=int(cli.seed),
        pose_ctx=pose_ctx,
        norm_stats=evaluator.norm_stats,
        args=args,
        buffer=buffer,
        output_dir=output.parent,
        random_budget=None,
        random_prob=0.0,
        random_seed=0,
        max_steps=args.eval_max_steps,
        expert_steps=int(cli.expert_steps),
        execute_sample=int(cli.execute_sample),
        save_video=False,
        drop_takeover_prefix_steps=0,
        only_successful_episodes=False,
        on_frame=recorder,
    )
    buffer.close()
    if buffer_path.exists():
        buffer_path.unlink()

    print(
        f"rollout: success={summary['success']} steps={summary['steps']} "
        f"interventions={summary['interventions']} "
        f"expert_steps={summary['expert_steps']} "
        f"durations={summary['expert_durations']}"
    )
    if not summary["success"] and not cli.allow_failure:
        print("episode did not succeed; pass --allow_failure to render anyway")
        return 2
    if int(summary["interventions"]) < int(cli.min_interventions):
        print(
            f"episode has {summary['interventions']} interventions "
            f"(< {cli.min_interventions}); pick another seed"
        )
        return 2

    sample = pose_ctx.samples[0] if pose_ctx.samples else None
    noise_text = _noise_text(cli.level, sample)
    frames = _annotate_frames(
        recorder,
        level=cli.level,
        seed=int(cli.seed),
        noise_text=noise_text,
        summary=summary,
    )
    to_mp4(str(output), frames)
    print(f"video -> {output} ({len(frames)} frames)")

    segments = []
    for segment in _segments_from_labels(recorder.labels, recorder.metas):
        first = recorder.metas[segment["start"]]
        last = recorder.metas[segment["end"]]
        segments.append(
            {
                "phase": segment["phase"],
                "intervention_index": segment.get("intervention_index", -1),
                "start_frame": int(segment["start"]),
                "end_frame": int(segment["end"]),
                "start_step": int(first.get("step", -1)),
                "end_step": int(last.get("step", -1)),
                "reason": first.get("segment_reason"),
            }
        )
    output_json = (
        Path(cli.output_json)
        if cli.output_json
        else output.with_suffix(".json")
    )
    payload = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "video": str(output),
        "checkpoint": str(ckpt_path),
        "level": cli.level,
        "seed": int(cli.seed),
        "noise_seed": int(cli.noise_seed),
        "tau": cfg.tau_sigma,
        "tau_source": cli.tau_source,
        "trigger_config": cfg.to_dict(),
        "pose_indices": list(pose_ctx.pose_indices),
        "noise": pose_noise_sample_to_record(sample) if sample is not None else None,
        "summary": summary,
        "segments": segments,
    }
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"metadata -> {output_json}")
    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
