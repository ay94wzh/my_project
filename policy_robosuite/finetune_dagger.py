"""Fine-tune SmolVLA on original demos + DAgger corrections.

- loads only ``model_state_dict`` from the base checkpoint;
- freezes the VLM (``train_expert_only=True``) and trains the action expert
  with a fresh AdamW (lr 1e-5 by default); ``--freeze_frontend`` additionally
  fixes the Plücker encoder/output projection/vision fusion so the frozen
  VLM's visual-token distribution cannot drift;
- ``mode=dagger`` mixes the original dataset 50/50 (by item) with DAgger
  segments whose noisy camera geometry is stored in the buffer;
- ``mode=pose_jitter`` is the offline Baseline 2 (L2 pose noise on Plücker);
- writes an eval-compatible checkpoint directory (``final.pth`` +
  ``config.json`` + ``dataset_stats.json``).

No modifications are made to ``train.py`` / ``models/smolvla.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from dagger_dataset import (
    MixedEpisodicDataset,
    build_datasets,
    stats_to_numpy,
)
from eval_noisy_pose import _build_env, _load_json
from finetune_utils import (
    assert_vlm_frozen,
    freeze_frontend,
    load_model_state,
    save_finetune_checkpoint,
    trainable_parameters,
)
from models.smolvla import SmolVLAPolicyWrapper
from utils import cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune SmolVLA on original + DAgger data"
    )
    parser.add_argument("--init_ckpt", required=True)
    parser.add_argument("--config_json", default=None)
    parser.add_argument("--stats_json", default=None)
    parser.add_argument("--original_dataset", required=True)
    parser.add_argument(
        "--dagger_buffers", nargs="*", default=[], help="cumulative buffer HDF5s"
    )
    parser.add_argument("--mode", choices=["dagger", "pose_jitter"], default="dagger")
    parser.add_argument("--pose_jitter_level", default="L2")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--num_steps",
        "--steps",
        dest="num_steps",
        type=int,
        default=2500,
        help="optimizer steps (``--steps`` is an alias)",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument(
        "--freeze_frontend",
        action="store_true",
        help=(
            "freeze plucker_encoder/plucker_out_proj/vision_fusion_proj so the "
            "frozen VLM's visual-token distribution does not drift"
        ),
    )
    parser.add_argument("--mix_ratio", type=float, default=0.5)
    parser.add_argument(
        "--orig_ratio",
        type=float,
        default=None,
        help="fraction of original data; overrides mix_ratio as 1 - orig_ratio",
    )
    parser.add_argument("--transform", default=None)
    parser.add_argument("--num_original_episodes", type=int, default=200)
    parser.add_argument("--max_first_delta_pos_m", type=float, default=None)
    parser.add_argument(
        "--max_action_z",
        type=float,
        default=None,
        help="clip normalized DAgger actions to [-Z, Z] (outlier guard)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--wandb_project", default="test")
    parser.add_argument("--wandb_mode", choices=["online", "disabled"], default="online")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def _build_finetune_args(cli: argparse.Namespace) -> SimpleNamespace:
    ckpt_path = Path(cli.init_ckpt).expanduser().resolve()
    if not ckpt_path.exists():
        raise SystemExit(f"checkpoint not found: {ckpt_path}")
    ckpt_dir = ckpt_path.parent
    config_path = (
        Path(cli.config_json) if cli.config_json else ckpt_dir / "config.json"
    )
    stats_path = (
        Path(cli.stats_json) if cli.stats_json else ckpt_dir / "dataset_stats.json"
    )
    if not config_path.exists():
        raise SystemExit(f"config not found: {config_path}")
    if not stats_path.exists():
        raise SystemExit(f"stats not found: {stats_path}")
    config = _load_json(config_path)
    args = SimpleNamespace(**config)

    args.dataset_path = str(Path(cli.original_dataset).expanduser().resolve())
    if not Path(args.dataset_path).exists():
        raise SystemExit(f"original dataset not found: {args.dataset_path}")
    args.ckpt_dir = str(Path(cli.output_dir).expanduser().resolve())
    args.num_episodes = int(cli.num_original_episodes)
    args.batch_size = int(cli.batch_size)
    args.grad_accum_steps = int(cli.grad_accum_steps)
    args.lr = float(cli.lr)
    args.weight_decay = float(cli.weight_decay)
    args.seed = int(cli.seed)
    args.transform = cli.transform or getattr(args, "transform", "crop")
    args.train_poses_file = getattr(args, "train_poses_file", "train_cameras.json")
    args.pose_jitter_level = cli.pose_jitter_level
    args.freeze_frontend = bool(cli.freeze_frontend)
    args.train_expert_only = True
    args.freeze_vision_encoder = True
    args.use_fp16 = True
    args.default_cam = False
    args.original = False
    args.action_dim = 8 if "joint" in args.dataset_path else 7
    args.obs_dim = int(getattr(args, "obs_dim", 7))
    args.num_side_cam = int(getattr(args, "num_side_cam", 1))
    args.chunk_size = int(getattr(args, "chunk_size", 30))
    args.use_plucker = bool(getattr(args, "use_plucker", True))
    args.use_cam_pose = bool(getattr(args, "use_cam_pose", False))
    args.prob_drop_proprio = float(getattr(args, "prob_drop_proprio", 1.0))
    if not args.use_plucker:
        raise SystemExit("checkpoint config has use_plucker=False")
    if not hasattr(args, "camera_poses_dir") or not Path(
        str(args.camera_poses_dir)
    ).exists():
        args.camera_poses_dir = str(REPO_ROOT / "policy_robosuite" / "camera_poses")
    return args, stats_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = _parse_args(argv)
    if cli.orig_ratio is not None:
        if not 0.0 <= float(cli.orig_ratio) <= 1.0:
            raise SystemExit("--orig_ratio must be in [0,1]")
        cli.mix_ratio = 1.0 - float(cli.orig_ratio)
    if cli.smoke:
        cli.num_steps = min(cli.num_steps, 2)
        cli.batch_size = min(cli.batch_size, 2)
        cli.grad_accum_steps = 1
        cli.num_original_episodes = min(cli.num_original_episodes, 2)
        cli.save_every = 1
        cli.wandb_mode = "disabled"

    args, stats_path = _build_finetune_args(cli)
    stats = _load_json(stats_path)
    norm_stats = stats_to_numpy(stats)
    ckpt = Path(cli.init_ckpt).expanduser().resolve()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(cli.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env, action_space, gl = _build_env(args)
    dataset = build_datasets(
        args,
        norm_stats,
        env,
        cli.dagger_buffers,
        mode=cli.mode,
        mix_ratio=cli.mix_ratio,
        seed=args.seed,
        max_first_delta_pos_m=cli.max_first_delta_pos_m,
        max_action_z=cli.max_action_z,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    policy = SmolVLAPolicyWrapper(args).cuda()
    load_model_state(policy, ckpt)
    policy.train()
    freeze_info = {}
    if cli.freeze_frontend:
        freeze_info.update(freeze_frontend(policy))
    freeze_info.update(assert_vlm_frozen(policy))
    print(f"trainable parameter summary: {freeze_info}")
    print(f"dataset type={type(dataset).__name__} len={len(dataset)}")

    params = trainable_parameters(policy)
    optimizer = torch.optim.AdamW(
        params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.weight_decay
    )
    total_steps = int(cli.num_steps)
    warmup = max(1, int(0.10 * total_steps))
    scheduler = cosine_schedule_with_warmup(optimizer, warmup, total_steps)

    wandb = None
    if cli.wandb_mode != "disabled":
        import wandb as _wandb

        wandb = _wandb
        wandb.init(
            project=cli.wandb_project,
            name=cli.run_name or f"{cli.mode}_round_{Path(out_dir).name}",
            config={k: v for k, v in vars(args).items() if not k.startswith("_")},
        )
    else:
        try:
            import wandb as _wandb

            wandb = _wandb
            wandb.init(mode="disabled", project=cli.wandb_project)
        except Exception:
            wandb = None

    config_for_eval = {
        k: v for k, v in vars(args).items() if not k.startswith("_")
    }
    data_iter = iter(loader)
    start_time = time.time()
    last_loss: Optional[float] = None
    try:
        for step in range(1, total_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(args.grad_accum_steps):
                try:
                    data = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    data = next(data_iter)
                with torch.autocast("cuda", dtype=torch.bfloat16) if args.use_fp16 else nullcontext():
                    out = policy(data)
                    loss = out["loss"]
                (loss / args.grad_accum_steps).backward()
                accum_loss += float(loss.detach().item()) / args.grad_accum_steps

            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            last_loss = accum_loss
            lr_now = optimizer.param_groups[0]["lr"]
            if wandb is not None:
                wandb.log({"train_loss": accum_loss, "lr": lr_now}, step=step)
            if step % 50 == 0 or step == 1:
                print(
                    f"[finetune] step {step}/{total_steps} loss={accum_loss:.5f} "
                    f"lr={lr_now:.3e} elapsed={time.time() - start_time:.0f}s"
                )
            if step % cli.save_every == 0 and step != total_steps:
                save_finetune_checkpoint(
                    out_dir,
                    policy,
                    step,
                    last_loss,
                    config_for_eval,
                    stats,
                    filename=f"step_{step}.pth",
                )

        save_finetune_checkpoint(
            out_dir, policy, total_steps, last_loss, config_for_eval, stats
        )
        print(
            f"[finetune] done: {total_steps} steps, loss={last_loss}, "
            f"checkpoint -> {out_dir / 'final.pth'}"
        )
    finally:
        try:
            if wandb is not None:
                wandb.finish()
        except Exception:
            pass
        try:
            if isinstance(dataset, MixedEpisodicDataset):
                dataset.close()
            else:
                if getattr(dataset, "env", None) is not None:
                    dataset.env = None
                env.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
