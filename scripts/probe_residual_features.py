#!/usr/bin/env python
"""T4: linear probe of frozen SmolVLA features for the Lift residual state.

Rolls out the frozen base policy under L2/L3 camera-pose noise on the
**training** camera windows (no test leakage), and at every environment step
records ``y_t = p_obj - p_eef`` together with two frozen representations:

* ``z_multimodal``: mean-pooled post-VLM / pre-action-expert hidden states.
* ``z_vision_raw``: mean-pooled SigLIP vision features *before* Plücker fusion.

A ridge regressor is fit on an 80/20 episode split; test R² and MAE (cm) decide
which representation ``residual_sac.py`` should consume.

Run on the GPU server, e.g.::

    CUDA_VISIBLE_DEVICES=0 python scripts/probe_residual_features.py \
        --ckpt <data_root>/table1_smolvla_lift_with_conditioning_seed_0/epoch_30000.pth \
        --output <data_root>/results/gate3/feature_probe.json
"""

from __future__ import annotations

import argparse
import os
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "policy_robosuite"))

from dagger_loop import build_inputs, choose_train_pose  # noqa: E402
from eval_noisy_pose import (  # noqa: E402
    NoisyPoseEvaluator,
    _build_env,
    _build_eval_args,
    _load_json,
    _load_policy,
)
from pose_noise import derive_flow_seed  # noqa: E402

EEF_SITE_NAME = "gripper0_right_grip_site"
DATA_ROOT = Path(os.environ.get("CAM_POSE_DATA_ROOT", "."))
DEFAULT_CKPT = str(
    DATA_ROOT
    / "table1_smolvla_lift_with_conditioning_seed_0"
    / "epoch_30000.pth"
)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--config_json", default=None)
    parser.add_argument("--stats_json", default=None)
    parser.add_argument("--camera_poses_dir", default=None)
    parser.add_argument("--output", default=str(DATA_ROOT / "results" / "gate3" / "feature_probe.json"))
    parser.add_argument("--levels", nargs="+", default=["L2", "L3"])
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--max_ep_steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise_seed", type=int, default=0)
    parser.add_argument("--ridge_alpha", type=float, default=1.0)
    parser.add_argument("--test_fraction", type=float, default=0.2)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def _build_context(cli: argparse.Namespace):
    ckpt_path = Path(cli.ckpt).expanduser().resolve()
    if not ckpt_path.exists():
        raise SystemExit(f"checkpoint not found: {ckpt_path}")
    ckpt_dir = ckpt_path.parent
    config_path = Path(cli.config_json) if cli.config_json else ckpt_dir / "config.json"
    stats_path = Path(cli.stats_json) if cli.stats_json else ckpt_dir / "dataset_stats.json"
    config = _load_json(config_path)

    gate1_cli = SimpleNamespace(
        ckpt=str(ckpt_path),
        config_json=str(config_path),
        stats_json=str(stats_path),
        dataset_path=None,
        camera_poses_dir=cli.camera_poses_dir,
        test_poses_file="test_cameras.json",
        eval_max_steps=cli.max_ep_steps,
        eval_save_n_video=0,
    )
    args = _build_eval_args(config, gate1_cli)
    args.noise_seed = int(cli.noise_seed)
    args.num_episodes = int(getattr(args, "num_episodes", 200))
    args.m = int(getattr(args, "m", 1))
    args.n = int(getattr(args, "n", 3))
    args.prob_drop_proprio = 1.0  # visual probe: never leak proprio
    args.eval_max_steps = int(
        cli.max_ep_steps
        if cli.max_ep_steps is not None
        else getattr(args, "eval_max_steps", 150)
    )
    env, action_space, _ = _build_env(args)
    evaluator = NoisyPoseEvaluator(
        env=env, norm_stats=_load_json(stats_path), dataset_path=args.dataset_path, args=args
    )
    policy, _ = _load_policy(args, ckpt_path)
    policy.eval()
    return args, evaluator, policy, ckpt_path, stats_path


def _extract_features(
    policy, data: Dict[str, torch.Tensor], use_fp16: bool = True
):
    """Return (z_multimodal[1,D1], z_vision_raw[1,D2]) for one observation."""
    sp = policy.policy
    batch = policy._make_batch(data)
    images, img_masks = sp.prepare_images(batch)
    state = sp.prepare_state(batch)
    lang_tokens, lang_masks = sp.prepare_language(batch)
    model = sp.model
    vlm = model.vlm_with_expert
    vm = vlm.get_vlm_model()

    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if use_fp16
        else nullcontext()
    )
    with torch.no_grad(), autocast_ctx:
        # Raw SigLIP features before Plücker fusion (mirror embed_image).
        # ``prepare_images`` keeps the 9-channel RGB+Plücker tensor; SigLIP
        # expects RGB only, exactly as ``embed_image`` splits it.
        rgb = images[0][:, :3]
        rgb_512 = F.interpolate(
            rgb, size=(512, 512), mode="bilinear", align_corners=False
        )
        vision_dtype = next(vm.vision_model.parameters()).dtype
        vis = vm.vision_model(
            pixel_values=rgb_512.to(dtype=vision_dtype),
            patch_attention_mask=None,
        ).last_hidden_state
        z_raw = vis.mean(dim=1).float()

        # Post-VLM / pre-action-expert feature: run the VLM path on the prefix.
        prefix_embs, prefix_pad_masks, _ = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        bsize, seq_len = prefix_pad_masks.shape
        causal = torch.tril(
            torch.ones(
                (seq_len, seq_len), dtype=torch.bool, device=prefix_pad_masks.device
            )
        )
        att = causal[None, :, :].expand(bsize, -1, -1)
        att = att & (
            prefix_pad_masks[:, None, :] & prefix_pad_masks[:, :, None]
        )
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
        z_mm = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

    return z_mm.detach().cpu().numpy()[0], z_raw.detach().cpu().numpy()[0]


def _predict_chunk(policy, data, args, flow_seed: int):
    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if bool(getattr(args, "use_fp16", True))
        else nullcontext()
    )
    with torch.no_grad(), autocast_ctx:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(int(flow_seed))
            torch.cuda.manual_seed_all(int(flow_seed))
            chunk = policy(data)
    return chunk[0].float().cpu().numpy()


def _relative_target(env) -> np.ndarray:
    site_id = env.sim.model.site_name2id(EEF_SITE_NAME)
    eef = np.asarray(env.sim.data.site_xpos[site_id], dtype=np.float64).copy()
    obj = np.asarray(env.sim.data.body_xpos[env.cube_body_id], dtype=np.float64).copy()
    return obj - eef


def _ridge_metrics(
    X: np.ndarray,
    Y: np.ndarray,
    episodes: np.ndarray,
    *,
    alpha: float,
    test_fraction: float,
    seed: int,
) -> Dict[str, Any]:
    unique = np.unique(episodes)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_test = max(1, int(round(test_fraction * len(unique))))
    if len(unique) - n_test < 1:
        n_test = max(0, len(unique) - 1)
    test_eps = set(unique[:n_test].tolist())
    test_mask = np.array([int(e) in test_eps for e in episodes])
    train_mask = ~test_mask
    if train_mask.sum() == 0 or test_mask.sum() == 0:
        raise RuntimeError("not enough episodes for a train/test split")

    Xtr, Ytr = X[train_mask], Y[train_mask]
    Xte, Yte = X[test_mask], Y[test_mask]
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0) + 1e-8
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    y_mean = Ytr.mean(axis=0)
    Yc = Ytr - y_mean
    gram = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1])
    weights = np.linalg.solve(gram, Xtr.T @ Yc)
    pred = Xte @ weights + y_mean

    ss_res = float(np.sum((pred - Yte) ** 2))
    ss_tot = float(np.sum((Yte - y_mean) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    per_dim = []
    for dim in range(Y.shape[1]):
        denom = float(np.sum((Yte[:, dim] - y_mean[dim]) ** 2))
        num = float(np.sum((pred[:, dim] - Yte[:, dim]) ** 2))
        per_dim.append(1.0 - num / max(denom, 1e-12))
    mae_m = float(np.mean(np.abs(pred - Yte)))
    return {
        "r2": float(r2),
        "r2_per_dim": [float(v) for v in per_dim],
        "mae_m": mae_m,
        "mae_cm": mae_m * 100.0,
        "num_train": int(train_mask.sum()),
        "num_test": int(test_mask.sum()),
        "num_train_episodes": int(len(unique) - n_test),
        "num_test_episodes": int(n_test),
    }


def main(argv: Optional[List[str]] = None) -> int:
    cli = _parse_args(argv)
    if cli.smoke:
        cli.max_steps = min(cli.max_steps, 60)
        cli.max_ep_steps = cli.max_ep_steps or 30

    args, evaluator, policy, ckpt_path, stats_path = _build_context(cli)
    env = evaluator.env
    stats = _load_json(stats_path)
    action_mean = np.asarray(stats["action_mean"], dtype=np.float64).reshape(-1)
    action_std = np.asarray(stats["action_std"], dtype=np.float64).reshape(-1)

    pose_path = Path(args.camera_poses_dir) / "train_cameras.json"
    with open(pose_path, "r", encoding="utf-8") as f:
        train_poses = json.load(f)["poses"]

    rng = np.random.default_rng(int(cli.seed))
    chunk_size = int(getattr(args, "chunk_size", 30))
    max_steps = int(cli.max_steps)
    max_ep_steps = int(args.eval_max_steps)

    feats_mm: List[np.ndarray] = []
    feats_raw: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    episode_ids: List[int] = []
    levels_log: List[str] = []

    episode_seed = 0
    steps_done = 0
    start_time = time.time()
    while steps_done < max_steps:
        level = cli.levels[episode_seed % len(cli.levels)]
        env.reset()
        if getattr(evaluator, "action_space", "eef_delta") in ("eef_delta", "joint_delta"):
            env.set_init_action()
        pose_ctx = choose_train_pose(
            args=args,
            train_poses=train_poses,
            intrinsics=evaluator.intrinsics,
            level=level,
            episode_seed=episode_seed,
            noise_master_seed=int(cli.noise_seed),
            rng=rng,
        )
        evaluator._active_noise_samples = pose_ctx.samples
        data = build_inputs(evaluator, env, pose_ctx, evaluator.norm_stats, args)

        chunk = None
        chunk_idx = chunk_size
        step_in_ep = 0
        replan_idx = 0
        while step_in_ep < max_ep_steps and steps_done < max_steps:
            z_mm, z_raw = _extract_features(
                policy, data, bool(getattr(args, "use_fp16", True))
            )
            y = _relative_target(env)
            feats_mm.append(z_mm.astype(np.float32))
            feats_raw.append(z_raw.astype(np.float32))
            targets.append(y.astype(np.float32))
            episode_ids.append(episode_seed)
            levels_log.append(level)

            if chunk is None or chunk_idx >= chunk.shape[0]:
                flow_seed = derive_flow_seed(int(cli.noise_seed), episode_seed, replan_idx)
                chunk = _predict_chunk(policy, data, args, flow_seed)
                chunk = chunk * action_std[None, :] + action_mean[None, :]
                chunk_idx = 0
                replan_idx += 1

            action = chunk[chunk_idx]
            chunk_idx += 1
            _, reward, done, _ = env.step(action)
            step_in_ep += 1
            steps_done += 1
            if done or reward == 1:
                break
            data = build_inputs(evaluator, env, pose_ctx, evaluator.norm_stats, args)

        episode_seed += 1

    env.close()
    X_mm = np.stack(feats_mm)
    X_raw = np.stack(feats_raw)
    Y = np.stack(targets)
    episodes = np.asarray(episode_ids, dtype=np.int64)

    mm_metrics = _ridge_metrics(
        X_mm, Y, episodes,
        alpha=float(cli.ridge_alpha),
        test_fraction=float(cli.test_fraction),
        seed=int(cli.seed),
    )
    raw_metrics = _ridge_metrics(
        X_raw, Y, episodes,
        alpha=float(cli.ridge_alpha),
        test_fraction=float(cli.test_fraction),
        seed=int(cli.seed),
    )
    use_multimodal = bool(mm_metrics["r2"] >= 0.70 and mm_metrics["mae_cm"] <= 3.0)
    result = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(ckpt_path),
        "stats_json": str(stats_path),
        "levels": list(cli.levels),
        "num_steps": int(len(Y)),
        "num_episodes": int(len(np.unique(episodes))),
        "wall_time_s": float(time.time() - start_time),
        "features": {
            "z_multimodal": {"dim": int(X_mm.shape[1]), **mm_metrics},
            "z_vision_raw": {"dim": int(X_raw.shape[1]), **raw_metrics},
        },
        "decision": {
            "selected": "z_multimodal" if use_multimodal else "z_vision_raw",
            "rule": "z_multimodal if R2 >= 0.70 and MAE <= 3.0 cm else z_vision_raw",
        },
    }
    out_path = Path(cli.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["features"], indent=2))
    print(json.dumps(result["decision"], indent=2))
    print(f"feature probe -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
