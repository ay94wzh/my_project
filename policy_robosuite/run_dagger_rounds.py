"""Orchestrate 3 rounds of DAgger data collection + fine-tuning + final eval.

Calls ``dagger_loop.py`` and ``finetune_dagger.py`` as subprocesses so each
stage gets a clean GPU/EGL context.  Rollouts each round use the policy from
the previous round, but every fine-tune is re-initialized from the original
base checkpoint and trained on the 50/50 mix of original data and the
cumulative correction buffer (standard DAgger aggregation).  This avoids
compounding front-end drift across rounds.

The random-trigger arm consumes per-episode intervention budgets from the
matching uncertainty round when ``--uncertainty_root`` is provided.

This script does not launch itself in tmux; use the remote shell wrappers.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORIGINAL_DATASET = str(
    REPO_ROOT / "policy_robosuite" / "demos" / "liftrand_eef_delta.hdf5"
)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _run(cmd: Sequence[str], *, dry_run: bool, env: Dict[str, str], log_path: Path) -> None:
    printable = " ".join(str(c) for c in cmd)
    print(f"[run_dagger_rounds] {printable}", flush=True)
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n[{_now()}] {printable}\n")
        log.flush()
        subprocess.run(
            list(cmd), cwd=str(REPO_ROOT), env=env, check=True,
            stdout=log, stderr=subprocess.STDOUT,
        )


def _make_random_budget(
    uncertainty_summary: Path, out_path: Path
) -> Optional[Path]:
    if not uncertainty_summary.exists():
        return None
    records: List[Dict[str, Any]] = []
    with open(uncertainty_summary, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                records.append(
                    {
                        "level": rec["level"],
                        "seed": int(rec["seed"]),
                        "interventions": int(rec["interventions"]),
                        "expert_steps": int(rec["expert_steps"]),
                    }
                )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"episodes": records}, f, indent=2)
    print(
        f"[run_dagger_rounds] random budget from {uncertainty_summary} -> {out_path} "
        f"({len(records)} episodes)"
    )
    return out_path


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3-round DAgger orchestrator")
    parser.add_argument("--method", choices=["uncertainty", "random"], required=True)
    parser.add_argument("--init_ckpt", required=True)
    parser.add_argument("--tau_json", required=True)
    parser.add_argument(
        "--tau_source",
        choices=["replan", "episode"],
        default="replan",
        help="calibration granularity that supplies the sigma threshold",
    )
    parser.add_argument("--original_dataset", default=DEFAULT_ORIGINAL_DATASET)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--levels", nargs="+", default=["L2", "L3"])
    parser.add_argument("--episodes_per_level", type=int, default=50)
    parser.add_argument("--expert_steps", type=int, default=32)
    parser.add_argument("--finetune_steps", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument(
        "--freeze_frontend",
        action="store_true",
        help="freeze the Plücker front-end + vision fusion during fine-tuning",
    )
    parser.add_argument("--mix_ratio", type=float, default=0.5)
    parser.add_argument(
        "--orig_ratio",
        type=float,
        default=None,
        help="fraction of original data; overrides mix_ratio as 1 - orig_ratio",
    )
    parser.add_argument(
        "--drop_takeover_prefix_steps",
        type=int,
        default=0,
        help="drop the first N frames of each expert segment",
    )
    parser.add_argument(
        "--only_successful_episodes",
        action="store_true",
        help="keep correction segments only from ultimately successful episodes",
    )
    parser.add_argument(
        "--stall_window",
        type=int,
        default=None,
        help="override the progress-stall window (steps)",
    )
    parser.add_argument(
        "--max_action_z",
        type=float,
        default=None,
        help="clip normalized DAgger actions to [-Z, Z] (outlier guard)",
    )
    parser.add_argument("--noise_seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb_project", default="test")
    parser.add_argument("--wandb_mode", choices=["online", "disabled"], default="online")
    parser.add_argument(
        "--uncertainty_root",
        default=None,
        help="root of the uncertainty arm (for random budget matching)",
    )
    parser.add_argument("--random_trigger_prob", type=float, default=0.0)
    parser.add_argument("--eval_num_seeds", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--skip_final_eval", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = _parse_args(argv)
    if cli.smoke:
        cli.rounds = 1
        cli.episodes_per_level = 1
        cli.finetune_steps = 2
        cli.batch_size = 2
        cli.grad_accum_steps = 1
        cli.levels = cli.levels[:1]
        cli.wandb_mode = "disabled"
    if cli.method == "random" and not cli.uncertainty_root:
        if cli.random_trigger_prob <= 0:
            raise SystemExit(
                "random arm needs --uncertainty_root (budget matching) or "
                "--random_trigger_prob > 0"
            )

    init_ckpt = Path(cli.init_ckpt).expanduser().resolve()
    if not init_ckpt.exists():
        raise SystemExit(f"init checkpoint not found: {init_ckpt}")
    tau_json = Path(cli.tau_json).expanduser().resolve()
    if not tau_json.exists():
        raise SystemExit(f"tau json not found: {tau_json}")
    original_dataset = Path(cli.original_dataset).expanduser().resolve()
    if not original_dataset.exists():
        raise SystemExit(f"original dataset not found: {original_dataset}")
    output_root = Path(cli.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    mix_ratio = float(cli.mix_ratio)
    if cli.orig_ratio is not None:
        if not 0.0 <= float(cli.orig_ratio) <= 1.0:
            raise SystemExit("--orig_ratio must be in [0,1]")
        mix_ratio = 1.0 - float(cli.orig_ratio)

    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PYOPENGL_PLATFORM", "egl")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("WANDB_MODE", "online" if cli.wandb_mode == "online" else "disabled")

    current_ckpt = init_ckpt
    state: Dict[str, Any] = {
        "method": cli.method,
        "started_at": _now(),
        "init_ckpt": str(init_ckpt),
        "tau_source": cli.tau_source,
        "mix_ratio": mix_ratio,
        "orig_ratio": (1.0 - mix_ratio),
        "drop_takeover_prefix_steps": int(cli.drop_takeover_prefix_steps),
        "only_successful_episodes": bool(cli.only_successful_episodes),
        "stall_window": cli.stall_window,
        "rounds": [],
    }
    buffer_path = output_root / "dagger_buffer.hdf5"

    try:
        for round_idx in range(1, cli.rounds + 1):
            round_dir = output_root / f"round_{round_idx}"
            ckpt_dir = round_dir / "ckpt"
            final_ckpt = ckpt_dir / "final.pth"
            rollout_dir = round_dir / "rollout"
            round_dir.mkdir(parents=True, exist_ok=True)

            if cli.resume and final_ckpt.exists():
                print(f"[run_dagger_rounds] round {round_idx}: resume -> {final_ckpt}")
                current_ckpt = final_ckpt
                state["rounds"].append(
                    {"round": round_idx, "resumed": True, "ckpt": str(final_ckpt)}
                )
                continue

            budget_path: Optional[Path] = None
            if cli.method == "random" and cli.uncertainty_root:
                budget_path = _make_random_budget(
                    Path(cli.uncertainty_root)
                    / f"round_{round_idx}"
                    / "rollout"
                    / "summary.jsonl",
                    round_dir / "random_budget.json",
                )
                if budget_path is None and cli.random_trigger_prob <= 0:
                    raise SystemExit(
                        f"missing uncertainty summary for round {round_idx}: "
                        f"{Path(cli.uncertainty_root) / f'round_{round_idx}'}"
                    )

            rollout_cmd = [
                sys.executable,
                "policy_robosuite/dagger_loop.py",
                "--ckpt", str(current_ckpt),
                "--tau_json", str(tau_json),
                "--tau_source", cli.tau_source,
                "--method", cli.method,
                "--levels", *cli.levels,
                "--num_seeds", str(cli.episodes_per_level),
                "--noise_seed", str(cli.noise_seed),
                "--buffer_path", str(buffer_path),
                "--output_dir", str(rollout_dir),
                "--round", str(round_idx),
                "--expert_steps", str(cli.expert_steps),
                "--drop_takeover_prefix_steps",
                str(cli.drop_takeover_prefix_steps),
            ]
            if cli.only_successful_episodes:
                rollout_cmd.append("--only_successful_episodes")
            if cli.stall_window is not None:
                rollout_cmd += ["--stall_window", str(cli.stall_window)]
            if cli.resume:
                rollout_cmd.append("--resume")
            if cli.smoke:
                rollout_cmd.append("--smoke")
            if budget_path is not None:
                rollout_cmd += ["--budget_from", str(budget_path)]
            elif cli.method == "random":
                rollout_cmd += ["--random_trigger_prob", str(cli.random_trigger_prob)]
            _run(
                rollout_cmd,
                dry_run=cli.dry_run,
                env=env,
                log_path=round_dir / "rollout.log",
            )

            # Standard DAgger aggregation: every round re-fits from the same
            # base checkpoint on the cumulative correction buffer.  Chaining
            # fine-tunes on top of each other compounds front-end drift.
            if cli.orig_ratio is not None:
                mix_args = ["--orig_ratio", str(cli.orig_ratio)]
            else:
                mix_args = ["--mix_ratio", str(mix_ratio)]
            finetune_cmd = [
                sys.executable,
                "policy_robosuite/finetune_dagger.py",
                "--init_ckpt", str(init_ckpt),
                "--original_dataset", str(original_dataset),
                "--dagger_buffers", str(buffer_path),
                "--mode", "dagger",
                "--output_dir", str(ckpt_dir),
                "--steps", str(cli.finetune_steps),
                "--batch_size", str(cli.batch_size),
                "--grad_accum_steps", str(cli.grad_accum_steps),
                "--lr", str(cli.lr),
                "--weight_decay", str(cli.weight_decay),
                *mix_args,
                "--seed", str(cli.seed),
            ]
            if cli.max_action_z is not None:
                finetune_cmd += ["--max_action_z", str(cli.max_action_z)]
            finetune_cmd += [
                "--wandb_project", cli.wandb_project,
                "--wandb_mode", cli.wandb_mode,
                "--run_name", f"dagger_{cli.method}_round{round_idx}",
            ]
            if cli.freeze_frontend:
                finetune_cmd.append("--freeze_frontend")
            if cli.smoke:
                finetune_cmd.append("--smoke")
            _run(
                finetune_cmd,
                dry_run=cli.dry_run,
                env=env,
                log_path=round_dir / "finetune.log",
            )
            current_ckpt = final_ckpt
            state["rounds"].append(
                {
                    "round": round_idx,
                    "ckpt": str(final_ckpt),
                    "finetune_init_ckpt": str(init_ckpt),
                    "buffer": str(buffer_path),
                    "budget_from": str(budget_path) if budget_path else None,
                }
            )
            with open(output_root / "run_state.json", "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)

        if not cli.skip_final_eval and not cli.smoke:
            eval_dir = output_root / "final_eval"
            eval_cmd = [
                sys.executable,
                "policy_robosuite/eval_noisy_pose.py",
                "--ckpt", str(current_ckpt),
                "--levels", "L0", "L1", "L2", "L3",
                "--num_seeds", str(cli.eval_num_seeds),
                "--seed_start", "0",
                "--noise_seed", "0",
                "--output_dir", str(eval_dir),
                "--fresh",
            ]
            _run(eval_cmd, dry_run=cli.dry_run, env=env, log_path=output_root / "final_eval.log")

        state["finished_at"] = _now()
        state["final_ckpt"] = str(current_ckpt)
        with open(output_root / "run_state.json", "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        if not cli.dry_run:
            (output_root / "gate2.done").write_text(
                f"done_at={_now()}\nmethod={cli.method}\nfinal_ckpt={current_ckpt}\n",
                encoding="utf-8",
            )
        print(f"[run_dagger_rounds] done: {output_root}")
        return 0
    except Exception as exc:
        if not cli.dry_run:
            (output_root / "gate2.failed").write_text(
                f"failed_at={_now()}\nmethod={cli.method}\nerror={exc!r}\n",
                encoding="utf-8",
            )
        raise


if __name__ == "__main__":
    sys.exit(main())
