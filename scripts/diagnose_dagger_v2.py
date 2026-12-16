#!/usr/bin/env python
"""CPU-only forensics for the DAgger v2 uncertainty / random buffers.

Metrics produced per arm (``uncertainty_v2`` / ``random_v2``):

* normalized-action tails (p95 / p99 / max of per-frame ``max_j |z_j|``);
* fraction of all ``|z| > 5`` frames that occur in the first 3 frames of an
  expert takeover, plus the fraction of segments with such a prefix;
* intervention split by trigger reason (``sigma`` / ``stall`` / ``both`` /
  ``random``) with mean trigger step per reason;
* fraction of buffer segments coming from failed episodes.

The JSON also contains the two branching decisions used by ``T2``:
whether to mask/clip takeover prefixes and whether to shorten the stall
window.

Run on the training server (CPU only), e.g.::

    python scripts/diagnose_dagger_v2.py \
        --stats_json <data_root>/table1_smolvla_lift_with_conditioning_seed_0/dataset_stats.json \
        --uncertainty_root <data_root>/dagger_runs/uncertainty_v2 \
        --random_root <data_root>/dagger_runs/random_v2 \
        --output <data_root>/results/gate2/v2_forensics.json
"""

from __future__ import annotations

import argparse
import os
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "policy_robosuite"))

from dagger_buffer import DaggerBufferReader  # noqa: E402


def _load_stats(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        stats = json.load(f)
    mean = np.asarray(stats["action_mean"], dtype=np.float64).reshape(-1)
    std = np.asarray(stats["action_std"], dtype=np.float64).reshape(-1)
    std = np.where(np.abs(std) < 1e-8, 1.0, std)
    return mean, std


def _summary_stats(values: np.ndarray) -> Dict[str, float]:
    if values.size == 0:
        return {"p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def _read_rollout_summaries(root: Path) -> Dict[str, Any]:
    """Aggregate per-round ``rollout/summary.jsonl`` if present."""
    rounds: List[Dict[str, Any]] = []
    total_episodes = 0
    total_success = 0
    total_interventions = 0
    total_stall_triggers = 0
    for round_dir in sorted(root.glob("round_*")):
        path = round_dir / "rollout" / "summary.jsonl"
        if not path.exists():
            continue
        episodes = 0
        successes = 0
        interventions = 0
        stall_triggers = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                episodes += 1
                successes += int(bool(rec.get("success", False)))
                interventions += int(rec.get("interventions", 0))
                stall_triggers += int(rec.get("stall_triggers", 0))
        rounds.append(
            {
                "round": round_dir.name,
                "episodes": episodes,
                "success": successes,
                "interventions": interventions,
                "stall_triggers": stall_triggers,
            }
        )
        total_episodes += episodes
        total_success += successes
        total_interventions += interventions
        total_stall_triggers += stall_triggers
    return {
        "rounds": rounds,
        "total_episodes": total_episodes,
        "total_success": total_success,
        "success_rate": (total_success / total_episodes) if total_episodes else None,
        "total_interventions": total_interventions,
        "total_stall_triggers": total_stall_triggers,
    }


def _analyze_buffer(
    buffer_path: Path, mean: np.ndarray, std: np.ndarray
) -> Dict[str, Any]:
    reader = DaggerBufferReader(buffer_path)
    try:
        records = [reader.load(i) for i in range(len(reader))]
    finally:
        reader.close()

    absmax_chunks: List[np.ndarray] = []
    first3_hits = 0
    all_hits = 0
    segments_with_first3 = 0
    trigger_counts: Counter[str] = Counter()
    trigger_steps: Dict[str, List[float]] = defaultdict(list)
    failed_segments = 0
    per_level: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"segments": 0, "frames": 0, "failed_segments": 0}
    )

    num_dims = int(mean.shape[0])
    per_dim_counts_lt3 = np.zeros(num_dims, dtype=np.int64)
    per_dim_counts_ge3 = np.zeros(num_dims, dtype=np.int64)
    per_dim_max_lt3 = np.zeros(num_dims, dtype=np.float64)
    per_dim_max_ge3 = np.zeros(num_dims, dtype=np.float64)
    hit_frames_lt3 = 0
    hit_frames_ge3 = 0
    global_max = {"value": 0.0, "dim": -1, "frame_t": -1, "segment": -1}

    for seg_idx, record in enumerate(records):
        actions = np.asarray(record.actions, dtype=np.float64)
        z = (actions - mean[None, :]) / std[None, :]
        absmax = np.max(np.abs(z), axis=1)
        absmax_chunks.append(absmax)

        hits = absmax > 5.0
        all_hits += int(hits.sum())
        prefix_hits = int(hits[:3].sum())
        first3_hits += prefix_hits
        if prefix_hits > 0:
            segments_with_first3 += 1

        hit_indices = np.flatnonzero(hits)
        hit_frames_lt3 += int((hit_indices < 3).sum())
        hit_frames_ge3 += int((hit_indices >= 3).sum())
        for t in hit_indices.tolist():
            absz = np.abs(z[t])
            if t < 3:
                per_dim_counts_lt3 += (absz > 5.0).astype(np.int64)
                per_dim_max_lt3 = np.maximum(per_dim_max_lt3, absz)
            else:
                per_dim_counts_ge3 += (absz > 5.0).astype(np.int64)
                per_dim_max_ge3 = np.maximum(per_dim_max_ge3, absz)
            dim = int(np.argmax(absz))
            if float(absz[dim]) > global_max["value"]:
                global_max = {
                    "value": float(absz[dim]),
                    "dim": dim,
                    "frame_t": int(t),
                    "segment": int(seg_idx),
                }

        meta = record.metadata or {}
        reason = str(meta.get("trigger_reason", "unknown"))
        trigger_counts[reason] += 1
        if "trigger_step" in meta:
            trigger_steps[reason].append(float(meta["trigger_step"]))
        if not bool(meta.get("episode_success", False)):
            failed_segments += 1

        level = str(meta.get("level", "unknown"))
        per_level[level]["segments"] += 1
        per_level[level]["frames"] += record.num_steps
        if not bool(meta.get("episode_success", False)):
            per_level[level]["failed_segments"] += 1

    absmax_all = (
        np.concatenate(absmax_chunks) if absmax_chunks else np.zeros(0, dtype=np.float64)
    )
    num_segments = len(records)
    stall_involved = trigger_counts.get("stall", 0) + trigger_counts.get("both", 0)
    all_trigger_steps = [t for steps in trigger_steps.values() for t in steps]

    return {
        "num_segments": num_segments,
        "num_frames": int(absmax_all.size),
        "norm_action_absmax": _summary_stats(absmax_all),
        "gt5": {
            "num_frames": all_hits,
            "num_first3_frames": first3_hits,
            "first3_fraction_of_hits": (first3_hits / all_hits) if all_hits else 0.0,
            "segments_with_first3_hit": segments_with_first3,
            "segment_fraction_with_first3_hit": (
                segments_with_first3 / num_segments if num_segments else 0.0
            ),
        },
        "trigger_reasons": {
            reason: {
                "segments": int(count),
                "mean_trigger_step": (
                    float(np.mean(trigger_steps[reason]))
                    if trigger_steps.get(reason)
                    else None
                ),
            }
            for reason, count in sorted(trigger_counts.items())
        },
        "stall_involved_segments": int(stall_involved),
        "stall_involved_fraction": (
            stall_involved / num_segments if num_segments else 0.0
        ),
        "mean_trigger_step": (
            float(np.mean(all_trigger_steps)) if all_trigger_steps else None
        ),
        "failed_episode_segments": failed_segments,
        "failed_episode_segment_fraction": (
            failed_segments / num_segments if num_segments else 0.0
        ),
        "outlier_dim_breakdown": {
            "threshold_z": 5.0,
            "num_hit_frames_lt3": int(hit_frames_lt3),
            "num_hit_frames_ge3": int(hit_frames_ge3),
            "per_dim_counts_lt3": per_dim_counts_lt3.tolist(),
            "per_dim_counts_ge3": per_dim_counts_ge3.tolist(),
            "per_dim_max_lt3": per_dim_max_lt3.tolist(),
            "per_dim_max_ge3": per_dim_max_ge3.tolist(),
            "global_max": global_max,
            "action_mean": mean.tolist(),
            "action_std": std.tolist(),
        },
        "per_level": {
            level: {
                "segments": int(v["segments"]),
                "frames": int(v["frames"]),
                "failed_segments": int(v["failed_segments"]),
            }
            for level, v in sorted(per_level.items())
        },
    }


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    data_root = Path(os.environ.get("CAM_POSE_DATA_ROOT", "."))
    parser.add_argument(
        "--stats_json",
        default=str(
            data_root
            / "table1_smolvla_lift_with_conditioning_seed_0"
            / "dataset_stats.json"
        ),
    )
    parser.add_argument(
        "--uncertainty_root",
        default=str(data_root / "dagger_runs" / "uncertainty_v2"),
    )
    parser.add_argument(
        "--random_root",
        default=str(data_root / "dagger_runs" / "random_v2"),
    )
    parser.add_argument(
        "--output",
        default=str(data_root / "results" / "gate2" / "v2_forensics.json"),
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    cli = _parse_args(argv)
    stats_path = Path(cli.stats_json).expanduser().resolve()
    mean, std = _load_stats(stats_path)

    roots = {
        "uncertainty": Path(cli.uncertainty_root).expanduser().resolve(),
        "random": Path(cli.random_root).expanduser().resolve(),
    }
    result: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "inputs": {
            "stats_json": str(stats_path),
            "roots": {k: str(v) for k, v in roots.items()},
        },
        "methods": {},
    }

    for name, root in roots.items():
        buffer_path = root / "dagger_buffer.hdf5"
        method: Dict[str, Any] = {"buffer": str(buffer_path)}
        if buffer_path.exists():
            method.update(_analyze_buffer(buffer_path, mean, std))
        else:
            method["error"] = "buffer not found"
        method["rollouts"] = _read_rollout_summaries(root)
        result["methods"][name] = method

    uncertainty = result["methods"].get("uncertainty", {})
    first3_ratio = float(
        uncertainty.get("gt5", {}).get("first3_fraction_of_hits", 0.0)
    )
    stall_fraction = float(uncertainty.get("stall_involved_fraction", 0.0))
    mean_trigger_step = uncertainty.get("mean_trigger_step")
    if mean_trigger_step is None:
        mean_trigger_step = 0.0

    result["branches"] = {
        "mask_takeover_prefix": bool(first3_ratio > 0.30),
        "reduce_stall_window": bool(
            stall_fraction > 0.50 or float(mean_trigger_step) > 120.0
        ),
        "evidence": {
            "uncertainty_first3_fraction_of_hits": first3_ratio,
            "uncertainty_stall_involved_fraction": stall_fraction,
            "uncertainty_mean_trigger_step": float(mean_trigger_step),
        },
    }

    out_path = Path(cli.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["branches"], indent=2))
    print(f"forensics -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
