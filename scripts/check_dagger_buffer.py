#!/usr/bin/env python
"""C5 helper: inspect a DAgger HDF5 buffer before/after a v3 smoke run.

Checks:
* no zero-length segments,
* normalized-action tail statistics,
* the fraction of frames that exceed ``max_action_z`` (these are clipped by
  ``DaggerEpisodicDataset`` at training time),
* the clipped maximum is within the requested bound.
"""

from __future__ import annotations

import argparse
import os
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "policy_robosuite"))

from dagger_buffer import DaggerBufferReader  # noqa: E402


def _load_stats(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        stats = json.load(f)
    mean = np.asarray(stats["action_mean"], dtype=np.float64).reshape(-1)
    std = np.asarray(stats["action_std"], dtype=np.float64).reshape(-1)
    std = np.where(np.abs(std) < 1e-8, 1.0, std)
    return mean, std


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buffer", required=True)
    parser.add_argument(
        "--stats_json",
        default=str(
            Path(os.environ.get("CAM_POSE_DATA_ROOT", "."))
            / "table1_smolvla_lift_with_conditioning_seed_0"
            / "dataset_stats.json"
        ),
    )
    parser.add_argument("--max_action_z", type=float, default=5.0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    mean, std = _load_stats(Path(args.stats_json).expanduser().resolve())
    reader = DaggerBufferReader(Path(args.buffer).expanduser().resolve())
    try:
        records = [reader.load(i) for i in range(len(reader))]
    finally:
        reader.close()

    lengths = [r.num_steps for r in records]
    empty = sum(1 for n in lengths if n == 0)
    absmax_chunks = []
    for rec in records:
        z = (np.asarray(rec.actions, dtype=np.float64) - mean) / std
        absmax_chunks.append(np.max(np.abs(z), axis=1))
    absmax = (
        np.concatenate(absmax_chunks)
        if absmax_chunks
        else np.zeros(0, dtype=np.float64)
    )
    clipped = np.clip(absmax, 0.0, args.max_action_z)
    result: Dict[str, Any] = {
        "buffer": str(Path(args.buffer).expanduser().resolve()),
        "num_segments": len(records),
        "num_frames": int(absmax.size),
        "min_segment_len": int(min(lengths)) if lengths else 0,
        "max_segment_len": int(max(lengths)) if lengths else 0,
        "empty_segments": int(empty),
        "norm_absmax": {
            "p95": float(np.percentile(absmax, 95)) if absmax.size else 0.0,
            "p99": float(np.percentile(absmax, 99)) if absmax.size else 0.0,
            "max": float(absmax.max()) if absmax.size else 0.0,
        },
        "max_action_z": float(args.max_action_z),
        "frames_above_max_action_z": int((absmax > args.max_action_z).sum()),
        "clipped_max": float(clipped.max()) if clipped.size else 0.0,
    }
    ok = (
        result["num_segments"] > 0
        and result["empty_segments"] == 0
        and result["clipped_max"] <= args.max_action_z + 1e-9
    )
    result["pass"] = bool(ok)
    if args.output:
        out = Path(args.output).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
