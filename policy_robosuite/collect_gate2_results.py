"""Aggregate Gate-2 results: DAgger vs offline baselines.

Reads ``eval_noisy_pose.py`` summaries (Baseline 1, Baseline 2, uncertainty,
random) and DAgger rollout summaries; emits a JSON/CSV/Markdown table plus
Gate-2 pass flags.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

LEVELS = ("L0", "L1", "L2", "L3")
METHODS = ("baseline1", "baseline2", "random", "uncertainty")


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_seed_map(eval_dir: Path, level: str) -> Optional[Dict[int, bool]]:
    path = eval_dir / "by_level" / level / "success_by_seed.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): bool(v) for k, v in raw.items()}


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value (binomial, p=0.5)."""
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return float(min(1.0, 2.0 * tail))


def paired_mcnemar(
    a: Dict[int, bool], b: Dict[int, bool]
) -> Dict[str, int | float]:
    seeds = sorted(set(a) & set(b))
    both = sum(1 for s in seeds if a[s] and b[s])
    only_a = sum(1 for s in seeds if a[s] and not b[s])
    only_b = sum(1 for s in seeds if b[s] and not a[s])
    neither = sum(1 for s in seeds if not a[s] and not b[s])
    return {
        "n": len(seeds),
        "both": both,
        "only_a": only_a,
        "only_b": only_b,
        "neither": neither,
        "p_value": mcnemar_exact(only_a, only_b),
    }


def _eval_levels(eval_dir: Optional[Path]) -> Dict[str, Any]:
    if eval_dir is None:
        return {}
    summary = _load_json(eval_dir / "summary.json")
    if summary is None:
        return {}
    return summary.get("levels", {})


def _rollout_rounds(root: Optional[Path], rounds: int = 3) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if root is None:
        return out
    for r in range(1, rounds + 1):
        summary = _load_json(root / f"round_{r}" / "rollout" / "summary.json")
        if summary is None:
            continue
        by_level = summary.get("by_level", {})
        episodes = sum(int(v.get("num_episodes", 0)) for v in by_level.values())
        interventions = sum(int(v.get("interventions", 0)) for v in by_level.values())
        expert_steps = sum(int(v.get("expert_steps", 0)) for v in by_level.values())
        out.append(
            {
                "round": r,
                "num_episodes": episodes,
                "interventions": interventions,
                "expert_steps": expert_steps,
                "intervention_rate": (interventions / episodes) if episodes else None,
                "expert_steps_per_episode": (
                    expert_steps / episodes if episodes else None
                ),
            }
        )
    return out


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate Gate-2 results")
    parser.add_argument("--baseline1_dir", default=None, help="Gate 1 eval dir")
    parser.add_argument("--baseline2_dir", default=None, help="Baseline 2 eval dir")
    parser.add_argument("--uncertainty_root", default=None)
    parser.add_argument("--random_root", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--levels", nargs="+", default=list(LEVELS))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--rel_gain_min", type=float, default=0.15)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = _parse_args(argv)
    out_dir = Path(cli.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dirs = {
        "baseline1": Path(cli.baseline1_dir).expanduser().resolve()
        if cli.baseline1_dir
        else None,
        "baseline2": Path(cli.baseline2_dir).expanduser().resolve()
        if cli.baseline2_dir
        else None,
        "uncertainty": (
            Path(cli.uncertainty_root).expanduser().resolve() / "final_eval"
            if cli.uncertainty_root
            else None
        ),
        "random": (
            Path(cli.random_root).expanduser().resolve() / "final_eval"
            if cli.random_root
            else None
        ),
    }
    levels_by_method = {m: _eval_levels(d) for m, d in dirs.items()}

    rows: List[Dict[str, Any]] = []
    for method in METHODS:
        levels = levels_by_method[method]
        if not levels:
            continue
        row: Dict[str, Any] = {"method": method}
        for level in cli.levels:
            info = levels.get(level, {})
            row[f"{level}_success_rate"] = info.get("success_rate")
            row[f"{level}_num_success"] = info.get("num_success")
            row[f"{level}_num_episodes"] = info.get("num_episodes")
        rows.append(row)

    # Pairwise McNemar vs offline baseline on L2/L3.
    baseline_key = "baseline2" if levels_by_method.get("baseline2") else "baseline1"
    paired: Dict[str, Any] = {}
    for method in ("uncertainty", "random"):
        if dirs.get(method) is None or dirs.get(baseline_key) is None:
            continue
        for level in cli.levels:
            a = _load_seed_map(dirs[method], level)
            b = _load_seed_map(dirs[baseline_key], level)
            if a is None or b is None:
                continue
            paired[f"{method}_vs_{baseline_key}_{level}"] = paired_mcnemar(a, b)

    rounds_unc = _rollout_rounds(
        Path(cli.uncertainty_root).expanduser().resolve()
        if cli.uncertainty_root
        else None,
        cli.rounds,
    )
    rounds_rand = _rollout_rounds(
        Path(cli.random_root).expanduser().resolve() if cli.random_root else None,
        cli.rounds,
    )

    # Gate-2 flags.
    def rate(method: str, level: str) -> Optional[float]:
        return levels_by_method.get(method, {}).get(level, {}).get("success_rate")

    gate: Dict[str, Any] = {}
    base_levels = levels_by_method.get(baseline_key, {})
    for level in ("L2", "L3"):
        base = base_levels.get(level, {}).get("success_rate")
        for method in ("uncertainty", "random"):
            val = rate(method, level)
            if val is None or base is None:
                gate[f"{method}_{level}_rel_gain"] = None
            else:
                gate[f"{method}_{level}_rel_gain"] = (
                    (val - base) / base if base > 0 else None
                )
        u = rate("uncertainty", level)
        r = rate("random", level)
        if u is not None and r is not None:
            gate[f"uncertainty_minus_random_{level}"] = u - r
    monotone = None
    if len(rounds_unc) >= 2:
        first = rounds_unc[0]["intervention_rate"]
        last = rounds_unc[-1]["intervention_rate"]
        monotone = bool(first is not None and last is not None and last <= first)
    gate["intervention_rate_declines_uncertainty"] = monotone
    for level in ("L2", "L3"):
        key = f"uncertainty_{level}_rel_gain"
        gate[f"gate2_rel_gain_{level}"] = bool(
            gate.get(key) is not None and gate[key] >= cli.rel_gain_min
        )
    gate["pass"] = bool(
        all(gate.get(f"gate2_rel_gain_{lvl}", False) for lvl in ("L2", "L3"))
        and gate.get("intervention_rate_declines_uncertainty", False)
    )

    result = {
        "levels": cli.levels,
        "baseline_key": baseline_key,
        "eval_dirs": {k: str(v) if v else None for k, v in dirs.items()},
        "table": rows,
        "paired_mcnemar": paired,
        "rollouts": {"uncertainty": rounds_unc, "random": rounds_rand},
        "gate2": gate,
    }

    with open(out_dir / "gate2_summary.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)

    fieldnames = ["method"] + [
        f"{level}_{kind}"
        for level in cli.levels
        for kind in ("success_rate", "num_success", "num_episodes")
    ]
    with open(out_dir / "gate2_table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})

    lines = ["# Gate 2 results", "", "| method | " + " | ".join(cli.levels) + " |"]
    lines.append("|---|" + "|".join(["---"] * len(cli.levels)) + "|")
    for row in rows:
        vals = []
        for level in cli.levels:
            val = row.get(f"{level}_success_rate")
            vals.append("n/a" if val is None else f"{100 * val:.1f}%")
        lines.append(f"| {row['method']} | " + " | ".join(vals) + " |")
    lines += ["", f"Gate 2 pass: **{gate['pass']}**", "", "```json", json.dumps(gate, indent=2), "```"]
    (out_dir / "gate2_table.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Gate 2 summary -> {out_dir}")
    print(json.dumps(gate, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
