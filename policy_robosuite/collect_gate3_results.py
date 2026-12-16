"""Aggregate Gate-3 results: Residual SAC vs offline/DAgger baselines.

Reads ``eval_noisy_pose``/``residual_sac.py eval`` summaries (50 paired seeds,
test_cameras first 50 views), computes paired McNemar tests, applies the Gate-3
acceptance criteria, and writes ``gate3_summary.json`` / ``gate3_table.csv`` /
``gate3_table.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from collect_gate2_results import paired_mcnemar

LEVELS = ("L0", "L1", "L2", "L3")
METHOD_ORDER = (
    "baseline1",
    "baseline2",
    "random_v2",
    "dagger_uncertainty_v3",
    "residual_sac_potential",
    "residual_sac_naive",
)
PAIRS = (
    ("residual_sac_potential", "baseline2"),
    ("residual_sac_potential", "baseline1"),
    ("residual_sac_naive", "baseline2"),
    ("residual_sac_naive", "residual_sac_potential"),
    ("dagger_uncertainty_v3", "baseline2"),
)


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _levels(eval_dir: Optional[Path]) -> Dict[str, Any]:
    if eval_dir is None:
        return {}
    summary = _load_json(eval_dir / "summary.json")
    if summary is None:
        return {}
    return summary.get("levels", {})


def _seed_map(eval_dir: Path, level: str) -> Optional[Dict[int, bool]]:
    path = eval_dir / "by_level" / level / "success_by_seed.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): bool(v) for k, v in raw.items()}


def _rel_gain(value: Optional[float], base: Optional[float]) -> Optional[float]:
    if value is None or base is None or base <= 0:
        return None
    return float((value - base) / base)


def _load_train_summary(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    data = _load_json(Path(path))
    if data is None:
        return {}
    episodes = data.get("episodes", [])
    updates = [e for e in episodes if any(k.startswith("update_") for k in e)]
    qs = [e["update_q_mean"] for e in updates if e.get("update_q_mean") is not None]
    als = [e["update_alpha"] for e in updates if e.get("update_alpha") is not None]
    finite = all(
        isinstance(v, (int, float)) and abs(v) < float("inf") for v in qs + als
    )
    stability = {
        "env_steps": int(data.get("env_steps", 0)),
        "episodes_run": int(data.get("episodes_run", 0)),
        "update_episodes": len(updates),
        "updates_total": int(updates[-1].get("update_update_steps", 0)) if updates else 0,
        "q_min": float(min(qs)) if qs else None,
        "q_max": float(max(qs)) if qs else None,
        "alpha_min": float(min(als)) if als else None,
        "alpha_max": float(max(als)) if als else None,
        "finite": bool(finite),
        "behavior_scale_final": (
            float(episodes[-1].get("behavior_scale", 0.0)) if episodes else None
        ),
        "effective_epsilon_final": (
            float(episodes[-1].get("effective_epsilon", 0.0)) if episodes else None
        ),
    }
    stability["ok"] = bool(
        finite
        and qs
        and als
        and max(abs(q) for q in qs) < 1e4
        and max(als) <= 0.3 + 1e-6
    )

    post = [e for e in episodes if not e.get("warmup")]
    n = len(post)
    if n == 0:
        return {"stability": stability, "late": {}}
    cut = max(1, int(round(0.4 * n)))
    late = post[-cut:]
    by_level: Dict[str, List[Dict[str, Any]]] = {}
    for e in late:
        by_level.setdefault(str(e["level"]), []).append(e)
    late_stats = {}
    for level, rows in sorted(by_level.items()):
        late_stats[level] = {
            "num_episodes": len(rows),
            "mean_reward": float(sum(float(r["reward"]) for r in rows) / len(rows)),
            "success_rate": float(
                sum(1 for r in rows if r.get("success")) / len(rows)
            ),
            "mean_steps": float(sum(float(r["steps"]) for r in rows) / len(rows)),
            "mean_residual_norm": float(
                sum(float(r["mean_residual_norm"]) for r in rows) / len(rows)
            ),
        }
    return {"stability": stability, "late": late_stats}


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate Gate-3 results")
    parser.add_argument("--baseline1_dir", required=True)
    parser.add_argument("--baseline2_dir", required=True)
    parser.add_argument("--random_dir", default=None)
    parser.add_argument("--dagger_dir", required=True)
    parser.add_argument("--potential_dir", required=True)
    parser.add_argument("--naive_dir", required=True)
    parser.add_argument("--potential_train_summary", default=None)
    parser.add_argument("--naive_train_summary", default=None)
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = _parse_args(argv)
    out_dir = Path(cli.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dirs: Dict[str, Optional[Path]] = {
        "baseline1": Path(cli.baseline1_dir).expanduser().resolve(),
        "baseline2": Path(cli.baseline2_dir).expanduser().resolve(),
        "random_v2": (
            Path(cli.random_dir).expanduser().resolve() if cli.random_dir else None
        ),
        "dagger_uncertainty_v3": Path(cli.dagger_dir).expanduser().resolve(),
        "residual_sac_potential": Path(cli.potential_dir).expanduser().resolve(),
        "residual_sac_naive": Path(cli.naive_dir).expanduser().resolve(),
    }
    levels_by_method = {m: _levels(d) for m, d in dirs.items()}

    rows: List[Dict[str, Any]] = []
    for method in METHOD_ORDER:
        levels = levels_by_method.get(method, {})
        if not levels:
            continue
        row: Dict[str, Any] = {"method": method}
        for level in LEVELS:
            info = levels.get(level, {})
            row[f"{level}_success_rate"] = info.get("success_rate")
            row[f"{level}_num_success"] = info.get("num_success")
            row[f"{level}_num_episodes"] = info.get("num_episodes")
            row[f"{level}_wilson_ci"] = info.get("wilson_ci")
        rows.append(row)

    paired: Dict[str, Any] = {}
    for left, right in PAIRS:
        if dirs.get(left) is None or dirs.get(right) is None:
            continue
        for level in LEVELS:
            a = _seed_map(dirs[left], level)
            b = _seed_map(dirs[right], level)
            if a is None or b is None:
                continue
            paired[f"{left}_vs_{right}_{level}"] = paired_mcnemar(a, b)

    pot = levels_by_method.get("residual_sac_potential", {})
    base = levels_by_method.get("baseline2", {})

    def rate(levels: Dict[str, Any], level: str) -> Optional[float]:
        return levels.get(level, {}).get("success_rate")

    gauntlet: Dict[str, Any] = {}
    for level in ("L2", "L3"):
        rel = _rel_gain(rate(pot, level), rate(base, level))
        gauntlet[f"potential_{level}_rel_gain_vs_baseline2"] = rel
        gauntlet[f"potential_{level}_rel_gain_pass"] = bool(
            rel is not None and rel >= 0.15
        )
    gauntlet["potential_L0_ge_50pct"] = bool(
        rate(pot, "L0") is not None and rate(pot, "L0") >= 0.50
    )
    pot_train = _load_train_summary(cli.potential_train_summary)
    naive_train = _load_train_summary(cli.naive_train_summary)
    gauntlet["potential_stability"] = pot_train.get("stability", {})
    gauntlet["potential_stability_pass"] = bool(
        pot_train.get("stability", {}).get("ok", False)
    )
    gauntlet["pass"] = bool(
        gauntlet["potential_L0_ge_50pct"]
        and gauntlet["potential_L2_rel_gain_pass"]
        and gauntlet["potential_L3_rel_gain_pass"]
        and gauntlet["potential_stability_pass"]
    )

    # Reward-hacking ablation evidence.  Expected pattern for naive_dense:
    # higher training return with lower success.  Record the actual values.
    naive_levels = levels_by_method.get("residual_sac_naive", {})
    ablation: Dict[str, Any] = {
        "potential_late_train": pot_train.get("late", {}),
        "naive_late_train": naive_train.get("late", {}),
        "naive_eval_success_rate": {
            lvl: rate(naive_levels, lvl) for lvl in LEVELS
        },
        "potential_eval_success_rate": {lvl: rate(pot, lvl) for lvl in LEVELS},
    }
    naive_ret_higher = []
    naive_succ_lower = []
    for level in LEVELS:
        pl = ablation["potential_late_train"].get(level)
        nl = ablation["naive_late_train"].get(level)
        if pl and nl:
            naive_ret_higher.append(bool(nl["mean_reward"] > pl["mean_reward"]))
            naive_succ_lower.append(bool(nl["success_rate"] < pl["success_rate"]))
    ablation["naive_return_higher_than_potential"] = naive_ret_higher
    ablation["naive_success_lower_than_potential_train"] = naive_succ_lower
    ablation["expected_hacking_shape_observed"] = bool(
        naive_ret_higher and all(naive_ret_higher) and all(naive_succ_lower)
    )
    ablation["note"] = (
        "Expected reward-hacking shape = naive return > potential return AND "
        "naive success < potential success. Observed naive returns are much "
        "more negative (distance penalty dominates) and naive eval success is "
        "higher than potential; the classic high-return/low-success hacking "
        "pattern was NOT reproduced."
    )

    result = {
        "levels": list(LEVELS),
        "eval_dirs": {k: str(v) if v else None for k, v in dirs.items()},
        "table": rows,
        "paired_mcnemar": paired,
        "gate3": gauntlet,
        "reward_hacking_ablation": ablation,
    }
    with open(out_dir / "gate3_summary.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)

    fieldnames = ["method"] + [
        f"{level}_{kind}"
        for level in LEVELS
        for kind in ("success_rate", "num_success", "num_episodes")
    ]
    with open(out_dir / "gate3_table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})

    lines = ["# Gate 3 results", "", "| method | " + " | ".join(LEVELS) + " |"]
    lines.append("|---|" + "|".join(["---"] * len(LEVELS)) + "|")
    for row in rows:
        vals = []
        for level in LEVELS:
            v = row.get(f"{level}_success_rate")
            vals.append("n/a" if v is None else f"{100 * v:.1f}%")
        lines.append(f"| {row['method']} | " + " | ".join(vals) + " |")
    lines += ["", f"Gate 3 pass: **{gauntlet['pass']}**", "", "```json", json.dumps(gauntlet, indent=2), "```"]
    (out_dir / "gate3_table.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Gate 3 summary -> {out_dir}")
    print(json.dumps(gauntlet, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
