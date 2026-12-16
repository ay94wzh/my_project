#!/usr/bin/env python3
"""A1: paired statistics, confidence intervals, gate-margin power diagnosis.

CPU-only analysis of existing eval records (6 methods x 4 noise levels x 50
paired seeds).  Produces:
  - a1_main_table.{csv,md}: success rates with Wilson 95% CI and relative gaps
  - a1_pairwise_level.csv: exact McNemar + Holm + paired bootstrap CI per pair/level
  - a1_pairwise_pooled.csv: seed-cluster pooled effect across L0-L3
  - a1_gate_power.csv: one-sided 95% upper bounds against the +15% gate margin,
    approximate 80%-power minimum detectable effect (MDE)
  - a1_summary.json + a1_report.md
"""

from __future__ import annotations

import argparse
import csv
import os
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

DEFAULT_ROOT = Path(os.environ.get("CAM_POSE_DATA_ROOT", "."))
DEFAULT_OUT = DEFAULT_ROOT / "results/analysis/a1_stats"

METHOD_DIRS = {
    "baseline1": "results/gate1_noisy_pose",
    "baseline2_v2_step500": "results/gate2/baseline2_v2_step500",
    "random_v2": "dagger_runs/random_v2/final_eval",
    "uncertainty_v3": "dagger_runs/uncertainty_v3/final_eval",
    "residual_potential_50k": "results/gate3/residual_sac_potential_50k/final_eval",
    "residual_naive_50k": "results/gate3/residual_sac_naive_50k/final_eval",
}
LEVELS = ["L0", "L1", "L2", "L3"]
SEEDS = list(range(50))
SHORT = {
    "baseline1": "B1",
    "baseline2_v2_step500": "B2",
    "random_v2": "Random",
    "uncertainty_v3": "UncV3",
    "residual_potential_50k": "SAC-pot",
    "residual_naive_50k": "SAC-naive",
}


def wilson(successes: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value via binomial tail on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail)


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def load_records(root: Path) -> Dict[str, Dict[Tuple[str, int], dict]]:
    out: Dict[str, Dict[Tuple[str, int], dict]] = {}
    for method, rel in METHOD_DIRS.items():
        path = root / rel / "records.jsonl"
        recs: Dict[Tuple[str, int], dict] = {}
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                key = (str(r["level"]), int(r["seed"]))
                if key in recs:
                    raise ValueError(f"duplicate record {method} {key}")
                recs[key] = r
        out[method] = recs
    return out


def bootstrap_paired_diff_pp(
    a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return bootstrap samples (absolute pp, relative fraction) for a-b."""
    diff = a.astype(np.int64) - b.astype(np.int64)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    abs_pp = 100.0 * means
    a_means = a[idx].mean(axis=1)
    b_means = b[idx].mean(axis=1)
    rel = np.full(n_boot, np.nan)
    ok = b_means > 0
    rel[ok] = (a_means[ok] - b_means[ok]) / b_means[ok]
    return abs_pp, rel


def pct_ci(samples: np.ndarray, lo: float = 2.5, hi: float = 97.5) -> Tuple[float, float]:
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(finite, lo)), float(np.percentile(finite, hi)))


def fmt_rate_pct(num: int, den: int) -> str:
    return f"{100.0 * num / den:.1f}% ({num}/{den})" if den else "n/a"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    records = load_records(args.root)
    methods = list(METHOD_DIRS.keys())
    for m in methods:
        if len(records[m]) != 200 or sorted(records[m]) != [
            (lv, s) for lv in LEVELS for s in SEEDS
        ]:
            raise SystemExit(f"{m}: incomplete or mismatched record grid ({len(records[m])})")

    # ----- array helper: [method, level, seed] -----
    succ: Dict[str, np.ndarray] = {}
    for m in methods:
        arr = np.zeros((len(LEVELS), len(SEEDS)), dtype=np.int64)
        for li, lv in enumerate(LEVELS):
            for si, s in enumerate(SEEDS):
                arr[li, si] = int(bool(records[m][(lv, s)]["success"]))
        succ[m] = arr

    # ----- main table -----
    main_rows = []
    for m in methods:
        for li, lv in enumerate(LEVELS):
            n = len(SEEDS)
            k = int(succ[m][li].sum())
            rate = k / n
            ci = wilson(k, n)
            base_rate = float(succ["baseline1"][li].mean())
            b2_rate = float(succ["baseline2_v2_step500"][li].mean())
            main_rows.append({
                "method": m,
                "level": lv,
                "num_success": k,
                "num_episodes": n,
                "success_rate": rate,
                "wilson_lo": ci[0],
                "wilson_hi": ci[1],
                "rel_drop_vs_baseline1": (rate - base_rate) / base_rate if base_rate > 0 else None,
                "rel_gain_vs_baseline2": (rate - b2_rate) / b2_rate if b2_rate > 0 else None,
            })
    with (out_dir / "a1_main_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(main_rows[0].keys()))
        w.writeheader()
        w.writerows(main_rows)

    # ----- pairwise per level + pooled + bootstrap -----
    pair_level_rows = []
    pooled_rows = []
    for i, ma in enumerate(methods):
        for mb in methods[i + 1:]:
            # per-level
            for li, lv in enumerate(LEVELS):
                a = succ[ma][li]
                b = succ[mb][li]
                b_only = int(np.sum((a == 0) & (b == 1)))  # only mb succeeds
                a_only = int(np.sum((a == 1) & (b == 0)))  # only ma succeeds
                # exact McNemar is symmetric in (b_only, a_only)
                p = mcnemar_exact_p(a_only, b_only)
                boot_abs, boot_rel = bootstrap_paired_diff_pp(a, b, rng, args.bootstrap)
                ci_abs = pct_ci(boot_abs)
                ci_rel = pct_ci(boot_rel)
                diff = float(a.mean() - b.mean())
                pair_level_rows.append({
                    "method_a": ma,
                    "method_b": mb,
                    "level": lv,
                    "n": len(SEEDS),
                    "rate_a": float(a.mean()),
                    "rate_b": float(b.mean()),
                    "diff_pp": 100.0 * diff,
                    "a_only": a_only,
                    "b_only": b_only,
                    "discordant": a_only + b_only,
                    "mcnemar_exact_p": p,
                    "diff_pp_boot_lo95": ci_abs[0],
                    "diff_pp_boot_hi95": ci_abs[1],
                    "rel_diff_boot_lo95": ci_rel[0],
                    "rel_diff_boot_hi95": ci_rel[1],
                })
            # pooled across levels: resample seeds (all four levels stay paired)
            per_seed = (succ[ma] - succ[mb]).mean(axis=0)  # [seeds], fraction units
            n = len(SEEDS)
            idx = rng.integers(0, n, size=(args.bootstrap, n))
            boot_pp = 100.0 * per_seed[idx].mean(axis=1)
            pooled_rows.append({
                "method_a": ma,
                "method_b": mb,
                "mean_diff_pp_over_levels": 100.0 * float(per_seed.mean()),
                "pooled_boot_lo95_pp": pct_ci(boot_pp)[0],
                "pooled_boot_hi95_pp": pct_ci(boot_pp)[1],
                "per_level_diff_pp": json.dumps(
                    [100.0 * float((succ[ma][li] - succ[mb][li]).mean()) for li in range(len(LEVELS))]
                ),
            })

    # Holm correction across all pairwise x level tests (family = all 60)
    all_p = [r["mcnemar_exact_p"] for r in pair_level_rows]
    all_adj = holm_adjust(all_p)
    for r, p_adj in zip(pair_level_rows, all_adj):
        r["mcnemar_p_holm_all60"] = p_adj

    # Holm correction for focused families: vs baseline2 and vs baseline1
    for focus_name, base_name in (("vs_baseline2", "baseline2_v2_step500"), ("vs_baseline1", "baseline1")):
        focus = [
            r for r in pair_level_rows
            if (r["method_a"] == base_name or r["method_b"] == base_name)
        ]
        adj = holm_adjust([r["mcnemar_exact_p"] for r in focus])
        for r, p_adj in zip(focus, adj):
            r[f"mcnemar_p_holm_{focus_name}"] = p_adj
    for r in pair_level_rows:
        r.setdefault("mcnemar_p_holm_vs_baseline1", None)
        r.setdefault("mcnemar_p_holm_vs_baseline2", None)

    with (out_dir / "a1_pairwise_level.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pair_level_rows[0].keys()))
        w.writeheader()
        w.writerows(pair_level_rows)
    with (out_dir / "a1_pairwise_pooled.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pooled_rows[0].keys()))
        w.writeheader()
        w.writerows(pooled_rows)

    # ----- gate margin / MDE table -----
    # Gate 2/3 relative-improvement margin is +15% vs Baseline 2 on L2/L3.
    gate_rows = []
    b2 = "baseline2_v2_step500"
    z_alpha = 1.959963984540054
    z_beta = 0.8416212335729143
    for m in methods:
        if m == b2:
            continue
        for li, lv in enumerate(LEVELS):
            a = succ[m][li]
            b = succ[b2][li]
            rng_gate = np.random.default_rng(args.seed + 1000 + li)
            boot_abs, boot_rel = bootstrap_paired_diff_pp(a, b, rng_gate, args.bootstrap)
            diff_pp = 100.0 * float(a.mean() - b.mean())
            b2_rate = float(b.mean())
            margin_pp = 15.0 * b2_rate  # 15% relative expressed in absolute pp
            upper95_pp = float(np.percentile(boot_abs, 95.0))
            upper95_rel = float(np.percentile(boot_rel[np.isfinite(boot_rel)], 95.0)) if np.any(np.isfinite(boot_rel)) else float("nan")
            lower95_pp = float(np.percentile(boot_abs, 5.0))
            d = (a - b).astype(np.float64)
            se_pp = 100.0 * float(d.std(ddof=1) / math.sqrt(len(d)))
            mde80_pp = (z_alpha + z_beta) * se_pp
            b_only = int(np.sum((a == 0) & (b == 1)))
            a_only = int(np.sum((a == 1) & (b == 0)))
            gate_rows.append({
                "method": m,
                "level": lv,
                "method_rate": float(a.mean()),
                "baseline2_rate": b2_rate,
                "gate_threshold_rel15_pp": margin_pp,
                "observed_diff_pp": diff_pp,
                "observed_rel_gain": (a.mean() - b.mean()) / b2_rate if b2_rate > 0 else None,
                "a_only": a_only,
                "b2_only": b_only,
                "boot_ci95_lo_pp": pct_ci(boot_abs)[0],
                "boot_ci95_hi_pp": pct_ci(boot_abs)[1],
                "upper95_one_sided_pp": upper95_pp,
                "upper95_one_sided_rel": upper95_rel,
                "gate_margin_excluded_at_95": bool(upper95_pp < margin_pp),
                "observed_paired_se_pp": se_pp,
                "approx_mde80_pp": mde80_pp,
                "approx_mde80_rel": mde80_pp / (100.0 * b2_rate) if b2_rate > 0 else None,
            })
    with (out_dir / "a1_gate_power.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(gate_rows[0].keys()))
        w.writeheader()
        w.writerows(gate_rows)

    # ----- markdown report -----
    lines: List[str] = []
    lines.append("# A1 — paired statistics, CIs, and gate-margin power")
    lines.append("")
    lines.append(
        "Protocol: 6 methods x L0-L3 x 50 paired seeds (seed 0-49, test_cameras "
        "first 50 views, noise_seed=0). Paired bootstrap uses 20,000 resamples "
        "(seed-level, keeping all four levels paired for pooled rows). "
        "McNemar p-values are exact two-sided; Holm adjustment families are "
        "reported explicitly."
    )
    lines.append("")
    lines.append("## Main table (50 paired seeds)")
    lines.append("")
    lines.append("| method | level | success (Wilson 95% CI) | rel. drop vs B1 | rel. gain vs B2 |")
    lines.append("| :--- | :---: | :--- | :---: | :---: |")
    for r in main_rows:
        lines.append(
            f"| {SHORT[r['method']]} | {r['level']} | "
            f"{fmt_rate_pct(r['num_success'], r['num_episodes'])} "
            f"[{100*r['wilson_lo']:.1f}, {100*r['wilson_hi']:.1f}] | "
            f"{100*r['rel_drop_vs_baseline1']:+.1f}% | "
            f"{100*r['rel_gain_vs_baseline2']:+.1f}% |"
        )
    lines.append("")
    lines.append("## Gate-margin exclusion (threshold = +15% relative vs Baseline 2)")
    lines.append("")
    lines.append(
        "`upper95` is the one-sided 95% bootstrap upper bound on (method - B2) "
        "in pp; `excluded?` means the data rule out reaching the +15% relative "
        "gate at 95% confidence. `MDE80` is the approximate 80%-power minimum "
        "detectable absolute difference using the observed paired SE "
        "(normal approximation; discrete paired data make this optimistic)."
    )
    lines.append("")
    lines.append("| method | level | B2 rate | +15% margin (pp) | observed Δ (pp) | upper95 Δ (pp) | excluded? | MDE80 (pp / rel) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in gate_rows:
        if r["level"] not in ("L2", "L3"):
            continue
        lines.append(
            f"| {SHORT[r['method']]} | {r['level']} | {100*r['baseline2_rate']:.1f}% | "
            f"{r['gate_threshold_rel15_pp']:.1f} | {r['observed_diff_pp']:+.1f} | "
            f"{r['upper95_one_sided_pp']:+.1f} | "
            f"{'yes' if r['gate_margin_excluded_at_95'] else 'no'} | "
            f"{r['approx_mde80_pp']:.1f} / {100*r['approx_mde80_rel']:.0f}% |"
        )
    lines.append("")
    lines.append("## Focused pairwise comparisons vs Baseline 2 (exact McNemar)")
    lines.append("")
    lines.append("| level | method vs B2 | rate A / B | only A / only B | Δ (pp) | boot 95% CI (pp) | p | p-Holm |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in pair_level_rows:
        if b2 not in (r["method_a"], r["method_b"]):
            continue
        if r["method_a"] == b2:
            other = r["method_b"]
            rate_other, rate_b2 = r["rate_b"], r["rate_a"]
            diff_pp = -r["diff_pp"]
            ci_lo, ci_hi = -r["diff_pp_boot_hi95"], -r["diff_pp_boot_lo95"]
            only_other, only_b2 = r["b_only"], r["a_only"]
        else:
            other = r["method_a"]
            rate_other, rate_b2 = r["rate_a"], r["rate_b"]
            diff_pp = r["diff_pp"]
            ci_lo, ci_hi = r["diff_pp_boot_lo95"], r["diff_pp_boot_hi95"]
            only_other, only_b2 = r["a_only"], r["b_only"]
        lines.append(
            f"| {r['level']} | {SHORT[other]} vs B2 | "
            f"{100*rate_other:.0f}% / {100*rate_b2:.0f}% | "
            f"{only_other} / {only_b2} | {diff_pp:+.1f} | "
            f"[{ci_lo:+.1f}, {ci_hi:+.1f}] | "
            f"{r['mcnemar_exact_p']:.3f} | {r['mcnemar_p_holm_vs_baseline2']:.3f} |"
        )
    lines.append("")
    lines.append("## Pooled (all four levels, seed-cluster bootstrap)")
    lines.append("")
    lines.append("| A vs B | mean Δ over levels (pp) | 95% CI (pp) | per-level Δ L0/L1/L2/L3 (pp) |")
    lines.append("| :--- | :---: | :---: | :--- |")
    for r in pooled_rows:
        ma, mb = r["method_a"], r["method_b"]
        if mb not in ("baseline1", b2) and ma not in ("baseline1", b2):
            continue
        per = json.loads(r["per_level_diff_pp"])
        lines.append(
            f"| {SHORT[ma]} vs {SHORT[mb]} | {r['mean_diff_pp_over_levels']:+.1f} | "
            f"[{r['pooled_boot_lo95_pp']:+.1f}, {r['pooled_boot_hi95_pp']:+.1f}] | "
            + " / ".join(f"{x:+.1f}" for x in per)
            + " |"
        )
    lines.append("")
    lines.append("Notes:")
    lines.append("- `a1_pairwise_level.csv` contains all 15 pairs x 4 levels with raw p, Holm over all 60 tests, and Holm within the focused vs-B1 / vs-B2 families.")
    lines.append("- A non-significant McNemar test is not evidence of equivalence; use the confidence intervals and the gate-margin upper bounds above.")
    (out_dir / "a1_report.md").write_text("\n".join(lines) + "\n")

    payload = {
        "schema_version": 1,
        "description": "A1 paired statistics, CIs, and gate-margin power diagnosis",
        "seed": args.seed,
        "bootstrap": args.bootstrap,
        "methods": methods,
        "main_table": main_rows,
        "pairwise_level": pair_level_rows,
        "pairwise_pooled": pooled_rows,
        "gate_power": gate_rows,
    }
    (out_dir / "a1_summary.json").write_text(json.dumps(payload, indent=2))
    print(f"A1 written to {out_dir}")
    print(f"  main rows: {len(main_rows)} pairwise-level: {len(pair_level_rows)} gate rows: {len(gate_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
