#!/usr/bin/env python3
"""W1: export a single lightweight source of truth for the wrap-up report.

Reads the already-persisted results on the server (or a local mirror passed via
``--root``), cross-checks the key numbers against Progress.md and the A5 audit,
and writes ``results/final_report_data.json`` (aggregated metrics plus the data
needed by the four figures).  CPU-only; no training or evaluation is run.
"""

from __future__ import annotations

import argparse
import csv
import os
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path(os.environ.get("CAM_POSE_DATA_ROOT", "."))
DEFAULT_OUTPUT = REPO_ROOT / "results/final_report_data.json"

LEVELS = ["L0", "L1", "L2", "L3"]
GATE3_METHODS = [
    "baseline1",
    "baseline2",
    "random_v2",
    "dagger_uncertainty_v3",
    "residual_sac_potential",
    "residual_sac_naive",
]
LABELS = {
    "baseline1": "Baseline 1 (SmolVLA + Plücker BC)",
    "baseline2": "Baseline 2 (Offline Pose-Jitter)",
    "random_v2": "Random-Trigger DAgger (v2)",
    "dagger_uncertainty_v3": "Uncertainty-Triggered DAgger (v3)",
    "residual_sac_potential": "Residual SAC (potential shaping, 50k)",
    "residual_sac_naive": "Residual SAC (naive dense, 50k)",
}
SHORT = {
    "baseline1": "Baseline 1",
    "baseline2": "Baseline 2",
    "random_v2": "Random v2",
    "dagger_uncertainty_v3": "Uncertainty v3",
    "residual_sac_potential": "SAC potential",
    "residual_sac_naive": "SAC naive",
}
SUMMARY_PATHS = {
    "baseline1": "results/gate1_noisy_pose/summary.json",
    "baseline2": "results/gate2/baseline2_v2_step500/summary.json",
    "random_v2": "dagger_runs/random_v2/final_eval/summary.json",
    "dagger_uncertainty_v3": "dagger_runs/uncertainty_v3/final_eval/summary.json",
    "residual_sac_potential": "results/gate3/residual_sac_potential_50k/final_eval/summary.json",
    "residual_sac_naive": "results/gate3/residual_sac_naive_50k/final_eval/summary.json",
}
A1_TO_GATE3 = {
    "baseline1": "baseline1",
    "baseline2_v2_step500": "baseline2",
    "random_v2": "random_v2",
    "uncertainty_v3": "dagger_uncertainty_v3",
    "residual_potential_50k": "residual_sac_potential",
    "residual_naive_50k": "residual_sac_naive",
}
# Key numbers from Progress.md (Gate 3 table).  Checked against both the
# persisted gate3_summary.json and the markdown table in Progress.md.
PROGRESS_EXPECTED = {
    "baseline1": [0.52, 0.44, 0.30, 0.20],
    "baseline2": [0.52, 0.36, 0.34, 0.22],
    "random_v2": [0.42, 0.34, 0.34, 0.18],
    "dagger_uncertainty_v3": [0.52, 0.36, 0.30, 0.18],
    "residual_sac_potential": [0.44, 0.38, 0.26, 0.14],
    "residual_sac_naive": [0.50, 0.44, 0.32, 0.24],
}
PROGRESS_ROW_NAMES = {
    "baseline1": "baseline1",
    "baseline2 (step_500)": "baseline2",
    "random_v2": "random_v2",
    "dagger uncertainty v3": "dagger_uncertainty_v3",
    "residual sac potential 50k": "residual_sac_potential",
    "residual sac naive 50k": "residual_sac_naive",
}


def load_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def bootstrap_rate_ci(
    values: Sequence[bool] | Sequence[int], rng: np.random.Generator, n_boot: int = 10000
) -> List[float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def parse_progress_gate3(progress_path: Path) -> Dict[str, List[float]]:
    """Parse the last matching Gate 3 main-table row for each method."""
    if not progress_path.exists():
        raise FileNotFoundError(f"Progress.md not found: {progress_path}")
    found: Dict[str, List[float]] = {}
    for line in progress_path.read_text(encoding="utf-8").splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip().replace("*", "").strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 5:
            continue
        name = cells[0].strip().lower()
        key = PROGRESS_ROW_NAMES.get(name)
        if key is None:
            continue
        pcts = []
        for c in cells[1:5]:
            m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)%", c)
            if not m:
                pcts = []
                break
            pcts.append(float(m.group(1)) / 100.0)
        if len(pcts) == 4:
            found[key] = pcts
    return found


def roc_points(scores: Sequence[float], labels: Sequence[int]) -> List[Dict[str, float]]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return []
    thresholds = np.unique(
        np.concatenate([[np.max(s) + 1e-12], np.unique(s)[::-1], [np.min(s) - 1e-12]])
    )
    rows = []
    for tau in thresholds:
        pred = s >= tau
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        rows.append({"fpr": fp / n_neg, "tpr": tp / n_pos, "threshold": float(tau)})
    # Sort by FPR for plotting; preserve endpoints
    rows.sort(key=lambda r: (r["fpr"], r["tpr"]))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="project data root containing results/ and dagger_runs/")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--progress", type=Path, default=REPO_ROOT / "Progress.md")
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    root: Path = args.root
    errors: List[str] = []
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------ #
    # Gate 3 main table + bootstrap CI from per-seed eval summaries
    # ------------------------------------------------------------------ #
    gate3 = load_json(root / "results/gate3/summary/gate3_summary.json")
    g3_by_method = {row["method"]: row for row in gate3["table"]}
    if sorted(g3_by_method) != sorted(GATE3_METHODS):
        raise RuntimeError(f"gate3 table methods mismatch: {sorted(g3_by_method)}")

    main_table = []
    for method in GATE3_METHODS:
        row = g3_by_method[method]
        summary = load_json(root / SUMMARY_PATHS[method])
        levels_out: Dict[str, Any] = {}
        for lv in LEVELS:
            rate = float(row[f"{lv}_success_rate"])
            k = int(row[f"{lv}_num_success"])
            n = int(row[f"{lv}_num_episodes"])
            ci = list(row[f"{lv}_wilson_ci"])
            sb = summary["levels"][lv].get("success_by_seed")
            if not isinstance(sb, dict) or len(sb) != 50:
                raise RuntimeError(f"{method} {lv}: missing 50 success_by_seed entries")
            vals = [bool(sb[str(seed)]) for seed in range(50)]
            if abs(sum(vals) / len(vals) - rate) > 1e-12:
                raise RuntimeError(f"{method} {lv}: success_by_seed disagrees with gate3 rate")
            boot = bootstrap_rate_ci(vals, rng, args.bootstrap)
            if abs(rate - PROGRESS_EXPECTED[method][LEVELS.index(lv)]) > 1e-9:
                errors.append(
                    f"gate3 {method} {lv}: rate {rate} != Progress expected "
                    f"{PROGRESS_EXPECTED[method][LEVELS.index(lv)]}"
                )
            levels_out[lv] = {
                "success_rate": rate,
                "num_success": k,
                "num_episodes": n,
                "wilson_ci": ci,
                "bootstrap_ci95": boot,
            }
        main_table.append({
            "method": method,
            "label": LABELS[method],
            "short": SHORT[method],
            "levels": levels_out,
        })

    # Cross-check against Progress.md markdown table when present
    progress_checked = False
    if args.progress.exists():
        prog_rows = parse_progress_gate3(args.progress)
        progress_checked = True
        for method in GATE3_METHODS:
            if method not in prog_rows:
                errors.append(f"Progress.md: missing Gate 3 table row for {method}")
            else:
                for i, lv in enumerate(LEVELS):
                    got = main_table[GATE3_METHODS.index(method)]["levels"][lv]["success_rate"]
                    if abs(got - prog_rows[method][i]) > 1e-9:
                        errors.append(
                            f"Progress.md vs gate3_summary mismatch for {method} {lv}: "
                            f"{prog_rows[method][i]} vs {got}"
                        )

    # ------------------------------------------------------------------ #
    # A1 statistics
    # ------------------------------------------------------------------ #
    a1 = load_json(root / "results/analysis/a1_stats/a1_summary.json")
    a1_by = {(r["method"], r["level"]): r for r in a1["main_table"]}
    for a1_name, g3_name in A1_TO_GATE3.items():
        for lv in LEVELS:
            a1_rate = float(a1_by[(a1_name, lv)]["success_rate"])
            g3_rate = g3_by_method[g3_name][f"{lv}_success_rate"]
            if abs(a1_rate - g3_rate) > 1e-12:
                errors.append(f"A1 vs gate3 rate mismatch {a1_name}/{lv}: {a1_rate} vs {g3_rate}")

    b2_a1 = "baseline2_v2_step500"
    focus_vs_b2 = []
    for r in a1["pairwise_level"]:
        if b2_a1 not in (r["method_a"], r["method_b"]):
            continue
        if r["method_a"] == b2_a1:
            other = r["method_b"]
            rate_other, rate_b2 = r["rate_b"], r["rate_a"]
            diff_pp = -r["diff_pp"]
            lo, hi = -r["diff_pp_boot_hi95"], -r["diff_pp_boot_lo95"]
            only_other, only_b2 = r["b_only"], r["a_only"]
        else:
            other = r["method_a"]
            rate_other, rate_b2 = r["rate_a"], r["rate_b"]
            diff_pp = r["diff_pp"]
            lo, hi = r["diff_pp_boot_lo95"], r["diff_pp_boot_hi95"]
            only_other, only_b2 = r["a_only"], r["b_only"]
        focus_vs_b2.append({
            "method_a1": other,
            "method_gate3": next((k for k, v in A1_TO_GATE3.items() if v == other and k in A1_TO_GATE3), None),
            "a1_method": other,
            "level": r["level"],
            "rate_other": rate_other,
            "rate_baseline2": rate_b2,
            "diff_pp": diff_pp,
            "boot_ci95_lo_pp": lo,
            "boot_ci95_hi_pp": hi,
            "only_other": only_other,
            "only_baseline2": only_b2,
            "mcnemar_exact_p": r["mcnemar_exact_p"],
            "mcnemar_p_holm_vs_baseline2": r.get("mcnemar_p_holm_vs_baseline2"),
        })
    # Map A1 method names to gate3 names for readability
    for row in focus_vs_b2:
        row["method"] = {
            "baseline1": "baseline1",
            "baseline2_v2_step500": "baseline2",
            "random_v2": "random_v2",
            "uncertainty_v3": "dagger_uncertainty_v3",
            "residual_potential_50k": "residual_sac_potential",
            "residual_naive_50k": "residual_sac_naive",
        }[row["a1_method"]]

    gate_power = a1["gate_power"]
    l2_l3_gate = [r for r in gate_power if r["level"] in ("L2", "L3")]
    pooled_sig = []
    for r in a1["pairwise_pooled"]:
        if r["pooled_boot_lo95_pp"] > 0 or r["pooled_boot_hi95_pp"] < 0:
            pooled_sig.append(r)
    a1_summary_stats = {
        "n_seeds": 50,
        "bootstrap_resamples": a1.get("bootstrap"),
        "max_holm_p_vs_baseline2": max(
            r["mcnemar_p_holm_vs_baseline2"] for r in focus_vs_b2
        ),
        "min_raw_p_vs_baseline2": min(r["mcnemar_exact_p"] for r in focus_vs_b2),
        "mde80_pp_range_L2_L3": [
            min(r["approx_mde80_pp"] for r in l2_l3_gate),
            max(r["approx_mde80_pp"] for r in l2_l3_gate),
        ],
        "mde80_rel_pct_range_L2_L3": [
            100.0 * min(r["approx_mde80_rel"] for r in l2_l3_gate),
            100.0 * max(r["approx_mde80_rel"] for r in l2_l3_gate),
        ],
        "gate_margin_excluded_rows": [
            {
                "method": r["method"],
                "level": r["level"],
                "upper95_one_sided_pp": r["upper95_one_sided_pp"],
                "gate_threshold_rel15_pp": r["gate_threshold_rel15_pp"],
            }
            for r in gate_power
            if r["gate_margin_excluded_at_95"]
        ],
        "pooled_effects_excluding_zero": pooled_sig,
    }

    # ------------------------------------------------------------------ #
    # Gate 2 + uncertainty v1/v2/v3 versions
    # ------------------------------------------------------------------ #
    gate2 = load_json(root / "results/gate2/summary_v3/gate2_summary.json")
    g2_table = {r["method"]: r for r in gate2["table"]}
    for lv in LEVELS:
        for m_g2, m_g3 in (("baseline1", "baseline1"), ("baseline2", "baseline2"),
                           ("random", "random_v2"), ("uncertainty", "dagger_uncertainty_v3")):
            if abs(g2_table[m_g2][f"{lv}_success_rate"] - g3_by_method[m_g3][f"{lv}_success_rate"]) > 1e-12:
                errors.append(f"gate2 vs gate3 mismatch {m_g2}/{lv}")

    versions = {}
    for ver, rel in (
        ("v1", "dagger_runs/uncertainty/final_eval/summary.json"),
        ("v2", "dagger_runs/uncertainty_v2/final_eval/summary.json"),
        ("v3", "dagger_runs/uncertainty_v3/final_eval/summary.json"),
    ):
        p = root / rel
        if not p.exists():
            errors.append(f"missing uncertainty {ver} summary: {p}")
            continue
        s = load_json(p)
        versions[ver] = {
            lv: {
                "success_rate": s["levels"][lv]["success_rate"],
                "num_success": s["levels"][lv]["num_success"],
                "num_episodes": s["levels"][lv]["num_episodes"],
            }
            for lv in LEVELS
        }

    # ------------------------------------------------------------------ #
    # B6 checkpoint curve
    # ------------------------------------------------------------------ #
    ckpt = load_json(root / "results/gate3/ckpt_curve/ckpt_curve_summary.json")
    curve_rows = []
    for row in ckpt["rows"]:
        levels_out = {}
        for lv in LEVELS:
            e = row["levels"].get(lv)
            if not e:
                continue
            levels_out[lv] = {
                "success_rate": e["success_rate"],
                "num_success": e["num_success"],
                "num_episodes": e["num_episodes"],
                "wilson_ci": e.get("wilson_ci"),
                "mean_residual_norm": e.get("mean_residual_norm"),
            }
        curve_rows.append({
            "method": row["method"],
            "step": int(row["step"]),
            "levels": levels_out,
        })
    # Cross-check final 50k rows against the Gate 3 main table
    for method_key, g3_key in (("potential", "residual_sac_potential"), ("naive", "residual_sac_naive")):
        row50 = next(r for r in curve_rows if r["method"] == method_key and r["step"] == 50000)
        for lv in LEVELS:
            if abs(row50["levels"][lv]["success_rate"] - g3_by_method[g3_key][f"{lv}_success_rate"]) > 1e-12:
                errors.append(f"ckpt curve 50k mismatch {method_key}/{lv}")
    curve_best = {}
    for method_key in ("potential", "naive"):
        rs = [r for r in curve_rows if r["method"] == method_key]
        best = {}
        for lv in ["L0", "L2", "L3"]:
            best_row = max(rs, key=lambda r: (r["levels"][lv]["success_rate"], -r["step"]))
            best[lv] = {
                "step": best_row["step"],
                "success_rate": best_row["levels"][lv]["success_rate"],
                "num_success": best_row["levels"][lv]["num_success"],
            }
        curve_best[method_key] = best

    # ------------------------------------------------------------------ #
    # A3 trigger diagnostics (including ROC curves)
    # ------------------------------------------------------------------ #
    a3 = load_json(root / "results/analysis/a3_trigger/a3_summary.json")
    ep_roc_rows = list(csv.DictReader((root / "results/analysis/a3_trigger/roc_curve.csv").open()))
    ep_roc = sorted(
        [{"fpr": float(r["fpr"]), "tpr": float(r["tpr"]), "threshold": float(r["threshold"])}
         for r in ep_roc_rows],
        key=lambda r: (r["fpr"], r["tpr"]),
    )
    warm_replans = [
        r for r in csv.DictReader((root / "results/analysis/a3_trigger/replan_episode_rows.csv").open())
        if r["group"] == "warm"
    ]
    replan_roc = roc_points(
        [float(r["sigma_6d"]) for r in warm_replans],
        [int(r["label_failure"]) for r in warm_replans],
    )
    v3_rounds = []
    for rnd in (1, 2, 3):
        d = a3["rollout_groups"]["uncertainty_v3"].get(f"round_{rnd}")
        if not d:
            continue
        ov = d["overall"]
        v3_rounds.append({
            "round": rnd,
            "success_rate_with_expert": ov["success_rate"],
            "interventions_per_episode_mean": ov["interventions_per_episode_mean"],
            "interventions_total": ov["interventions_total"],
            "stall_trigger_share_of_interventions": ov["stall_trigger_share_of_interventions"],
            "episodes_with_any_intervention": ov["episodes_with_any_intervention"],
            "episodes_with_ge2_interventions": ov["episodes_with_ge2_interventions"],
            "episodes_with_any_stall": ov["episodes_with_any_stall"],
            "success_rate_given_intervention": ov["success_rate_given_intervention"],
            "n_given_intervention": ov["n_given_intervention"],
            "success_rate_no_intervention": ov["success_rate_no_intervention"],
            "n_no_intervention": ov["n_no_intervention"],
            "failed_episodes_with_intervention": ov["failed_episodes_with_intervention"],
            "expert_steps_per_episode_mean": ov["expert_steps_per_episode_mean"],
            "written_segments_total": ov["written_segments_total"],
        })
    op = a3["operating_point_at_tau"]
    trigger_section = {
        "calibration_n": {"n_failure": a3["episode_metrics"]["max_sigma"]["n_pos_failure"],
                          "n_success": a3["episode_metrics"]["max_sigma"]["n_neg_success"]},
        "episode_metrics": a3["episode_metrics"],
        "per_level_episode": a3["per_level_episode"],
        "stall_binary_predictor": a3["stall_binary_predictor"],
        "stall_timing_by_level": a3["stall_timing_by_level"],
        "logistic_no_stall": a3["logistic_failure_model_no_stall"],
        "operating_point_at_tau": {
            k: op[k] for k in (
                "tau", "tp", "fp", "tn", "fn", "tpr", "fpr", "youden_j",
                "ppv", "npv", "trigger_rate", "tpr_wilson95", "fpr_wilson95",
                "ppv_wilson95",
            ) if k in op
        },
        "operating_point_inclusive": a3["operating_point_at_tau"].get("inclusive_operator_at_tau"),
        "stored_matches_inclusive": a3["operating_point_at_tau"].get("stored_matches_inclusive"),
        "replan_summary": a3["replan_summary"],
        "calibration_bins": a3["calibration_bins"],
        "roc_episode_max_sigma": ep_roc,
        "roc_replan_warm": replan_roc,
        "v3_rounds": v3_rounds,
        "v3_final_eval_levels": a3["rollout_groups"]["uncertainty_v3"].get("final_eval_levels"),
    }

    # ------------------------------------------------------------------ #
    # A4 reward diagnostics + full 600-point grid for figure 4
    # ------------------------------------------------------------------ #
    a4 = load_json(root / "results/analysis/a4_reward/a4_summary.json")
    grid_rows = []
    with (root / "results/analysis/a4_reward/a4_hackability_grid.csv").open() as f:
        for r in csv.DictReader(f):
            grid_rows.append({
                "alpha": float(r["alpha"]),
                "beta": float(r["beta"]),
                "success_bonus": float(r["success_bonus"]),
                "horizon": float(r["horizon"]),
                "d_hover": float(r["d_hover"]),
                "hover_return": float(r["hover_return"]),
                "success_return": float(r["success_return"]),
                "hover_minus_success": float(r["hover_minus_success"]),
                "hackable": float(r["hackable"]),
                "critical_hover_distance_m": float(r["critical_hover_distance_m"]),
            })
    if len(grid_rows) != 600:
        errors.append(f"A4 hackability grid expected 600 rows, got {len(grid_rows)}")
    reward_section = {
        "scenario": a4["scenario"],
        "scale_stats": a4["scale_stats"],
        "train_outcome_returns": a4["train_outcome_returns"],
        "eval_behavior": a4["eval_behavior"],
        "fisher_hover_tests": a4["fisher_hover_tests"],
        "reward_scenarios": a4["reward_scenarios"],
        "hackability_grid_size": a4["hackability_grid_size"],
        "hackability_grid_hackable_fraction": a4["hackability_grid_hackable_fraction"],
        "hackability_by_param": a4["hackability_by_param"],
        "training_eval_gap": a4["training_eval_gap"],
        "corrected_assessment": a4["corrected_assessment"],
        "hackability_grid": grid_rows,
    }

    feature_probe_path = root / "results/gate3/feature_probe.json"
    feature_probe = load_json(feature_probe_path) if feature_probe_path.exists() else None

    # ------------------------------------------------------------------ #
    # A5 audit
    # ------------------------------------------------------------------ #
    a5 = load_json(root / "results/analysis/a5_audit/a5_summary.json")
    recompute_mismatches = [
        r for r in a5["summary_recompute"]
        if r.get("mismatch_fields") or r.get("stored_by_seed_file_matches") is False
    ]
    if recompute_mismatches:
        errors.append(f"A5 summary recompute mismatches: {recompute_mismatches[:3]}")
    noise_ok = True
    noise_compact = {}
    for method, fields in a5["noise_identity_vs_baseline1"].items():
        noise_compact[method] = {}
        for field, c in fields.items():
            noise_compact[method][field] = {
                "exact": c["exact"], "max_abs_diff": c["max_abs_diff"],
            }
            if c["exact"] != 200:
                noise_ok = False
                errors.append(f"A5 noise mismatch {method}/{field}: {c['exact']}/200")
    if not noise_ok:
        errors.append("A5 paired-noise identity failed")
    for row in a5["checkpoint_manifest"]:
        if row.get("checkpoint_sha256_matches") is not True or row.get("checkpoint_exists") is not True:
            errors.append(f"A5 checkpoint mismatch: {row['method']}")
    missing_init = [
        m for m, v in a5["init_state_hash"].items() if v["n_present"] == 0
    ]
    audit_section = {
        "grid_checks": a5["grid_checks"],
        "summary_recompute_mismatch_count": len(recompute_mismatches),
        "noise_identity_vs_baseline1": noise_compact,
        "noise_identity_all_200_exact": noise_ok,
        "init_state_hash": a5["init_state_hash"],
        "init_state_hash_known_missing": missing_init,
        "camera_overlap": a5["camera_overlap"],
        "checkpoint_manifest": a5["checkpoint_manifest"],
        "gate0_vs_gate1_l0": a5["gate0_vs_gate1_l0"],
        "code_sha256": a5["code_sha256"],
        "all_grid_200_paired": all(
            v["num_records"] == 200 and v["unique_keys"] == 200
            and v["duplicates"] == 0 and v["missing_keys"] == 0
            and v["extra_keys"] == 0 and v["non_bool_success"] == 0
            for v in a5["grid_checks"].values()
        ),
    }
    # Sanity: expected missing init-state telemetry (documented limitation)
    expected_missing = {"residual_potential_50k", "residual_naive_50k"}
    if set(missing_init) != expected_missing:
        errors.append(f"unexpected init_state_hash gap: {missing_init}")

    if errors:
        print("W1 CROSS-CHECK FAILED:", file=sys.stderr)
        for e in errors:
            print(" -", e, file=sys.stderr)
        return 1

    payload = {
        "schema_version": 1,
        "description": "Single source of truth for the wrap-up report (from persisted results only)",
        "sources": {
            "root": "<data_root>",
            "files": [
                "results/gate3/summary/gate3_summary.json",
                "results/gate2/summary_v3/gate2_summary.json",
                "results/gate3/ckpt_curve/ckpt_curve_summary.json",
                "results/analysis/a1_stats/a1_summary.json",
                "results/analysis/a3_trigger/a3_summary.json",
                "results/analysis/a4_reward/a4_summary.json",
                "results/analysis/a5_audit/a5_summary.json",
            ],
        },
        "cross_checks": {"progress_md_checked": bool(progress_checked)},
        "method_labels": {
            m: {"label": LABELS[m], "short": SHORT[m]} for m in GATE3_METHODS
        },
        "main_table": main_table,
        "statistics_a1": {
            "summary": a1_summary_stats,
            "pairwise_vs_baseline2": focus_vs_b2,
            "gate_power": gate_power,
            "pairwise_pooled": a1["pairwise_pooled"],
        },
        "gate2": {
            "gate": gate2["gate2"],
            "table": gate2["table"],
            "rollouts": gate2["rollouts"],
            "uncertainty_versions": versions,
        },
        "gate3": {
            "gate": gate3["gate3"],
            "paired_mcnemar": gate3["paired_mcnemar"],
            "checkpoint_curve": {
                "rows": curve_rows,
                "best_by_level_within_curve": curve_best,
                "baseline_refs": {
                    "baseline1": {lv: g3_by_method["baseline1"][f"{lv}_success_rate"] for lv in LEVELS},
                    "baseline2": {lv: g3_by_method["baseline2"][f"{lv}_success_rate"] for lv in LEVELS},
                },
            },
        },
        "trigger_a3": trigger_section,
        "reward_a4": reward_section,
        "feature_probe_t4": feature_probe,
        "audit_a5": audit_section,
    }
    # Scrub absolute run-specific paths before publishing the report data.
    root_prefix = str(root).rstrip("/") + "/"

    def _relpath(value: str) -> str:
        if value.startswith(root_prefix):
            value = value[len(root_prefix):]
        value = value.replace(root_prefix, "")
        # Generic scrub for absolute paths copied from another machine:
        # /data/<user>/<project>/..., /home/<user>/<repo>/..., /tmp/<dir>/...
        value = re.sub(r"^/(?:data|home|mnt|share)/[^/]+/[^/]+/", "", value)
        value = re.sub(r"^/tmp/[^/]+/", "", value)
        return value

    def _scrub(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _scrub(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_scrub(v) for v in obj]
        if isinstance(obj, str):
            return _relpath(obj)
        return obj

    payload = _scrub(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"W1 OK: wrote {args.output} ({args.output.stat().st_size} bytes)")
    print("  cross-checks passed: Progress.md, gate2/3, A1, A5 recompute/noise/checkpoints, ckpt curve, A4 grid")
    print(f"  main table methods: {len(main_table)}; a1 focused rows: {len(focus_vs_b2)}; "
          f"trigger v3 rounds: {len(v3_rounds)}; grid rows: {len(grid_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
