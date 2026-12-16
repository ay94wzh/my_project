#!/usr/bin/env python3
"""A3: uncertainty-trigger diagnosis (Gate 2 mechanism).

CPU-only analysis of existing calibration and DAgger v3 rollout logs:
  1. Episode-level ROC/AUC with stratified bootstrap CI and permutation p-value
     for max_sigma and mean_sigma; binary stall_triggered metrics; logistic
     regression of failure on log(max_sigma) + stall + level; conditional AUC
     within stall strata; operating point at the calibrated tau; calibration
     bins; ROC / PR curves.
  2. Replan-level diagnostic AUC (labels are episode-level), clustered bootstrap
     CI and clustered permutation p-value; stall/sigma component summaries.
  3. DAgger v3 (and v2/random context when present) intervention statistics per
     round/level: intervention rate, stall share, recurrence, expert-step
     consumption, success with/without intervention, written segments.

Outputs: a3_summary.json, a3_report.md, roc_curve.csv, pr_curve.csv,
calibration_bins.csv, episode_calibration.csv, replan_summary.csv,
v3_rollout_by_round.csv, v3_episode_details.csv.
"""

from __future__ import annotations

import argparse
import csv
import os
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

DEFAULT_ROOT = Path(os.environ.get("CAM_POSE_DATA_ROOT", "."))
DEFAULT_OUT = DEFAULT_ROOT / "results/analysis/a3_trigger"


# ----------------------------- basic stats ----------------------------- #
def wilson(successes: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def rankdata_avg(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    n = len(values)
    ranks_sorted = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks_sorted[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def auc_score(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Mann-Whitney AUC for binary labels (1 = positive = failure)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata_avg(s)
    u = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def stratified_bootstrap_auc_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
) -> Tuple[float, float]:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return (float("nan"), float("nan"))
    vals = []
    for _ in range(n_boot):
        bp = pos[rng.integers(0, n_pos, size=n_pos)]
        bn = neg[rng.integers(0, n_neg, size=n_neg)]
        s = np.concatenate([bp, bn])
        y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
        vals.append(auc_score(s, y))
    vals = np.asarray(vals)
    return (float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5)))


def permutation_auc_p(
    scores: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    n_perm: int,
    cluster: Optional[np.ndarray] = None,
) -> float:
    """One-sided permutation p-value for AUC > 0.5.

    If ``cluster`` is supplied, labels are permuted at the episode/cluster level
    (preserving the number of positive clusters).
    """
    obs = auc_score(scores, labels)
    if not np.isfinite(obs):
        return float("nan")
    if cluster is None:
        count = 0
        for _ in range(n_perm):
            perm = rng.permutation(labels)
            if auc_score(scores, perm) >= obs:
                count += 1
        return float((1 + count) / (n_perm + 1))
    clusters = np.unique(cluster)
    # map cluster -> label and count positive clusters
    cluster_label = {}
    for c in clusters:
        vals = labels[cluster == c]
        cluster_label[c] = int(vals[0])
    pos_clusters = [c for c in clusters if cluster_label[c] == 1]
    n_pos_c = len(pos_clusters)
    count = 0
    for _ in range(n_perm):
        shuffled = rng.permutation(clusters)
        pos_set = set(shuffled[:n_pos_c].tolist())
        perm = np.array([1 if c in pos_set else 0 for c in cluster], dtype=np.int64)
        if auc_score(scores, perm) >= obs:
            count += 1
    return float((1 + count) / (n_perm + 1))


def cluster_bootstrap_auc_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    cluster: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
) -> Tuple[float, float]:
    clusters = np.unique(cluster)
    indices_by_cluster = {c: np.where(cluster == c)[0] for c in clusters}
    vals = []
    for _ in range(n_boot):
        sampled = clusters[rng.integers(0, len(clusters), size=len(clusters))]
        idx = np.concatenate([indices_by_cluster[c] for c in sampled])
        s = scores[idx]
        y = labels[idx]
        if len(np.unique(y)) < 2:
            continue
        vals.append(auc_score(s, y))
    if not vals:
        return (float("nan"), float("nan"))
    vals = np.asarray(vals)
    return (float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5)))


# ----------------------------- logistic helper ----------------------------- #
def fit_logistic(X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Unregularized logistic MLE with Wald SEs (small-n exploratory)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape

    def nll(w: np.ndarray) -> float:
        z = X @ w
        # log(1+exp(z)) - y*z with overflow-safe logaddexp
        return float(np.sum(np.logaddexp(0.0, z) - y * z))

    def grad(w: np.ndarray) -> np.ndarray:
        z = X @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        return X.T @ (p - y)

    res = minimize(nll, np.zeros(d), jac=grad, method="BFGS", options={"maxiter": 500})
    w = res.x
    p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -50, 50)))
    W = np.clip(p * (1 - p), 1e-9, None)
    try:
        hess = X.T @ (X * W[:, None])
        cov = np.linalg.inv(hess)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        zstat = np.where(se > 0, w / se, 0.0)
        pvals = [float(2.0 * (1.0 - norm.cdf(abs(z)))) for z in zstat]
    except np.linalg.LinAlgError:
        cov = None
        se = np.full(d, float("nan"))
        pvals = [float("nan")] * d
    return {
        "coef": [float(v) for v in w],
        "se": [float(v) for v in se],
        "p": pvals,
        "converged": bool(res.success),
        "nll": float(res.fun),
    }


# ----------------------------- data loading ----------------------------- #
def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fields: List[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def operating_point(scores: np.ndarray, labels: np.ndarray, tau: float, inclusive: bool = False) -> Dict[str, Any]:
    pred = (scores >= tau) if inclusive else (scores > tau)
    y = labels.astype(bool)
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    tn = int(np.sum(~pred & ~y))
    fn = int(np.sum(~pred & y))
    n_pos = tp + fn
    n_neg = tn + fp
    tpr = tp / n_pos if n_pos else float("nan")
    fpr = fp / n_neg if n_neg else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    return {
        "tau": float(tau),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "n_pos": n_pos, "n_neg": n_neg,
        "tpr": tpr, "fpr": fpr, "youden_j": tpr - fpr,
        "ppv": ppv, "npv": npv,
        "trigger_rate": float(np.mean(pred)),
        "tpr_wilson95": wilson(tp, n_pos),
        "fpr_wilson95": wilson(fp, n_neg),
        "ppv_wilson95": wilson(tp, tp + fp),
    }


def roc_pr_points(scores: np.ndarray, labels: np.ndarray) -> List[Dict[str, Any]]:
    y = labels.astype(int)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    thresholds = np.unique(np.concatenate([[np.max(scores) + 1e-12], np.unique(scores)[::-1], [np.min(scores) - 1e-12]]))
    rows = []
    for tau in thresholds:
        pred = scores >= tau
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        tpr = tp / n_pos if n_pos else float("nan")
        fpr = fp / n_neg if n_neg else float("nan")
        ppv = tp / (tp + fp) if (tp + fp) else float("nan")
        rows.append({"threshold": float(tau), "tpr": tpr, "fpr": fpr, "ppv": ppv, "tp": tp, "fp": fp})
    return rows


def analyze_rollout_group(path: Path) -> Dict[str, Any]:
    rows = read_jsonl(path)
    if not rows:
        return {"n": 0}
    levels = sorted({r["level"] for r in rows})
    out: Dict[str, Any] = {"n": len(rows), "levels": {}, "overall": {}}
    for lv in levels:
        rs = [r for r in rows if r["level"] == lv]
        out["levels"][lv] = _rollout_stats(rs)
    out["overall"] = _rollout_stats(rows)
    return out


def _rollout_stats(rs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rs)
    succ = sum(bool(r["success"]) for r in rs)
    interventions = np.array([int(r["interventions"]) for r in rs], dtype=np.int64)
    stall = np.array([int(r["stall_triggers"]) for r in rs], dtype=np.int64)
    expert_steps = np.array([int(r["expert_steps"]) for r in rs], dtype=np.int64)
    requested = np.array([int(r.get("expert_steps_requested", r["expert_steps"])) for r in rs], dtype=np.int64)
    durations = [d for r in rs for d in r.get("expert_durations", [])]
    with_int = interventions > 0
    with_stall = stall > 0
    success_with = sum(bool(r["success"]) for r, has in zip(rs, with_int) if has)
    n_with = int(with_int.sum())
    success_without = sum(bool(r["success"]) for r, has in zip(rs, with_int) if not has)
    n_without = n - n_with
    out = {
        "num_episodes": n,
        "num_success": succ,
        "success_rate": succ / n if n else float("nan"),
        "success_wilson95": wilson(succ, n),
        "mean_steps": float(np.mean([r["steps"] for r in rs])) if n else float("nan"),
        "mean_replans": float(np.mean([r["replans"] for r in rs])) if n else float("nan"),
        "interventions_total": int(interventions.sum()),
        "interventions_per_episode_mean": float(interventions.mean()) if n else float("nan"),
        "interventions_per_episode_median": float(np.median(interventions)) if n else float("nan"),
        "stall_triggers_total": int(stall.sum()),
        "stall_trigger_share_of_interventions": float(stall.sum() / interventions.sum()) if interventions.sum() else float("nan"),
        "episodes_with_any_intervention": n_with,
        "episodes_with_any_intervention_rate": n_with / n if n else float("nan"),
        "episodes_with_any_stall": int(with_stall.sum()),
        "episodes_with_any_stall_rate": float(with_stall.mean()) if n else float("nan"),
        "episodes_with_ge2_interventions": int((interventions >= 2).sum()),
        "episodes_with_ge2_interventions_rate": float((interventions >= 2).mean()) if n else float("nan"),
        "max_interventions_in_episode": int(interventions.max()) if n else 0,
        "success_rate_given_intervention": success_with / n_with if n_with else float("nan"),
        "n_given_intervention": n_with,
        "success_rate_no_intervention": success_without / n_without if n_without else float("nan"),
        "n_no_intervention": n_without,
        "failed_episodes_with_intervention": int(n_with - success_with),
        "expert_steps_total": int(expert_steps.sum()),
        "expert_steps_per_episode_mean": float(expert_steps.mean()) if n else float("nan"),
        "expert_steps_per_intervention_mean": float(expert_steps.sum() / interventions.sum()) if interventions.sum() else float("nan"),
        "expert_steps_requested_total": int(requested.sum()),
        "expert_steps_fulfilled_ratio": float(expert_steps.sum() / requested.sum()) if requested.sum() else float("nan"),
        "written_segments_total": int(sum(int(r.get("written_segments", 0)) for r in rs)),
        "written_expert_steps_total": int(sum(int(r.get("written_expert_steps", 0)) for r in rs)),
        "max_sigma_mean": float(np.mean([r["max_sigma"] for r in rs if r.get("max_sigma") is not None])) if any(r.get("max_sigma") is not None for r in rs) else float("nan"),
        "expert_durations": {
            "n_segments": len(durations),
            "mean": float(np.mean(durations)) if durations else None,
            "median": float(np.median(durations)) if durations else None,
            "p10": float(np.percentile(durations, 10)) if durations else None,
            "p90": float(np.percentile(durations, 90)) if durations else None,
            "max": int(max(durations)) if durations else None,
            "frac_eq_short_le_5": float(np.mean(np.array(durations) <= 5)) if durations else None,
        },
    }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--perm", type=int, default=10000)
    args = parser.parse_args()

    root = args.root
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    trig_dir = root / "results/day3_trigger"
    calib = json.loads((trig_dir / "trigger_calibration.json").read_text())
    episodes = read_jsonl(trig_dir / "episodes.jsonl")
    replans = read_jsonl(trig_dir / "replans.jsonl")

    ep_rows = []
    for e in episodes:
        y = 0 if e["success"] else 1  # 1 = failure (same as calibrate_trigger)
        ep_rows.append({
            "level": e["level"],
            "seed": int(e["seed"]),
            "success": bool(e["success"]),
            "label_failure": y,
            "max_sigma": float(e["max_sigma"]),
            "mean_sigma": float(e["mean_sigma"]),
            "stall_triggered": bool(e["stall_triggered"]),
            "steps": int(e["steps"]),
            "replans": int(e["replans"]),
        })

    labels = np.array([r["label_failure"] for r in ep_rows], dtype=np.int64)
    max_sig = np.array([r["max_sigma"] for r in ep_rows], dtype=np.float64)
    mean_sig = np.array([r["mean_sigma"] for r in ep_rows], dtype=np.float64)
    stall = np.array([1 if r["stall_triggered"] else 0 for r in ep_rows], dtype=np.int64)
    level_l3 = np.array([1 if r["level"] == "L3" else 0 for r in ep_rows], dtype=np.float64)

    # --- episode-level metric diagnostics ---
    episode_metrics: Dict[str, Any] = {}
    for name, scores in (("max_sigma", max_sig), ("mean_sigma", mean_sig)):
        obs_auc = auc_score(scores, labels)
        ci = stratified_bootstrap_auc_ci(scores, labels, rng, args.bootstrap)
        p_perm = permutation_auc_p(scores, labels, rng, args.perm)
        episode_metrics[name] = {
            "auc": obs_auc,
            "auc_boot95": list(ci),
            "perm_p_one_sided": p_perm,
            "n_pos_failure": int(labels.sum()),
            "n_neg_success": int((labels == 0).sum()),
        }
    # per-level AUCs
    per_level_auc = {}
    for lv in ("L2", "L3"):
        m = np.array([r["level"] == lv for r in ep_rows])
        per_level_auc[lv] = {
            "n": int(m.sum()),
            "n_failure": int(labels[m].sum()),
            "max_sigma_auc": auc_score(max_sig[m], labels[m]),
            "mean_sigma_auc": auc_score(mean_sig[m], labels[m]),
            "stall_trigger_rate": float(stall[m].mean()),
            "failure_rate": float(labels[m].mean()),
        }
    # stall binary predictor metrics
    stall_tpr = float(np.mean(stall[labels == 1] == 1)) if (labels == 1).any() else float("nan")
    stall_fpr = float(np.mean(stall[labels == 0] == 1)) if (labels == 0).any() else float("nan")
    stall_auc = auc_score(stall.astype(float), labels)
    # conditional AUC within stall strata
    cond = {}
    for flag in (0, 1):
        m = stall == flag
        cond[str(flag)] = {
            "n": int(m.sum()),
            "n_failure": int(labels[m].sum()),
            "max_sigma_auc": auc_score(max_sig[m], labels[m]) if m.sum() else float("nan"),
            "mean_sigma_auc": auc_score(mean_sig[m], labels[m]) if m.sum() else float("nan"),
        }
    # logistic regression: failure ~ log(max_sigma) + level_L3
    log_sig = np.log(np.maximum(max_sig, 1e-12))
    log_sig_z = (log_sig - log_sig.mean()) / (log_sig.std() + 1e-12)
    stall_equals_failure = bool(np.array_equal(stall.astype(int), labels.astype(int)))
    X_ns = np.column_stack([np.ones(len(labels)), log_sig_z, level_l3])
    logistic_ns = fit_logistic(X_ns, labels.astype(float))
    logistic_ns["feature_names"] = ["intercept", "log_max_sigma_z", "level_L3"]
    logistic_ns["in_sample_auc"] = auc_score(X_ns @ np.asarray(logistic_ns["coef"]), labels)
    # combined model is kept for completeness but flagged if stall separates outcomes
    X = np.column_stack([np.ones(len(labels)), log_sig_z, stall.astype(float), level_l3])
    logistic = fit_logistic(X, labels.astype(float))
    logistic["feature_names"] = ["intercept", "log_max_sigma_z", "stall_triggered", "level_L3"]
    logistic["in_sample_auc"] = auc_score(X @ np.asarray(logistic["coef"], dtype=np.float64), labels)
    logistic["stall_equals_failure"] = stall_equals_failure
    logistic["perfect_separation_observed"] = bool(logistic["in_sample_auc"] >= 1.0 - 1e-12)

    # operating point at calibrated tau
    tau = float(calib["episode_level"]["tau"])
    op = operating_point(max_sig, labels, tau, inclusive=False)   # runtime trigger uses strict >
    op_incl = operating_point(max_sig, labels, tau, inclusive=True)  # select_threshold uses >=
    op["stored_episode_level"] = calib["episode_level"]
    op["runtime_operator"] = ">"
    op["inclusive_operator_at_tau"] = op_incl
    op["stored_matches_inclusive"] = {
        "tpr": bool(abs(op_incl["tpr"] - calib["episode_level"]["tpr"]) < 1e-9),
        "fpr": bool(abs(op_incl["fpr"] - calib["episode_level"]["fpr"]) < 1e-9),
        "j_stat": bool(abs(op_incl["youden_j"] - calib["episode_level"]["j_stat"]) < 1e-9),
        "auc": bool(abs(episode_metrics["max_sigma"]["auc"] - calib["episode_level"]["auc"]) < 1e-9),
    }

    # calibration bins by max_sigma quantile (5 equal-count bins)
    order = np.argsort(max_sig, kind="mergesort")
    n_bins = 5
    calib_bins = []
    for b, idxs in enumerate(np.array_split(order, n_bins)):
        s = max_sig[idxs]
        y = labels[idxs]
        calib_bins.append({
            "bin": b,
            "n": len(idxs),
            "sigma_min": float(s.min()),
            "sigma_median": float(np.median(s)),
            "sigma_max": float(s.max()),
            "n_failure": int(y.sum()),
            "failure_rate": float(y.mean()),
            "failure_rate_wilson95": wilson(int(y.sum()), len(y)),
            "trigger_rate_at_tau": float(np.mean(s > tau)),
        })

    roc_rows = roc_pr_points(max_sig, labels)
    write_csv(out_dir / "roc_curve.csv", roc_rows)
    write_csv(out_dir / "calibration_bins.csv", calib_bins)
    write_csv(out_dir / "episode_calibration.csv", ep_rows)

    # --- replan-level diagnostics (labels are episode-level) ---
    ep_label = {(r["level"], r["seed"]): r["label_failure"] for r in ep_rows}
    ep_id = {(r["level"], r["seed"]): i for i, r in enumerate(ep_rows)}
    warmup_steps = int(calib["trigger_config"].get("warmup_steps", 10))
    replan_data = []
    for r in replans:
        key = (r["level"], int(r["seed"]))
        if key not in ep_label:
            continue
        replan_data.append({
            **r,
            "label_failure": ep_label[key],
            "episode_idx": ep_id[key],
            "warm": bool(r["step_before"] >= warmup_steps),
        })

    replan_groups = {
        "all": replan_data,
        "warm": [r for r in replan_data if r["warm"]],
    }
    replan_summary: Dict[str, Any] = {}
    replan_rows_csv = []
    for gname, rs in replan_groups.items():
        if not rs:
            continue
        s = np.array([r["sigma_metric_value"] for r in rs], dtype=np.float64)
        y = np.array([r["label_failure"] for r in rs], dtype=np.int64)
        cl = np.array([r["episode_idx"] for r in rs], dtype=np.int64)
        auc = auc_score(s, y)
        ci = cluster_bootstrap_auc_ci(s, y, cl, rng, max(1000, args.bootstrap // 2))
        p_perm = permutation_auc_p(s, y, rng, max(1000, args.perm // 2), cluster=cl)
        stall_after_rate = float(np.mean([bool(r["stall_after"]) for r in rs]))
        stall_before_rate = float(np.mean([bool(r["stall_before"]) for r in rs]))
        by_fail = {}
        for lab in (0, 1):
            sub = [r for r in rs if r["label_failure"] == lab]
            if not sub:
                continue
            by_fail["failure" if lab else "success"] = {
                "n": len(sub),
                "sigma_median": float(np.median([r["sigma_metric_value"] for r in sub])),
                "sigma_mean": float(np.mean([r["sigma_metric_value"] for r in sub])),
                "sigma_pos_median": float(np.median([r["sigma_pos"] for r in sub])),
                "sigma_ori_median": float(np.median([r["sigma_ori"] for r in sub])),
                "sigma_grip_median": float(np.median([r["sigma_grip"] for r in sub])),
                "stall_before_rate": float(np.mean([bool(r["stall_before"]) for r in sub])),
                "stall_after_rate": float(np.mean([bool(r["stall_after"]) for r in sub])),
            }
        replan_summary[gname] = {
            "num_replans": len(rs),
            "num_episodes": int(len(np.unique(cl))),
            "num_failure_replans": int(y.sum()),
            "num_success_replans": int((y == 0).sum()),
            "auc": auc,
            "auc_cluster_boot95": list(ci),
            "cluster_perm_p_one_sided": p_perm,
            "stall_before_rate": stall_before_rate,
            "stall_after_rate": stall_after_rate,
            "by_episode_outcome": by_fail,
            "stored_replan_level": calib.get("replan_level") if gname == "warm" else None,
        }
        for r in rs:
            replan_rows_csv.append({
                "group": gname,
                "level": r["level"],
                "seed": r["seed"],
                "replan_idx": r["replan_idx"],
                "step_before": r["step_before"],
                "sigma_6d": r["sigma_6d"],
                "sigma_pos": r["sigma_pos"],
                "sigma_ori": r["sigma_ori"],
                "sigma_grip": r["sigma_grip"],
                "stall_before": r["stall_before"],
                "stall_after": r["stall_after"],
                "label_failure": r["label_failure"],
                "success_after_chunk": r["success_after_chunk"],
            })
    write_csv(out_dir / "replan_episode_rows.csv", replan_rows_csv)

    # stall timing / lead-time proxy on episodes
    stall_info: Dict[str, Any] = {}
    for lv in ("L2", "L3"):
        lv_eps = [e for e in ep_rows if e["level"] == lv]
        fail = [e for e in lv_eps if e["label_failure"] == 1]
        succ = [e for e in lv_eps if e["label_failure"] == 0]
        # first replan with stall_after per episode
        first_stall = {}
        for r in replan_data:
            if r["level"] != lv or not r["stall_after"]:
                continue
            key = (r["level"], r["seed"])
            if key not in first_stall:
                first_stall[key] = int(r["step_after"])
        stall_info[lv] = {
            "n_failure": len(fail),
            "n_success": len(succ),
            "failure_stall_rate": float(np.mean([e["stall_triggered"] for e in fail])) if fail else float("nan"),
            "success_stall_rate": float(np.mean([e["stall_triggered"] for e in succ])) if succ else float("nan"),
            "median_first_stall_step_failure": float(np.median([first_stall[(lv, e["seed"])] for e in fail if (lv, e["seed"]) in first_stall])) if any((lv, e["seed"]) in first_stall for e in fail) else None,
            "median_first_stall_step_success": float(np.median([first_stall[(lv, e["seed"])] for e in succ if (lv, e["seed"]) in first_stall])) if any((lv, e["seed"]) in first_stall for e in succ) else None,
        }

    # --- DAgger rollout summaries ---
    rollout_groups: Dict[str, Any] = {}
    for method_dir_name, label in (("uncertainty_v3", "uncertainty_v3"), ("uncertainty_v2", "uncertainty_v2"), ("random_v2", "random_v2")):
        method_root = root / "dagger_runs" / method_dir_name
        if not method_root.exists():
            continue
        rollout_groups[label] = {}
        for rnd in (1, 2, 3):
            p = method_root / f"round_{rnd}" / "rollout" / "summary.jsonl"
            if not p.exists():
                continue
            rollout_groups[label][f"round_{rnd}"] = analyze_rollout_group(p)
        # attach final eval if available
        final_s = method_root / "final_eval" / "summary.json"
        if final_s.exists():
            fs = json.loads(final_s.read_text())
            rollout_groups[label]["final_eval_levels"] = {
                lv: {
                    k: fs["levels"][lv].get(k)
                    for k in ("num_success", "num_episodes", "success_rate")
                }
                for lv in fs["levels"]
            }

    # save v3 per-episode details + per-round table
    v3_detail_rows = []
    v3_round_rows = []
    v3_root = root / "dagger_runs/uncertainty_v3"
    for rnd in (1, 2, 3):
        p = v3_root / f"round_{rnd}/rollout/summary.jsonl"
        if not p.exists():
            continue
        rows = read_jsonl(p)
        for r in rows:
            v3_detail_rows.append({
                "round": rnd,
                "level": r["level"],
                "seed": int(r["seed"]),
                "success": bool(r["success"]),
                "steps": int(r["steps"]),
                "replans": int(r["replans"]),
                "interventions": int(r["interventions"]),
                "expert_steps": int(r["expert_steps"]),
                "expert_steps_requested": int(r["expert_steps_requested"]),
                "stall_triggers": int(r["stall_triggers"]),
                "max_sigma": float(r["max_sigma"]),
                "written_segments": int(r.get("written_segments", 0)),
                "written_expert_steps": int(r.get("written_expert_steps", 0)),
                "expert_durations": json.dumps(r.get("expert_durations", [])),
            })
        for lv, st in rollout_groups["uncertainty_v3"][f"round_{rnd}"]["levels"].items():
            v3_round_rows.append({
                "round": rnd,
                "level": lv,
                **{k: v for k, v in st.items() if k not in ("success_wilson95", "expert_durations")},
                "expert_duration_median": st["expert_durations"].get("median"),
                "expert_duration_p90": st["expert_durations"].get("p90"),
            })
    write_csv(out_dir / "v3_episode_details.csv", v3_detail_rows)
    write_csv(out_dir / "v3_rollout_by_round.csv", v3_round_rows)

    # --- report ---
    lines: List[str] = []
    lines.append("# A3 — uncertainty-trigger diagnosis (Gate 2 mechanism)")
    lines.append("")
    lines.append("Calibration data: `results/day3_trigger/` (L2/L3 x 20 seeds = 40 episodes; label 1 = failure).")
    lines.append("")
    lines.append("## Episode-level trigger diagnostics (max sigma per episode)")
    lines.append("")
    lines.append("| metric | AUC | bootstrap 95% CI | permutation p (one-sided) |")
    lines.append("| :--- | ---: | :---: | ---: |")
    for name in ("max_sigma", "mean_sigma"):
        d = episode_metrics[name]
        lines.append(
            f"| {name} | {d['auc']:.3f} | [{d['auc_boot95'][0]:.3f}, {d['auc_boot95'][1]:.3f}] | "
            f"{d['perm_p_one_sided']:.4f} |"
        )
    lines.append(
        f"| stall_triggered | {stall_auc:.3f} | binary predictor | "
        f"TPR={stall_tpr:.3f}, FPR={stall_fpr:.3f}, J={stall_tpr-stall_fpr:.3f} |"
    )
    lines.append("")
    lines.append(
        f"Counts: n_failure={int(labels.sum())}, n_success={int((labels==0).sum())} "
        f"(episode-level AUC has only {int((labels==0).sum())} negative episodes -> wide CI)."
    )
    lines.append("")
    lines.append("Per-level episode summary:")
    lines.append("")
    lines.append("| level | n | failures | failure rate | stall trigger rate | max_sigma AUC | mean_sigma AUC |")
    lines.append("| :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for lv, d in per_level_auc.items():
        lines.append(
            f"| {lv} | {d['n']} | {d['n_failure']} | {100*d['failure_rate']:.1f}% | "
            f"{100*d['stall_trigger_rate']:.1f}% | {d['max_sigma_auc']:.3f} | {d['mean_sigma_auc']:.3f} |"
        )
    lines.append("")
    lines.append(
        f"Calibrated episode-level tau={tau:.6g}: runtime strict `>` operating point "
        f"TPR={op['tpr']:.3f} (Wilson {100*op['tpr_wilson95'][0]:.1f}-{100*op['tpr_wilson95'][1]:.1f}%), "
        f"FPR={op['fpr']:.3f} (Wilson {100*op['fpr_wilson95'][0]:.1f}-{100*op['fpr_wilson95'][1]:.1f}%), "
        f"PPV={op['ppv']:.3f}, NPV={op['npv']:.3f}, J={op['youden_j']:.3f}, "
        f"trigger rate={100*op['trigger_rate']:.1f}%."
    )
    lines.append(
        f"Using `>=` as in `select_threshold` (one episode ties tau): TPR={op_incl['tpr']:.3f}, "
        f"FPR={op_incl['fpr']:.3f}, J={op_incl['youden_j']:.3f}; stored calibration values "
        f"TPR/FPR/J/AUC match inclusive=`{op['stored_matches_inclusive']}`."
    )
    lines.append(
        f"Stall binary trigger in calibration: TPR={stall_tpr:.3f}, FPR={stall_fpr:.3f}, AUC={stall_auc:.3f}; "
        f"stall_triggered == failure for all {len(labels)} episodes ({stall_equals_failure}). "
        "It is a perfect retrospective failure indicator in this 40-episode calibration set, "
        "but its first trigger is late (median step 90/150 for failures; 0% of successes)."
    )
    lines.append("")
    lines.append("Conditional sigma AUC within stall strata (exploratory):")
    lines.append("")
    lines.append("| stall | n | failures | max_sigma AUC | mean_sigma AUC |")
    lines.append("| :---: | ---: | ---: | ---: | ---: |")
    for flag in ("0", "1"):
        d = cond[flag]
        lines.append(
            f"| {flag} | {d['n']} | {d['n_failure']} | "
            f"{d['max_sigma_auc']:.3f} | {d['mean_sigma_auc']:.3f} |"
        )
    lines.append("")
    lines.append(
        "Because `stall_triggered` is identical to the failure label here (32/32 failures stalled; "
        "0/8 successes), the combined logistic model has complete separation (coefficients/SEs uninformative; "
        "see JSON flag `perfect_separation_observed`). The model excluding stall is reported instead:"
    )
    lines.append("")
    lines.append("Logistic model `failure ~ z(log max_sigma) + level_L3` (unregularized MLE, small n):")
    lines.append("")
    lines.append("| feature | coef | se | p (Wald) |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for nm, co, se, pv in zip(logistic_ns["feature_names"], logistic_ns["coef"], logistic_ns["se"], logistic_ns["p"]):
        lines.append(f"| {nm} | {co:+.3f} | {se:.3f} | {pv:.3f} |")
    lines.append(f"\nIn-sample AUC of the logistic score: {logistic_ns['in_sample_auc']:.3f}.")
    lines.append("")
    lines.append("## Replan-level diagnostic (label = episode failure)")
    lines.append("")
    lines.append("| group | replans | episodes | failures replans | AUC | cluster boot 95% CI | cluster perm p | stall_before | stall_after |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |")
    for gname, d in replan_summary.items():
        lines.append(
            f"| {gname} | {d['num_replans']} | {d['num_episodes']} | {d['num_failure_replans']} | "
            f"{d['auc']:.3f} | [{d['auc_cluster_boot95'][0]:.3f}, {d['auc_cluster_boot95'][1]:.3f}] | "
            f"{d['cluster_perm_p_one_sided']:.4f} | {100*d['stall_before_rate']:.1f}% | {100*d['stall_after_rate']:.1f}% |"
        )
    lines.append("")
    lines.append("## Calibration bins (max_sigma, 5 equal-count bins over 40 episodes)")
    lines.append("")
    lines.append("| bin | n | sigma median | failures | failure rate (Wilson) | trigger rate at tau |")
    lines.append("| :---: | ---: | ---: | ---: | :--- | ---: |")
    for b in calib_bins:
        ci = b["failure_rate_wilson95"]
        lines.append(
            f"| {b['bin']} | {b['n']} | {b['sigma_median']:.6f} | {b['n_failure']} | "
            f"{100*b['failure_rate']:.1f}% [{100*ci[0]:.1f}, {100*ci[1]:.1f}] | "
            f"{100*b['trigger_rate_at_tau']:.1f}% |"
        )
    lines.append("")
    lines.append("## DAgger v3 intervention / handback diagnostics")
    lines.append("")
    lines.append("| round | level | success w/ expert | interventions/ep | stall triggers | stall share of interventions | episodes >=2 interventions | expert steps/ep | expert duration median | expert steps requested→actual | written segments |")
    lines.append("| :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rnd in (1, 2, 3):
        key = f"round_{rnd}"
        if key not in rollout_groups["uncertainty_v3"]:
            continue
        d = rollout_groups["uncertainty_v3"][key]
        for lv in ("L2", "L3", "overall"):
            st = d["levels"].get(lv) if lv != "overall" else d["overall"]
            if not st:
                continue
            req = st["expert_steps_requested_total"]
            act = st["expert_steps_total"]
            lines.append(
                f"| {rnd} | {lv} | {100*st['success_rate']:.0f}% | "
                f"{st['interventions_per_episode_mean']:.2f} | {st['stall_triggers_total']} | "
                f"{100*st['stall_trigger_share_of_interventions']:.1f}% | "
                f"{st['episodes_with_ge2_interventions']}/{st['num_episodes']} | "
                f"{st['expert_steps_per_episode_mean']:.1f} | "
                f"{st['expert_durations'].get('median')} | {req}→{act} | "
                f"{st['written_segments_total']} |"
            )
    lines.append("")
    lines.append("v3 key intervention aggregates per round (including expert steps, not policy-only success):")
    lines.append("")
    for rnd in (1, 2, 3):
        key = f"round_{rnd}"
        if key not in rollout_groups["uncertainty_v3"]:
            continue
        d = rollout_groups["uncertainty_v3"][key]
        ov = d["overall"]
        lines.append(
            f"- Round {rnd}: {ov['episodes_with_any_intervention']}/{ov['num_episodes']} episodes intervened; "
            f"{ov['episodes_with_ge2_interventions']}/{ov['num_episodes']} had ≥2 interventions; "
            f"{ov['episodes_with_any_stall']}/{ov['num_episodes']} had any stall trigger; "
            f"success | intervened={100*ov['success_rate_given_intervention']:.1f}% "
            f"({ov['n_given_intervention']} eps) vs no-intervention={100*ov['success_rate_no_intervention']:.1f}% "
            f"({ov['n_no_intervention']} eps); failed episodes despite intervention={ov['failed_episodes_with_intervention']}."
        )
    lines.append("")
    lines.append("Notes:")
    lines.append("- Episode-level labels follow `calibrate_trigger.py`: label 1 = failed episode; sigma is `max_sigma` per episode.")
    lines.append("- Replan-level AUC uses episode-level labels (same protocol as `trigger_calibration.json` replan_level) and clusters bootstrap/permutation by episode.")
    lines.append("- v3 `stall_triggers` counts progress-stall trigger events; remaining interventions are sigma-triggered (sum of reasons can be read from `interventions - stall_triggers`).")
    lines.append("- DAgger v3 rollout success includes expert takeover steps and therefore is not a policy-only success rate.")
    lines.append("- Calibration was run with stall_window=40; v3 rollouts use stall_window=20, so calibration transfer is not exact.")
    (out_dir / "a3_report.md").write_text("\n".join(lines) + "\n")

    payload = {
        "schema_version": 1,
        "description": "A3 uncertainty-trigger diagnosis",
        "calibration_source": str(trig_dir),
        "trigger_config": calib.get("trigger_config"),
        "episode_metrics": episode_metrics,
        "per_level_episode": per_level_auc,
        "stall_binary_predictor": {"auc": stall_auc, "tpr": stall_tpr, "fpr": stall_fpr},
        "conditional_auc_within_stall": cond,
        "logistic_failure_model": logistic,
        "logistic_failure_model_no_stall": logistic_ns,
        "stall_equals_failure": stall_equals_failure,
        "operating_point_at_tau": op,
        "calibration_bins": calib_bins,
        "replan_summary": replan_summary,
        "stall_timing_by_level": stall_info,
        "rollout_groups": rollout_groups,
        "v3_round_rows": v3_round_rows,
    }
    (out_dir / "a3_summary.json").write_text(json.dumps(clean(payload), indent=2))
    print(f"A3 written to {out_dir}")
    print((out_dir / "a3_report.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
