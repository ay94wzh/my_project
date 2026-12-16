#!/usr/bin/env python3
"""W2: generate the four core static figures from results/final_report_data.json.

Pure matplotlib (CPU only), dpi=200.  Outputs:
  assets/figures/fig1_robustness_main.png
  assets/figures/fig2_dagger_diagnosis.png
  assets/figures/fig3_residual_sac_curve.png
  assets/figures/fig4_reward_hacking_boundary.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO_ROOT / "results/final_report_data.json"
DEFAULT_OUT = REPO_ROOT / "assets/figures"

# Reference palette (dataviz skill), light surface
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "savefig.dpi": 200,
})


def style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(axis="y", color=GRID, linewidth=0.8, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.8)


def save_fig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"  {path.name}: {w}x{h}px, {size_mb:.2f} MB")


def fig1(data: dict, out: Path) -> None:
    rows = data["main_table"]
    levels = ["L0", "L1", "L2", "L3"]
    x_labels = ["L0\nClean", "L1\nMild", "L2\nModerate", "L3\nSevere +\nIntrinsic"]
    x = np.arange(len(levels))
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    style_axes(ax)
    for i, row in enumerate(rows):
        color = CAT[i]
        marker = MARKERS[i]
        y = np.array([100.0 * row["levels"][lv]["success_rate"] for lv in levels])
        lo = np.array([100.0 * row["levels"][lv]["bootstrap_ci95"][0] for lv in levels])
        hi = np.array([100.0 * row["levels"][lv]["bootstrap_ci95"][1] for lv in levels])
        yerr = np.vstack([np.maximum(y - lo, 0), np.maximum(hi - y, 0)])
        ax.errorbar(
            x, y, yerr=yerr, fmt="none", ecolor=color, elinewidth=1.0,
            capsize=2.0, alpha=0.32, zorder=1,
        )
        ax.plot(
            x, y, color=color, linewidth=2.0, marker=marker, markersize=6.5,
            markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=1.2,
            label=row["short"], zorder=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 70)
    ax.set_xlim(-0.25, 3.25)
    ax.set_title("Noise robustness across four camera-pose levels", loc="left", pad=28)
    holm_max = data["statistics_a1"]["summary"]["max_holm_p_vs_baseline2"]
    ax.text(
        0.0, 1.035,
        f"n = 50 paired seeds  ·  error bars: bootstrap 95% CI  ·  "
        f"Holm-corrected McNemar p ≈ {holm_max:.2f} vs Baseline 2 (20 tests)",
        transform=ax.transAxes, fontsize=8.5, color=INK_2, va="bottom",
    )
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3,
        frameon=False, fontsize=8.5, handlelength=2.2, columnspacing=1.6,
    )
    fig.subplots_adjust(bottom=0.24)
    save_fig(fig, out)


def fig2(data: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
    # ---- left: v1 -> v2 -> v3 L0 recovery ----
    ax = axes[0]
    style_axes(ax)
    versions = data["gate2"]["uncertainty_versions"]
    ver_keys = ["v1", "v2", "v3"]
    ver_labels = ["v1\nunfrozen\nfront-end", "v2\nfrozen\nfront-end", "v3\nfrozen +\nbase reload"]
    rates = [100.0 * versions[k]["L0"]["success_rate"] for k in ver_keys]
    counts = [(versions[k]["L0"]["num_success"], versions[k]["L0"]["num_episodes"]) for k in ver_keys]
    x = np.arange(len(ver_keys))
    bars = ax.bar(x, rates, width=0.48, color=CAT[0], edgecolor="none", zorder=2)
    for xi, r, (k, n) in zip(x, rates, counts):
        ax.text(xi, r + 1.3, f"{r:.0f}%\n({k}/{n})", ha="center", va="bottom",
                fontsize=9, color=INK)
    ax.axhline(52.0, color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.text(-0.48, 53.4, "Baseline 1 / Baseline 2: 52%", ha="left", va="bottom",
            fontsize=8, color=INK_2)
    ax.set_xticks(x)
    ax.set_xticklabels(ver_labels, fontsize=8.5)
    ax.set_ylabel("L0 Clean success rate (%)")
    ax.set_ylim(0, 68)
    ax.set_xlim(-0.55, 2.55)
    ax.set_title("Front-end freeze fixes the clean-view collapse", loc="left", pad=26)
    ax.text(0.0, 1.02,
            "Uncertainty-Triggered DAgger (50 paired seeds per version)",
            transform=ax.transAxes, fontsize=8.5, color=INK_2, va="bottom")
    v3_rounds = data["trigger_a3"]["v3_rounds"]
    ivs = " → ".join(f"{r['interventions_per_episode_mean']:.2f}" for r in v3_rounds)
    ax.text(
        0.0, -0.34,
        f"v3 interventions / episode across rounds: {ivs}  (not declining)",
        transform=ax.transAxes, fontsize=8.5, color=INK_2, va="top",
    )

    # ---- right: trigger ROC diagnostics ----
    ax = axes[1]
    style_axes(ax)
    ax.plot([0, 1], [0, 1], color=INK_2, linewidth=1.2, linestyle=(0, (6, 4)),
            zorder=1)
    ep = data["trigger_a3"]["episode_metrics"]["max_sigma"]
    replan = data["trigger_a3"]["replan_summary"]["warm"]
    rocs = [
        (data["trigger_a3"]["roc_episode_max_sigma"], CAT[0],
         f"Episode-level max σ  (AUC={ep['auc']:.3f}, p={ep['perm_p_one_sided']:.3f})"),
        (data["trigger_a3"]["roc_replan_warm"], CAT[1],
         f"Replan-level σ  (AUC={replan['auc']:.3f}, p={replan['cluster_perm_p_one_sided']:.3f})"),
    ]
    for pts, color, label in rocs:
        fpr = [p["fpr"] for p in pts]
        tpr = [p["tpr"] for p in pts]
        ax.plot(fpr, tpr, color=color, linewidth=2.0, label=label, zorder=3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False positive rate (success predicted as failure)")
    ax.set_ylabel("True positive rate (failed episodes)")
    ax.set_title("Flow-variance trigger ROC on calibration set", loc="left", pad=26)
    ax.text(0.0, 1.02,
            "40 episodes (32 failures / 8 successes; stratified bootstrap CI)",
            transform=ax.transAxes, fontsize=8.5, color=INK_2, va="bottom")
    ax.legend(loc="upper left", frameon=False, fontsize=8.0, handlelength=2.0,
              bbox_to_anchor=(0.01, 0.99))
    stall = data["trigger_a3"]["stall_binary_predictor"]
    timing = data["trigger_a3"]["stall_timing_by_level"]["L2"]
    ax.text(
        0.98, 0.04,
        f"Stall binary trigger: {stall['tpr']:.2f} TPR / {stall['fpr']:.2f} FPR\n"
        f"== failure on all 40 episodes\n"
        f"first stall median step {timing['median_first_stall_step_failure']:.0f}/150\n"
        "(retrospective failure indicator, not early signal)",
        transform=ax.transAxes, fontsize=7.8, color=INK_2, ha="right", va="bottom",
    )
    fig.subplots_adjust(wspace=0.32, bottom=0.24)
    save_fig(fig, out)


def fig3(data: dict, out: Path) -> None:
    curve = data["gate3"]["checkpoint_curve"]
    rows = curve["rows"]
    refs = curve["baseline_refs"]
    levels = [("L0", "L0 Clean"), ("L2", "L2 Moderate"), ("L3", "L3 Severe + Intrinsic")]
    steps = [10000, 20000, 30000, 40000, 50000]
    x_labels = ["10k", "20k", "30k", "40k", "50k"]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.5), sharey=True)
    for ax, (lv, title) in zip(axes, levels):
        style_axes(ax)
        for i, method in enumerate(("potential", "naive")):
            rs = [r for r in rows if r["method"] == method]
            by_step = {r["step"]: 100.0 * r["levels"][lv]["success_rate"] for r in rs}
            y = [by_step[s] for s in steps]
            ax.plot(
                np.arange(len(steps)), y, color=CAT[i], linewidth=2.0,
                marker=MARKERS[i], markersize=6.5, markerfacecolor=CAT[i],
                markeredgecolor=SURFACE, markeredgewidth=1.2,
                label="potential_shaped" if method == "potential" else "naive_dense",
                zorder=3,
            )
        # baseline reference lines (dashed/dotted secondary ink)
        b1 = 100.0 * refs["baseline1"][lv]
        b2 = 100.0 * refs["baseline2"][lv]
        ax.axhline(b1, color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
        if abs(b2 - b1) > 1e-9:
            ax.axhline(b2, color=INK_2, linewidth=1.5, linestyle=(0, (2, 3)), zorder=1)
            ref_text = f"B1 {b1:.0f}% / B2 {b2:.0f}%"
        else:
            ref_text = f"B1 = B2 {b1:.0f}%"
        # annotate peak(s) requested by plan
        if lv == "L2":
            ax.annotate("naive peak 40%\n@ 20k", xy=(1, 40), xytext=(1.35, 48),
                        fontsize=7.8, color=INK_2,
                        arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.9))
        if lv == "L3":
            ax.annotate("naive peak 28%\n@ 30k", xy=(2, 28), xytext=(2.25, 39),
                        fontsize=7.8, color=INK_2,
                        arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.9))
        ax.set_xticks(np.arange(len(steps)))
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_title(f"{title}  ·  {ref_text}", loc="left", fontsize=10)
        ax.set_xlabel("SAC training env steps")
        ax.set_ylim(8, 60)
        ax.set_xlim(-0.25, 4.25)
    axes[0].set_ylabel("Success rate (%)")
    handles = [
        Line2D([0], [0], color=CAT[0], lw=2, marker=MARKERS[0], markersize=6,
               markeredgecolor=SURFACE, label="potential_shaped"),
        Line2D([0], [1], color=CAT[1], lw=2, marker=MARKERS[1], markersize=6,
               markeredgecolor=SURFACE, label="naive_dense"),
        Line2D([0], [2], color=INK_2, lw=1.5, ls=(0, (6, 4)), label="Baseline 1 (dashed)"),
        Line2D([0], [3], color=INK_2, lw=1.5, ls=(0, (2, 3)), label="Baseline 2 (dotted)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=4, frameon=False, fontsize=8.5, columnspacing=1.6)
    fig.suptitle("Residual SAC checkpoint curves (L0–L3 × 50 paired seeds)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.10)
    fig.text(0.01, 1.035,
             "Best intermediate checkpoints still do not satisfy Gate 3 (L0 ≥ 50% and L2/L3 ≥ +15% relative vs Baseline 2)",
             fontsize=8.5, color=INK_2, ha="left")
    fig.subplots_adjust(wspace=0.16, bottom=0.16)
    save_fig(fig, out)


def fig4(data: dict, out: Path) -> None:
    reward = data["reward_a4"]
    grid = reward["hackability_grid"]
    betas = sorted({r["beta"] for r in grid})
    Rs = sorted({r["success_bonus"] for r in grid})
    # Left: aggregate hackable fraction over the full 600-point grid
    frac = np.zeros((len(betas), len(Rs)))
    for i, b in enumerate(betas):
        for j, R in enumerate(Rs):
            sub = [r for r in grid if r["beta"] == b and r["success_bonus"] == R]
            frac[i, j] = float(np.mean([r["hackable"] for r in sub]))
    # Right: fixed scenario at actual alpha=2, horizon=150, d_hover=0.02
    vals = np.zeros((len(betas), len(Rs)))
    for i, b in enumerate(betas):
        for j, R in enumerate(Rs):
            sub = [r for r in grid
                   if r["beta"] == b and r["success_bonus"] == R
                   and r["alpha"] == 2.0 and r["horizon"] == 150.0
                   and r["d_hover"] == 0.02]
            vals[i, j] = sub[0]["hover_minus_success"]

    seq = LinearSegmentedColormap.from_list(
        "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
    )
    div = LinearSegmentedColormap.from_list(
        "div_blue_red", ["#1757ac", "#6aabf1", "#efefef", "#f18a8a", "#dc3c3d"]
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8))
    ax = axes[0]
    im = ax.imshow(frac, origin="lower", aspect="auto", cmap=seq,
                   vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(Rs)))
    ax.set_xticklabels([f"{r:.0f}" for r in Rs])
    ax.set_yticks(range(len(betas)))
    ax.set_yticklabels([f"{b:g}" for b in betas])
    ax.set_xlabel("R_success")
    ax.set_ylabel("β (per-step grasp bonus)")
    ax.set_title("Hackable fraction over 600-point grid", loc="left", fontsize=11)
    for i in range(len(betas)):
        for j in range(len(Rs)):
            v = frac[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="#ffffff" if v >= 0.55 else "#191919")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("fraction hackable", fontsize=8.5, color=INK_2)
    cb.ax.tick_params(labelsize=8, colors=INK_2)
    # star on actual config cell
    j_star = Rs.index(10.0)
    i_star = betas.index(0.5)
    ax.scatter([j_star + 0.30], [i_star + 0.30], marker="*", s=140, color="#ffffff",
               edgecolors=INK, linewidths=0.9, zorder=5)

    ax = axes[1]
    norm = TwoSlopeNorm(vmin=-24.0, vcenter=0.0, vmax=12.0)
    im2 = ax.imshow(vals, origin="lower", aspect="auto", cmap=div, norm=norm)
    ax.set_xticks(range(len(Rs)))
    ax.set_xticklabels([f"{r:.0f}" for r in Rs])
    ax.set_yticks(range(len(betas)))
    ax.set_yticklabels([f"{b:g}" for b in betas])
    ax.set_xlabel("R_success")
    ax.set_ylabel("β (per-step grasp bonus)")
    ax.set_title("Actual scale (α=2, horizon=150, hover=2 cm)", loc="left", fontsize=11)
    # zero contour separates non-hackable from hackable
    ax.contour(np.arange(len(Rs)), np.arange(len(betas)), vals, levels=[0.0],
               colors=[INK], linewidths=1.2, linestyles="-")
    ax.scatter([j_star], [i_star], marker="*", s=190, color="#ffffff",
               edgecolors=INK, linewidths=1.0, zorder=5)
    scen = {s["scenario"]: s for s in reward["reward_scenarios"]}["naive_actual"]
    ax.text(
        0.5, -0.30,
        f"White star = this run (β=0.5, R=10, α=2, horizon=150, hover=2 cm):\n"
        f"hover return {scen['hover_return']:+.2f} vs success {scen['success_return']:+.2f} → not hackable",
        transform=ax.transAxes, fontsize=8.0, color=INK, ha="center", va="top",
    )
    cb2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)
    cb2.set_label("hover return − success return", fontsize=8.5, color=INK_2)
    cb2.ax.tick_params(labelsize=8, colors=INK_2)
    fig.suptitle("Reward-hacking parameter boundary (naive_dense)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.03)
    fig.text(0.01, 0.975,
             "Left: share of 600 grid settings (α, β, R, horizon, hover distance) where hover out-earns success.  "
             "Right: fixed actual trajectory scale; blue = success better, red = hover better.",
             fontsize=8.2, color=INK_2, ha="left")
    fig.subplots_adjust(wspace=0.35, bottom=0.22, top=0.88)
    save_fig(fig, out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    print("Rendering figures from", args.data)
    fig1(data, out / "fig1_robustness_main.png")
    fig2(data, out / "fig2_dagger_diagnosis.png")
    fig3(data, out / "fig3_residual_sac_curve.png")
    fig4(data, out / "fig4_reward_hacking_boundary.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
