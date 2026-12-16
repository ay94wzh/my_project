# Stress-Testing VLA Post-Training Under Noisy Camera Poses

**A diagnostic study of camera-conditioned VLA manipulation (`SmolVLA + Plücker`) under SE(3) + intrinsic camera noise, evaluating Uncertainty-Triggered DAgger and frozen-base Residual SAC.**

Built on *Do You Know Where Your Camera Is?* (ICRA 2026), which noted that camera pose estimation errors can compound with downstream control. We build a 4-level paired perturbation benchmark (`L0`–`L3`, 50 seeds/level) on RoboSuite `LiftRand` and test whether online post-training can recover closed-loop performance. **Neither online method passed its pre-registered gate**; instead, full statistical and mechanistic diagnostics pinpoint *why* they fail and how to fix them.

<p align="center">
  <img src="assets/media/dagger_expert_rescue_L3_seed1.gif" alt="DAgger expert rescue at L3 seed 1" width="360">
  &nbsp;&nbsp;
  <img src="assets/media/noisy_pose_comparison.gif" alt="Same-seed L2 comparison: Baseline 1 fails, Residual SAC naive succeeds" width="480">
</p>

*Left: L3 expert takeover demo (`0–29` autonomous → `30–61` expert rescue → `62–85` autonomous handback → success). Right: same-seed L2 comparison (Baseline 1 fails vs. Residual SAC naive succeeds).*

---

## Main Results (50 Paired Seeds, Unseen Views)

`L0` Clean · `L1` Mild (±1 cm, ±2°) · `L2` Moderate (±3 cm, ±5°) · `L3` Severe + Intrinsic (±5 cm, ±10°, focal ×0.85–1.15).

| Method | L0 | L1 | L2 | L3 |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline 1** — SmolVLA + Plücker BC | **52.0%** | **44.0%** | 30.0% | 20.0% |
| **Baseline 2** — Offline Pose-Jitter (step 500) | **52.0%** | 36.0% | **34.0%** | 22.0% |
| Random-Trigger DAgger (v2) | 42.0% | 34.0% | **34.0%** | 18.0% |
| Uncertainty-Triggered DAgger (v3) | **52.0%** | 36.0% | 30.0% | 18.0% |
| Residual SAC — `potential_shaped` (50k) | 44.0% | 38.0% | 26.0% | 14.0% |
| Residual SAC — `naive_dense` (50k) | 50.0% | **44.0%** | 32.0% | **24.0%** |

- **Statistical note:** All 20 method×level comparisons vs. Baseline 2 are non-significant after Holm correction (`p-Holm ≈ 1.0`, paired exact McNemar). At `n=50`, 80%-power MDE is 11–22 pp, so non-significance does not imply equivalence.
- **Checkpoint curve:** On intermediate 50-seed evals (10k–50k), Residual SAC `naive` peaked at **20k–40k** (`L0 54%`, `L2 40%`, `L3 28%`) before degrading at 50k, yet no single checkpoint met Gate 3 (`L0 ≥ 50%` and `L2/L3 ≥ +15%` vs. Baseline 2).

![Six-method robustness curves across L0–L3](assets/figures/fig1_robustness_main.png)

*Success rate (50 paired seeds) for all six methods across L0–L3. Error bars are bootstrap 95% CIs; all method×level comparisons vs. Baseline 2 are non-significant after Holm correction (`p-Holm ≈ 1.0`).*

---

## Key Findings

### 1. Systematic Pose Noise Breaks Plücker-Conditioned VLA
Reproducing the paper baseline yields **56.0%** clean unseen accuracy (vs. 54.4% reported). Under paired perturbation, Baseline 1 drops **52% → 44% → 30% → 20%** (−61.5% relative at L3), with failures shifting from grasp slip to `missed_object` and `never_grasped`. Offline pose-jitter augmentation (Baseline 2) only modestly recovers L2/L3 (`34% / 22%`).

### 2. Freezing the Entire Front-End Prevents VLA Collapse
Unfreezing `plucker_encoder` while keeping `SmolVLM2` frozen caused an **interface mismatch**:
- **2.3%** relative drift in `plucker_encoder` (Baseline 2) crashed L0 from **52% → 28%**;
- **8.0%** drift across 3 DAgger rounds (single tensor up to **19.1%**) collapsed L0 to **26%**.
- Freezing all 9 front-end tensors (`plucker_encoder`, `plucker_out_proj`, `vision_fusion_proj`), reloading from the base checkpoint each round, and tuning only the Action Expert (`lr=1e-5`, 500 steps) restored L0 to **52.0%**.

![DAgger front-end fix and flow-variance trigger ROC](assets/figures/fig2_dagger_diagnosis.png)

*Left: freezing the front-end interface and reloading from the base checkpoint restores clean-view accuracy across DAgger versions (v1 → v2 → v3: 26% → 38% → 52%). Right: ROC curves on the 40-episode trigger calibration set; the stall flag matches every failure but is retrospective (median first trigger step 90/150).*

### 3. Single-Model Flow Variance Is "Confidently Wrong" Under Calibration Bias
On the 40-episode calibration set (32 fail / 8 success), flow-matching sample variance failed as an early OOD trigger:
- **Replan-level `σ`:** AUC = **0.526** (`p = 0.350`, near chance); **Episode-level `max σ`:** AUC = **0.652** (`p = 0.097`).
- **Stall detector** caught 32/32 failures (`TPR 1.0 / FPR 0.0`), but only retrospectively (median step **90/150**).
- Across 3 DAgger rounds, intervention rates stayed flat (**2.19 → 2.23 → 2.21** / episode). Under systematic SE(3) bias, a single model remains low-variance even when geometrically wrong.

### 4. Residual SAC Peaks Early, and Reward Hacking Has a Sharp Boundary
- **Non-monotonic training & weak frozen features:** Both SAC runs degraded after 20k–30k steps. Linear Ridge probing of frozen `z_vision_raw` decoded the relative object vector with only **$R^2 = 0.276$** (MAE **5.49 cm**), limiting residual visual servoing.
- **Reward-hacking boundary:** Neither run exhibited hover hacking (Fisher `p ≥ 0.42`). A 600-point parameter grid explains why: under our negative distance penalty (`α=2, β=0.5, R=10`), a 2 cm hover earns **−6.00** vs. **−0.14** for success (**non-hackable**). Setting `β=0` flips the ordering (success **−7.14** < hover **−6.00**), with 32.7% of grid points hackable.

![Residual SAC checkpoint curves](assets/figures/fig3_residual_sac_curve.png)

*L0/L2/L3 success across 10k–50k Residual SAC checkpoints (50 paired seeds each). Dashed/dotted lines are Baseline 1/2 references; `naive_dense` peaks at 20k–40k and both runs degrade by 50k.*

![Reward-hacking parameter boundary](assets/figures/fig4_reward_hacking_boundary.png)

*Left: hackable fraction over the 600-point parameter grid (β vs. R_success). Right: fixed actual trajectory scale (α=2, horizon=150, hover=2 cm); the white star marks this run (β=0.5, R=10), which lies in the non-hackable region (hover −6.00 vs. success −0.14).*

---

## Next Steps (If Continuing)

1. **Replace single-model variance with an independent failure predictor** (e.g., learned progress critic or cross-view consistency) validated via ROC before entering DAgger.
2. **Improve residual observability & constrain online updates** by using spatial-softmax / patch-level features decoupled from noisy Plücker maps, or applying KL-constrained online AWR / Flow-GRPO to the Action Expert.

---

## Verification & Audit

- **Unit tests:** `pytest tests/` → **87 passed** (CPU-only: SE(3) noise, expert alignment, DAgger buffer/fine-tuning, trigger calibration, reward shaping, Residual SAC).
- **Data audit:** All 6 methods have **200/200** paired records (`1,200` total) with identical noise realizations, zero summary recomputation mismatches, and zero exact train/test camera duplicates.
- **Single source of truth:** All numbers and figures are generated from [results/final\_report\_data.json](results/final_report_data.json).

<details>
<summary><b>Known limitations &amp; audit details</b></summary>

1. `ResidualNoisyPoseEvaluator` did not log `init_state_sha1_16` (0/200 vs. 200/200 identical hashes for the other four methods).
2. Residual SAC is single-seed and non-deterministic across GPU runs (diagnostic 20k vs. 50k-run step-20k flipped 5/40 paired L0/L2 outcomes); 50-seed checkpoint curves are the primary reference.
3. Trigger calibration used 40 episodes (8 successes, wide CIs) and `stall_window=40`, whereas DAgger v3 used `stall_window=20`.
4. Gate 0 (56%) vs. Gate 1 L0 (52%) agree on 44/50 seeds (`McNemar p=0.688`); the difference comes from global RNG (`eval.py`) vs. per-replan seeded RNG (`NoisyPoseEvaluator`).

</details>

---

## Code Map & Reproduction

| Path | Purpose |
| :--- | :--- |
| `policy_robosuite/pose_noise.py`, `eval_noisy_pose.py` | SE(3) + intrinsic noise & 50-seed paired evaluator |
| `policy_robosuite/expert_wrapper.py`, `uncertainty_trigger.py` | Scripted expert takeover & flow-variance / stall trigger |
| `policy_robosuite/dagger_*.py`, `run_dagger_rounds.py` | DAgger rollout, buffer, frozen-frontend fine-tuning |
| `policy_robosuite/reward_shaping.py`, `residual_sac.py` | Dense/potential rewards & frozen-base Residual SAC |
| `scripts/diag_a*.py`, `plot_final_figures.py`, `make_showcase_gifs.py` | CPU-only statistical/mechanistic diagnostics & figure generation |

```bash
# Run unit tests & regenerate all figures from exported report data (CPU-only)
pytest tests/
python scripts/plot_final_figures.py
```

Original upstream installation, datasets, and training instructions are preserved in [README\_UPSTREAM.md](README_UPSTREAM.md).

---

## Citation

Built on [ripl/CamPoseOpensource](https://github.com/ripl/CamPoseOpensource) (*Do You Know Where Your Camera Is? View-Invariant Policy Learning with Camera Conditioning*, Jiang et al., ICRA 2026).

```bibtex
@inproceedings{jiang2026knowyourcamera,
  title     = {Do You Know Where Your Camera Is? {V}iew-Invariant Policy Learning with Camera Conditioning},
  author    = {Tianchong Jiang and Jingtian Ji and Xiangshan Tan and Jiading Fang and Anand Bhattad and Vitor Guizilini and Matthew R. Walter},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2026},
}
```
