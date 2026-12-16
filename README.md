# Noisy Camera Pose as a Stress Test for VLA Post-Training

**A rigorous negative-result study on camera-conditioned VLA manipulation (SmolVLA + Plücker), with DAgger, residual RL, and a full statistical + mechanistic audit.**

This project starts from the conclusion of *Do You Know Where Your Camera Is? View-Invariant Policy Learning with Camera Conditioning* (ICRA 2026): pose-estimation errors can compound with downstream control. We reproduced the camera-conditioned `SmolVLA + Plücker` baseline, built a controlled SE(3) + intrinsic noise benchmark (`L0`–`L3`), and tested two closed-loop post-training families — uncertainty-triggered HG-DAgger and frozen-base Residual SAC — against offline pose-jitter augmentation. **None of the online methods passed their pre-registered gates.** Instead of hiding that, this repository documents the full result, the engineering failures found along the way, and a set of CPU-only statistical, mechanism, and audit diagnostics that make the negative outcome interpretable and reproducible.

> **TL;DR:** 6 methods × 4 noise levels × 50 paired seeds (`test_cameras` first 50 views) are stored and audited (`200/200` paired records per method, zero summary recomputation mismatches). All 20 method×level comparisons against the strongest offline baseline are non-significant after Holm correction (`p-Holm ≈ 1.0`), and the study's approximate 80%-power MDE is 11–22 pp (33–95% relative) — small effects are not detectable with `n=50`. The most useful findings are mechanistic: a frozen front-end interface prevents VLA collapse; flow-matching variance is a weak detector of systematic pose bias; and the naive reward configuration chosen here lies outside the reward-hacking region.

---

## Results at a glance

### Main table — 50 paired seeds per cell

`L0` Clean Unseen · `L1` Mild (±1 cm, ±2°) · `L2` Moderate (±3 cm, ±5°) · `L3` Severe + Intrinsic (±5 cm, ±10°, focal ×0.85–1.15). All evaluations use the same 50 seeds, camera views, and noise realizations (`noise_seed=0`).

| Method | L0 | L1 | L2 | L3 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline 1 — SmolVLA + Plücker BC | 52.0% | 44.0% | 30.0% | 20.0% |
| Baseline 2 — Offline Pose-Jitter (step 500) | 52.0% | 36.0% | 34.0% | 22.0% |
| Random-Trigger DAgger (v2) | 42.0% | 34.0% | 34.0% | 18.0% |
| Uncertainty-Triggered DAgger (v3) | 52.0% | 36.0% | 30.0% | 18.0% |
| Residual SAC — potential shaping (50k) | 44.0% | 38.0% | 26.0% | 14.0% |
| Residual SAC — naive dense reward (50k) | 50.0% | 44.0% | 32.0% | 24.0% |

**B6 checkpoint-curve note.** Intermediate checkpoints (10k–50k) were also evaluated on the full 50-seed protocol. `potential_shaped` peaked early (10k: **48% / 34% / 22%** on L0/L2/L3); `naive_dense` peaked at 20k–40k (L0 **54%** at 40k, L2 **40%** at 20k, L3 **28%** at 30k). **No single checkpoint satisfies Gate 3** (L0 ≥ 50% and L2/L3 ≥ +15% relative vs Baseline 2), and the 50k final checkpoint is not the best checkpoint for either run. Full curves: [`fig3_residual_sac_curve.png`](assets/figures/fig3_residual_sac_curve.png) and `results/final_report_data.json`.

**A1 statistics note.** Paired exact McNemar tests with Holm correction: all 20 method×level comparisons against Baseline 2 are non-significant (`p-Holm ≈ 1.0`, max 1.000; raw minimum `p=0.227`). Across-level seed-cluster bootstrap CIs exclude zero only for Baseline 1 > SAC potential (`+6.0 pp`, 95% CI `[+1.0, +11.0]`) and naive > potential (`+7.0 pp`, CI `[+0.5, +14.5]`), both without multiplicity correction. The approximate 80%-power MDE at L2/L3 is **11.2–22.4 pp** (33–95% relative). **Non-significance is not equivalence**; the +15% relative margin vs Baseline 2 (evaluated on all four levels for illustration; formal Gate 2/3 margins apply to L2/L3) is excluded at 95% one-sided confidence in only 4 of 20 method×level cells: Random v2 L0/L3, Uncertainty v3 L2, and SAC potential L0.

### Core figures

![Six-method robustness curves across L0–L3](assets/figures/fig1_robustness_main.png)

<p align="center">
  <img src="assets/media/dagger_expert_rescue_L3_seed1.gif" alt="DAgger expert rescue at L3 seed 1" width="360">
  &nbsp;&nbsp;
  <img src="assets/media/noisy_pose_comparison.gif" alt="Same-seed L2 comparison: Baseline 1 fails, Residual SAC naive succeeds" width="480">
</p>

*Left GIF: L3 seed 1 — autonomous (0–29) → expert takeover (30–61) → autonomous handback (62–85) → success; this illustrates the expert-rescue mechanism and why the logged rollout success includes expert steps. Right GIF: same L2 seed 5 — Baseline 1 fails, Residual SAC naive succeeds.*

---

## Key findings

### 1. Camera-pose and intrinsic noise cause compounding control failure
Reproducing the paper baseline gives **56.0%** clean unseen accuracy (paper Table I reports 54.4%; difference is within sampling noise). Under our paired noise benchmark, Baseline 1 drops from **52% (L0) → 44% (L1) → 30% (L2) → 20% (L3)** (relative drop −42.3% at L2 and −61.5% at L3). Failure modes shift from grasp slip toward `missed_object` and `never_grasped`, consistent with systematic extrinsic bias distorting the Plücker geometry rather than random per-frame jitter.

### 2. Front-end/VLM interface mismatch: a small parameter drift breaks a frozen VLM
Unfreezing the Plücker front-end during fine-tuning caused catastrophic clean-view collapse. CPU parameter-drift diagnosis showed:
- Baseline 2 (unfrozen) drifted the Plücker encoder by **2.3%** relative parameter norm yet dropped L0 from **52% → 28%**;
- Uncertainty DAgger v1 round 3 drifted Plücker encoder by **8.0%** (single tensor up to **19.1%**) and collapsed to **L0 26%**.

Freezing the entire front-end interface (`plucker_encoder`, `plucker_out_proj`, `vision_fusion_proj`, 9 tensors / 5.50M params) and fine-tuning only the 156 action-expert tensors restored clean-view performance: **v1 26% → v2 38% → v3 52%** (v3 also reloads from the base checkpoint each round and uses a 75/25 original/DAgger mix, 500 steps at `lr=1e-5`).

![DAgger front-end fix and trigger ROC diagnosis](assets/figures/fig2_dagger_diagnosis.png)

### 3. Single-model flow variance fails as an OOD trigger under systematic SE(3) bias
On the 40-episode calibration set (L2/L3 × 20 seeds; **32 failures / 8 successes**):
- Episode-level `max σ`: **AUC = 0.652**, stratified bootstrap 95% CI **[0.430, 0.859]**, permutation `p = 0.097`;
- Replan-level `σ`: **AUC = 0.526**, episode-cluster CI **[0.421, 0.638]**, cluster permutation `p = 0.350`;
- The progress-stall flag equals failure on all 40 episodes (**TPR 1.00 / FPR 0.00**), but its first trigger occurs at median **step 90/150** — a retrospective failure indicator, not an early warning;
- At the calibrated episode-level τ, the runtime strict-`>` operating point is TPR 0.531, FPR 0.250, PPV 0.895, NPV 0.286, trigger rate 47.5%;
- DAgger v3 intervention rate did **not** decline across rounds (**2.19 → 2.23 → 2.21** interventions/episode); 87–92/100 episodes were intervened; 71–75/100 had ≥2 interventions; success conditional on any intervention was 42.5–47.3%, while 48–50 intervened episodes still failed per round.

Interpretation: flow-matching sample variance measures model **aleatoric / sampling spread**, not calibration bias. Under systematic extrinsic error the policy is confidently wrong, so larger model capacity or more DAgger rounds alone do not fix trigger selectivity.

### 4. Residual SAC is non-monotonic, and the reward-hacking ablation did not reach the hackable regime
- Residual SAC with frozen base features (`z_vision_raw`) degrades after 20k–30k steps; final 50k is worse than intermediate checkpoints (see main table + B6 curves).
- **T4 feature probe:** linear Ridge decoding of the relative target vector from `z_vision_raw` gives **R² = 0.276**, MAE **5.49 cm** (`z_multimodal`: R² = 0.336, MAE 5.27 cm; 13 train / 3 test episodes) — weak linear observability of object geometry in the frozen feature, while the residual actor's proprioceptive state is only 7-dim robot qpos.
- **Reward-hacking diagnosis (A4):** the original raw-return cross-reward comparison is invalid: `potential_shaped` mean training return is **+2.98** (telescoping potential + success bonus) while `naive_dense` is **−26.87** (per-step distance penalty integrated over 150 steps). Within each reward family, successful episodes out-earn failed ones (potential +10.06; naive +32.8 to +37.1). Hover-proxy failure rates are not elevated in naive (Fisher `p ≥ 0.42`).
- **Coefficient boundary:** at the actual configuration (`α=2, β=0.5, R_success=10`), a 2 cm hover earns **−6.00** while the stylized successful trajectory earns **−0.14** (observed mean success returns span −1.07 to +1.62 across levels), so it is **not hackable**. Setting `β=0` flips the ordering (**success −7.14 < hover −6.00**); across a 600-point grid over α, β, R, horizon, and hover distance, 32.7% of settings are hackable (β=0: 52%; β=0.5: 22%; R=0: 57%; R=10: 18%). Note: with this **negative** distance penalty `−αd`, merely extending horizon does not favor hovering (hackable fraction falls 44% → 22% when horizon 150 → 300); to reproduce the classic exploit, set `β≈0` and/or lower `R_success`, or use a positive proximity bonus.

![Residual SAC checkpoint curves](assets/figures/fig3_residual_sac_curve.png)

![Reward-hacking parameter boundary](assets/figures/fig4_reward_hacking_boundary.png)

---

## Engineering & research audit

- **Unit tests:** `pytest tests/` → **87 passed** (CPU-only: pose-noise SE(3) legality, expert alignment, buffer/dataset/fine-tune, trigger calibration, reward shaping, residual SAC bounds/SAC update/checkpoint round-trip).
- **Paired-protocol audit (A5):** all 6 methods have exactly 200 records (L0–L3 × seed 0–49; 1,200 records total), no duplicates; all 24 method-level summaries recompute from `records.jsonl` with **zero mismatches**; paired noise fields (`T_true`, `T_hat`, `K_true`, `K_hat`, translation, rotation, focal) are **200/200 exact-equal** across every method; checkpoint size/SHA-256 all match stored summaries.
- **No view leakage:** train (1,000 poses) vs test (100 poses) have **zero exact duplicate poses**; among the 50 evaluated views, the closest train-view translation distance is 1.34 cm and the closest rotation distance is 0.17° (dense random sampling, not the same view).
- **Gate 0 vs Gate 1 L0 reconciliation:** 44/50 seed outcomes agree (Gate 0 56% vs Gate 1 L0 52%; 4 gate-0-only, 2 gate-1-only; McNemar `p=0.688`); the difference is explained by the flow-sampling RNG protocol (original `eval.py` global RNG vs `NoisyPoseEvaluator` per-replan `derive_flow_seed`), not a different policy.
- **Single source of truth:** `results/final_report_data.json` is exported by `scripts/export_report_data.py` from persisted result JSONs, with automatic cross-checks against `Progress.md` and A5 audit assertions.

### Known limitations (kept explicit)

1. `ResidualNoisyPoseEvaluator` eval records do not store `init_state_sha1_16` (0/200 for the two residual methods; other four methods 200/200 and identical). Suggested fix: add the same telemetry field to the residual evaluator record.
2. Residual SAC training is single-seed and not bitwise deterministic across GPU runs: the diagnostic 20k checkpoint and 50k-run step-20k checkpoint have different SHA-256 and **5/40** paired L0/L2 outcomes flip; checkpoint-curve results (50 seeds each) are the primary reference.
3. The trigger calibration set has only 40 episodes (8 successes), so trigger AUC confidence intervals are wide; the calibration used `stall_window=40` while DAgger v3 used `stall_window=20`.
4. Reward-hacking was not reproduced at the chosen coefficients; the A4 diagnosis explains why and gives the parameter region where an ablation would be expected to hack, but no new training ablation was run.

---

## Actionable next steps

1. **Replace single-model flow variance with an independent progress / failure estimator.** Candidates: multi-view or temporal consistency, learned progress critic trained on success labels, or an explicit stall/lead-time predictor; evaluate with the A3 ROC/calibration protocol before feeding it into DAgger. The current stall detector is perfect only retrospectively (median step 90/150).
2. **Decouple visual features from noisy Plücker and constrain online updates.** The frozen-base residual actor's feature has only R²=0.276 linear decodability of the object vector; try spatial-softmax / patch-level features or a denoised auxiliary view decoder, and pair online updates with KL-constrained AWR / Flow-GRPO or a frozen VLM interface to avoid the parameter-drift failure mode documented in Finding 2.

---

## Code map & reproduction

New core modules under `policy_robosuite/`:

| Module | Role |
| :--- | :--- |
| `pose_noise.py`, `eval_noisy_pose.py` | SE(3) + intrinsic perturbation protocol and 50-seed paired evaluator |
| `expert_wrapper.py`, `validate_expert.py` | Scripted motion-planner takeover aligned to the env action space |
| `uncertainty_trigger.py`, `calibrate_trigger.py` | Flow-variance sampler, progress-stall detector, threshold calibration |
| `dagger_buffer.py`, `dagger_dataset.py`, `dagger_loop.py`, `finetune_dagger.py`, `finetune_utils.py`, `run_dagger_rounds.py` | DAgger rollout, replay buffer, mixed fine-tuning, 3-round orchestration |
| `reward_shaping.py`, `residual_sac.py` | Dense / potential rewards and frozen-base Residual SAC with chunk caching |
| `collect_gate2_results.py`, `collect_gate3_results.py` | Gate summaries, paired McNemar, gate decisions |

Analysis & wrap-up scripts under `scripts/`:

```bash
# 1) CPU-only diagnostics on persisted result JSONs/CSVs
python scripts/diag_a1_stats.py        # pairs, Holm, bootstrap CIs, MDE
python scripts/diag_a3_trigger.py      # trigger ROC/AUC, stall/rollout diagnostics
python scripts/diag_a4_reward.py       # reward-hacking and 600-point boundary grid
python scripts/diag_a5_audit.py        # 200/200 summary, noise, camera, checkpoint audit
python scripts/export_report_data.py --root <results_root>   # writes results/final_report_data.json
python scripts/plot_final_figures.py   # regenerates assets/figures/*.png
python scripts/make_showcase_gifs.py --results-dir <results_root>  # regenerates assets/media/*.gif
pytest tests/                          # 87 CPU unit tests
```

Training and final evaluations require the upstream environment, datasets, and large checkpoints (not committed to git). Original upstream setup/training instructions are preserved in [`README_UPSTREAM.md`](README_UPSTREAM.md).

---

## Attribution & citation

This work builds on the open-source repository and paper:

- Upstream repository: `ripl/CamPoseOpensource` — see [`README_UPSTREAM.md`](README_UPSTREAM.md) for original installation and training instructions.
- Paper: *Do You Know Where Your Camera Is? View-Invariant Policy Learning with Camera Conditioning*, Jiang et al., ICRA 2026.

```bibtex
@inproceedings{jiang2026knowyourcamera,
  title     = {Do You Know Where Your Camera Is? {V}iew-Invariant Policy Learning with Camera Conditioning},
  author    = {Tianchong Jiang and Jingtian Ji and Xiangshan Tan and Jiading Fang and Anand Bhattad and Vitor Guizilini and Matthew R. Walter},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2026},
}
```
