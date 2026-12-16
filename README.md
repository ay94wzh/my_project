# VLA Post-Training Under Noisy Camera Poses

**A diagnostic study of camera-conditioned VLA manipulation (`SmolVLA + Plücker`) under SE(3) + intrinsic camera noise, evaluating Uncertainty-Triggered DAgger and frozen-base Residual SAC.**

Built on *Do You Know Where Your Camera Is?* (ICRA 2026), which noted that camera pose estimation errors can compound with downstream control. I build a 4-level paired perturbation benchmark (`L0`–`L3`) on RoboSuite `LiftRand` and test whether online post-training can recover closed-loop performance.

<p align="center">
  <img src="assets/media/dagger_expert_rescue_L3_seed1.gif" alt="DAgger expert rescue at L3 seed 1" width="360">
  &nbsp;&nbsp;
  <img src="assets/media/noisy_pose_comparison.gif" alt="Same-seed L2 comparison: Baseline 1 fails, Residual SAC naive succeeds" width="480">
</p>

*Left: L3 expert takeover demo. Right: Baseline 1 fails vs. Residual SAC naive succeeds with a clear lift.*

---

## Main Results

| Level | Description | Translation perturbation | Rotation perturbation | Focal scale |
| :--- | :--- | :---: | :---: | :---: |
| `L0` | Clean unseen | 0 | 0° | 1.0× |
| `L1` | Mild | ±1 cm | ±2° | 1.0× |
| `L2` | Moderate | ±3 cm | ±5° | 1.0× |
| `L3` | Severe + intrinsic | ±5 cm | ±10° | ×0.85–1.15 |

| Method | L0 | L1 | L2 | L3 |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline 1** — SmolVLA + Plücker BC | **52.0%** | **44.0%** | 30.0% | 20.0% |
| **Baseline 2** — Offline Pose-Jitter (step 500) | **52.0%** | 36.0% | **34.0%** | 22.0% |
| Random-Trigger DAgger | 42.0% | 34.0% | **34.0%** | 18.0% |
| Uncertainty-Triggered DAgger | **52.0%** | 36.0% | 30.0% | 18.0% |
| Residual SAC — `potential_shaped` (50k) | 44.0% | 38.0% | 26.0% | 14.0% |
| Residual SAC — `naive_dense` (50k) | 50.0% | **44.0%** | 32.0% | **24.0%** |
| **Residual SAC — `naive_dense` (best intermediate†, 20k–40k)** | **54.0%**† | **50.0%**† | **40.0%**† | **28.0%**† |

† *Per-level peak over the 10k–50k prefix checkpoints : L0 at 40k, L1/L2 at 20k, L3 at 30k. These cells come from different checkpoints, not a single policy.*

![Six-method robustness curves across L0–L3](assets/figures/fig1_robustness_main.png)

---

## Key Findings

### 1. Systematic Pose Noise Breaks Plücker-Conditioned VLA
Reproducing the paper baseline yields **56.0%** clean unseen accuracy (vs. 54.4% reported). Under paired perturbation, Baseline 1 drops **52% → 44% → 30% → 20%**, with failures shifting from grasp slip to `missed_object` and `never_grasped`. Offline pose-jitter augmentation (Baseline 2) only modestly recovers L2/L3 (`34% / 22%`).

### 2. Freezing the Entire Front-End Prevents VLA Collapse
Unfreezing `plucker_encoder` while keeping `SmolVLM2` frozen caused an **interface mismatch**:
- **8.0%** drift across 3 DAgger rounds collapsed L0 to **26%**.
- Freezing all 9 front-end tensors, reloading from the base checkpoint each round, and tuning only the Action Expert (`lr=1e-5`, 500 steps) restored L0 to **52.0%**.

![DAgger front-end fix across versions](assets/figures/fig2_dagger_diagnosis.png)

*Freezing the front-end interface restores clean-view accuracy across DAgger versions.*

### 3. A Single Model Is "Confidently Wrong" When the Camera Is Miscalibrated
When the camera has a fixed calibration error, asking a single model to sample multiple actions and measuring their disagreement (variance `σ`) does **not** work as an early warning system:
- **Variance cannot predict failures early:** At each replanning step, action variance predicts failure no better than a coin flip (AUC = **0.526**). The highest variance spike across an entire episode remains weak and statistically unreliable (AUC = **0.652**).
- **Training didn't fix the trigger:** Across 3 DAgger rounds, expert interventions stayed flat (**2.19 → 2.23 → 2.21** per episode). Because the camera offset is consistent, the model trusts the wrong geometry and repeatedly outputs the same wrong action with high confidence.

### 4. Residual SAC Peaks Early
- **Non-monotonic training & weak frozen features:** Both SAC runs degraded after 20k–30k steps. Linear Ridge probing of frozen `z_vision_raw` decoded the relative object vector with only **$R^2 = 0.276$** (MAE **5.49 cm**), limiting residual visual servoing.

![Residual SAC checkpoint curves](assets/figures/fig3_residual_sac_curve.png)

*L0/L2/L3 success across 10k–50k Residual SAC checkpoints. Dashed/dotted lines are Baseline 1/2 references; `naive_dense` peaks at 20k–40k and both runs degrade by 50k.*

---

## Next Steps (If Continuing)

1. **Replace single-model variance with an independent failure predictor** (e.g., learned progress critic or cross-view consistency) validated via ROC before entering DAgger.
2. **Improve residual observability & constrain online updates** by using spatial-softmax / patch-level features decoupled from noisy Plücker maps, or applying KL-constrained online AWR / Flow-GRPO to the Action Expert.

Original upstream installation, datasets, and training instructions are preserved in [README\_UPSTREAM.md](README_UPSTREAM.md).

---

## Repository Layout & Quick Checks

```
policy_robosuite/        # noise protocol, evaluator, DAgger loop, expert, reward shaping, Residual SAC
policy_maniskill/        # upstream ManiSkill baseline code (unchanged)
scripts/                 # CPU-only statistical/mechanistic diagnostics, export, figure & GIF generation
tests/                   # CPU-only unit tests (pose noise, expert alignment, DAgger, rewards, SAC)
results/                 # aggregated report data (final_report_data.json)
assets/                  # figures and showcase GIFs
reproduce/               # upstream reproduction entry points
```

```bash
pytest tests/                              
python scripts/plot_final_figures.py   
```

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
