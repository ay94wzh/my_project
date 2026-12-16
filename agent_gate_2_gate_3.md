# Agent Execution Plan: Gate 2 Closure & Gate 3 (Residual SAC)

> **Target Reader**: Autonomous Coding Agent
>
> **Plan Version**: v2.1 (Updated with `T1` Forensics & `T2` Additional Fixes)
>
> **Date**: 2026-12-12
>
> **Primary Objective**: Execute Track A (apply `T1`-driven surgical fixes in `T2` → close Gate 2) in parallel with Track B (feature probe → implement & train Gate 3 Residual SAC + Reward Hacking ablation).

## 0. Environment Context & Hard Constraints (MUST READ)

### 0.1 Execution Topology

* **Local (Coding Only)**: `/home/zihan-wang/my_project`
* **Remote (`miroc-server`, Compute & Eval)**: `ssh miroc-server '<cmd>'`, repo at `~/my_project`, large artifacts at `/data/zihan/my_project`
* **File Sync**: Mutagen (`my-project`, `two-way-safe`) automatically syncs code between local and `miroc-server`. Do **NOT** use git to sync files.
* **Python Env (Remote)**: `source ~/anaconda3/etc/profile.d/conda.sh && conda activate know_your_camera`
* **Mandatory Runtime Flags (Remote MuJoCo/Eval)**:
  ```bash
  ulimit -n 65536
  export MUJOCO_GL=egl
  export PYOPENGL_PLATFORM=egl
  export PYTHONUNBUFFERED=1
  ```
* **GPU Allocation Rule**: Only launch GPU jobs on a GPU with `>= 12000 MiB` free VRAM. Use `tmux` for any job exceeding 5 minutes.

### 0.2 Hard Guardrails

1. **NO GIT WRITE OPS**: Never execute `git commit` or `git push`.
2. **DO NOT MODIFY**: `policy_robosuite/train.py`, `policy_robosuite/eval.py`, `policy_robosuite/pose_noise.py`, `policy_robosuite/eval_noisy_pose.py`, `policy_robosuite/models/smolvla.py` (unless explicitly authorized for feature extraction hooks in `T4`, in which case keep backward compatibility).
3. **PRE-FLIGHT REQUIREMENT**: Before launching any remote GPU job, run `python -m py_compile <modified_files>` and `pytest tests/` on `miroc-server`.
4. **EVALUATION PROTOCOL**: All final evaluations must use `policy_robosuite/eval_noisy_pose.py` on L0–L3 $\times$ 50 paired seeds (`seed 0..49`, `test_cameras.json` first 50 poses).
5. **STATE LOGGING**: After completing each task (`T1`–`T7`), append concise results, artifact paths, and pass/fail status to `Progress.md`.

### 0.3 Key Existing Artifacts (Read-Only Inputs)

* **Base Checkpoint (Gate 0)**: `/data/zihan/my_project/table1_smolvla_lift_with_conditioning_seed_0/epoch_30000.pth`
* **Baseline 1 (Gate 1)**: L0 `52%` / L1 `44%` / L2 `30%` / L3 `20%`
* **Baseline 2 v2 (`step_500`)**: L0 `52%` / L1 `36%` / L2 `34%` / L3 `22%`
* **DAgger v2 Runs**:
  * `/data/zihan/my_project/dagger_runs/uncertainty_v2/` (Eval: `38/34/34/24%`)
  * `/data/zihan/my_project/dagger_runs/random_v2/` (Eval: `42/34/34/18%`)
* **`T1` Forensics Output**: `/data/zihan/my_project/results/gate2/v2_forensics.json`

## 1. Task Dependency Graph & Parallelism

```
Track A (Gate 2 Closure):
  [T1: v2 CPU Forensics (DONE)] ──▶ [T2.0: Outlier Dim Check] ──▶ [T2: DAgger v3 Surgical Fix & Eval] ──▶ [T3: Gate 2 Final Summary]

Track B (Gate 3 Residual SAC - Run in parallel with Track A):
  [T4: z_t Feature Observability Probe] ──┬──▶ [T6: residual_sac.py + Smoke] ──▶ [T7: Full RL + Reward Hacking Ablation]
  [T5: reward_shaping.py + Unit Tests]  ──┘
```

## 2. Detailed Task Specifications

### `T1`: DAgger v2 Forensics — **COMPLETED**

* **Output**: `/data/zihan/my_project/results/gate2/v2_forensics.json`
* **Key Findings**:
  1. **Severe Action Outliers**: Normalized action `p95 / p99 / max` = `5.10 / 8.91 / 216.4` (Uncertainty v2) and `4.26 / 7.92 / 187.5` (Random v2). Only **47.0%** (378/804) of $\vert z \vert > 5$ frames occur in the first 3 takeover frames—**53.0% occur at $t \ge 3$**, meaning prefix-only dropping is insufficient.
  2. **Trigger Blindness & Late Intervention**: Uncertainty v2 triggers are **79.5% `stall`**, 17.1% `sigma`, 3.4% `both`. Flow variance misses systematic SE(3) calibration bias (confidently wrong), forcing late recovery after 40 stall steps.
  3. **Failed-Episode Contamination**: **60.3%** of Uncertainty v2 buffer segments come from failed episodes (vs. 23.7% for Random v2); rollout success with expert is 56.0% vs. 81.7%.
  4. **Confound Discovered**: `dagger_loop.py` did not gate `progress-stall` by `method`, so Random v2 was actually `random + stall` (9.5% stall triggers).
* **Activated Branches**: `mask_takeover_prefix = True`, `reduce_stall_window = True`, plus additional global outlier protection and confound fix added to `T2` below.

---

### `T2.0`: Post-Prefix Outlier Dimension Breakdown (2-Min CPU Sub-Check)

* **Track**: A | **Target**: `miroc-server` (CPU) | **Depends On**: `T1`
* **Files to Modify/Run**: Extend `scripts/diagnose_dagger_v2.py` (or run one-off check)
* **Outputs**: Append `outlier_dim_breakdown` to `/data/zihan/my_project/results/gate2/v2_forensics.json`
* **Implementation Spec**:
  1. Split all $\vert z \vert > 5$ frames in `uncertainty_v2` into `t < 3` vs. `t >= 3`.
  2. Report per-dimension (dims `0..6`) counts and `max(|z|)` to identify which action dimension produces the `216.4σ` spike (e.g., orientation axis-angle jump, phase switch, or tiny-std dimension).
* **Verification**: Output printed and saved; informs exact clipping/filtering threshold in `T2`.

---

### `T2`: DAgger v3 Surgical Fix & Single-Shot Run (UPDATED)

* **Track**: A | **Target**: Local code → `miroc-server` (GPU) | **Depends On**: `T2.0`
* **Files to Modify**:
  * `policy_robosuite/dagger_buffer.py` or `dagger_dataset.py`
  * `policy_robosuite/dagger_loop.py`
  * `policy_robosuite/finetune_dagger.py` (keep backward-compatible CLI flags)
  * `/data/zihan/my_project/run_dagger_full.sh` (create `v3` output dir)
* **Outputs**: `/data/zihan/my_project/dagger_runs/uncertainty_v3/` & `results/gate2/uncertainty_v3/`
* **Implementation Spec (All 5 Fixes Required)**:
  1. **Prefix + Global Outlier Protection** *(Updated from `T1`)*:
     * Drop/mask the first 3 frames of every expert takeover (`--drop_takeover_prefix_steps 3`).
     * **Additional Guard**: For remaining frames ($t \ge 3$), add `--max_action_z 5.0` (either drop frames with $\max_d \vert z_d \vert > 5.0$ or clip normalized actions to $[-5.0, 5.0]$ in `DaggerEpisodicDataset`, based on `T2.0` dim breakdown) so `216σ` spikes can never reach the Flow Matching MSE loss.
  2. **Success-Only Episode Filtering**:
     * Add `--only_successful_episodes` to `dagger_loop.py` / `dagger_buffer.py` so segments from failed episodes (`success == False`) are excluded from training, eliminating the 60.3% failed-trajectory contamination.
  3. **Shorter Stall Window**:
     * Reduce `progress-stall` window from `40` to **`15–20` steps** (default `20`) in the `uncertainty` arm to catch systematic pose-bias drift before the block is knocked away or episode horizon is exhausted.
  4. **Fix `random` Arm Confound** *(New from `T1`)*:
     * In `dagger_loop.py`, strictly **disable `progress-stall` when `method == "random"`** (pure random budget-matched trigger). Add a unit test in `tests/test_dagger_pipeline.py` verifying `random` never triggers via `stall`.
  5. **Safe Finetune Recipe**:
     * Set `--steps 500`, `--lr 1e-5`, `--freeze_frontend`, `--orig_ratio 0.75` (75% original + 25% DAgger), always reload weights from `epoch_30000.pth` at the start of each round.
  6. **Execution**:
     * Run 3 rounds of Uncertainty-Triggered DAgger v3 + final L0–L3 $\times$ 50 eval.
     * *(Optional)* Only re-run clean `random_v3` if `uncertainty_v3` passes L0 $\ge 48\%$ and beats Baseline 2 v2 (`34%/22%`); otherwise skip `random_v3` to save GPU time for Gate 3.
* **Verification / Go-No-Go**:
  * `pytest tests/test_dagger_pipeline.py` passes (including new tests for prefix drop, `max_action_z` guard, success-only filtering, and `random` stall-off).
  * Check final L0–L3 $\times$ 50 metrics. **Do NOT iterate to v4.**

---

### `T3`: Gate 2 Closure & Documentation

* **Track**: A | **Target**: `miroc-server` (CPU) | **Depends On**: `T2`
* **Outputs**: `/data/zihan/my_project/results/gate2/summary_v3/`
* **Implementation Spec**:
  1. Run `collect_gate2_results.py` to generate updated comparison table (Baseline 1, Baseline 2 v2 `step_500`, Random v2 *(annotate `random+stall` confound)*, Uncertainty v3).
  2. **Decision Rule**:
     * `IF` Uncertainty v3 achieves L0 $\ge 48\%$ AND L2/L3 beat Baseline 2 (`34%/22%`) by $\ge 15\%$ relative: mark Gate 2 **PASS**.
     * `ELSE`: mark Gate 2 **CLOSED (Mechanistic Negative Result)**—document in `Progress.md` that systematic SE(3) pose bias is epistemic shift where single-model Flow variance has limited selectivity (79.5% stall-driven in v2), motivating Gate 3 online RL.

---

### `T4`: Feature Observability Probe ($z_t$ Spatial Verification)

* **Track**: B | **Target**: Local code → `miroc-server` (GPU, ~2 min) | **Depends On**: None
* **Files to Create**: `scripts/probe_residual_features.py`
* **Outputs**: `/data/zihan/my_project/results/gate3/feature_probe.json`
* **Implementation Spec**:
  1. Roll out frozen base `SmolVLA` (`epoch_30000.pth`) under L2/L3 noise for ~2,000 steps, logging true relative vector $y_t = p_{\text{obj}} - p_{\text{eef}} \in \mathbb{R}^3$ alongside two candidate frozen representations:
     * `z_multimodal`: pooled post-VLM / pre-action-expert feature.
     * `z_vision_raw`: pooled pure vision encoder feature **before** Plücker fusion.
  2. Fit Ridge linear regression (80/20 episode split) from each candidate to $y_t$ and compute test $R^2$ and MAE (cm).
* **Branching Logic (Feeds `T6`)**:
  * `IF` `z_multimodal` $R^2 \ge 0.70$ and MAE $\le 3.0\text{ cm}$: use `z_multimodal` in `T6`.
  * `ELSE`: use `z_vision_raw` (or Spatial Softmax over vision feature map) in `T6`.

---

### `T5`: Reward Shaping Module & Unit Tests

* **Track**: B | **Target**: Local code → `miroc-server` (CPU pytest) | **Depends On**: None
* **Files to Create**:
  * `policy_robosuite/reward_shaping.py`
  * `tests/test_reward_shaping.py`
* **Implementation Spec**:
  1. Implement two reward calculators sharing a common interface `compute(prev_state, action, delta_action, curr_state, info) -> (reward, metrics_dict)`:
     * `naive_dense`:
       $$r_{\text{naive}}(s_t, a_t) = -\alpha \Vert p_{\text{eef}} - p_{\text{obj}} \Vert_2 + \beta \cdot \mathbb{I}_{\text{grasp}} + R_{\text{success}}$$
     * `potential_shaped`:
       $$r_{\text{shaped}}(s_t, a_t, s_{t+1}) = \gamma \Phi(s_{t+1}) - \Phi(s_t) + \lambda_{\text{lift}} \max(0, \Delta z_{\text{obj}}) - \lambda_{\text{act}} \Vert \Delta a_t \Vert_2^2 + R_{\text{success}}$$
       where $\Phi(s) = -\alpha \Vert p_{\text{eef}} - p_{\text{obj}} \Vert_2$.
  2. Unit tests must verify: (a) closed-loop zero-progress trajectory yields $\le 0$ cumulative shaping reward for `potential_shaped` (no hovering exploit), (b) positive reward on actual lift/success, (c) action penalty monotonicity.
* **Verification**: `pytest tests/test_reward_shaping.py` passes 100%.

---

### `T6`: Residual SAC Implementation & Smoke Test

* **Track**: B | **Target**: Local code → `miroc-server` (GPU) | **Depends On**: `T4`, `T5`
* **Files to Create**:
  * `policy_robosuite/residual_sac.py`
  * `tests/test_residual_sac.py`
  * `/data/zihan/my_project/run_residual_sac_smoke.sh`
* **Implementation Spec**:
  1. **Base Chunk Caching**: Run frozen `SmolVLA` only on replan steps (every $K$ steps) to cache $a_{\text{base}}$ chunk; run Residual Actor at **every single env step**.
  2. **Residual Action**: 3-layer MLP + LayerNorm Actor & Twin-Q Critic taking $(z_t, s_t, a_{\text{base}})$ where $z_t$ follows `T4` decision:
     $$a_t = a_{\text{base}} + \epsilon \cdot \tanh(\Delta a_t), \quad \epsilon = 0.15$$
  3. **Training Env Mixture**: Sample episode noise level as `20% L0 + 40% L2 + 40% L3` (using `train_cameras` window to prevent test leakage).
  4. **Stability**: Auto-$\alpha$ SAC, UTD = 2–4, LayerNorm in Critic, Replay Buffer warmup with 50 base-policy episodes.
  5. **Eval Compatibility**: Expose a wrapper so `eval_noisy_pose.py` can evaluate `base + residual` checkpoints on L0–L3 $\times$ 50 paired seeds.
* **Verification**:
  * `pytest tests/test_residual_sac.py` passes (checks action bounds $\vert \Delta a \vert \le \epsilon$, gradient flow only to residual nets, frozen base params).
  * 10k-step smoke run completes without OOM, NaN, or Q-value divergence.

---

### `T7`: Full Gate 3 Training, Reward Hacking Ablation & Eval

* **Track**: B | **Target**: `miroc-server` (GPU, `tmux`) | **Depends On**: `T6`
* **Outputs**:
  * `/data/zihan/my_project/results/gate3/residual_sac_potential/`
  * `/data/zihan/my_project/results/gate3/residual_sac_naive/`
* **Implementation Spec**:
  1. Train `residual_sac.py --reward_mode potential_shaped` to convergence; log return, success rate, Q-values, and mean $\Vert \Delta a_t \Vert_2$ to wandb (`zihanwa23`).
  2. Run L0–L3 $\times$ 50 paired evaluation on the best/final checkpoint.
  3. Train `residual_sac.py --reward_mode naive_dense` with identical seed/budget to reproduce Reward Hacking (high return, low success rate); save paired comparison videos (`eval_save_n_video=10`).
* **Gate 3 Acceptance Criteria**:
  * `potential_shaped`: L0 $\ge 50\%$, and L2/L3 exceed Baseline 2 v2 (`34%/22%`) with stable Q-values.
  * `naive_dense`: Clear divergence between Episode Return and Success Rate documented with rollout videos.

## 3. Agent Execution Checklist (Run Order)

* [x] **Step 1a (`T1`)**: Run `diagnose_dagger_v2.py` — **DONE** (activated `mask_takeover_prefix`, `reduce_stall_window`, global `max_action_z` guard, `random` stall-off fix).
* [ ] **Step 1b (Parallel)**: Finish `T4` (`probe_residual_features.py`) + `T5` (`reward_shaping.py` & tests) + run `T2.0` (2-min outlier dim breakdown).
* [ ] **Step 2 (Sync Point)**: Log `T1` / `T2.0` / `T4` metrics in `Progress.md` and lock `T2` clipping strategy & `T6` feature layer.
* [ ] **Step 3 (Parallel)**: Implement & launch `T2` (DAgger v3 on GPU) while implementing `T6` (`residual_sac.py` & CPU unit tests).
* [ ] **Step 4**: Complete `T3` (Gate 2 closure) and run `T6` smoke test on GPU.
* [ ] **Step 5**: Launch `T7` (Full Residual SAC + Reward Hacking ablation + L0–L3 $\times$ 50 eval) and update `Progress.md`.