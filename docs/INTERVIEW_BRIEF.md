# 面试汇报与简历速查稿

> 所有数字均来自 `results/final_report_data.json`（由 `scripts/export_report_data.py` 从已落盘结果导出并自动交叉核验）。项目全部实验与诊断已完成；以下是可背诵/直接复用的版本。

---

## 1. 30 秒项目开场白

我的项目承接 ICRA 2026 最佳论文 *Do You Know Where Your Camera Is?* 的 Conclusion：真实部署中相机外参/内参估计误差会通过 Plücker 条件放大到下游控制。我复现了 `SmolVLA + Plücker` 基线，在 RoboSuite `LiftRand` 上搭建了 L0–L3 相机位姿与内参噪声压力协议（50 个配对 seeds × `test_cameras` 前 50 个视角），实现了离线 Pose-Jitter、Uncertainty-Triggered HG-DAgger、Random-Trigger 消融，以及冻结基座的 Residual SAC（potential / naive dense 两种奖励）。结果是：Gate 0 基线复现与 Gate 1 退化复现通过，Gate 2 与 Gate 3 都是**机制性负结果**。我的主要产出不是刷出更高成功率，而是建立了一条可解释、可审计的证据链：定位并修复 VLA 微调中的前端-VLM 接口失配；量化 Flow Matching 方差触发器在系统性 SE(3) 偏差下的失效；用统计功效、ROC/校准、参数网格和 200/200 配对审计说明负结果可信且可复现。

---

## 2. 简历项目描述

### 中文（3 条）

- **相机位姿噪声压力基准与系统性负结果**：基于 `SmolVLA + Plücker` 在 RoboSuite `LiftRand` 复现原论文基线（Clean Unseen **56.0%**，论文 54.4%），构建 L0–L3 外参/内参扰动协议与 50 paired seeds 评测；量化 Success 从 **52% → 20%**，完成 6 方法 × 4 档主表（全部 1,200 条配对记录通过 200/200 审计、24 个汇总零重算误差），并用配对 McNemar + Holms 校正、bootstrap CI 与 MDE（11–22 pp）明确统计边界。
- **VLA 后训练“前端-VLM 接口失配”定位与修复**：通过 CPU 参数漂移分析定位微调破坏 Plücker 几何通路的根因（未冻结时 Plücker encoder 仅漂移 **2.3%** 即致 L0 从 52% 降至 28%，v1 轮 3 漂移 **8.0%** 崩至 26%）；冻结 9 个前端张量（5.5M 参数）、仅训 156 个 action-expert 张量，并配合 base 重载 / 500 steps / lr 1e-5 / 75:25 原始-DAgger 混合，将 L0 恢复到 **52%**（v1 26% → v2 38% → v3 52%）；沉淀 87 项 CPU 单元测试。
- **在线后训练机制诊断与 Reward Hacking 边界**：实现 Uncertainty-Triggered DAgger（v3：**52/36/30/18%**）与 Residual SAC（potential 50k：44/38/26/14%；naive 50k：50/44/32/24%），完成 B6 中间 checkpoint 50-seed 曲线；诊断出 Flow 方差在系统性位姿偏差下区分度弱（replan AUC **0.526**，episode max σ AUC **0.652**，95% CI 0.430–0.859，p=0.097；stall 触发器与 failure **40/40** 一致但中位延迟到第 90/150 步），并用 600 点参数网格给出 Reward Hacking 数学边界（实际 α=2、β=0.5、R=10 不可 hack；β=0 可复现）。

### English (3 matching bullets)

- **Camera-pose noise stress benchmark & rigorous negative result:** Reproduced the camera-conditioned `SmolVLA + Plücker` baseline on RoboSuite `LiftRand` (clean unseen **56.0%** vs. 54.4% in the paper), built an L0–L3 extrinsic/intrinsic perturbation protocol with 50 paired seeds, and quantified the drop from **52% to 20%**; delivered a 6-method × 4-level benchmark with 1,200 audited paired records (200/200 protocol checks, zero summary recomputation mismatches) and explicit error control (exact McNemar + Holm, bootstrap CIs, MDE 11–22 pp).
- **Diagnosing and fixing a front-end/VLM interface mismatch in VLA fine-tuning:** CPU parameter-drift analysis revealed that unfrozen Plücker front-end updates broke the frozen VLM input manifold (2.3% Plücker-encoder drift coincided with L0 52% → 28%; 8.0% drift in DAgger v1 collapsed to 26%). Froze 9 front-end tensors (5.5M params) and trained only 156 action-expert tensors with base-checkpoint reloads, 500 steps at lr 1e-5, and a 75:25 original/DAgger mix, restoring L0 to **52%** (v1 26% → v2 38% → v3 52%); supported by 87 CPU unit tests.
- **Mechanistic diagnosis of online post-training and a reward-hacking boundary:** Implemented uncertainty-triggered DAgger (v3 **52/36/30/18%**) and frozen-base Residual SAC (potential 50k: 44/38/26/14%; naive 50k: 50/44/32/24%), plus 50-seed intermediate checkpoint curves. Showed flow-matching variance has weak selectivity under systematic SE(3) bias (replan AUC **0.526**; episode max-σ AUC **0.652**, 95% CI 0.430–0.859, p=0.097), that the stall flag equals failure on 40/40 calibration episodes but fires at median step 90/150, and derived a 600-point reward-hacking boundary (actual α=2, β=0.5, R=10 is non-hackable; β=0 reproduces hacking).

---

## 3. 六个高频深挖题与答辩要点

### Q1：你的方法都是负结果，这个项目的价值在哪里？

**答题结构：问题 → 预注册门控 → 可信负结果 → 机制发现 → 可行动结论。**

- 起点是原论文明确指出的真问题（pose error compounding），而 Gate 2/3 的判据是事先写死的，不是事后找理由：Gate 2 要求 L2/L3 相对 Baseline 2 提升 ≥15% 且干预率单调下降；Gate 3 要求 L0 ≥50% 且 L2/L3 相对提升 ≥15%，并复现 reward hacking。实际 Gate 2/3 均未通过（Gate 2 相对 -11.8%/-18.2%；Gate 3 potential 44/38/26/14%），因此如实判定 CLOSED/NOT PASS。
- 负结果不等于“没做事”：① 完成了可复现的 6 方法 × 4 档 50-seed 评测与 **1,200 条记录、200/200 噪声一致、24 个汇总零重算误差**审计；② 找到了可复用的工程根因（前端-VLM 接口失配，冻结修复将 L0 从 26% 拉回 52%）；③ 给出了触发器与奖励设计的机制解释（弱 AUC、stall 回溯性、reward 参数边界），并明确写出下一步应改什么。
- 统计上也没有过度宣称：配对 McNemar 经 Holm 校正后全部不显著（p-Holm ≈1.0），MDE 为 11–22 pp（相对 B2 33–95%），因此我说的是“未检测到提升 / 预注册门控未通过”，而不是“证明等价或方法永远不行”。这种区分本身是研究严谨性的体现。

### Q2：为什么单模型 Flow Matching 方差在系统性位姿误差下 AUC 只有 0.526？

- 机制：Flow 方差衡量的是在同一带噪条件下、对不同初始高斯噪声采样得到的 action chunk 的**采样离散度 / 偶然不确定性**；而系统性 SE(3) 外参偏差是**认知/协变量偏移**：M=4 条样本都在同一个错误 Plücker 条件下生成，方向高度一致，表现为“自信地犯错”。所以 `σ` 在 calibration 的 40 个 episode（32 fail / 8 success）上：
  - episode-level `max σ` AUC **0.652**（分层 bootstrap 95% CI **0.430–0.859**，permutation p=**0.097**）；
  - replan-level `σ` AUC **0.526**（episode-cluster CI **0.421–0.638**，p=**0.350**），接近随机。
- 另一个关键发现：进度 stall 触发器在 calibration 中与 failure **完全一致**（32/32 失败触发，0/8 成功触发，TPR 1.00/FPR 0.00），但首次 stall 中位发生在 **第 90/150 步**，属于回溯性失败指示器，不能早期预警。
- 结果落地：DAgger v3 三轮干预率 **2.19 → 2.23 → 2.21** 次/episode，不下降；87–92/100 个 episode 被干预、71–75/100 有 ≥2 次干预；被干预 episode 成功率仅 42.5–47.3%（未干预的 8–13 个 episode 为 100% 但样本小），每轮仍有 **48–50** 个被干预 episode 失败。说明仅靠单模型 Flow 方差 + 事后 stall 无法有效选择干预时机；这也是我下一步主张改用多视角一致性 / 独立进度估计器的依据。

### Q3：微调时为什么解冻 `plucker_encoder` 仅漂移 2.3% 就让 L0 从 52% 腰斩？

- 结构原因：下游 SmolVLM 视觉语言主干是冻结的，它预期看到的视觉 token 分布在某个流形上；`plucker_encoder` / `plucker_out_proj` / `vision_fusion_proj` 是唯一把几何条件注入 VLM 的接口。哪怕参数相对范数只动 2.3%，Plücker token 的分布也会整体偏移，冻结 VLM 输入失配，策略在干净视角也开始抓偏。
- 实证：未冻结的 Baseline 2 中 Plücker encoder 漂移 2.3%、action expert 0.96%、投影层约 3.15%，L0 从 52% 跌到 28%；Uncertainty DAgger v1 round 3 累计漂移 **8.0%**（单张量最大 19.1%，`action_time_mlp_in` 12.0%），L0 崩到 **26%**。
- 修复：冻结前端 9 个张量 / 5.50M 参数，只解冻 action expert 的 156 个张量；每轮从 base checkpoint 重载，使用累计纠错 buffer，500 steps、lr 1e-5、75% 原始数据 + 25% DAgger、前缀丢弃 3 帧、动作裁剪 ±5σ、仅保留成功 episode。结果 L0：v1 **26%** → v2 **38%** → v3 **52%**，说明修复的是前端接口失配而非数据不足。
- 补充：这也解释了为什么“在线后训练”不能简单端到端解冻大模型；冻结接口 + 小学习率 + checkpoint 曲线监控是更稳的 post-training 配方。

### Q4：为什么 Residual SAC 在 20k–30k 后退化，且 `naive` 反而没出现 Reward Hacking？

- 曲线事实（B6，全部 50 seeds）：`potential_shaped` 峰值在早期（10k：L0 48% / L2 34% / L3 22%；20k：L2 34%），到 50k 退化为 44/26/14%；`naive_dense` 在 20k–40k 更强（L0 54% @40k、L2 40% @20k、L3 28% @30k），50k 回落到 50/32/24%。**没有任何单个 checkpoint 满足 Gate 3**，且 50k final 不是最佳 checkpoint；20k 诊断 checkpoint 与 50k run 的 20k checkpoint SHA-256 不同，40 个配对结果中 5 个翻转（35/40 一致），说明单 seed 训练非确定性也不小。
- 机制线索：T4 特征探针显示冻结视觉特征对物体相对位置的线性可解码性很弱（`z_vision_raw` R²=**0.276**，MAE **5.49 cm**；`z_multimodal` R²=0.336，MAE 5.27 cm；13 训练 / 3 测试 episode），而 residual actor 的本体状态只有 7 维机器人 qpos，不含物体位置。因此 residual 学到的是带噪的弱空间信号，长训练后在 40/40/20% 的 L0/L2/L3 混合分布上过拟合/漂移，出现非单调退化。
- Reward Hacking 未复现的原因有数学解释：原 `collect_gate3_results.py` 用**跨 reward 的原始 return** 比较不成立——potential 是势能差分 telescoping，均值 **+2.98**；naive 有每步 `-αd` 惩罚（α=2，失败跑满 150 步），均值 **-26.87**。同 reward 内部成功轨迹回报都显著高于失败（potential +10.06；naive +32.8~+37.1）。行为代理（失败中距离≤3 cm 且未 grasp/lift）naive 13/125 vs potential 11/139，Fisher p=0.525，没有 hover 迹象。
- 参数边界（A4）：stylized 轨迹下实际 `α=2, β=0.5, R=10` 的 2 cm hover 回报 **−6.00**，成功轨迹 **−0.14**，所以不在 hackable 区；若 `β=0`，成功轨迹变为 **−7.14 < −6.00**，即进入可 hack 区。600 点网格中 32.7% 设置可 hack（β=0：52%；β=0.5：22%；R=0：57%；R=10：18%）。注意当前 naive 的距离项是负惩罚 `-αd`，单纯拉长 horizon 不会让 hover 更优（150→300 步 hackable 比例 44%→22%）；要复现应设 `β≈0`、降低 success bonus 或改用正的 proximity 奖励。

### Q5：统计检验全部不显著（p-Holm≈1.0），你还能得出什么可靠结论？

- 先讲统计边界：6 方法 × 4 档 × 50 配对 seeds，exact McNemar 对相对 B2 的全部 20 个 method×level 比较经 Holm 校正后 p-Holm 均≈1.0（原始 p 最小 0.227）。n=50 时近似 80% 功效的 MDE 约 **11–22 pp**（相对 B2 的 33–95%），Wilson CI 也很宽（例如 Baseline 2 L2 34%，CI 22.4–47.8%）。所以**不能把不显著说成等价**；我们只能拒绝“大于 MDE 的大效应”。
- 可说的可靠结论：
  1. 预注册 Gate 2/3 判据按点估计与相对增益明确未通过（例如 Gate 2 L2/L3 为 −11.8%/−18.2%，Gate 3 potential 为 −23.5%/−36.4%），且 intervention rate 2.19→2.23→2.21 不下降；
  2. 跨档 pooled 且未做多重校正的 seed-cluster bootstrap 只有两对 CI 排除 0：Baseline 1 优于 SAC potential **+6.0 pp [1.0, 11.0]**，naive 优于 potential **+7.0 pp [0.5, 14.5]**；
  3. 95% 单侧上界仅在 4/20 个 method×level 单元低于 +15% 相对门槛（Random v2 L0/L3、Uncertainty v3 L2、SAC potential L0），说明多数比较连“能否排除 Gate 级提升”都做不到；
  4. 机制与审计结论独立于显著性检验：A1 的 MDE/CI、A3 的 ROC 置信区间、A4 的解析边界、A5 的 200/200 配对/噪声/摘要审计（24 个汇总零 mismatch、无精确 camera 视角重叠）都是确定的。
- 如果继续做研究，需要预注册更大样本或跨档 pooled 的 hierarchical/GEE 模型，并报告等效性检验而非只看 p 值。

### Q6：如果给你两周继续做，你最先改哪两个地方把结果翻正？

**先改触发器，再改视觉表征 / 在线更新约束。**

1. **替代单模型 Flow 方差触发器**：用独立于动作采样方差的信号，例如多视角/时序一致性、学习到的 progress/failure critic（以 success 标签训练）、或显式 early-stall predictor；必须先在现有 calibration 协议上报告 AUC + bootstrap CI + lead time（当前 stall 中位第 90/150 步且与 failure 完全共线，不能预警）。目标是在相同专家步预算下达到高于随机触发的成功率-干预率 Pareto 曲线（随机 v2 1.43–1.55 次/ ep、含专家成功率 78–88%，仍是强对照）。
2. **解耦受噪声 Plücker 污染的视觉特征并约束在线更新**：把 `z_vision_raw` 的全局池化替换为 spatial softmax / patch-level 特征，或加去噪辅助视角解码；同时用 KL-constrained AWR / Flow-GRPO 或继续冻结 VLM 接口，避免前端-VLM 接口漂移复现（Plücker encoder 2.3% 漂移即可让 L0 52→28%）。每轮先跑 T4 特征探针（目标 R² 从 0.276 提升、MAE 从 5.49 cm 降低）和 L0 保持 ≥50% 的小步诊断，再决定是否放大到 50k，且必须报告完整 checkpoint 曲线，不能只看 final（B6 显示 50k final 不是最佳）。

---

## 4. 关键数字速查表

| 项目 | 数值 |
| :--- | :--- |
| Gate 1 Baseline 1 (L0/L1/L2/L3) | 52% / 44% / 30% / 20% |
| Baseline 2 (Pose-Jitter step 500) | 52% / 36% / 34% / 22% |
| Random v2 | 42% / 34% / 34% / 18% |
| Uncertainty DAgger v3 | 52% / 36% / 30% / 18% |
| Residual SAC potential 50k | 44% / 38% / 26% / 14% |
| Residual SAC naive 50k | 50% / 44% / 32% / 24% |
| B6 best potential checkpoint | L0 48% / L2 34% / L3 22% @ 10k |
| B6 best naive checkpoint | L0 54% @40k / L2 40% @20k / L3 28% @30k |
| A1 max Holm p vs B2 / raw min p | 1.000 / 0.227 |
| A1 MDE80 (L2/L3) | 11.2–22.4 pp (33–95% relative) |
| Trigger episode max-σ AUC (95% CI, p) | 0.652 (0.430–0.859), p=0.097 |
| Trigger replan σ AUC (CI, p) | 0.526 (0.421–0.638), p=0.350 |
| Stall calibration TPR / FPR / median first step | 1.00 / 0.00 / 90 / 150 |
| v3 interventions per episode | 2.19 → 2.23 → 2.21 |
| T4 feature probe z_vision_raw | R² 0.276, MAE 5.49 cm |
| Reward boundary actual vs β=0 | success −0.14 > hover −6.00; β=0: −7.14 < −6.00 |
| A5 audit | 1,200 records, 200/200 noise exact, 0 recompute mismatch, 87 tests |
