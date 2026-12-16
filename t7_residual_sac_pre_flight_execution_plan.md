# T7 Residual SAC Pre-Flight Audit & Execution Plan

> **适用对象**：代码与实验执行 Agent  
> **前置状态**：Gate 2 已 CLOSED（机制性负结果）；T6 `residual_sac.py` 及 10k 长 smoke 已完成（`|Q|max=158.9`，`α∈[0.219, 1.557]`，短评测 L0 0/5、L2 2/5）。  
> **核心目标**：在启动 50k 全量 T7 之前，修复早期残差探索破坏 L0 干净表现的冷启动风险，通过 20k 诊断实验确认“L0 不崩 + L2/L3 抬头”后再放行全量训练与 `naive_dense` 消融。

---

## 0. 全局工作约束（必须遵守）

1. **不执行 `git commit` / `git push`**；阶段完成后更新 `Progress.md` 供人工查核。
2. 所有代码改动必须先在本地/服务器通过 `py_compile` 与 `pytest tests/`，再启动 GPU 任务。
3. 服务器执行训练或长评测前，确保 `ulimit -n 65536`、`MUJOCO_GL=egl`、`PYOPENGL_PLATFORM=egl`，且目标 GPU 空闲显存 $\ge 12000\text{ MiB}$。
4. wandb 保持在线模式（账号 `zihanwa23`，entity `zihanwa23-tsinghua-university`）。
5. 评测严格遵循配对种子协议与 `test_cameras.json` 前 $N$ 个视角；训练仅使用 `train_cameras.json` 窗口，严禁测试视角泄漏。

---

## 1. Phase 1：代码审计与冷启动保护（Pre-Flight C1–C4）

在启动任何新的 GPU 训练前，Agent 必须逐项核查并修改 `policy_robosuite/residual_sac.py` 及相关测试：

### C1. 核对评测动作模式（Deterministic Eval）
- **检查项**：确认 `ResidualNoisyPoseEvaluator` 在评测（`eval`）阶段调用 `ResidualActor` 时，使用的是 **deterministic mean**（$\epsilon \cdot \tanh(\mu)$），而非带高斯探索噪声的采样动作。
- **要求**：若当前评测走了采样分支，必须修复为 deterministic；在日志中打印 `eval_deterministic=True`。

### C2. ResidualActor 输出层零初始化（Zero-Init）
- **检查项**：检查 `ResidualActor` 最后一层线性层（输出 `mean` 的层，以及 `log_std` 初始偏置）。
- **要求**：
  - 将 `mean` 输出层的 `weight` 与 `bias` 初始化为全 0（或 `1e-3` 极小均匀分布），确保 step 0 时 $\Delta a \approx 0$，初始策略严格等价于冻结的 Base Policy（L0 52%）。
  - 将初始 `log_std` 压低（例如初始 std $\approx 0.1\text{–}0.2$，避免初始采样直接打满 $\pm \epsilon$）。

### C3. 抑制 $\alpha$ 飙升与残差 Warmup（Exploration Control）
- **背景**：10k smoke 中 $\alpha$ 升至 `1.557`，配合 $|Q| \approx 159$ 导致早期残差严重扰动 L0。
- **要求**（至少实现前两项，第三项可选配为 CLI 参数）：
  1. **降低初始 $\alpha$**：新增或调整 `--init_alpha` 默认值至 `0.05`（或 `0.1`）。
  2. **$\alpha$ 上限截断**：在 SAC 更新中对 `log_alpha`（或 $\alpha$）增加上限裁剪，默认 `--max_alpha 0.3`（可配置范围 `0.2–0.5`），防止 auto-$\alpha$ 失控抬高探索噪声。
  3. **残差幅度 Warmup（推荐）**：新增 `--residual_warmup_steps`（默认 `5000`），在前 $N$ 个更新步内将实际生效的 $\epsilon$ 从 `0.0` 线性增长到目标值 `0.15`。

### C4. 单元测试与 CPU 验证
- **要求**：
  - 在 `tests/test_residual_sac.py` 中补充单测：
    1. 初始化后 `ResidualActor` 的 deterministic 输出最大绝对值 $< 10^{-3}$；
    2. 经过多步 SAC 更新后，$\alpha \le \text{max\_alpha}$ 恒成立；
    3. `residual_warmup_steps` 调度在 step 0 为 0、step $\ge$ warmup 后等于 $\epsilon$。
  - 在服务器执行 `pytest tests/`，确保全部通过（$\ge 87$ passed）。

---

## 2. Phase 2：20k 诊断训练与中间评测

完成 C1–C4 后，不直接跑 50k 全量，先运行一次 **20k env steps 诊断实验**（按 ~43 steps/s 预计耗时 ~8 分钟）：

### 2.1 训练配置
- **奖励模式**：`potential_shaped`
- **步数与预热**：`STEPS=20000`，50 episode base warmup（$\Delta a \equiv 0$），UTD=2，batch 256
- **噪声采样比例**：保持 `20% L0 + 40% L2 + 40% L3`（若后续 L0 仍偏低，再考虑提至 30% L0）
- **Checkpoint 保存**：确保在 **10k** 与 **20k** 步各保存一个 checkpoint（例如 `ckpt_step_10000.pth`、`ckpt_step_20000.pth`）
- **输出目录**：`/data/zihan/my_project/results/gate3/residual_sac_diag_20k/`

### 2.2 中间评测配置
对 **10k** 与 **20k** 两个 checkpoint 分别运行评测：
- **档位与种子**：`L0` 和 `L2`，各 **20 paired seeds**（seed `0–19`，`test_cameras.json` 前 20 视角）
- **统计指标**：
  - 成功率（对比 Base 同 20 seeds 的 L0 / L2 基准）
  - 平均残差幅度 `mean(res_norm)`（分别记录 L0 与 L2）
  - 训练稳定性：`Q` 范围、$\alpha$ 曲线、无 NaN/Inf

---

## 3. Phase 3：门控判定与执行分支（Go / No-Go Gate）

Agent 根据 20k 诊断结果，严格按以下三个分支决策，并在 `Progress.md` 中记录判定依据：

### 分支 A：GO → 启动 T7 全量 50k 训练与消融
- **触发条件**：
  1. 稳定性通过（无 NaN/Inf，$|Q|_{\max} < 10^4$，$\alpha$ 受控）；
  2. L0 成功率保持在 **$\ge 40\text{–}45\%$**（相对 Base 未发生崩盘）；
  3. L2 成功率相对 Base（30%）呈现**明确上升趋势**（或 20k > 10k 且高于 Base）。
- **执行动作**：
  1. 启动 **`potential_shaped` 全量 50k env steps** 训练（输出至 `results/gate3/residual_sac_potential_50k/`），训练完成后执行 **L0–L3 $\times$ 50 paired seeds** 正式评测。
  2. 紧接着启动等预算（50k env steps）的 **`naive_dense` 对照训练**（输出至 `results/gate3/residual_sac_naive_50k/`），复现 Reward Hacking（高 return / 低 success），执行 L0–L3 $\times$ 50 评测并保存对比视频。
  3. 汇总五方法 $\times$ 四档位完整主表，判定 Gate 3。

### 分支 B：NO-GO（表征瓶颈）→ 升级视觉特征为 Spatial Softmax
- **触发条件**：
  - L0 稳住了（$\ge 45\%$），训练稳定，但 10k 与 20k 的 L2 成功率**完全无提升**（持平或略低于 Base），且 `res_norm` 极小或方向无效。
- **根因定位**：对应 T4 探针预警（`z_vision_raw` 全局池化线性解码 $R^2 = 0.276$，空间位置信息丢失）。
- **执行动作**：
  - **暂停** 50k 训练，向用户汇报并切换方案：将 Residual Actor/Critic 的视觉特征提取从全局平均池化升级为 **Spatial Softmax**（保留 2D 空间关键点坐标），先跑 T4 探针验证 $R^2$ 提升后再重启 20k 诊断。

### 分支 C：NO-GO（探索/奖励失衡）→ 排查 L0 退化
- **触发条件**：
  - 即使完成了 C1–C3，20k 时 L0 仍跌破 **40%**。
- **执行动作**：
  - **暂停** 50k 训练；检查 L0 评测时的 `res_norm` 是否过大、Q 值尺度是否仍偏大；
  - 候选调优项（需汇报用户确认后执行）：提高 L0 训练采样比例（如 `30% L0 / 35% L2 / 35% L3`）、调大动作惩罚 $\lambda_{\text{act}}$、或将 $\epsilon$ 从 `0.15` 降至 `0.10`。

---

## 4. Agent 执行验收清单

Agent 完成各阶段后，按此表核对状态并同步写入 `Progress.md`：

| 检查项 | 状态 | 备注 / 实测数值 |
| :--- | :---: | :--- |
| **C1**：`eval` 确认为 deterministic mean | `[ ]` | |
| **C2**：`ResidualActor` 输出层 Zero-Init + 低初始 `log_std` | `[ ]` | init `max|\Delta a|` = |
| **C3**：`init_alpha=0.05` + `max_alpha=0.3` + `residual_warmup_steps` | `[ ]` | |
| **C4**：`pytest tests/` 全量通过 | `[ ]` | passed = |
| **P2**：20k 诊断训练完成（稳定性检查通过） | `[ ]` | Q 范围 / α 范围 = |
| **P2**：10k / 20k 中间评测（L0/L2 $\times$ 20 seeds） | `[ ]` | 10k: L0 __ / L2 __ ; 20k: L0 __ / L2 __ |
| **P3**：门控分支判定（A / B / C） | `[ ]` | 选定分支： |