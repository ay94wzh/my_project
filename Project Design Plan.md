# 项目设计计划：面向噪声相机位姿的 VLA 在线后训练与闭环纠错

> **目标岗位对齐**：自然意志（Nature Will）— 强化学习算法研究员（具身智能 / 基础模型后训练方向）及同类 VLA / Embodied RL 实习岗位  
> **技术起点**：直接承接 Jiang et al. (ICRA 2026 Best Paper on Robot Learning), *Do You Know Where Your Camera Is? View-Invariant Policy Learning with Camera Conditioning* (`arXiv:2510.02268v1`) 的 Section V (Conclusion) 核心局限  
> **代码基座**：从原始开源仓库 `ripl/CamPoseOpensource` 全新出发（基于 `policy_robosuite/`、`reproduce/` 与 `script_robosuite_demos/`）

---

## 1\. 研究背景、痛点定位与岗位映射

### 1.1 锚定原论文 Conclusion 的核心问题

原论文证明，通过 `PluckerEmbedder` 将像素级 Plücker raymap 作为显式相机外参条件输入后，ACT、Diffusion Policy 与 SmolVLA 在新视角下的泛化能力均显著提升。但作者在 **Section V (Conclusion)** 中明确指出了真机部署的首要瓶颈：

> *"Current pose estimation methods remain imperfect, particularly in scenarios with featureless surfaces, limited view overlap, or highly dynamic scenes. In such cases, **pose estimation errors can compound with downstream control if no mitigation strategies are applied.** ... a natural extension would be to support generalization across cameras with different intrinsics."*

在真实机器人部署（手眼标定残差、支架受碰撞偏移，或使用 VGGT/ViPE/SLAM 在线估计位姿）中，纯离线行为克隆（BC）存在两个结构性缺陷：

1. **误差耦合放大（Compounding Control Error）**：外参偏差会通过 Plücker 特征扭曲策略对物体 3D 相对位置的判断，末端一旦抓偏即进入离线示范未覆盖的状态（OOD），策略无法自主纠偏。  
2. **离线加噪的上限**：离线训练时随机抖动外参（Pose-Jitter Augmentation）虽能平滑局部小误差，但面对系统性标定偏移、跨镜头内参变化或接触后的滑落，仍缺乏闭环恢复能力。

### 1.2 与目标 JD 要求的逐条对齐

| 目标 JD 核心职责与要求 | 本项目对应模块 | 面试可展示的量化证据 |
| :---- | :---- | :---- |
| **1\. 基础模型强化学习**（VLA / DP / Flow Matching 后训练、策略优化、价值估计） | 冻结 `SmolVLA`（`VLAFlowMatching`）基座 \+ 轻量 **Residual SAC** 在线残差后训练 | 残差策略学习曲线、与离线基线的成功率对比、样本效率对比 |
| **2\. DAgger 与人在回路学习**（干预触发、纠正数据聚合、迭代训练、恢复能力） | **Uncertainty-Triggered HG-DAgger**：基于 Flow Matching 采样方差触发自动专家接管并迭代微调 | 成功率 vs. 专家干预率（Intervention Rate）双轴曲线、与随机触发消融对比 |
| **3\. 任务与奖励设计**（过程奖励、进度估计、识别并解决 Reward Hacking） | 分阶段过程奖励 \+ 专门的 **Reward Hacking 对比消融**（朴素距离奖励 vs. 势能差分奖励） | Reward Hacking 失败案例视频/曲线对比及修复后成功率 |
| **4\. 在线训练闭环**（采样、数据回流、持续训练、状态/动作对齐） | 统一在线交互管线：策略 rollout → 触发/奖励计算 → buffer 回流 → 周期微调与配对评测 | 端到端可复现脚本、单卡训练耗时与显存占用记录 |
| **5\. 实验与模型迭代**（可信基线、对照实验、失败分析、消融实验） | 固定 50 组配对种子协议、4 档噪声/内参压力测试、失败模式分类统计 | 完整 5 方法 × 4 场景主表、同种子 Side-by-Side 恢复对比 GIF |

---

## 2\. 核心假设与阶段门控（Go/No-Go Gates）

每个阶段设立明确门控，确保实验推进高效、不陷入无效调参：

- **Gate 0（原始基线复现）**：直接用原仓库 `reproduce/reproduce.py` 复现 `SmolVLA + Plücker` 在 `LiftRand` 上的离线基线，验证 `test_cameras.json` 新视角成功率接近论文水平（原论文 Table I 报告 `SmolVLA w. Conditioning` 在 Lift 为 54.4%，Pick Place Can 为 70.0%）。  
- **Gate 1（退化复现与离线强基线）**：在 Moderate / Severe 相机位姿噪声下，原始 `SmolVLA + Plücker` 成功率出现明显退化（目标观测到 $\ge 20\%$ 相对掉点），且纯离线 `Pose-Jitter Aug` 在 Severe \+ Intrinsic Shift 档位下仍有显著恢复空间。  
- **Gate 2（DAgger 闭环验证）**：经过 2–3 轮 Uncertainty-Triggered DAgger 迭代后，Moderate/Severe 档位成功率较离线基线提升 $\ge 15\%$，且在相同专家接管步数预算下优于 Random-Trigger DAgger，同时轮次间专家干预率呈单调下降趋势。  
- **Gate 3（RL 后训练与奖励验证）**：Residual SAC 在单卡可控交互步数内稳定收敛，Severe 档位成功率超越离线 `Pose-Jitter Aug` 基线；且能清晰复现并修复至少一类过程奖励引起的 Reward Hacking 现象。

---

## 3\. 实验基准与噪声扰动协议

### 3.1 任务与基座选择

- **主开发与消融任务**：RoboSuite **`LiftRand`**（`liftrand_eef_delta.hdf5`，`n=3, m=1`，单视角评测）。单轮 50-episode 评测耗时短，适合快速跑通并迭代后训练闭环。  
- **泛化验证任务**：RoboSuite **`Pick Place Can (Rand)`**（`canrand_eef_delta.hdf5`，原论文 `SmolVLA w. Conditioning` 达 70.0%，更贴近长程抓取放置任务）。  
- **基座模型**：  
  - **首选**：原仓库 `policy_robosuite/models/smolvla.py` 中的 **`SmolVLAPolicyWrapper`（`VLAFlowMatching` \+ `use_plucker=1`）**，对应 `reproduce/paper_runs.yaml` 中的 `robosuite_smolvla_lift_with_conditioning` 与 `robosuite_smolvla_can_with_conditioning`，直接命中 **VLA \+ Flow Matching**。  
  - **轻量化备选**：若单卡显存或训练时长紧张，可同步使用原仓库 `policy_robosuite/models/dp.py` 的 **`DiffusionPolicy`（`use_plucker=1`）** 跑通同套管线后再切回 `SmolVLA`。

### 3.2 四档位姿与内参压力测试协议

仿真环境渲染始终使用真实相机外参 ${T}_{c2w}$ 与真实内参 $K$；策略推理时构造扰动后的 ${\hat{T}}_{c2w}={T}_{c2w}\cdot \Delta T$（每个 episode 重置时采样一次系统标定偏差，可选叠加帧级微小抖动）和扰动内参 $\hat{K}$，再通过 `PluckerEmbedder` 计算喂给模型的 Plücker raymap：

| 评测档位 | 物理场景对应 | 外参平移扰动 $\Delta t$ | 外参旋转扰动 $\Delta R$ | 内参焦距缩放 |
| :---- | :---- | :---- | :---- | :---- |
| **L0: Clean Unseen** | 原论文理想标定新视角 | $0$ | $0$ | $1.0\times$ |
| **L1: Mild Noise** | AprilTag / 手眼标定残差 | $\mathcal{U}(-1, +1)\text{ cm}$ | $\mathcal{U}(-2^\circ, +2^\circ)$ | $1.0\times$ |
| **L2: Moderate Noise** | 单目 SLAM / ViPE 估计误差 | $\mathcal{U}(-3, +3)\text{ cm}$ | $\mathcal{U}(-5^\circ, +5^\circ)$ | $1.0\times$ |
| **L3: Severe \+ Intrinsic** | 支架碰歪 \+ 跨镜头内参偏移 | $\mathcal{U}(-5, +5)\text{ cm}$ | $\mathcal{U}(-10^\circ, +10^\circ)$ | $\mathcal{U}(0.85, 1.15)\times$ |

- **配对评测规范**：沿用原仓库 `policy_robosuite/eval.py` 中的 `Evaluator` 协议，统一使用 `policy_robosuite/camera_poses/test_cameras.json` 前 50 个视角，固定 episode seed $0\dots49$ 与初始状态，保证所有对比方法看到完全一致的环境布局与扰动样本。

---

## 4\. 方法与算法架构设计

### 4.1 离线对照基线

1. **Baseline 1 (`Zero-shot Offline BC`)**：直接通过 `reproduce/reproduce.py` 复现的 `SmolVLA + Plücker`（`robosuite_smolvla_lift_with_conditioning`），在 L0–L3 上评测。  
2. **Baseline 2 (`Offline Pose-Jitter Aug`)**：在 `policy_robosuite/utils.py` 数据加载与 `PluckerEmbedder` 调用前注入与 L2 同分布的随机外参扰动继续微调模型，作为“纯离线鲁棒性”强基线。

### 4.2 核心方法 A：Uncertainty-Triggered HG-DAgger（人在回路纠错闭环）

解决“噪声位姿导致抓偏后策略卡死或漂移”的问题，由三个组件构成：

1. **多样本不确定性干预触发器（Intervention Trigger）**  
   - 在每次 replan 时刻 $t$，对同一观测调用 `VLAFlowMatching.sample_actions` 并行采样 $M=4$ 条 action chunk（不同初始高斯噪声）。  
   - 计算前 $K=8$ 步执行区间内动作的维度平均标准差作为不确定性指标： $$\sigma_t = \frac{1}{K \cdot d_a} \sum_{k=0}^{K-1} \sum_{j=1}^{d_a} \text{Std}_{m=1..M}\left(a_{t+k, j}^{(m)}\right)$$
   - 辅以**进度停滞检测**（连续 $N_{\text{stall}}=40$ 步末端到目标物体距离未缩短超过 $1\text{ cm}$）。  
   - 当 ${\sigma }_{t}>\tau$ 或触发进度停滞时，判定进入 OOD 危险区，触发专家接管。  
2. **自动专家接管与状态恢复（Simulated Human Expert）**  
   - 直接复用原仓库 `script_robosuite_demos/mp_lift_abs.py` 中的 `LiftAbsMotionPlanningController`（以及 `mp_can_abs.py`），读取当前仿真物体位姿与机械臂末端位姿，接管执行 $H=16\sim 32$ 步将夹爪拉回正轨，随后交还控制权给 VLA 策略。  
   - 将接管片段产生的 `(rgb, noisy_plucker, state, expert_action_chunk)` 写入增量纠错 HDF5 buffer `dagger_buffer_round_r.hdf5`，并确保动作空间与原数据集的 `eef_delta` 归一化统计量严格对齐。  
3. **防遗忘混合微调与迭代**  
   - **参数冻结策略**：冻结 `SmolVLM2` 视觉语言主干，仅解冻 **Flow Matching Action Expert \+ `plucker_encoder`**，兼顾训练速度、显存与防遗忘。  
   - **数据聚合比例**：按 **50% 原始离线数据 \+ 50% 累计 DAgger 纠错数据** 混合采样，每轮微调固定梯度步数（如 2,000–3,000 steps），共迭代 3 轮。  
   - **关键消融**：对比 `Random-Trigger DAgger`（相同接管步数预算下随机触发），证明不确定性触发在样本效率与人工干预成本上的优势。

### 4.3 核心方法 B：冻结基座的 Residual SAC \+ 过程奖励（在线 RL 后训练）

验证无需专家示范、纯靠在线环境交互与奖励信号驱动 VLA 闭环纠偏的能力：

1. **残差策略公式化**  
   - 冻结离线 `SmolVLA` 作为 base policy，输出基础动作 $a_{\text{base}} = \pi_{\text{base}}(o_t, \hat{P}_t)$。
   - 轻量级 Residual Actor $\pi_\theta(\Delta a_t \mid z_t, s_t, a_{\text{base}})$ 与 Twin-Q Critic $Q_{\phi_{1,2}}(z_t, s_t, a_{\text{base}}, \Delta a_t)$（3 层 MLP \+ LayerNorm）在局部空间输出受限修正量： $$a_t = a_{\text{base}} + \epsilon \cdot \tanh(\Delta a_t), \quad \epsilon = 0.15$$
   - 状态表征 ${z}_{t}$ 直接复用冻结基座提取的紧凑视觉/多模态特征，拼接本体状态 ${s}_{t}$ 与 $a_{\text{base}}$，避免从零端到端用像素训 SAC 导致的极低样本效率。  
   - 残差网络按单步控制频率运行，实时修正 base action chunk 在噪声位姿下的累积漂移。  
2. **分阶段过程奖励与防 Reward Hacking 消融**  
   - **对照组 1（反例 — 朴素稠密奖励）**： $$r_{\text{naive}}(s_t, a_t) = -\alpha \|p_{\text{eef}} - p_{\text{obj}}\|_2 + \beta \cdot \mathbb{I}_{\text{grasp}} + R_{\text{success}}$$ *用于诊断与展示 Reward Hacking*：机械臂容易学会贴近物体后原地悬停刷距离奖励而不完成抓取。  
   - **对照组 2（正例 — 势能差分 \+ 动作正则奖励）**： $$r_{\text{shaped}}(s_t, a_t, s_{t+1}) = \gamma \Phi(s_{t+1}) - \Phi(s_t) + \lambda_{\text{lift}} \max(0, \Delta z_{\text{obj}}) - \lambda_{\text{act}} \|\Delta a_t\|_2^2 + R_{\text{success}}$$ 其中 $\Phi(s) = -\alpha \|p_{\text{eef}} - p_{\text{obj}}\|_2$ 为 Potential-Based Shaping 项（不改变最优策略，消除刷分激励），叠加物体抬升正向增量与残差动作幅度惩罚。  
3. **训练稳定性配置**  
   - 高 UTD（Update-To-Data ratio \= 2–4）+ Critic LayerNorm \+ Auto\-$\alpha$ SAC \+ Replay Buffer 预热（先用 base policy 采集 50 个 episode 填入 buffer，加速冷启动）。

---

## 5\. 代码改造清单（基于原始 `ripl/CamPoseOpensource`）

所有新增代码保持独立模块化，最小化改动原有 `policy_robosuite/train.py` 与 `eval.py`：

| 文件路径 | 类型 | 核心职责 | 复用的原仓库模块 |
| :---- | :---- | :---- | :---- |
| `policy_robosuite/pose_noise.py` | 新建 | 实现 L0–L3 外参平移/旋转扰动与内参焦距缩放，输出带噪 Plücker raymap | `policy_robosuite/cam_embedding.py` (`PluckerEmbedder`)、`cam_utils.py` |
| `policy_robosuite/eval_noisy_pose.py` | 新建 | 配对 50-seed 多档噪声压力评测脚本，输出成功率 JSON、失败分类统计与对比 MP4 | `policy_robosuite/eval.py` (`Evaluator`, `to_mp4`) |
| `policy_robosuite/expert_wrapper.py` | 新建 | 封装运动规划器为任意中间状态可接管的专家接口，并转换输出与数据集一致的 `eef_delta` 动作 | `script_robosuite_demos/mp_lift_abs.py` (`LiftAbsMotionPlanningController`)、`mp_can_abs.py` |
| `policy_robosuite/dagger_loop.py` | 新建 | 实现 Uncertainty-Triggered / Random-Trigger DAgger 在线采样、纠错 HDF5 回流与冻结主干微调循环 | `policy_robosuite/models/smolvla.py`、`train.py`、`utils.py` |
| `policy_robosuite/reward_shaping.py` | 新建 | 实现 `naive_dense` 与 `potential_shaped` 两套过程奖励及 Reward Hacking 诊断日志 | RoboSuite env state API |
| `policy_robosuite/residual_sac.py` | 新建 | 冻结基座特征提取 \+ 轻量 Residual Actor / Twin-Q Critic（LayerNorm \+ Buffer 预热）在线训练脚本 | `policy_robosuite/models/smolvla.py`（或 `dp.py`） |
| `tests/test_posttrain_pipeline.py` | 新建 | 单元测试：噪声 SE(3) 合法性、专家接管动作坐标系与归一化对齐、残差限幅、势能奖励零和性质 | 独立 pytest 校验 |

---

## 6\. 10 天分阶段执行排期

| 时间 | 阶段 | 具体任务 | 交付物与门控检查点 |
| :---- | :---- | :---- | :---- |
| **Day 1** | 环境搭建与原始基线复现 | 运行 `bash setup.sh` 配好环境并下载 `liftrand_eef_delta` 与 `SmolVLM2-500M` 权重；启动 `reproduce/reproduce.py` 复现 `robosuite_smolvla_lift_with_conditioning` | **通过 Gate 0**：拿到 Clean Unseen 达标 checkpoint |
| **Day 2** | 噪声评测与离线强基线 | 编写 `pose_noise.py`、`eval_noisy_pose.py` 与单元测试；评测 Baseline 1（L0–L3）；微调并评测 Baseline 2（`Offline Pose-Jitter Aug`） | **通过 Gate 1**：产出 L0–L3 退化曲线与失败模式统计 |
| **Day 3** | 专家接管与触发器验证 | 编写 `expert_wrapper.py`，通过回放测试验证中间状态接管的 `eef_delta` 动作对齐；实现 $M=4$ 采样方差触发器并标定阈值 $\tau$ | 专家接管独立成功率 $>90\%$；触发器单元测试通过 |
| **Day 4–5** | DAgger 闭环与消融 | 运行 3 轮 `Uncertainty-Triggered DAgger` 与等预算 `Random-Trigger DAgger`；完成 L0–L3 50-seed 配对评测 | **通过 Gate 2**：产出成功率-干预率双轴曲线与消融数据 |
| **Day 6–7** | Residual SAC 实现与训练 | 编写 `reward_shaping.py` 与 `residual_sac.py`；使用 `potential_shaped` 在 L2/L3 混合噪声环境下跑通在线训练 | 训练稳定收敛，无 Q 值发散或策略退化 |
| **Day 8** | RL 消融与 Reward Hacking | 补跑 `naive_dense` 对照实验，捕获典型 Reward Hacking 轨迹与对比曲线；完成 L0–L3 50-seed 配对评测 | **通过 Gate 3**：集齐 5 方法 × 4 场景完整主表数据 |
| **Day 9** | 跨任务泛化验证 | 在 `Pick Place Can (Rand)` 上复现 `robosuite_smolvla_can_with_conditioning` 并迁移最优后训练闭环跑一轮验证 | CanRand L2 噪声档位对比数据与 rollout 视频 |
| **Day 10** | 展示包装与面试准备 | 生成 3 张核心图表 \+ 2 组同种子 Side-by-Side 恢复 GIF；撰写独立项目 `README.md`；整理简历要点与高频 Q\&A | 面试可直接展示的 GitHub 项目主页 \+ 简历终稿 |

---

## 7\. 评测记录模板与面试展示包

### 7.1 核心实验主表模板（50 配对种子，待实测填入）

| 方法 | L0 Clean Unseen | L1 Mild ($\pm 1\text{cm}, 2^\circ$) | L2 Moderate ($\pm 3\text{cm}, 5^\circ$) | L3 Severe \+ Intrinsic ($\pm 5\text{cm}, 10^\circ, \pm 15\%$) | 在线专家步数 / 交互步数 | 平均干预率 |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SmolVLA + Plücker` (原论文 BC) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | 0 | — |
| `+ Offline Pose-Jitter Aug` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | 0 | — |
| `+ Random-Trigger DAgger` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `+ Uncertainty-Triggered DAgger` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `+ Residual SAC (Potential Shaped)` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | 0 |

### 7.2 必须产出的 3 张图 \+ 2 组 GIF

1. **图 1 — 误差鲁棒性曲线**：横轴为 L0→L3 扰动强度，纵轴为 50-seed 成功率，同图对比 5 条曲线，直观展示“原论文离线崩溃 → 离线加噪局部缓解 → 在线后训练显著恢复”。  
2. **图 2 — DAgger 迭代与干预成本图**：横轴为 DAgger 轮次（Round 0→3），左纵轴为 L2/L3 成功率上升曲线，右纵轴为专家干预率下降曲线，并叠加 Random-Trigger 对照线。  
3. **图 3 — Residual SAC 学习曲线与 Reward Hacking 消融图**：对比 `naive_dense`（高回报但低任务成功率）与 `potential_shaped`（回报与成功率同步上升）。  
4. **GIF 1 & 2 — 同种子 Side-by-Side 闭环恢复对比**：选取 L3 严重噪声下的同一 episode seed，左侧展示原论文 `SmolVLA` 抓偏后空抓/卡死，右侧展示后训练策略在初次偏移后实时调整末端位姿并成功完成抓取。

### 7.3 面试高频追问预案

- **Q1：为什么不直接对 `SmolVLA` 的 Flow Matching 去噪链条做全量 PPO / GRPO，而选 Residual SAC？**  
  *回答要点*：多步 ODE/去噪反向传播显存高、梯度方差大且容易破坏预训练流形；本项目场景中基座已有较强先验，只需应对标定误差引起的局部偏移，冻结基座 \+ 限幅 Residual SAC 在样本效率、训练稳定性和防遗忘上是最优工程解。若进一步优化生成分布本身，可结合 ODE-to-SDE 探索与 GRPO / AWR 风格优势加权。  
- **Q2：仿真里用了 scripted motion planner 当专家，真机上没有特权状态怎么办？**  
  *回答要点*：仿真运动规划器只是 **Human-in-the-Loop（遥操作人工接管）的低成本可复现代理**；真正具备真机迁移价值的是**不依赖特权状态的不确定性触发器（基于 Flow Matching 多次采样方差 ${\sigma }_{t}$）与防遗忘混合回流微调流程**——迁移到真机时，只需将 `expert_wrapper` 替换为人类遥操作接管即可复用整套闭环。  
- **Q3：离线 Pose-Jitter Augmentation 也能抗噪声，在线后训练到底多学到了什么？**  
  *回答要点*：离线加噪只能让策略在专家示范轨迹附近对小幅位姿误差更平滑，但离线数据集中**没有“抓偏之后如何退回并重新对齐”的 recovery 轨迹**；在线 DAgger 与 Residual RL 让策略真正见过并学会了 OOD 状态下的视觉伺服闭环恢复。