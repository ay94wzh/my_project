# 收尾与汇报包装执行计划（Agent Execution Plan — Wrap-Up）

> **任务定位**：本项目全部实验（Gate 0–3、B6 checkpoint 曲线、A1/A3/A4/A5 统计与机制诊断）均已完成。本计划指导 Agent 在 **零新增 GPU 训练/评测（100% CPU-only）** 的前提下，将已有结果整理为**可直接用于算法研究员/具身 RL 实习面试的 GitHub 项目主页、可视化图表、演示 GIF 与汇报材料**。  
> **执行目录**：本地/服务器 `my_project` 仓库根目录；数据读取源为服务器 `/data/zihan/my_project/results/`。

---

## 0. 全局硬约束（Hard Constraints）

1. **严禁启动任何新训练或重跑模型评测**：所有数字、曲线与视频必须严格来自 `/data/zihan/my_project/results/` 中已落盘的产物。
2. **100% 忠实数据与统计口径**：
   - 严禁编造、四舍五入美化或挑选性隐藏负结果；
   - 严格区分“统计不显著”与“等价”（遵循 A1 诊断的 80% 功效 MDE 11–22pp 结论）；
   - 如实记录 A5 审计发现的 telemetry 缺口（`ResidualNoisyPoseEvaluator` 未保存 `init_state_sha1_16`）与 Gate 0 (56%) vs Gate 1 L0 (52%) 的 RNG 协议差异。
3. **Git 体积与隐私 Hygiene**：
   - 严禁将 `.pth` 权重、原始 HDF5、原始大体积 MP4 提交进 git；
   - 提交进 `assets/` 的 PNG 图表与压缩 GIF 单文件严格控制在 **$\le 3\text{ MB}$**；
   - 面向外部展示的 `README.md` 中不得暴露服务器本地路径（如 `/data/zihan/...`）或个人 wandb 隐私信息。
4. **不破坏现有代码与测试**：改动完成后 `pytest tests/` 必须保持 **87 passed** 无回归。

---

## 1. 任务清单（W1–W6）

### W1：汇总与核验数据真相源（Single Source of Truth）
- **输入文件**（服务器 `/data/zihan/my_project/results/`）：
  - `gate3/summary/gate3_summary.json`（6 方法 × L0–L3 主表与 McNemar 检验）
  - `gate2/summary_v3/gate2_summary.json`（DAgger 干预率与 expert steps）
  - `gate3/ckpt_curve/ckpt_curve_summary.json`（B6 10k–50k checkpoint 曲线）
  - `analysis/a1_stats/*_summary.json`（Holm 校正、bootstrap 95% CI、MDE）
  - `analysis/a3_trigger/*_summary.json`（replan/episode AUC、permutation p、stall 统计）
  - `analysis/a4_reward/*_summary.json`（600 点参数网格 hackable 比例、hover proxy）
  - `analysis/a5_audit/*_summary.json`（200/200 审计、噪声一致性、无视角泄漏结论）
- **执行动作**：
  - 新增脚本 `scripts/export_report_data.py`，自动读取上述 JSON 并导出仓库内轻量的 `results/final_report_data.json`（仅保留聚合指标与画图所需数据，不含大体积逐帧明细）。
  - 自动交叉核验关键数字与 `Progress.md` 一致性（如 Baseline 1 `52/44/30/20%`、Baseline 2 `52/36/34/22%`、Uncertainty v3 `52/36/30/18%`、SAC potential 50k `44/38/26/14%`、SAC naive 50k `50/44/32/24%`），出现任何 mismatch 立即报错停止。
- **验收标准**：`results/final_report_data.json` 生成成功且交叉核验 0 error。

---

### W2：生成 4 张核心静态图表（`assets/figures/`）
- **执行动作**：新增 `scripts/plot_final_figures.py`（纯 matplotlib/seaborn，CPU 运行，高分辨率 `dpi=200`，统一配色与清晰字号），基于 W1 与 A1/A3/A4/B6 产物输出以下 4 张图：
  1. `assets/figures/fig1_robustness_main.png` — **六方法跨扰动档位（L0–L3）50-seed 成功率对比图**
     - 横轴：L0 Clean / L1 Mild / L2 Moderate / L3 Severe+Intrinsic；纵轴：Success Rate (%)；
     - 绘制 6 条方法曲线（含 `Baseline 1`、`Baseline 2`、`Random v2`、`Uncertainty v3`、`Residual SAC potential 50k`、`Residual SAC naive 50k`），并叠加 A1 的 bootstrap 95% 置信区间误差带/误差棒，副标题注明 `n=50 paired seeds, Holm-corrected p≈1.0 vs B2`。
  2. `assets/figures/fig2_dagger_diagnosis.png` — **DAgger 排错与触发器机制诊断双子图**
     - 左子图：展示前端未冻结漂移导致崩溃（v1 L0 26%）→ 冻结前端 + base 重载恢复 L0（v3 L0 52%），同时标出 3 轮干预率未下降（2.19 → 2.23 → 2.21 次/ep）；
     - 右子图：绘制 A3 的 ROC 曲线对比——`replan-level σ`（AUC=0.526, p=0.350）vs `episode-level max_σ`（AUC=0.652, p=0.097），标注对角瞎猜线与 `stall` 中位触发步数（90/150）。
  3. `assets/figures/fig3_residual_sac_curve.png` — **Residual SAC（10k–50k）50-seed Checkpoint 曲线（B6）**
     - 3 个并排子图（L0 / L2 / L3），横轴 10k→50k env steps，对比 `potential_shaped` 与 `naive_dense` 两条曲线，用虚线标出 `Baseline 1` 与 `Baseline 2 (step 500)` 基准线；直观标出 `naive` 在 20k–30k 达峰（L2 40% / L3 28%）以及两条曲线在 50k 后段退化的现象。
  4. `assets/figures/fig4_reward_hacking_boundary.png` — **Reward Hacking 600 点参数网格边界图（A4）**
     - 基于 A4 的 600 点参数网格 CSV/JSON 绘制可 hack 区域热力图/相图（展示 `β` 与 `R_success` 对 hackable 比例的影响），用醒明星标标出本次实测配置（`α=2.0, β=0.5, R=10.0`，处于不可 hack 区：success=-0.14 > hover=-6.00）以及可触发 hacking 的参数边界（`β≈0` 或降低 `R_success`）。
- **验收标准**：4 张 PNG 均成功生成，人工/脚本检查无文字重叠、无截断、单图 `< 1MB`。

---

### W3：制作 2 组轻量演示 GIF（`assets/media/`）
- **执行动作**：新增 `scripts/make_showcase_gifs.py`（使用 `ffmpeg` 或 `imageio`/`PIL`），产出 2 组可直接嵌入 `README.md` 的 GIF：
  1. `assets/media/dagger_expert_rescue_L3_seed1.gif`
     - 来源：`/data/zihan/my_project/results/gate2/video_expert_rescue/round1_L3_seed1.mp4`（87 帧，展示 L3 扰动下 `0–29 自主 → 30–61 专家接管 → 62–85 交还自主成功`）。
     - 压缩策略：保持顶部横幅与底部时间轴清晰可读，调色板优化（palettegen/paletteuse），文件控制在 **`< 2.0 MB`**。
  2. `assets/media/noisy_pose_comparison.gif`
     - 来源：从已有的 `results/gate1_noisy_pose/videos/L2|L3` 与 `results/gate3/residual_sac_naive_50k/final_eval/videos/L2|L3`（或 `baseline2_v2_step500`）的 10 个已保存 seed 中，自动检索 1 个**同 seed 下 Baseline 1 失败、另一方法成功**（若前 10 个 seed 中无此配对，则选取同 seed 下“L0 成功 vs L3 位姿噪声抓偏失败”直观展示原论文 Conclusion 的误差放大现象），左右拼接加清晰顶部标签，输出为 **`< 2.5 MB`** 的 GIF。
- **验收标准**：2 组 GIF 可正常播放、标注清晰、单文件 `< 3 MB`。

---

### W4：重写根目录 `README.md`（保留上游文档为 `README_UPSTREAM.md`）
- **执行动作**：
  1. 将原上游 `README.md` 重命名为 `README_UPSTREAM.md`（保留原论文与原仓库完整致谢）。
  2. 撰写全新的项目主页 `README.md`，结构严格按以下顺序组织（简洁高信噪比，面向面试官 3 分钟速览）：
     - **标题与 TL;DR**：一句话说明项目起点（`CamPoseOpensource` ICRA 2026 Conclusion 的噪声相机位姿局限）、方法范围（`SmolVLA` Flow Matching + DAgger + Residual SAC）与核心定位（**严谨的机制性负结果实证与诊断研究**）。
     - **核心对比主表**：6 方法 × L0–L3 50-seed 配对成功率表 + B6 最佳 checkpoint 注记 + A1 统计检验说明（明确标注 Holm 校正不显著与 MDE 范围）。
     - **视觉展示区**：嵌入 `fig1_robustness_main.png` 与 `dagger_expert_rescue_L3_seed1.gif`、`noisy_pose_comparison.gif`。
     - **四大核心实证发现（Key Findings）**：
       1. 复现并量化噪声外参/内参导致的误差放大（52% → 20%）；
       2. VLA 后训练中的“前端-VLM 接口失配”排错与冻结修复（L0 26% → 52%）；
       3. 单模型 Flow 方差在系统性 SE(3) 偏差下的机制失效（“自信地犯错”，附 `fig2_dagger_diagnosis.png`）；
       4. 冻结特征 Residual SAC 的 20k–50k 非单调退化与 Reward Hacking 数学边界（附 `fig3_residual_sac_curve.png` 与 `fig4_reward_hacking_boundary.png`）。
     - **工程与科研审计摘要**：87 项 CPU 单元测试、200/200 配对零误差审计（A5）、无视角泄漏验证，并如实列出 2 项已知局限（`ResidualNoisyPoseEvaluator` 未记 `init_state_sha1_16`；单 seed 训练非确定性）。
     - **基于诊断的下一步改进方向（Actionable Next Steps）**：仅列 2 条最直接针对上述根因的方案（多视角/独立进度估计器替代单模型方差；解耦未受噪声 Plücker 污染的视觉特征或采用带 KL 约束的在线 AWR/Flow-GRPO）。
     - **代码结构与复现入口**：简明列出新增核心模块与主要分析脚本运行命令，并链接 `README_UPSTREAM.md` 与原论文 BibTeX。
- **验收标准**：`README.md` 所有相对路径图片/GIF 链接有效、无服务器绝对路径、数字与 `results/final_report_data.json` 100% 一致。

---

### W5：生成面试汇报与简历速查稿（`docs/INTERVIEW_BRIEF.md`）
- **执行动作**：创建 `docs/INTERVIEW_BRIEF.md`，供用户面试前直接背诵/复制：
  1. **30 秒项目开场白**（怎么自然引出原论文 Conclusion、实验规模与核心洞见）；
  2. **简历项目描述（中文 3 条精炼 bullet + 英文 3 条对应 bullet）**：聚焦“噪声压力基准 + 前端接口失配排错 + DAgger/Residual SAC 闭环与统计/机制诊断”，所有数字 100% 对齐 `final_report_data.json`；
  3. **6 个高频面试深挖题与标准答辩要点**：
     - Q1：你的方法都是负结果，这个项目的价值在哪里？
     - Q2：为什么单模型 Flow Matching 方差在系统性位姿误差下 AUC 只有 0.526？
     - Q3：微调时为什么解冻 `plucker_encoder` 仅漂移 2.3% 就让 L0 从 52% 腰斩？
     - Q4：为什么 Residual SAC 在 20k–30k 后退化，且 `naive` 反而没出现 Reward Hacking？
     - Q5：统计检验全部不显著（p-Holm≈1.0），你还能得出什么可靠结论？
     - Q6：如果给你两周继续做，你最先改哪两个地方把结果翻正？
- **验收标准**：所有数字与 `results/final_report_data.json` 逐项一致，无夸大、无编造。

---

### W6：最终验收、测试与 Git 交付准备
- **执行动作**：
  1. 运行全量单元测试：`pytest tests/`，确认 **87 passed**。
  2. 运行静态验收脚本检查：
     - `README.md` 中所有 `assets/...` 引用文件均存在；
     - `assets/` 下所有文件体积均 `< 3 MB`；
     - `git status` 中无 `.pth` / `.hdf5` / `.mp4` / 大日志文件混入。
  3. 更新 `Progress.md` 顶部“当前状态”为 **已完成收尾与汇报包装（Wrap-up Ready）**，补充本次 W1–W6 的文件清单。
  4. **停在 `git commit` 前**：向用户汇报最终变更清单与验收结果，待用户确认后再执行 commit / push。

---

## 2. 给 Agent 的执行顺序与汇报约定

1. 按 **W1 → W2 → W3 → W4 → W5 → W6** 顺序执行；W1 校验不通过则立即暂停向用户报告差异，不要强行继续。
2. W2 和 W3 完成后，打印每个生成图/GIF 的分辨率与文件大小。
3. 全流程预计纯 CPU 耗时 **15–30 分钟**，完成后输出一份简洁的验收报告（含新增/修改文件列表、`pytest` 结果、图表大小和待确认的 `git status` 摘要）。
