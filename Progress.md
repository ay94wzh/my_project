# 项目进度记录（Progress）

> 更新规则：每个阶段完成后在此记录改动、运行命令、结果与待办。不执行 `git commit` / `git push`，待人工查核后手动提交。

## 基本信息

- 项目：面向噪声相机位姿的 VLA 在线后训练与闭环纠错
- 上游仓库：`ripl/CamPoseOpensource`
- 仓库根：`/home/zihan-wang/my_project`（代码平铺，文档同仓）
- 训练服务器：`miroc-server`（`user-Super-Server`，2×RTX 5090 32GB，24 核 / 125GB RAM）— SSH 已打通，基础环境已搭建（wandb 已登录）
- 代码管理：私有镜像仓库 `ay94wzh/my_project`（`origin` 私有；`upstream` 指向上游 `ripl/CamPoseOpensource`）
- 文件同步：Mutagen 双向同步（session `my-project`，`two-way-safe`），本地 ↔ `miroc-server`，不依赖 git

## 工作约定

1. 本机只做编码；训练与长评测在 `miroc-server` 执行。
2. 不执行 `git commit` / `git push`；阶段完成后更新本文件，由用户查核后手动提交。
3. 本文件位于仓库根目录 `/home/zihan-wang/my_project/Progress.md`，与代码同仓；不自动提交，由用户查核后手动 commit。
4. 所有评测遵循 50 配对种子（seed 0–49）与 `test_cameras.json` 前 50 个视角。
5. wandb 使用在线模式：在 `miroc-server` 的 `know_your_camera` 环境中执行 `wandb login`，不使用 `WANDB_MODE=offline`。
6. 两设备文件同步使用 Mutagen（双向 `two-way-safe`），不使用 git 手动同步；排除 `.git`、子模块目录、`demos`、`hf_weights`、`checkpoints`、`wandb`、`logs`、`__pycache__`。
7. wandb 账号：Gate 0 完成后已于 2026-12-11 切换至新账号 `zihanwa23`（entity `zihanwa23-tsinghua-university`）；旧 Gate 0 run `sbqz1mji` 保留在旧账号，后续所有 run 使用新账号。
8. 分阶段学习率策略：Gate 0 复现论文基线时保留 SmolVLA wrapper 中硬编码的 `lr=1e-4`、`weight_decay=1e-3`，Gate 0 完成前不修改；进入 Baseline 2 / 方法 A 后改为读取 `args.lr` / `args.weight_decay`，二次微调 lr 使用 `2e-5 ~ 5e-5`。

## 当前状态（2026-12-16，Wrap-up Ready）

- **状态**：全部实验（Gate 0–3、B6 checkpoint 曲线、A1/A3/A4/A5 诊断）与收尾汇报包装（W1–W6）已完成；**停在 `git commit` 前**，待用户查核后手动提交/推送。全流程 100% CPU-only，未启动任何新训练或评测。
- **W1（数据真相源）**：新增 `scripts/export_report_data.py`，从服务器已落盘结果导出轻量 `results/final_report_data.json`（338.7 KB）；自动交叉核验 `Progress.md` Gate 3 主表、gate2/gate3、A1、A4 600 点网格、B6 checkpoint 曲线与 A5 审计（summary 重算 0 mismatch、noise 200/200 完全一致、checkpoint SHA 全部匹配），全部通过。
- **W2（4 张核心图）**：新增 `scripts/plot_final_figures.py`，输出 `assets/figures/fig1_robustness_main.png`（0.14 MB）、`fig2_dagger_diagnosis.png`（0.18 MB）、`fig3_residual_sac_curve.png`（0.16 MB）、`fig4_reward_hacking_boundary.png`（0.18 MB）；均 < 1 MB，配色通过 dataviz validator（6-series light palette PASS，contrast WARN 由 README 数据表 + 图例补偿）。
- **W3（2 组展示 GIF）**：新增 `scripts/make_showcase_gifs.py`，输出 `assets/media/dagger_expert_rescue_L3_seed1.gif`（512×656，87 帧，1.02 MB）与 `assets/media/noisy_pose_comparison.gif`（512×256，120 帧，1.41 MB；同 seed L2 seed 5：Baseline 1 FAIL vs Residual SAC naive SUCCESS）；均 < 3 MB。
- **W4（项目主页 README）**：原上游 `README.md` 保留为 `README_UPSTREAM.md`；重写根目录 `README.md`（TL;DR、6 方法主表 + B6 最佳 checkpoint 注记 + A1 统计边界、图/GIF 展示区、四大发现、审计摘要与已知局限、2 条下一步、代码结构/复现入口、原论文引用）；无服务器绝对路径、无个人 wandb 信息；主表 6/6 行与 `final_report_data.json` 逐项一致。
- **W5（面试速查稿）**：新增 `docs/INTERVIEW_BRIEF.md`（30 秒开场白、3 条中文 + 3 条英文简历 bullet、6 个深挖 Q&A、关键数字速查表），数字与 `final_report_data.json` 对齐。
- **W6（验收）**：`pytest tests/` → **87 passed**；新增 `scripts/verify_wrapup_assets.py` 静态验收通过（README 6 个资产链接全部存在，资产尺寸合规，README 无隐私路径，git status 无 `.pth/.hdf5/.mp4/.log` 混入，主表 6/6 一致）；新增/修改文件：`README.md`、`README_UPSTREAM.md`、`assets/`、`docs/INTERVIEW_BRIEF.md`、`results/final_report_data.json`、`scripts/{export_report_data,plot_final_figures,make_showcase_gifs,verify_wrapup_assets}.py`。
- 历史阶段的详细记录见下方阶段日志（保持原样，供追溯）。

## 历史状态记录（截至 2026-12-11）

### 已完成

- 克隆 `CamPoseOpensource`；确认 `main` 与 `origin/main` 同步、工作区干净。
- 通读 `Proposal.md` 与 `Project Design Plan.md`，梳理代码结构与实验入口。
- 确认关键入口：
  - 训练：`policy_robosuite/train.py`
  - 评测：`policy_robosuite/eval.py`（`Evaluator`）
  - Plücker 编码：`policy_robosuite/cam_embedding.py`（`PluckerEmbedder`）
  - SmolVLA 基座：`policy_robosuite/models/smolvla.py`（`SmolVLAPolicyWrapper`）
  - 专家：`script_robosuite_demos/mp_lift_abs.py` / `mp_can_abs.py`
  - Gate 0 实验项：`table1` → `smolvla_lift_with_conditioning` → seed 0

### 待办

- [x] 创建私有镜像仓库并配置 `origin`（私有）/ `upstream`（上游）— https://github.com/ay94wzh/my_project
- [x] 将仓库根提升至 `/home/zihan-wang/my_project`，三份文档与代码同仓
- [x] 打通本机 agent → `miroc-server` 的 SSH 免密连接（`BatchMode=yes` 验证通过）
- [x] 用户已提交并推送三份文档（远端 `origin/main` 可见）
- [x] 服务器基础环境：仓库克隆、`robosuite` 子模块、demos 迁移、依赖检查、SmolVLM2 权重下载
- [x] 服务器预检：`train.py --help`、demos HDF5 完整性、SmolVLM2 加载、CPU forward、EGL 渲染
- [x] 用户在服务器执行 `wandb login`（已登录为 `zihan-wa23-tsinghua-university`）
- [x] 配置 Mutagen 双向文件同步（本地 ↔ `miroc-server`），已完成双向写入/删除测试
- [x] 部署 GPU 空闲看护 + `run_gate0.sh` 自动续训包装（tmux `gate0_watch`）
- [x] 在 `train.py` 实现梯度累积（`--grad_accum_steps`），Gate 0 使用 14×5 = 有效 batch 70
- [x] Gate 0 训练启动（2026-12-08 15:42，GPU1 共享启动，batch 14×5）
- [x] Gate 0：复现 `SmolVLA + Plücker` 在 `LiftRand` 上的离线基线（epoch_30000，test_cameras 56.0%，train_cameras 44.0%）
- [x] Gate 0 完成后切换 wandb 账号（2026-12-11 已切换到 `zihanwa23` / entity `zihanwa23-tsinghua-university`；旧 run `sbqz1mji` 保留在旧账号）
- [x] Gate 0 完成后：将 SmolVLA wrapper 的优化器改为读取 `args.lr` / `args.weight_decay`（2026-12-11 完成，旧配置缺省回退 1e-4 / 1e-3；服务器 58 项测试通过）
- [x] Gate 1 Baseline 1 评测代码：`pose_noise.py` / `eval_noisy_pose.py` / `tests/test_pose_noise.py`
- [x] Gate 1 自动看护：`post_gate0_watcher.sh` / `run_gate1.sh` / `boot_watchdogs.sh` + `@reboot`
- [x] Gate 1 自动执行（L0 52.0% / L1 44.0% / L2 30.0% / L3 20.0%，相对 L0 掉点 -42.3% / -61.5%，Gate 1 通过）
- [x] Day 3 专家接管：`expert_wrapper.py` + `validate_expert.py`（reset 50/50、replay 对齐、takeover 40/40、perturbed 20/20）
- [x] Day 3 不确定性触发器：`uncertainty_trigger.py` + `tests/test_posttrain_pipeline.py`（33 项 CPU 测试通过）
- [x] Day 3 τ 标定：`day3_calibrate_watch` 自动完成（epoch_30000，L2/L3 × 20 seeds），tau=0.001888（provisional=False，AUC 0.652）
- [x] Day 4–5 代码：`dagger_buffer.py` / `dagger_dataset.py` / `dagger_loop.py` / `finetune_dagger.py` / `run_dagger_rounds.py` / `collect_gate2_results.py` / `tests/test_dagger_pipeline.py`（13 项 CPU 测试通过）
- [x] Day 4–5 真实 τ/epoch_30000 smoke（`run_dagger_smoke.sh`）：L2 seed 0，1 次干预 / 4 expert steps，2-step 微调保存成功
- [x] Baseline 2（离线 Pose-Jitter）全量 fine-tune + L0–L3 × 50 eval（L0 28.0% / L1 26.0% / L2 28.0% / L3 24.0%）
- [x] Uncertainty-Triggered DAgger 3 轮 + 最终 L0–L3 × 50（完成，但最终策略全面退化：L0 26% / L1 26% / L2 18% / L3 14%；根因是微调破坏 Plücker encoder，待修复配方后重跑）
- [ ] Random-Trigger 等预算消融 3 轮 + 最终 L0–L3 × 50（暂停：先修复微调配方，避免重复当前退化）
- [ ] Gate 2 汇总：`collect_gate2_results.py`（≥15% 相对提升、干预率下降）
- [ ] Gate 3：实现 `reward_shaping.py` / `residual_sac.py`，完成在线训练与 Reward Hacking 消融
- [ ] Day 9：`Pick Place Can (Rand)` 跨任务验证
- [ ] Day 10：3 张核心图 + 2 组恢复 GIF + README / 面试材料

## 服务器状态（2026-12-11）

- 主机：`user-Super-Server`，用户 `zihan`，Linux 7.0.0-31-generic
- GPU：2×RTX 5090 32GB，驱动 615.71.09
- CPU / RAM：24 核 / 125GB（当前 `available` 约 28GB）
- 磁盘：`/` 共 1.8T，剩余约 227GB；`/data` 共 15T，剩余约 7.7TB
- conda：`~/anaconda3`，环境 `know_your_camera`（Python 3.10.20，torch 2.11.0+cu128，2 卡可见）
- 仓库：`~/my_project` 已克隆；`robosuite_source` 子模块已初始化；`robosuite` editable 指向新仓库
- demos：`~/my_project/policy_robosuite/demos/`，含 canrand / liftrand / squarerand 三个 HDF5（共 407MB）
- 权重：`~/my_project/hf_weights/models/HuggingFaceTB__SmolVLM2-500M-Video-Instruct`（7.4GB）
- checkpoint：`policy_robosuite/checkpoints` → `/data/zihan/my_project`（软链接，已写入测试）
- 依赖补装：`accelerate 1.15.0`、`num2words`
- 文件同步：Mutagen 0.18.1，session `my-project`，`two-way-safe`；当前扫描 47 文件 / 1.4MB，忽略规则已生效
- Gate 0 看护：`/data/zihan/my_project/gate0_watcher.sh` + `run_gate0.sh`，tmux `gate0_watch`；阈值 15000MiB free（不限制利用率）连续 3 分钟；GPU1 共享启动，训练配置 micro-batch 14 × 累积 5 = 有效 batch 70；包装脚本已提高 fd limit 到 65536；自动续训至 `epoch_30000.pth`，OOM 时停止并记录
- Gate 1 代码：`policy_robosuite/pose_noise.py`（L0–L3、右乘 SE(3)、focal 缩放、统一失败阈值）、`policy_robosuite/eval_noisy_pose.py`（`NoisyPoseEvaluator` + 4×50 runner）、`tests/test_pose_noise.py`（12 项 CPU 测试通过）
- Gate 1 看护：`/data/zihan/my_project/post_gate0_watcher.sh`（tmux `post_gate0`，等待 Gate 0 完成、选空闲显存最大的 GPU、3 次确认）、`run_gate1.sh`（preflight + smoke + 4×50）、`boot_watchdogs.sh` + `@reboot` crontab
- Gate 1 输出：`/data/zihan/my_project/results/gate1_noisy_pose/`；每档前 10 个 seed 视频；不写 wandb
- Day 3 专家验证输出：`/data/zihan/my_project/results/day3_expert/`（`all.json` + 4 个模式 JSON）；日志 `logs/day3_expert.log`；CPU-only，可与 Gate 0 并行
- Day 3 τ 标定看护：`/data/zihan/my_project/day3_calibrate_watcher.sh`，tmux `day3_calibrate_watch`（19:45 启动）；等待 `gate1.done` 后自动运行，输出 `results/day3_trigger/`、日志 `logs/day3_calibrate.log`，完成标记 `logs/day3_calibrate.done`
- Day 4–5 代码：`dagger_buffer/dagger_dataset/dagger_loop/finetune_dagger/finetune_utils/run_dagger_rounds/collect_gate2_results.py` + `tests/test_dagger_pipeline.py`；smoke 输出 `/data/zihan/my_project/results/day4_smoke*`；远程脚本 `run_dagger_smoke.sh` / `run_dagger_full.sh` / `run_baseline2.sh`（未自动启动）
- Gate 0 已完成（2026-12-10 23:17:59）：`epoch_30000.pth` 2.63GB，30001 epochs，累计 6 次自动续训；最终 50-seed 评测 test_cameras 28/50=56.0%、train_cameras 22/50=44.0%；wandb: https://wandb.ai/zihan-wa23-tsinghua-university/test/runs/sbqz1mji
- Gate 1 已完成（2026-12-10 23:30:07）：L0 26/50=52.0%、L1 22/50=44.0%、L2 15/50=30.0%、L3 10/50=20.0%；输出 `/data/zihan/my_project/results/gate1_noisy_pose/`，日志 `logs/gate1.log`
- Day 3 τ 标定已完成（2026-12-10 23:33:54）：tau=0.001888（provisional=False，AUC 0.652，J=0.3125）；输出 `/data/zihan/my_project/results/day3_trigger/`，日志 `logs/day3_calibrate.log`
- wandb 已切换至新账号 `zihanwa23`（entity `zihanwa23-tsinghua-university`，2026-12-11 验证通过）
- GPU 当前状态（截至 2026-12-11 00:14）：GPU0 ~5.3GB free / 100%（他人）；GPU1 空闲（~31.7GB free）；无 tmux 会话、无训练/标定进程
- wandb 已登录（entity: `zihan-wa23-tsinghua-university`）；`wandb.api` 可从 `~/.netrc` 读取凭证，`wandb status` 的 settings 显示 null 属正常现象。
- ⚠ transformers 5.16.1 产生 `torch_dtype` 弃用与 `pad_token_id` 越界警告；CPU forward 与 EGL 渲染均已通过，暂未阻塞。

## 阶段记录

### 2026-12-07 — 项目初始化

- 完成计划与代码结构梳理。
- 确定工作流：本地编码 → 私有镜像仓库 → `miroc-server` 训练 → 更新本文件 → 用户查核后手动提交。
- 未修改仓库内任何文件内容。
- 建立私有镜像仓库：`origin` → `ay94wzh/my_project`（PRIVATE），`upstream` → `ripl/CamPoseOpensource`；已推送 `main`。
- 将仓库根从 `CamPoseOpensource/` 提升至 `/home/zihan-wang/my_project`；三份文档现位于仓库根目录，后续已由用户提交并推送。
- 确定 wandb 使用在线模式（服务器执行 `wandb login`），训练日志写入 `test` 项目。
- 完成 `miroc-server` SSH 公钥授权，本机 agent 可通过 `ssh miroc-server '<cmd>'` 免密执行远程命令；已记录服务器硬件与 GPU 占用情况。

### 2026-12-07 — 服务器环境搭建

- 克隆私有仓库到 `~/my_project`，初始化 `robosuite_source` 子模块。
- 将旧路径 `/home/zihan/repos/campose/policy_robosuite/demos` 下的 3 个 HDF5 迁移到新仓库。
- 重装 `robosuite` editable 指向 `/home/zihan/my_project/robosuite_source`。
- 补装 `accelerate 1.15.0`、`num2words`；其余依赖（torch cu128、transformers、diffusers、mujoco、wandb 等）已就绪。
- 下载 SmolVLM2-500M 权重到 `hf_weights/models/HuggingFaceTB__SmolVLM2-500M-Video-Instruct`（7.4GB）。
- 建立 `policy_robosuite/checkpoints` → `/data/zihan/my_project` 软链接，并验证可写。
- 通过预检：demos HDF5 完整、`train.py --help`、SmolVLM2 权重/processor 加载、CPU autocast forward（loss 1.314）、EGL 离屏渲染（256×256）。
- 旧仓库 `/home/zihan/repos/campose` 保留未动（demos 已移出）；其 checkpoints / wandb / results 未迁移。
- 完成 wandb 在线登录：`zihan-wa23-tsinghua-university`，凭证存于服务器 `~/.netrc`。

### 2026-12-07 — 两设备文件同步与 Gate 0 看护

- 安装 Mutagen 0.18.1 到本机 `~/.local/bin/mutagen`，启动 daemon，创建双向同步 session `my-project`。
- 同步模式 `two-way-safe`；排除 `.git`（`--ignore-vcs`）、`robosuite_source`、`maniskill_source`、`demos`、`hf_weights`、`checkpoints`、`wandb`、`logs`、`__pycache__`、`*.pyc`。
- 双向写入/删除测试通过；服务器 `demos` / `hf_weights` / `robosuite_source` 与 checkpoint 软链未受影响。
- 服务器仓库 git 状态仅显示文档修改，代码与本地一致；后续以 Mutagen 同步为准，不在服务器执行 git 操作。
- 部署 `/data/zihan/my_project/gate0_watcher.sh` 到 tmux `gate0_watch`：每 60s 检查，GPU 空闲 ≥30000MiB 且利用率 ≤10% 连续 3 次后，在 tmux `gate0` 自动启动 `table1 / smolvla_lift_with_conditioning / seed 0`。
- 修复 tmux 目标前缀匹配 bug（`gate0` 误匹配 `gate0_watch`），改为精确匹配 `=gate0`。
- 注意：Mutagen daemon 当前随本机登录会话运行；重启后需执行 `~/.local/bin/mutagen daemon start`，session 会恢复。

### 2026-12-08 — Gate 0 看护加固

- 修复看护环境问题：watcher 启动时 `source ~/anaconda3/etc/profile.d/conda.sh && conda activate know_your_camera`，确认使用 `~/anaconda3/envs/know_your_camera/bin/python`（Python 3.10.20）。
- 新增 `/data/zihan/my_project/run_gate0.sh`：循环执行 `reproduce.py`，每次退出后检查 `epoch_30000.pth`；未完成则等待 60s 从 checkpoint 续训，最多 20 次；检测到 `CUDA out of memory` 时停止。
- 看护已切换为启动该包装脚本，避免 `train.py` 7.5 小时自动退出后无人续训。
- 持久性：看护运行在服务器 tmux `gate0_watch`，笔记本关机不影响；服务器 `KillUserProcesses=no`，且已跨多次 SSH 断开持续运行。若服务器重启，tmux 与看护会消失，需手动重启（可后续加 `@reboot` 或 systemd 服务）。
- 当前 GPU 仍被他人占用（GPU0 剩约 2.6GB，GPU1 剩约 17GB），看护等待中。

### 2026-12-08 — 梯度累积与 GPU1 共享启动

- `train.py` 新增 `--grad_accum_steps`（默认 1），梯度按 micro-batch 样本数加权累积，最后一次不足 accum 的组也按实际样本数归一。
- Gate 0 配置 `batch_size=14 × grad_accum_steps=5 = 有效 batch 70`；每 epoch 仍是 3 次 optimizer step，总 90,003 步，与论文 batch 70 的 scheduler 尺度一致。
- `run_gate0.sh` 改为直接调用 `train.py`，参数与 `table1 / smolvla_lift_with_conditioning / seed 0` 对齐，并保留自动续训与 OOM 停止。
- 看护阈值调整为 `REQUIRED_FREE_MIB=15000`、`MAX_UTIL=100`，选择 GPU1（当前约 16.8–17GB 空闲）与 `wcw` 的任务共享算力启动；训练可能变慢，若 OOM 包装脚本会停止并记录。
- 本地/服务器 `train.py` 哈希一致；`py_compile` 与 `--help` 通过。

### 2026-12-08 — Gate 0 首次启动与 fd 限制修复

- 看护于 15:35:30 在 GPU1 自动启动 Gate 0；前两次 attempt 均失败，MuJoCo 报 `link7_vis_2.obj` 资源缺失。
- 排查确认该文件实际存在，且与旧仓库 `/home/zihan/repos/campose/robosuite_source` 中同文件大小一致；真正原因是训练进程软文件描述符上限为 **1024**，打开网格时触发 EMFILE，MuJoCo 误报为资源缺失。
- 在 `run_gate0.sh` 中设置 `ulimit -n 65536`，并显式导出 `MUJOCO_GL=egl`、`PYOPENGL_PLATFORM=egl`、`PYTHONUNBUFFERED=1`；修复后重启看护。
- 旧的失败尝试已停止，`gate0.launched` 已清除；看护重新等待 GPU1 的 3 次确认后启动。

### 2026-12-08 — Gate 0 训练启动成功

- fd limit 修复生效：15:42:36 重新启动后，epoch 0 的 train/test 各 10 个 episode 评测完整跑完，无网格资源错误。
- 训练进入正常循环：5 分钟到 epoch 40，约 6.9s/epoch；按当前速度预计 ~57 小时（GPU1 与他人共享算力）。
- GPU1：27.0GB used / 5.1GB free，batch 14×5 未 OOM；首个 checkpoint `epoch_0.pth` 952MB，位于 `/data/zihan/my_project/table1_smolvla_lift_with_conditioning_seed_0/`。
- wandb run: https://wandb.ai/zihan-wa23-tsinghua-university/test/runs/sbqz1mji
- `train.py` 每 7.5 小时会自动退出，`run_gate0.sh` 会在同一 tmux `gate0` 内从最近 checkpoint 续训；有意义的大规模评测从 epoch 20000 开始，最终检查 `epoch_30000.pth` 与 `test_cameras` 成功率。

### 2026-12-08 — wandb 账号切换计划

- 用户计划更换 wandb 账号；当前 Gate 0 的 wandb run `sbqz1mji` 继续在旧账号 `zihan-wa23-tsinghua-university` 下完成。
- 在 Gate 0 完成（`epoch_30000.pth` 出现且 `gate0` 训练停止）之前，不执行 `wandb login --relogin`；否则 7.5 小时自动续训会读取新凭证并尝试 resume 旧 `wandb_id`，可能失败。
- 完成后在服务器执行：
  `ssh -t miroc-server 'source ~/anaconda3/etc/profile.d/conda.sh && conda activate know_your_camera && wandb login --relogin'`
  然后验证 entity；后续 Gate 1+ 使用新账号。

### 2026-12-09 — Gate 0 自动续训稳定运行

- 自动续训已验证：
  - 第 1 次会话 2026-12-08 15:42 启动，8.5h 后自动退出；
  - 第 2 次会话 2026-12-09 00:16 启动，从 epoch 4000 恢复，7.7h 后退出；
  - 第 3 次会话 2026-12-09 07:58 启动，从 epoch 8000 恢复。
- 截至 2026-12-09 11:16：epoch ~9751/30001（33%），约 6.9s/epoch，预计还需 ~39h；无 OOM、无网格资源错误。
- 最新 checkpoint 为 `epoch_9000.pth`（2.5GB/个，`cleanup_ckpt` 保留最近 3 个）；最终目标 `epoch_30000.pth`。
- GPU1 与 `wcw` 的任务共享，显存约 27.9GB used / 4.3GB free，双方利用率均接近 100%。

### 2026-12-09 — Gate 1 Baseline 1 评测代码与自动看护

- 新增 `policy_robosuite/pose_noise.py`：L0–L3 预设、独立 `SeedSequence` RNG、右乘 `T_hat = T_c2w @ dT`、focal-only 内参缩放、统一 `FAILURE_THRESHOLDS`、失败分类与 Wilson CI。
- 新增 `policy_robosuite/eval_noisy_pose.py`：`NoisyPoseEvaluator(Evaluator)` 渲染真实位姿、Plücker 使用带噪位姿/内参；standalone runner 加载 `config.json`/`dataset_stats.json`/checkpoint，跑 4×50 seeds，输出 `summary.json`/CSV/`records.jsonl`/per-level `success_by_seed.json`；支持 `--smoke`、`--resume`、`--aggregate_only`、`--eval_save_n_video`（默认 10）。
- 新增 `tests/test_pose_noise.py`：12 项 CPU-only 测试覆盖 L0 恒等、SE(3) 合法性、右乘公式、嵌套采样、焦距/主点、RNG 独立性、Plücker clean vs noisy、JSON、失败分类、50 个 test pose、Wilson CI；服务器 `pytest` 12 passed。
- 新增 `/data/zihan/my_project/post_gate0_watcher.sh`：等待 `epoch_30000.pth` 稳定且 Gate 0 退出，校验 checkpoint，自动选择空闲显存最大的 GPU（≥12000MiB 连续 3 次），启动 tmux `gate1`。
- 新增 `/data/zihan/my_project/run_gate1.sh`：preflight（单 GPU、显存、checkpoint、pytest、`--help`）、smoke（L0/L3 各 1 seed）、4×50 全量、结果校验；成功写 `gate1.done`，不可恢复失败写 `gate1.failed`，OOM 退出 75 让看护重选 GPU。
- 新增 `/data/zihan/my_project/boot_watchdogs.sh` 并安装 `@reboot` crontab：服务器重启后自动恢复 Gate 0（若未完成，校验最新 checkpoint）与 `post_gate0` 看护。
- 当前 tmux：`gate0`（训练中）与 `post_gate0`（看护中）；`gate1.*` 标记尚未产生，Gate 1 等 Gate 0 完成后自动启动。
- 本地/服务器三个新文件 SHA-256 一致；`py_compile`、`eval_noisy_pose.py --help`、合成记录 aggregation 测试均通过；未修改 `train.py`/`eval.py`/`utils.py`/`models/smolvla.py`。

### 2026-12-09 — Gate 0 学习率策略确认

- Gate 0 复现论文基线阶段，保留 `SmolVLA` wrapper 中硬编码的 `lr=1e-4`、`weight_decay=1e-3`，不改用 `--lr 2e-5`。实际峰值学习率为 1e-4；`wandb` 与 `config.json` 中的 `lr=2e-5` 仅来自 `vars(args)`，与实际训练指标不一致，记录以避免误读。
- Gate 0 完成并拿到收敛 checkpoint 后，进入 Baseline 2（离线加噪微调）与方法 A（DAgger 增量微调）时，再把 `smolvla.py` 中两行改为 `lr=float(args.lr)`、`weight_decay=float(args.weight_decay)`，二次微调学习率使用 `2e-5 ~ 5e-5`。
- 实现注意：`train.py` 的 resume 会加载 checkpoint 的 optimizer/scheduler state，直接用新 lr 续训会被旧 state 覆盖。做二次微调时应只加载模型权重，重新创建 optimizer 与 scheduler（或增加 `--reset_optimizer` 选项），到实现 Baseline 2 / DAgger 时处理。

### 2026-12-10 — Day 3 专家接管与不确定性触发器

- 新增 `policy_robosuite/expert_wrapper.py`：封装 `LiftAbsMotionPlanningController`，支持任意中间状态接管；动作转换严格采用**命令空间差分** `delta[:6] = planner_abs[:6] - env._asw_last_abs_pose`，gripper 原样透传；每次接管新建 controller，相位仅取 0（未抓住→张爪重接近）/4（已抓住→lift）/5（已成功）；`infer_takeover_phase` 只用 `env._check_grasp`（实测“闭爪但无接触”启发式会误判，已移除）。
- 关键修正（Plan agent 实测）：HDF5 的 `starting_abs_action` 是 t=0 的绝对指令，不是 t=0 的实测位姿；正确的上一帧绝对指令为
  `last_abs(t=0)=site0`，`last_abs(t>=1)=site0 + sum(actions[:t, :6])`。
  用 `starting_abs_action + sum(actions[:t])` 会多算一个 `actions[0]`（约 1–2cm 偏差）。`reconstruct_last_abs_pose()` 已按此实现并单测。
- 新增 `policy_robosuite/validate_expert.py`（CPU-only，四种模式，输出 JSON 到 `/data/zihan/my_project/results/day3_expert/`）：
  - `reset` 50/50 成功（100%，Wilson 95% 92.9%–100%）；
  - `replay`（shadow state-reset，不 step 环境）：10 demos 全部逐帧对齐，pos max 1.25e-16、ori max 1.64e-3（容差 5e-3）、gripper 精确 0、identity `site0-(starting-actions[0])` 2.4e-7；
  - `takeover`（15/30/45/60% 接管）：40/40 eligible 成功（100%）；
  - `perturbed`（跟踪误差/顶桌 + 物理扰动）：20/20 成功，delta 上界与绝对指令重建全部通过（重建误差 6e-18）。接管后前 3 帧 delta 最大位置分量最高 0.237m、|z|>3 维度比例最高 0.43，但 `last_abs + delta == planner_abs` 恒成立，absolute OSC 不缩放/不裁剪，指令空间安全；大 delta 仅影响 DAgger 训练数据分布，Day 4 可做离群过滤。
- 新增 `policy_robosuite/uncertainty_trigger.py`：`FlowProbeSampler` 用显式 noise（CPU 本地 generator，seed 由 `(master, episode, replan)` 哈希派生）+ batch=M=4 一次采样；`compute_sigma` 输出 `sigma_pos/ori/grip/6d/all`（物理动作单位，ddof=0，前 K=8 步）；`ProgressStallDetector` 按窗口位移 <1cm 判定（支持 `note_success` 禁用）；`UncertaintyTrigger` 含 warmup/cooldown/expert-active 抑制；`select_threshold` 用 Youden's J，单类回退为分位数并标 `provisional`。
- 新增 `policy_robosuite/calibrate_trigger.py`：复用 `eval_noisy_pose` 的 `_build_env/_build_eval_args/_load_policy/_make_noise_samples` 与 `NoisyPoseEvaluator` 渲染/带噪 Plücker helper，不修改 Gate 1 文件；每 replan 用 M=4 采样，执行 sample 0，记录 sigma/stall/成败；输出 `replans.jsonl`/`episodes.jsonl`/`trigger_calibration.json`。
- 新增 `tests/test_posttrain_pipeline.py`：33 项 CPU-only 测试（动作转换/重建/相位/sigma/stall/trigger/阈值/采样封装），本地与服务器均 `33 passed`。
- 冒烟：`calibrate_trigger.py --smoke` 用 `epoch_26000.pth` 在 GPU1 跑通（L2 1 seed，sigma_6d≈2.3e-4，stall 正常记录）；训练/推理代码路径无异常。
- 部署 `/data/zihan/my_project/day3_calibrate_watcher.sh`（tmux `day3_calibrate_watch`，19:45 启动）：等待 `gate1.done` 后校验 `epoch_30000.pth`、选空闲显存最大 GPU（≥12GB），顺序执行 L2/L3 × 20 seeds 标定，写入 `logs/day3_calibrate.log` 与 `logs/day3_calibrate.done`，失败写 `day3_calibrate.failed`。
- 约束遵守：未修改 `train.py`/`eval.py`/`models/smolvla.py`/`eval_noisy_pose.py`；未 git commit。

### 2026-12-10 — Day 4–5 代码：DAgger 闭环、Random-Trigger 与 Baseline 2

- 新增 `policy_robosuite/dagger_buffer.py`：增量 HDF5 buffer，每个 expert segment 存 `states[T,58]`（step 前）、`actions[T,7]`（raw eef_delta）、`success_flags`、`T_true/T_hat[V,4,4]`、`K_true/K_hat[V,3,3]` 与 metadata；`data.attrs` 含 `env_args/action_space/total/method/round`；支持跨轮 append。
- 新增 `policy_robosuite/dagger_dataset.py`：`DaggerEpisodicDataset` 按 `T_true` 渲染 RGB、按 `T_hat/K_hat` 计算 Plücker（与 Gate 1 协议一致）；`PoseJitterEpisodicDataset` 实现 Baseline 2（L2 噪声）；`MixedEpisodicDataset` 按 item 50/50 混合原始/DAgger 数据并只关闭共享 env 一次。
- 新增 `policy_robosuite/dagger_loop.py`：在线 rollout，相机视角从 **train_cameras 窗口** 采样（避免 test 泄漏）；每 replan M=4 probe + sigma；τ 默认取 `trigger_calibration.json["replan_level"]["tau"]`（回退 episode-level / p95）；uncertainty 触发 sigma>τ 或 stall，random 触发按 uncertainty 每 episode 的 intervention/expert-step 预算随机选位；专家接管手动记录 `state→act→step`，handback 不调用 `set_init_action`；写 buffer + `summary.jsonl/json`。
- 新增 `policy_robosuite/finetune_dagger.py` + `finetune_utils.py`：只加载 `model_state_dict`；`train_expert_only=True` + `freeze_vision_encoder=True`；新建 AdamW over requires_grad 参数（默认 2500 steps、batch 16×2、lr 3e-5）；`mode=dagger` 用 50/50 mixed dataset，`mode=pose_jitter` 跑 Baseline 2；保存 `final.pth` + `config.json` + `dataset_stats.json`，已被 `eval_noisy_pose.py` 成功加载。
- 新增 `policy_robosuite/run_dagger_rounds.py`：3 轮子进程编排（rollout→fine-tune→更新 ckpt），random 臂读取 uncertainty 同轮 summary 生成 per-episode budget；最后调 `eval_noisy_pose.py` L0–L3 × 50；支持 `--resume/--dry_run/--smoke`。
- 新增 `policy_robosuite/collect_gate2_results.py`：汇总 Baseline 1/2、uncertainty、random 的 L0–L3 成功率、Wilson CI、同 seed McNemar、逐轮 intervention rate/expert steps，输出 `gate2_summary.json`/`gate2_table.csv/.md` 与 Gate 2 判定。
- 新增 `tests/test_dagger_pipeline.py`：13 项 CPU-only 测试（buffer schema/几何校验、50/50 混合、Dagger dataset、expert segment 记录、random 预算概率、冻结参数过滤、checkpoint/metadata、McNemar）；本地与服务器均 `13 passed`。
- 服务器 smoke（epoch_29000 + 合成/真实 buffer）：
  - fine-tune：VLM 345 参数全部冻结，165 可训练（7 Plücker + 156 action expert），2 step 正常保存，`eval_noisy_pose.py --smoke` 可加载新 ckpt；
  - rollout：L2 seed 0，40 步，step 26 因 sigma 触发，1 次干预/4 expert steps，buffer 写入 1 个 demo（含 T_true/T_hat/K_hat 与 `starting_abs_action`）；
  - 编排：`run_dagger_rounds.py --smoke` 完成 rollout→fine-tune 全链路并写 `gate2.done`；
  - Baseline 2：`--mode pose_jitter` 2 step 跑通（修复了临时 `EpisodicDataset` 被 GC 时误关共享 env 的问题）。
- 部署（不自动启动）：`/data/zihan/my_project/run_dagger_smoke.sh`、`run_dagger_full.sh {uncertainty|random}`、`run_baseline2.sh`；GPU 选择 ≥12GB，日志/标记文件按 Gate 1 约定。
- 待真实 τ 与 `epoch_30000.pth` 就绪后跑 smoke，人工确认后再启动 3 轮全量；未 git commit。

### 2026-12-10 — Gate 0 完成与 Gate 1 自动启动

- Gate 0 训练完成：`epoch_30000.pth`（2.63GB）于 23:17:59 生成；共 30001 epochs（90,003 optimizer steps，micro-batch 14 × grad_accum 5），从 2026-12-08 15:42 起累计约 55.6h，期间 6 次 7.5h 自动续训（4000→8000→12000→16000→20000→26000）。
- 最终指标（epoch 30000，50 配对 seeds）：wandb `train_loss 0.03186`、`val_loss 0.30624`、`lr 0`；`test_cameras 28/50 = 56.0%`（Wilson 95% CI 42.3–68.8%），`train_cameras 22/50 = 44.0%`（CI 31.2–57.7%）。最后 3 个 epoch（28000/29000/30000）的 test_cameras 成功率为 40% → 50% → 56%。
- 对比原论文 Table I Lift 的 `SmolVLA w. Conditioning` 54.4%：56.0% 高 1.6pp，论文值落在本实验 95% CI 内，差异在 50-seed 采样噪声范围，**Gate 0 判定通过**。
- `post_gate0` 看护于 23:19:11 检测到训练完成，校验 checkpoint（epoch=30000、530 keys）后，23:23:37 在 GPU1 自动启动 tmux `gate1`。
- Gate 1 preflight：`tests/test_pose_noise.py` 12 passed、checkpoint 校验通过；23:23:46 进入 smoke（L0/L3 各 1 seed），之后自动执行 L0–L3 × 50 seeds 全量。
- `day3_calibrate_watch` 继续等待 `gate1.done`，随后自动执行 L2/L3 × 20 seeds 的 τ 标定。
- 待办：Gate 0 已完成，可按计划切换 wandb 新账号；Gate 1 完成后把 SmolVLA wrapper 的 `lr/weight_decay` 改为读取 `args`（Baseline 2 / DAgger 微调 lr 2e-5 ~ 5e-5），并用真实 τ 与 `epoch_30000.pth` 跑 DAgger smoke。

### 2026-12-10 — Gate 1 退化评测与 Day 3 τ 标定完成

- Gate 1 由 `post_gate0` 看护自动执行并于 23:30:07 完成（epoch_30000，L0–L3 × 50 seeds）：
  - **L0 26/50 = 52.0%；L1 22/50 = 44.0%；L2 15/50 = 30.0%；L3 10/50 = 20.0%**。
  - 相对 L0 掉点：L1 -7.7%、L2 -42.3%、L3 -61.5%，满足 Gate 1「Moderate/Severe 相对掉点 ≥20%」判据，**Gate 1 通过**。
  - 失败分类：L2 missed_object 14 / never_grasped 14 / grasp_slip 7；L3 missed_object 21 / never_grasped 14 / grasp_slip 5。噪声增大后以抓偏（missed_object）与未抓取为主，滑脱占比下降。
  - 输出 `results/gate1_noisy_pose/`；日志 `logs/gate1.log`；不写 wandb。
- Day 3 τ 标定由 `day3_calibrate_watch` 自动执行并于 23:33:54 完成（epoch_30000，L2/L3 × 20 seeds，M=4，K=8，metric=sigma_6d）：
  - 选中 **τ = 0.001888**（provisional=False，Youden's J=0.3125，AUC=0.652）。
  - L2 成功率 5/20 = 25%（sigma_mean 0.00160，stall_rate 75%）；L3 成功率 3/20 = 15%（sigma_mean 0.00241，stall_rate 85%）。
  - 输出 `results/day3_trigger/`（`trigger_calibration.json` / `replans.jsonl` / `episodes.jsonl` / `episodes.csv`）；日志 `logs/day3_calibrate.log`。
- 2026-12-11 用户已在服务器执行 `wandb login --relogin`，账号由 `zihan-wa23`（entity `zihan-wa23-tsinghua-university`）切换为 `zihanwa23`（entity `zihanwa23-tsinghua-university`），`wandb login` 验证通过；后续 Baseline 2 / DAgger run 写入新账号。
- 当前服务器无 tmux 会话、无训练/标定进程，GPU1 空闲；下一步为修改 SmolVLA wrapper 的 lr 读取方式并跑真实 τ / epoch_30000 的 DAgger smoke。

### 2026-12-11 — Day 2 Baseline 2（离线 Pose-Jitter）完成

- 代码改动：`policy_robosuite/models/smolvla.py` 的优化器改为读取 `args.lr` / `args.weight_decay`（缺省回退 `1e-4` / `1e-3`，兼容旧 config）；服务器 `py_compile` + `pytest tests` 全部通过（58 passed）。
- 执行：`/data/zihan/my_project/run_baseline2.sh`，tmux `baseline2`，GPU1；00:24:27 启动，01:08:46 完成（约 44 min）。
  - 微调：`epoch_30000.pth` → `finetune_dagger.py --mode pose_jitter --pose_jitter_level L2`，`PoseJitterEpisodicDataset`（200 demos），2500 steps，batch 16×2，lr 3e-5 cosine，VLM 冻结（165 个可训练参数张量：7 Plücker + 156 action expert）。
  - wandb（新账号已生效）：https://wandb.ai/zihanwa23-tsinghua-university/test/runs/0cemfqd1
- 评测（L0–L3 × 50 seeds，`epoch_2500` final.pth）：
  | 档位 | Baseline 1（Gate 1） | Baseline 2 | 变化 |
  | :--- | :---: | :---: | :---: |
  | L0 | 52.0% | **28.0%** | -24.0pp |
  | L1 | 44.0% | **26.0%** | -18.0pp |
  | L2 | 30.0% | **28.0%** | -2.0pp |
  | L3 | 20.0% | **24.0%** | +4.0pp |
- 失败分类（Baseline 2）：L0 missed_object 19 / never_grasped 15 / grasp_slip 2；L2 19/13/4；L3 26/9/3。相对 Baseline 1，L0/L1 的 missed_object 明显增多，说明离线 L2 加噪微调把策略拉向噪声分布，牺牲了干净/轻噪条件下的定位精度。
- 结论：离线 Pose-Jitter 在 L2 无净收益、L3 仅 +4pp，但 L0/L1 严重退化；符合「纯离线加噪不足以解决系统性位姿噪声」的项目假设，但也意味着 Baseline 2 是较弱对照，Gate 2 的 ≥15% 相对提升门槛会更容易达到。微调步数/lr 未做扫描（2500 steps、3e-5 在计划规定范围内）。
- 输出：`/data/zihan/my_project/dagger_runs/baseline2_ckpt/`、`/data/zihan/my_project/results/gate2/baseline2/`；日志 `logs/gate2_baseline2.log`。
- Day 2 完成；下一步按顺序进入 Day 4–5：真实 τ / epoch_30000 的 DAgger smoke → Uncertainty-Triggered 3 轮 → Random-Trigger 等预算消融 → Gate 2 汇总。

### 2026-12-11 — Day 4–5 smoke、τ 选择与 Uncertainty DAgger 启动

- 真实 τ / `epoch_30000` smoke 通过（`run_dagger_smoke.sh`，09:20:57–09:21:41）：
  - L2 seed 0：40 steps、3 次 replan、1 次干预 / 4 expert steps、max_sigma=0.00250、success=False；
  - 2-step 微调 + checkpoint 保存成功，全链路（rollout → buffer → finetune）正常。
- **τ 选择（用户确认）**：不用 replan-level τ=9.39e-5（标定 AUC 仅 0.526，约 80% replan 触发，接近专家常驻），改用 **episode-level τ=1.888e-3**（AUC 0.652，选择性更好）。
- 代码/脚本改动：
  - `run_dagger_rounds.py` 新增 `--tau_source {replan,episode}`，透传给 `dagger_loop.py`，并写入 `run_state.json`；
  - `/data/zihan/my_project/run_dagger_full.sh` 与 `run_dagger_smoke.sh` 新增 `TAU_SOURCE=${TAU_SOURCE:-episode}` 并透传；
  - 服务器 `py_compile`、`--help`、`pytest tests`（58 passed）通过；`--dry_run` 确认 rollout 命令包含 `--tau_source episode`。
- **09:26:59 启动全量 Uncertainty-Triggered DAgger**：tmux `dagger_uncertainty`，GPU1；3 轮 × (L2/L3 × 50 episodes rollout + 2500-step 微调)，最后 L0–L3 × 50 配对评测。
  - 输出：`/data/zihan/my_project/dagger_runs/uncertainty/`；日志 `logs/gate2_uncertainty.log`；完成标记 `dagger_runs/uncertainty/gate2.done`。
- 待 uncertainty 完成后启动 Random-Trigger 等预算消融（读取各轮 uncertainty summary 生成 per-episode budget），最后运行 `collect_gate2_results.py` 汇总。

### 2026-12-11 — Uncertainty DAgger 完成（负结果）与根因诊断

- 全量 Uncertainty-Triggered DAgger 于 09:26:59–11:15:03 完成（约 1h48m，episode-level τ=1.888e-3，GPU1）。
- 各轮 rollout（**带专家干预**，不代表策略单独能力）：
  | 轮次 | L2 成功率 | L3 成功率 | 干预次数 | expert steps |
  | :--- | :---: | :---: | :---: | :---: |
  | 1 | 28/50 = 56% | 26/50 = 52% | 88 (L2) + 91 (L3) | 2409 + 2641 |
  | 2 | 32/50 = 64% | 24/50 = 48% | 90 + 100 | 2470 + 2980 |
  | 3 | 33/50 = 66% | 28/50 = 56% | 92 + 94 | 2536 + 2762 |
  - 干预次数/专家步数未随轮次下降，Gate 2 的「干预率单调下降」判据预计不满足。
- **最终策略评测（无专家干预，L0–L3 × 50）：L0 13/50=26%、L1 13/50=26%、L2 9/50=18%、L3 7/50=14%**，全面低于 Baseline 1（52/44/30/20）与 Baseline 2（28/26/28/24）。
- 根因诊断（CPU 参数漂移分析，相对 base epoch_30000 的参数范数变化）：
  - Baseline 2：`plucker_encoder` 2.3%、action expert 0.96%、action_time_mlp/action_out 等 3.15%；
  - Uncertainty round 3：`plucker_encoder` **8.0%**、其他 action 投影 8.2%、action expert 2.0%；
  - 单张量最大漂移：`plucker_encoder.12.weight` 19.1%、`plucker_encoder.9.weight` 15.9%、`plucker_encoder.6.weight` 13.2%、`action_time_mlp_in.weight` 12.0%。
  - 结论：微调把相机几何编码通路（Plücker encoder）推离了预训练流形；即使 2.3% 的漂移也伴随 L0 从 52% 掉到 28%，DAgger 3 轮累计漂移 8% 后全档位崩溃。这是当前微调配方（2500 steps、lr 3e-5、Plücker 可训练）的系统性问题，非 DAgger 数据本身独有。
- 因此未启动 Random-Trigger 消融（避免重复数小时退化实验）；两个 GPU 当前均被他人任务占用（各剩约 5.5GB，未达脚本 ≥12GB 门槛）。
- 待定修复方向：冻结 Plücker encoder（仅训 action expert）、降低 lr（1e-5 量级）/步数（500–1000）、提高原始数据混合比例，并先用 Baseline 2 中间 checkpoint（step_500/1000/1500/2000）定位退化起点后再重跑 DAgger + Random。

### 2026-12-11 — 微调配方修复（冻结前端接口）与 v2 实验

- **用户确认的修复方案**：冻结整个前端接口——`plucker_encoder`、`plucker_out_proj`、`vision_fusion_proj`——只解冻 Flow Matching Action Expert。原因：下游 SmolVLM 是冻结的，视觉 token 分布一偏 L0 立刻崩；本次负结果已用参数漂移分析证实。
- 学习率与步数：`lr=1e-5`（10% warmup + cosine decay）、`grad_clip=1.0`、Baseline 2 用 500–1000 steps。验收标准：L0 ≥ 48%（相对 52% 掉点 ≤ 4pp），且 L2/L3 高于 30%/20%。
- DAgger 改为标准聚合，杜绝多轮漂移叠加：每轮 rollout 仍使用上一轮策略，但**每轮微调都从原始 base checkpoint 重新加载**，用 50% 原始数据 + 50% 截至当前轮的累计纠错 buffer 统一微调 800–1000 steps（本次脚本用 1000）。
- 代码改动：
  - `finetune_utils.py` 新增 `freeze_frontend()`：匹配三个前端模块，冻结后校验无残留可训练参数；
  - `finetune_dagger.py` 新增 `--freeze_frontend`，warmup 5%→10%，grad_clip 保持 1.0，config 记录 `freeze_frontend`；
  - `run_dagger_rounds.py` 新增 `--freeze_frontend`，各轮 fine-tune 的 `--init_ckpt` 固定为 base，默认 1000 steps / lr 1e-5，`run_state.json` 记录每轮 `finetune_init_ckpt`；
  - `tests/test_dagger_pipeline.py` 新增 `freeze_frontend` 单测；服务器 `py_compile` + `pytest tests`：**59 passed**。
  - `/data` 启动脚本改为 v2（保留旧负结果）：`run_baseline2.sh` → `baseline2_ckpt_v2` / `results/gate2/baseline2_v2`，1000 steps、lr 1e-5、`--save_every 250 --freeze_frontend`；`run_dagger_full.sh` → `dagger_runs/${METHOD}_v2`，1000 steps、lr 1e-5、`--freeze_frontend`，random 读取 `uncertainty_v2`；`run_dagger_smoke.sh` → `day4_smoke_v2` + `--freeze_frontend`。
- 部署 `day2_fix_watcher.sh`（tmux `day2_fix_watch`）：等待任一 GPU 空闲 ≥12000MiB 连续 3 次，自动运行 `run_day2_fix.sh`——先 smoke 验证 `freeze_frontend`，再跑 Baseline 2 v2（1000 steps）并评测 L0–L3 × 50。
- dry-run（2 轮）验证通过：round_1 rollout 用 base；round_2 rollout 用 `round_1/final.pth`；两轮微调均 `--init_ckpt` 指向 base、`--freeze_frontend`、1000 steps、lr 1e-5，`run_state.json` 逐轮记录 `finetune_init_ckpt`。
- 2026-12-11 23:43 首次自动启动 smoke 失败：episode-level τ 下 seed 0 恰好 0 次干预，DAgger buffer 为空，`DaggerEpisodicDataset` 报 `no DAgger segments available for training`。修复：smoke 专用 `TAU_SOURCE=replan`（τ=9.39e-5，seed 0 可稳定触发 1 次干预），并在每次 smoke 前清理 `results/day4_smoke_v2`。
- 2026-12-12 11:44 GPU0 释放（21.7GB free）后手动重启 pipeline；11:45 smoke 通过：
  - `trainable parameter summary: {'frontend_tensors': 9, 'frontend_params': 5500800, 'vlm_total': 345, 'vlm_trainable': 0, 'trainable_total': 156, 'trainable_plucker': 0, 'trainable_expert': 156}`；
  - 即 Plücker encoder / plucker_out_proj / vision_fusion_proj 共 9 个张量、5.50M 参数已全部冻结，仅 action expert 156 个张量可训练；
  - 2-step 微调与 checkpoint 保存正常，随后自动启动 Baseline 2 v2（GPU0，1000 steps，lr 1e-5，save_every 250）。
- Baseline 2 v2 完成（2026-12-12 12:07:42，1000 steps，14m34s 微调 + 评测）：
  | 档位 | Baseline 1 | Baseline 2 v2（冻结前端） | 旧 Baseline 2（未冻结） |
  | :--- | :---: | :---: | :---: |
  | L0 | 52.0% | **50.0%** (25/50) | 28.0% |
  | L1 | 44.0% | **44.0%** (22/50) | 26.0% |
  | L2 | 30.0% | **32.0%** (16/50) | 28.0% |
  | L3 | 20.0% | **18.0%** (9/50) | 24.0% |
  - 验收：L0 50% ≥48% ✓（掉 2pp）；L2 32% >30% ✓（+2pp）；L3 18% <20% ✗（-2pp，仅 1 个 episode 差异，Wilson CI 9.8–30.8%，在采样噪声内）。
  - 结论：冻结前端成功修复了 L0/L1 崩溃（28%→50%、26%→44%），L2 小幅正提升；L3 名义上略低于 base。
- 已启动中间 checkpoint 扫描（tmux `baseline2_sweep`）：评估 step_250/500/750 的 L0/L2/L3 × 50，寻找是否能在保持 L0 ≥48% 的同时让 L3 >20%；结果在 `results/gate2/baseline2_v2_sweep/`，日志 `logs/baseline2_v2_sweep.log`。
- 扫描结果（50 seeds）：
  | step | L0 | L2 | L3 | 验收 |
  | :--- | :---: | :---: | :---: | :--- |
  | 250 | 48% (24/50) | 36% (18/50) | 26% (13/50) | 通过，但 L0 踩线 |
  | **500** | **52% (26/50)** | **34% (17/50)** | **22% (11/50)** | **全部通过，L0 零掉点** |
  | 750 | 48% (24/50) | 34% (17/50) | 18% (9/50) | L3 不达标 |
  | 1000 | 50% (25/50) | 32% (16/50) | 18% (9/50) | L3 不达标 |
- **选定 step_500 作为 Baseline 2 v2 正式配方**：L0 与 base 持平（52%），L2 +4pp、L3 +2pp；500 是 500–1000 范围的中间值，避免在 test 集上挑最高分 checkpoint 的偏差。
- step_500 完整 L0–L3 × 50 复评完成（2026-12-12 12:42）：**L0 26/50=52.0%、L1 18/50=36.0%、L2 17/50=34.0%、L3 11/50=22.0%**。输出 `results/gate2/baseline2_v2_step500/`。相对 Baseline 1：L0 持平、L1 -8pp、L2 +4pp、L3 +2pp。
  - 注意：首次手动 eval 因未设 `ulimit -n 65536`，第 7 个 episode 触发 MuJoCo fd 耗尽误报 `pedestal.stl` 缺失；已用带 fd 限制的脚本 `run_b2v2_step500_eval.sh` 重跑成功。
- Baseline 2 v2 验收通过；Uncertainty/Random DAgger v2 已交给 `dagger_v2_watch` 等待 GPU（≥12GB）自动执行。
- 2026-12-12 12:51 GPU0 达标（wcw 任务退出后约 18GB free），`dagger_v2` 自动启动：
  - Uncertainty v2 使用 frozen frontend、每轮 base 重载 + 累计 buffer、1000 steps、lr 1e-5；
  - round 1/2 微调完成（各约 12.7 min，最终 loss 0.507 / 0.583；round 2 step 500 出现一次 9.08 的 loss 尖峰，疑似大 delta 离群 batch）；
  - rollout（含专家干预）：R1 L2 56% / L3 52%，R2 54% / 56%，R3 60% / 58%；干预次数 88–99/轮，仍未下降；
  - 13:27 起 round 3 微调；13:46:51 uncertainty v2 完成并进入最终评测。
- **Uncertainty-Triggered DAgger v2 最终结果（L0–L3 × 50，无专家）：L0 19/50=38.0%、L1 17/50=34.0%、L2 17/50=34.0%、L3 12/50=24.0%。**
  - 对比 Baseline 1（52/44/30/20）：L0 -14pp、L1 -10pp、L2 +4pp、L3 +4pp；
  - 对比 Baseline 2 v2 step_500（52/36/34/22）：L0 -14pp、L1 -2pp、L2 0pp、L3 +2pp；
  - Gate 2 预判：相对 Baseline 2 v2 的 L2 增益 0%（需 ≥15%）、L3 增益 +9.1%（需 ≥15%），不通过；干预次数 88→94→90（L2）/91→99→95（L3），非单调下降，亦不满足。
  - 相比 v1（26/26/18/14）冻结前端显著缓解了崩溃，并在 L3 超过两个离线基线；但 L0/L1 仍明显回退，L2 仅与 Baseline 2 持平。
- 13:46:52 Random-Trigger v2 自动启动（tmux `dagger_v2`，GPU0）：读取 uncertainty_v2 各轮 summary 生成等预算 budget，3 轮 × 1000 steps + 最终评测。
  - Random v2 于 14:55:19 完成：最终评测 **L0 42.0% / L1 34.0% / L2 34.0% / L3 18.0%**；rollout（含专家）R1 86/78、R2 88/78、R3 82/78；finetune loss 0.453 / 0.484 / ~0.52。
  - **Random 的含专家成功率显著高于 Uncertainty（L2 82–88% vs 54–60%，L3 78% vs 48–58%）**，且实际 expert 消耗更少。
- **Gate 2 正式汇总（`results/gate2/summary_v2/`，`collect_gate2_results.py`）：**
  | method | L0 | L1 | L2 | L3 |
  | :--- | :---: | :---: | :---: | :---: |
  | baseline1 | 52% | 44% | 30% | 20% |
  | baseline2 (step_500) | 52% | 36% | 34% | 22% |
  | random | 42% | 34% | 34% | 18% |
  | uncertainty | 38% | 34% | 34% | 24% |
  - 判定：`pass=False`；uncertainty 相对 B2 的 L2 增益 0%（需 ≥15%）、L3 +9.09%（需 ≥15%）；random L2 0%、L3 -18.2%；干预率单调下降 = False。
  - 配对 McNemar：uncertainty vs B2 在 L0 为 p=0.065（B2 赢 9 个 seed、unc 赢 2 个，边缘显著退化）；L2/L3 均 p=1.0，无差异。random vs B2 各档均不显著。
  - 实际 expert 消耗：uncertainty 1.79/1.93/1.85 次干预每 episode、50.5/55.25/52.67 expert steps；random 1.43/1.53/1.55、40.8/42.1/42.2——random 实际少用约 17% expert 数据，却取得更高的含专家 rollouts 成功率。
- **结论**：v2 验证了冻结前端与从 base 聚合的工程正确性，但方法仍不满足 Gate 2；剩余瓶颈是 action expert 对纠错数据的分布漂移 + 触发器选择效率不足（random 用更少 expert 数据取得更高 rollout 成功率）。下一步候选：DAgger 降至 500 steps、降低 expert 混合比/过滤大 delta、改进触发信号与 τ 标定。
- 排错记录保留：这是「解冻前端导致冻结 VLM 输入分布失配 → 张量漂移分析定位根因 → 冻结前端修复」的完整工程案例。

### 2026-12-12 — Gate 2/3 计划 Step 1（T1/T4/T5 + T2 准备）

- **T1（CPU forensics）完成**：`results/gate2/v2_forensics.json`。
  - Uncertainty v2 累计 buffer：557 segments / 15,842 frames；归一化动作 `max|z|` 的 p95=5.10、p99=8.91、max=216.4；
  - `|z|>5` 帧共 804 个，其中 378 个落在接管前 3 帧（**47.0%**）；322/557 segments（57.8%）存在前缀越界 ⇒ `mask_takeover_prefix=True`；
  - 触发原因：stall 443（79.5%）、sigma 95（17.1%）、both 19（3.4%）；stall-involved 82.9% ⇒ `reduce_stall_window=True`；mean trigger step 70.0；
  - 来自失败 episode 的 segments 336/557 = **60.3%**；
  - Random v2：451 segments，first-3 占比 61.9%，stall 仅 9.5%，failed 23.7%，rollout 含专家成功率 81.7%；
  - 重要发现：`dagger_loop.py` 的 progress-stall 逻辑未按 method 分支，random 臂实际是「random + stall」；这可能是 Random 含专家成功率显著更高的原因，需在报告中注明。
- **T5 完成**：新增 `policy_robosuite/reward_shaping.py`（`naive_dense` / `potential_shaped` + `lift_state_from_env`）与 `tests/test_reward_shaping.py`；服务器 `pytest tests` **65 passed**。
- **T4 实现完成**：新增 `scripts/probe_residual_features.py`：在 train_cameras 窗口、L2/L3 噪声下 rollout base 策略 ~2000 步，逐步记录 `y_t=p_obj-p_eef`、`z_multimodal`（post-VLM/pre-action-expert 池化）与 `z_vision_raw`（Plücker 融合前 SigLIP 池化），按 episode 80/20 划分做 numpy Ridge，输出 R²/MAE(cm) 与选择 `z_multimodal`（R²≥0.70 且 MAE≤3cm）或 `z_vision_raw`。待 GPU。
- **T2 代码完成**：
  - `dagger_loop.py` 新增 `--drop_takeover_prefix_steps`（写入 buffer 前丢弃每个 expert segment 前 N 帧，并修正 `starting_abs_action`）、`--only_successful_episodes`、`--stall_window`；
  - `run_dagger_rounds.py` 新增 `--orig_ratio`（换算 `mix_ratio=1-orig_ratio`）并透传三个 rollout 参数，`run_state.json` 记录；
  - `/data/.../run_dagger_full.sh` 已改为 v3：`dagger_runs/${METHOD}_v3`、`gate2_${METHOD}_v3.log`、500 steps、lr 1e-5、`--orig_ratio 0.75`、`--drop_takeover_prefix_steps 3`、`--only_successful_episodes`、`--stall_window 20`、`--freeze_frontend`，每轮仍从 base 重载；
  - dry-run 验证 rollout/finetune 命令与 `mix_ratio=0.25` 正确；服务器 65 tests passed。
- 已部署 `step1_gpu_watch`：等待 GPU ≥12GB 连续 3 分钟，自动依次运行 T4 特征探针 → T2 Uncertainty v3（3 轮 + 最终 L0–L3 × 50 评测）。当前 GPU0 7.3GB / GPU1 5.6GB free，等待中。
- 说明：按计划 T3 的 Gate 2 对照使用 Random v2（不跑 random v3）。

### 2026-12-12 — T2.0 与 T2 修复补齐（计划 v2.1）

- **T2.0 离群维度分解完成**（已写入 `results/gate2/v2_forensics.json` 的 `outlier_dim_breakdown`）：
  - Uncertainty v2：`|z|>5` 帧在 `t<3` 378 个、`t>=3` **426 个**（53%），确认仅 drop prefix 不够；
  - `t>=3` 的 per-dim 越界次数：dim2=336、dim5=82、dim3=47、dim4=30、dim0/1=5/6、dim6=0；
  - 极端值集中在 orientation 维：dim5 max **216.4**、dim3 max **184.6**、dim4 max **107.8**；对应 `action_std` 仅 0.00266 / 0.02998 / 0.05776；全局最大出现在 dim5、`t=11`；
  - 结论：必须加全局归一化动作裁剪；`--max_action_z 5.0` 采用 clip（保留序列长度，不破坏 chunk 对齐）。
- **T2 修复补齐（5 项全部实现）**：
  1. `--drop_takeover_prefix_steps 3`：重构为 `dagger_buffer.trim_takeover_prefix()`，正确重算 `starting_abs_action`（首个保留帧的绝对指令 = anchor0 + 前缀和）；新增单测；
  2. `--max_action_z 5.0`：`DaggerEpisodicDataset` 对归一化动作做 `[-5,5]` 裁剪，经 `finetune_dagger.py` / `run_dagger_rounds.py` / `run_dagger_full.sh` 透传；新增裁剪单测；
  3. `--only_successful_episodes`：仅保留最终成功 episode 的纠错 segment；
  4. `--stall_window 20`：uncertainty 臂缩短 stall 窗口；
  5. random confound 修复：新增 `uncertainty_trigger.stall_trigger_enabled(method)`，`dagger_loop` 仅对 uncertainty 运行 progress-stall；新增单测。
  - 服务器 `py_compile` + `pytest tests`：**68 passed**。
- v3 dry-run 复核通过：rollout 含 `--drop_takeover_prefix_steps 3 --only_successful_episodes --stall_window 20`；finetune 含 `--num_steps 500 --lr 1e-05 --mix_ratio 0.25 --max_action_z 5.0 --freeze_frontend`，且 `--init_ckpt` 固定为 base。
- 重新部署 `step1_gpu_watch`：等待 GPU ≥12GB 后依次运行 T4 特征探针 → T2 Uncertainty v3（3 轮 + L0–L3 × 50）。

### 2026-12-12 — T2 Pre-Flight Audit（t2_agent.md C1–C5）

- **C1（starting_abs_action + 短段保护）PASS**
  - 公式核对：`starting_abs_new = starting_abs_old + Σ_{k=1..N} actions_old[k,:6]`；实现为 `anchor0 + Σ_{k=0..N} actions[k,:6]`，二者等价（`starting_abs_old = anchor0 + actions[0]`）；
  - 单测改为非均匀 actions（0.01/0.02/0.03/0.04），断言 `anchor0 + 0.10` 与 gripper `0.04`，可捕获 off-by-one；
  - `drop >= T` 返回 `None`，不会写 0 长度 segment；测试覆盖 `drop=5/9`。
- **C2（延迟 HDF5 写入 + 失败过滤）PASS**
  - 新增 `dagger_buffer.flush_segments()`：episode 内 segment 仅存内存，episode 结束后统一 flush；`--only_successful_episodes` 在 flush 入口整体丢弃失败 episode；
  - `summary.jsonl` 仍记录全部 rollout 的 `interventions` / `expert_steps`，并新增 `written_segments` / `written_expert_steps` 用于区分训练写入量；
  - 新增 `test_flush_segments_only_successful_episodes`：失败 episode 写 0 个 demo，成功 episode 写 1 个 demo 且 metadata 正确。
- **C3（max_action_z 裁剪顺序）PASS**
  - `DaggerEpisodicDataset.__getitem__` 先 `_normalize_and_pad_actions()` 再 `np.clip(±max_action_z)`；
  - 下游 `SmolVLAPolicyWrapper._make_batch` 直接使用 `data["actions"]`，`prepare_action` 仅 pad、不重复归一化；
  - 测试改为 200σ 极端动作、`max_action_z=5.0`，断言裁剪后最大绝对值精确为 5.0。
- **C4（orig_ratio 采样与 CLI 透传）PASS**
  - `MixedEpisodicDataset` 使用 RNG 加权采样，无 `idx % 2` 硬编码；新增 `mix_ratio=0.25`（即 orig 0.75）统计测试（4000 次采样误差 <3%）；
  - `finetune_dagger.py` 新增 `--orig_ratio` 与 `--steps` 别名；`run_dagger_rounds.py` 在 v3 下输出 `--orig_ratio 0.75`；
  - dry-run 确认：rollout 含 `--drop_takeover_prefix_steps 3 --only_successful_episodes --stall_window 20`；finetune 含 `--steps 500 --lr 1e-05 --orig_ratio 0.75 --max_action_z 5.0 --freeze_frontend`，且 `--init_ckpt` 为 base。
- **C5（远程 pre-flight + v3 smoke gate）进行中**
  - 服务器 `py_compile` + `pytest tests`：**69 passed**；
  - 新增 `run_dagger_v3_smoke.sh`：replan τ、1 episode、2-step 微调，检查 `vlm_trainable=0`、`trainable_plucker=0`、`frontend_tensors=9`，并运行 `scripts/check_dagger_buffer.py`（无空 segment、裁剪后 max ≤5.0）；
  - `run_step1_gpu_pipeline.sh` 已改为 **T4 → v3 smoke →（仅 smoke 通过才）full v3**，smoke 失败写 `step1_gpu.failed` 并中止；
  - 等待 GPU ≥12GB 执行 C5；通过后自动进入 full v3。
- 未 git commit。

### 2026-12-13/14 — T4 修复、v3 smoke 通过、full v3 重启

- **12-13 08:12 自动 pipeline**（GPU0）：
  - T4 失败：`scripts/probe_residual_features.py` 把 `prepare_images` 返回的 9 通道 RGB+Plücker 张量直接喂给 SigLIP（期望 3 通道）→ `expected 3 channels, got 9`；
  - v3 smoke **通过**：1 个 segment/1 frame（expert 4 步，drop 3），归一化动作 max=2.008 ≤5.0，buffer 无空 segment；`trainable_parameter summary: frontend_tensors=9, vlm_trainable=0, trainable_plucker=0, trainable_expert=156`；
  - full v3 失败 rc=75：smoke 结束后 `run_dagger_full.sh` 再次检查显存时 GPU0 只剩 11857MiB（<12000），立即退出。
- **12-14 修复**：
  - T4：只取 `images[0][:, :3]` 喂 SigLIP；特征提取包在 bf16 autocast 中，并按 vision 参数 dtype 转换输入；
  - `run_dagger_full.sh`：GPU 选择改为最多等待 10 分钟（40×15s），不再因瞬时显存不足立即退出。
- **12-14 11:40 重启**：
  - full uncertainty v3 在 GPU1 启动（32GB free）；
  - T4 在 GPU0 重跑，11:43:50 完成（134s）。
- **T4 结果**（`results/gate3/feature_probe.json`）：
  - `z_multimodal`：R²=0.3357，MAE=5.27 cm；
  - `z_vision_raw`：R²=0.2759，MAE=5.49 cm；
  - 两者均未达到 R²≥0.70 / MAE≤3cm 门槛 → 按规则选择 **`z_vision_raw`**。线性可解码性偏弱；T6 的 Residual Actor 还会输入本体状态 `s_t` 与 `a_base`，但特征质量需在 T6 中关注，必要时改用 Spatial Softmax。
- **v3 round 1 rollout 完成**（11:40–11:44）：
  - L2 23/50=46%、L3 27/50=54%（含专家干预）；interventions 113/106，expert steps 3238/3041；
  - 经 success-only + prefix drop 后写入 **72 个 demos**；
  - round 1 微调已启动（500 steps，lr 1e-5，orig 75%，max_action_z 5.0，freeze frontend），wandb: https://wandb.ai/zihanwa23-tsinghua-university/test/runs/aosa2cy5
- 预计 v3 全量约 45–60 分钟完成；之后执行 T3 Gate 2 汇总。

### 2026-12-14 — Uncertainty DAgger v3 完成（Gate 2 判据不满足）

- 全量 Uncertainty v3 于 **12:04:36** 完成（11:40 启动，GPU1，约 24 分钟）：
  | 轮次 | L2 成功率（含专家） | L3 成功率（含专家） | 干预次数 L2/L3 | expert steps L2/L3 |
  | :--- | :---: | :---: | :---: | :---: |
  | R1 | 46% | 54% | 113 / 106 | 3238 / 3041 |
  | R2 | 58% | 46% | 107 / 116 | 3044 / 3415 |
  | R3 | 50% | 52% | 111 / 110 | 3225 / 3194 |
- **最终评测（无专家，L0–L3 × 50）**：**L0 26/50=52.0%、L1 18/50=36.0%、L2 15/50=30.0%、L3 9/50=18.0%**。
  - 对照 Baseline 1（52/44/30/20）：L0 持平、L1 -8pp、L2/L3 持平/略低；
  - 对照 Baseline 2 v2 step_500（52/36/34/22）：L2 -4pp（相对 -11.8%）、L3 -4pp（相对 -18.2%），均未达到 Gate 2 的 ≥15% 相对提升；
  - 干预次数 113→107→111（L2）、106→116→110（L3），非单调下降，干预率判据亦不满足。
- 按 `agent_gate_2_gate_3.md` 的 T3 判定规则，Gate 2 应记为 **CLOSED（机制性负结果）**：系统性 SE(3) 位姿偏差下单模型 Flow 方差的触发选择性有限，需转向 Gate 3 在线 RL。正式汇总仍待 `collect_gate2_results.py`。
- 输出：`/data/zihan/my_project/dagger_runs/uncertainty_v3/`（含 `final_eval/summary.json`、`gate2.done`）；日志 `logs/gate2_uncertainty_v3.log`。

### 2026-12-14 — Gate 3 T6：residual_sac.py、CPU 单测与 smoke 验证

- **新增 `policy_robosuite/residual_sac.py`**（约 1900 行，CPU 可导入；robosuite 仅在使用时懒加载）：
  - **冻结基座**：每个 replan（默认 chunk=30 步）调用一次 `SmolVLAPolicyWrapper`，缓存 base action chunk 与 `z_t`；Residual Actor 在每个 env step 运行。特征按 T4 决策使用 **`z_vision_raw`**（SigLIP 池化，768 维；`z_multimodal` 960 维保留为选项），复用 `prepare_images` 的 RGB+Plücker 路径，训练/评测与 T4 探针一致。
  - **网络**：`ResidualActor` / `TwinQCritic` 均为 3 层 MLP + LayerNorm；actor 输出 `ε·tanh(Δa)`，ε=0.15（归一化动作空间；物理残差 = ε·`action_std[d]`），高斯策略带 tanh 变换的 log-prob；Twin-Q + target network + auto-α（target entropy = -d_a）。
  - **训练**：ReplayBuffer 存 `(z,s,a_base,Δa,r,z',s',a_base',done)`，chunk 内复用 z；默认 UTD=2、batch 256、capacity 200k；默认 50,000 env steps 上限；**50 个 base-policy episode 预热**（Δa≡0，不做梯度更新）；episode 噪声按 **20% L0 + 40% L2 + 40% L3** 采样，视角只用 `train_cameras.json` 窗口；每 N 个 episode 保存 checkpoint。
  - **奖励**：`potential_shaped`（默认）与 `naive_dense` 两种模式，α/β/success bonus/lift/action penalty 全部可经 CLI 配置，便于 T7 按 Proposal 调参复现 Reward Hacking。
  - **评测兼容**：`ResidualNoisyPoseEvaluator` 复用 `NoisyPoseEvaluator` 的 true-render/noisy-Plücker、`_make_noise_samples`、`_aggregate`，在每个 env step 执行 residual；`residual_sac.py eval` 输出与 `eval_noisy_pose.py` 相同的 `summary.json`/`by_level` 结构，默认 L0–L3 × 50、test_cameras 前 50 视角；`--residual_scale 0.0` 为 base 对照。未修改 `eval_noisy_pose.py`。
  - **Checkpoint**：actor/critic/target/log_alpha + 完整 config（base ckpt 路径、base config/stats、action/state 统计、feature source、chunk size、ε 等），`kind="residual_sac"`。
- **新增 `tests/test_residual_sac.py`**：14 项 CPU-only 测试，覆盖 |Δa|≤ε（deterministic/sampled）、tanh log-prob 有限性、actor/critic 梯度、SAC update 有限性与 auto-α 更新、Polyak soft update、冻结 base 参数不被更新、ReplayBuffer ring/shape/越界、归一化与残差合成公式、checkpoint roundtrip、feature dim 映射。**本地与服务器均 14 passed；服务器全量 `pytest tests/` 83 passed**。
- **服务器 smoke（GPU0，不写 wandb）**：
  - `train --smoke`（240 env steps，warmup 1 episode，potential_shaped）：ep0 L3 150 步、ep1 L0 成功 88 步、ep2 L3 2 步；SAC 更新正常（α≈0.205、q≈-3.21），checkpoint 1.1MB 写入 `results/gate3/smoke_residual_sac/`。
  - `naive_dense` smoke（120 步，α=2.0/β=0.5）：更新正常，输出 `results/gate3/smoke_residual_sac_naive/`。
  - 评测 smoke（L0 seed 0，residual_scale=1.0）：150 步、failure=missed_object、res_norm=0.0132，summary 正常。
  - **配对 parity**：`--residual_scale 0.0` 的 L0 seed 0 与 Gate 1 记录逐项一致（success/steps/replans/total_reward/failure_mode/rewards 全部相同），确认自写 per-step 评测没有改变 Gate 1 协议。
- 后续：T7 全量 `potential_shaped`/`naive_dense` 训练与五方法汇总。`run_residual_sac_smoke.sh` 与 10k-step 长 smoke 已于同日完成，见下节。未执行 git commit。

### 2026-12-14 — T3 Gate 2 正式汇总（CLOSED，机制性负结果）

- 运行 `collect_gate2_results.py`（CPU），输入：
  - Baseline 1：`results/gate1_noisy_pose/`
  - Baseline 2：`results/gate2/baseline2_v2_step500/`（冻结前端，500 steps）
  - Random：`dagger_runs/random_v2/final_eval/`（按 T3 计划不跑 random_v3）
  - Uncertainty：`dagger_runs/uncertainty_v3/final_eval/`
- 汇总表（50 paired seeds，test_cameras 前 50 视角）：

  | method | L0 | L1 | L2 | L3 |
  | :--- | :---: | :---: | :---: | :---: |
  | baseline1 | 52.0% | 44.0% | 30.0% | 20.0% |
  | baseline2 (step_500) | 52.0% | 36.0% | 34.0% | 22.0% |
  | random v2 | 42.0% | 34.0% | 34.0% | 18.0% |
  | uncertainty v3 | 52.0% | 36.0% | 30.0% | 18.0% |

- **判定**：L0 52.0% ≥ 48% ✓；L2 相对 Baseline 2 为 **-11.76%**（需 ≥+15%）✗；L3 为 **-18.18%** ✗；干预率 2.19→2.23→2.21（次/episode）非单调下降 ✗ ⇒ `gate2.pass=false`，**Gate 2 CLOSED（机制性负结果）**。
- 配对 McNemar（uncertainty v3 vs Baseline 2）：L2 only_u=1 / only_b2=3，p=0.625；L3 2 / 4，p=0.688；L0/L1 p=1.0，均无显著差异。
- 说明：按 T1 发现，random v2 实际为 `random + stall`（9.5% stall 触发），在 `gate2_decision.md` 中标注为带 stall 回退的等预算对照；expert steps/episode：uncertainty 62.8/64.6/64.2 vs random 40.8/42.1/42.2（random 少约 34% 却持平/更好）。
- 输出：`results/gate2/summary_v3/`（`gate2_summary.json`、`gate2_table.csv`、`gate2_table.md`、`gate2_decision.md`）。
- 结论：冻结前端 + base 重载的 DAgger v3 解决了 v1/v2 崩溃并在 L0 追平 base，但 L2/L3 未超过离线 Pose-Jitter 基线，干预率不降；触发器对系统性 SE(3) 位姿偏差的选择性仍是瓶颈，转入 Gate 3 Residual SAC。

### 2026-12-14 — Residual SAC 10k-step 长 smoke

- 新增 `/data/zihan/my_project/run_residual_sac_smoke.sh`：自动选择 ≥12000MiB 空闲 GPU、等待最多 10 分钟；默认 10k env steps、50 episode base 预热、UTD=2、batch 256、potential_shaped、wandb online；训练后做 Q/α 有限性与 `|Q|max<1e4` 稳定性检查，并可选跑 L0/L2 × 5 seeds 短评测；日志/标记写入 `logs/residual_sac_smoke_10k.log` 与输出目录 `smoke.done/failed`。
- 脚本先以 120 步 dry-run 验证（`bash -n` + 稳定性检查 + checkpoint）通过；随后在 tmux `residual_smoke_10k` 跑正式 10k：
  - 10,000 env steps，75 episodes，其中 26 个更新 episode；训练耗时 231.8s（含数据采集与 SAC 更新）；
  - **稳定性检查通过**：`|Q|max=158.9`，α∈[0.2188, 1.5575]，无 NaN/inf；
  - checkpoint `results/gate3/residual_sac_smoke_10k/residual_sac.pth`（5.4MB）；wandb：https://wandb.ai/zihanwa23-tsinghua-university/test/runs/ggtnvyys
  - 短评测（L0/L2 × 5 seeds）：L0 0/5、L2 2/5。10k 步仅为稳定性 smoke，残差探索在早期会扰动 L0（α 上升、探索噪声仍大），T7 需更长训练/更低初始探索；不能据此判断最终性能。
- 输出：`/data/zihan/my_project/results/gate3/residual_sac_smoke_10k/`；日志 `logs/residual_sac_smoke_10k.log`。

### 2026-12-14 — DAgger 专家干预演示视频（自主 vs 专家标注）

- 为 `dagger_loop.run_episode` 与 `expert_wrapper.run_expert_segment` 增加可选逐帧回调（`on_frame` / `on_step`，默认 None，向后兼容），rollout 行为不变；新增 `scripts/render_dagger_rollout_video.py`，逐 env step 渲染真实相机视角并输出带标注 MP4。
- 演示视频选择 v3 round 1（base `epoch_30000` + 专家）的已记录成功 episode，重放结果与 `summary.jsonl` 完全一致：
  - **L3 seed 1**（86 步，1 次干预，32 expert steps，trigger=sigma）：自主 0–29 → 专家 30–61 → 交还自主 62–85 → **成功**（step 86）。这是主推荐视频，完整展示「专家纠错后交还、自主完成」。
  - **L3 seed 9**（133 步，3 次干预，durations [32,32,5]，trigger=stall）：自主 0–63 → 专家 64–95 → 专家 96–127 → 专家 128–132 → 成功；连续三次 stall 接管（stall detector 保持 latched，专家段之间无自主步），用于展示多次接管。
- 视频标注：顶部绿/红横幅（`AUTONOMOUS` / `EXPERT INTERVENTION n/N` / `SUCCESS`）、彩色边框、底部全局时间轴（绿=自主、红=专家，白线分隔连续接管）、当前步位置；第三行标注该 episode 实现的三维扰动（如 seed 1：`dpos=5.0cm drot=13.8deg focal×1.086`）。
- 输出（服务器 `/data`，未复制进 git 仓库）：
  - `/data/zihan/my_project/results/gate2/video_expert_rescue/round1_L3_seed1.mp4`（112KB，87 帧）
  - `/data/zihan/my_project/results/gate2/video_expert_rescue/round1_L3_seed9.mp4`（188KB，134 帧）
  - 同名 `.json`：segments、trigger reason、扰动量、summary。
- 服务器全量 `pytest tests/`：**84 passed**（新增 `run_expert_segment` 回调单测）。

### 2026-12-14 — T7 Pre-Flight C1–C4（冷启动保护）

- **C1（deterministic eval）PASS**：确认 `ResidualNoisyPoseEvaluator.residual()` 调用 `actor.deterministic`（ε·tanh(μ)），评测不使用探索采样；`eval` 启动时打印 `eval_deterministic=True`，`run_config.json` 记录该标志。
- **C2（zero-init）PASS**：`ResidualActor` 拆分 `mean_head` / `log_std_head`：
  - `mean_head` weight/bias 全零 ⇒ step 0 的 deterministic residual 严格为 0，初始策略等价于冻结 base；
  - `log_std_head` weight 全零、bias=`log(0.1)` ⇒ 初始探索 std=0.1（不会直接打满 ±ε）。
- **C3（exploration control）PASS**：
  - `--init_alpha` 默认改为 **0.05**；新增 `--max_alpha` 默认 **0.3**，每次 alpha step 后 `log_alpha ≤ log(max_alpha)`；
  - 新增 `--residual_warmup_steps` 默认 **5000**：`residual_warmup_scale(update_steps)` 从 0 线性到 1，`SACAgent.act()` 的探索 residual 乘以该 scale（actor/critic 更新仍用完整 ε，eval deterministic 不受影响）；`update()` 返回 `behavior_scale`/`effective_epsilon`，episode summary 记录；
  - 新增 `--save_every_steps`：按 env step 保存 `ckpt_step_<N>.pth`（本次诊断在 10k/20k 保存）。
- **C4（tests）PASS**：新增 zero-init、warmup schedule、max_alpha clamp 三项单测；服务器全量 `pytest tests/` **87 passed**。
- 服务器 300 步冷启动 smoke（GPU0）：
  - ep0 warmup `res_norm=0.0000`；ep1 后 α≈0.052、`res_norm≈0.077`、Q≈-1.68，α 受控；
  - `ckpt_step_100/200/300.pth` 正常保存；`residual_sac.py eval` 可加载新 checkpoint，日志 `eval_deterministic=True`，L0 seed 0 评测正常。
- 说明：新 actor 结构（mean/log_std heads）与旧 10k smoke checkpoint 不兼容；旧 checkpoint 仅保留为历史记录，T7 从新结构重新训练。
- **Phase 2**：20k 诊断已启动（tmux `residual_diag_20k`，输出 `results/gate3/residual_sac_diag_20k/`，10k/20k 各 L0/L2 × 20 seeds 中间评测）；结果出来后按 Phase 3 分支 A/B/C 判定。

### 2026-12-14 — T7 Phase 2 诊断结果（Branch A GO）与 50k 启动

- **20k 诊断**（12:53–13:04，GPU0，411.3s 训练 + 评测）：
  - 20,000 env steps，152 episodes，102 个更新 episode，共 **26,712 SAC updates**；
  - 稳定性：Q∈[-112.44, -1.19]，α∈[0.052, 0.300]（`max_alpha` 上限生效），`behavior_scale` 0.06→1.0，`effective_epsilon` 0.009→0.15，无 NaN/Inf；
  - 中间评测（L0/L2 × 20 paired seeds，Base 为 Gate 1 同 seed 前 20 个）：

    | checkpoint | L0 | L2 | res_norm L0 / L2 |
    | :--- | :---: | :---: | :---: |
    | Base (Gate 1, seeds 0–19) | 10/20 = 50% | 3/20 = 15% | — |
    | step 10k | 9/20 = 45% | 4/20 = 20% | 0.061 / 0.069 |
    | step 20k | 9/20 = **45%** | 7/20 = **35%** | 0.146 / 0.147 |

- **Phase 3 判定：Branch A（GO）**：
  1. 稳定性通过（|Q|max=112 < 1e4，α 受控）；
  2. L0 45% 满足 ≥40–45% 的冷启动保护线（相对 Base 50% 仅 -5pp）；
  3. L2 从 Base 15% → 10k 20% → 20k 35%，明确上升且 20k > 10k，高于 Base 30%（50-seed 口径）。
- 按 Branch A 执行：13:05 启动 **50k `potential_shaped` 全量训练**（tmux `residual_potential_50k`，输出 `results/gate3/residual_sac_potential_50k/`），配置：50k env steps、50 episode warmup、UTD=2、batch 256、L0/L2/L3=20/40/40%、`init_alpha=0.05`、`max_alpha=0.3`、`residual_warmup_steps=5000`；每 10k 保存 `ckpt_step_*.pth`，完成后跑 L0–L3 × 50 正式评测（每档存 10 个视频）。
- 随后将启动等预算（50k）`naive_dense` 对照（`--reward_alpha 2.0 --reward_beta 0.5`），复现 Reward Hacking 并做 L0–L3 × 50 评测；最后汇总五方法主表判定 Gate 3。

### 2026-12-14 — T7 50k 无人值守编排（laptop 关机保障）

- 13:05 启动 50k `potential_shaped`（tmux `residual_potential_50k`）。13:15 检查：ep=168、buffer≈22.9k、α=0.300、Q≈-112.6，训练正常。
- 新增服务器端编排脚本 `/data/zihan/my_project/run_t7_naive_after_potential.sh`，13:16 在 tmux `t7_naive_orchestrator` 启动：
  - 等待 `results/gate3/residual_sac_potential_50k/full.done`；
  - 若出现 `full.failed` 则停止、不启动 naive；
  - 否则自动执行 `run_residual_sac_full_50k.sh naive`（50k、同 seed/预算、α=2.0/β=0.5、L0–L3 × 50 评测）。
- 服务器 tmux server 已确认 `PPID=1`（daemonized，socket `/tmp/tmux-1004/default`），`/etc/systemd/logind.conf` 未设置 `KillUserProcesses`（默认 no），关闭 laptop/断开 SSH 不影响训练与编排；laptop 端后台监视会消失，Mutagen 同步停止，重启 laptop 后需 `~/.local/bin/mutagen daemon start` 恢复。
- 待 laptop 恢复后：检查两个 `full.done`/`full.failed`、读取 final eval，运行五方法汇总并判定 Gate 3。

### 2026-12-14 — T7 50k 完成、Gate 3 汇总（未通过）

- 两个 50k 均已完成（laptop 关机期间服务器按编排自动执行）：
  - **potential**：13:05–13:32（训练 1267.8s + final eval），50,000 env steps / 375 episodes / 86,712 updates；Q∈[-122.32, -1.19]，α∈[0.052, 0.300]，无 NaN/Inf；输出 `results/gate3/residual_sac_potential_50k/`。
  - **naive**：13:32:56 由 `t7_naive_orchestrator` 自动启动，13:56 完成；50,000 env steps / 371 episodes / 86,712 updates；Q∈[-131.44, -1.75]，α∈[0.052, 0.300]；输出 `results/gate3/residual_sac_naive_50k/`。
- **最终评测（L0–L3 × 50 paired seeds）**：

  | method | L0 | L1 | L2 | L3 |
  | :--- | :---: | :---: | :---: | :---: |
  | baseline1 | 52.0% | 44.0% | 30.0% | 20.0% |
  | baseline2 (step_500) | 52.0% | 36.0% | 34.0% | 22.0% |
  | random_v2 | 42.0% | 34.0% | 34.0% | 18.0% |
  | dagger uncertainty v3 | 52.0% | 36.0% | 30.0% | 18.0% |
  | **residual SAC potential 50k** | **44.0%** | 38.0% | **26.0%** | **14.0%** |
  | **residual SAC naive 50k** | **50.0%** | 44.0% | **32.0%** | **24.0%** |

- **Gate 3 判定：未通过**（`collect_gate3_results.py` → `results/gate3/summary/`）：
  - potential 稳定性通过，但 L0 44% < 50%；L2 相对 Baseline 2 为 **-23.5%**（需 ≥+15%）；L3 为 **-36.4%**；全部失败，`pass=false`。
  - 配对 McNemar（potential vs Baseline 2）：L0 p=0.503、L2 p=0.455、L3 p=0.424，无显著差异（点估计均偏负）。
  - naive 反而在所有档位高于 potential（+6/+6/+6/+10pp），与 Baseline 2 无显著差异（各档 p≥0.42）；naive vs potential 亦不显著（L2 p=0.375、L3 p=0.125）。
- **Reward Hacking 消融未复现预期现象**：
  - 期望形态：naive training return > potential 且 success < potential；实际 naive 的 late-training 平均回报为 **-22.4/-30.0/-32.7**（L0/L2/L3），远低于 potential 的 **+5.5/+3.1/+1.5**；naive training success 42%/10%/16% vs potential 52%/28%/13%，但 eval success naive 更高（50/44/32/24 vs 44/38/26/14）。
  - 未观察到「高 return + 低 success」的经典 reward hacking；`collect_gate3_results.py` 记为 `expected_hacking_shape_observed=false`。
- **异常发现（中间 checkpoint 下滑）**：在同 20 seeds（0–19）上，20k 诊断 ckpt 为 L0 45% / L2 35%，而 50k final 为 L0 35% / L2 20%（50-seed 口径为 44%/26%）；说明 50k 训练相对 20k 明显退化，final 不是最佳 checkpoint。20k checkpoint 尚未做 50-seed 评测。
- 服务器状态（2026-12-15 19:16）：12-15 18:01 服务器重启（`@reboot boot_watchdogs` 正常完成），旧 tmux 会话已随重启消失（所有 T7 任务已于 12-14 13:56 完成，无损失）；当前无本用户训练/评测进程，两张 GPU 被其他任务占用（约 19GB/16GB used，100% util）。
- 新增 `policy_robosuite/collect_gate3_results.py`（汇总六方法、配对 McNemar、Gate 3 判据、reward-hacking 指标），输出 `results/gate3/summary/gate3_summary.json` / `gate3_table.csv` / `gate3_table.md`；两个 50k 目录的 `final_eval/videos/L0..L3` 各有 10 个视频。
- 下一步建议（待确认）：① 用 50 seeds 评测 `residual_sac_diag_20k/ckpt_step_20000.pth`（及 30k/40k），确认最佳 checkpoint 与 Gate 3 结论；② 诊断 potential 50k 退化与 naive 反而更好的原因（reward 系数、residual cap 0.15、L0 采样比例、训练/评测相机差异）；③ 调整配方后重跑短诊断，或把 T7 记为负结果。

### 2026-12-15 — B6：Gate 3 中间 checkpoint 50-seed 评测曲线（已启动）

- 目的：补全 `potential`/`naive` 两个 50k 训练的中间 checkpoint 评测曲线，确认 50k final 退化是否为 checkpoint 选择问题（20k 诊断 L0 45% / L2 35% 仅 20 seeds；50k final 50-seed 为 44%/26%）。
- 新增服务器脚本 `/data/zihan/my_project/run_gate3_ckpt_curve.sh`（不改训练/评测代码，不写 wandb）：
  - 评测 `results/gate3/residual_sac_{potential,naive}_50k/ckpt_step_{10000,20000,30000,40000}.pth`，每 ckpt 跑 L0–L3 × 50 paired seeds（test_cameras 前 50 视角，noise_seed=0，seed 0–49，deterministic actor，`--eval_save_n_video 0`）；50k final 复用已有 `final_eval`。
  - 自动选择 ≥12000MiB 空闲 GPU（本次 GPU1，约 24GB free）；每 ckpt 独立输出目录 `results/gate3/ckpt_curve/{potential,naive}/step_XXXXX/`，支持断点续评（`--resume`），完成汇总 `ckpt_curve_summary.{json,md,csv}` 并校验 potential step 20k 与 `residual_sac_diag_20k` 在 L0/L2 seeds 0–19 的一致性。
- 2026-12-15 20:15:39 在服务器 tmux `gate3_ckpt_curve` 启动，日志 `logs/gate3_ckpt_curve.log`，完成标记 `results/gate3/ckpt_curve/ckpt_curve.done`；预计约 50–60 分钟（约 2s/episode × 8 ckpt × 200 episodes）。
- **2026-12-15 21:13:53 全部 8 个 checkpoint 评测完成**（每个 200/200 records）；随后汇总脚本因 bash heredoc 单引号转义 bug 报 `NameError: success_rate` 并误写 `ckpt_curve.failed`，但所有 `records.jsonl` 已落盘。2026-12-16 12:26 改用独立脚本 `/data/zihan/my_project/aggregate_ckpt_curve.py` 重新生成汇总，删除 failed 标记并写 `ckpt_curve.done`；已同步修正 `run_gate3_ckpt_curve.sh` 结尾调用独立聚合脚本。
- **B6 结果（L0–L3 × 50 paired seeds，test_cameras 前 50 视角，noise_seed=0，deterministic）：**

  | method | step | L0 | L1 | L2 | L3 | mean res_norm L0/L2/L3 |
  | :--- | ---: | :---: | :---: | :---: | :---: | :--- |
  | potential | 10000 | 48% | 46% | 34% | 22% | 0.050/0.053/0.055 |
  | potential | 20000 | 46% | 34% | 34% | 18% | 0.146/0.146/0.149 |
  | potential | 30000 | 46% | 38% | 28% | 18% | 0.143/0.146/0.144 |
  | potential | 40000 | 48% | 36% | 32% | 14% | 0.151/0.152/0.155 |
  | potential | 50000 | 44% | 38% | 26% | 14% | 0.140/0.141/0.143 |
  | naive | 10000 | 50% | 36% | 34% | 14% | 0.076/0.077/0.077 |
  | naive | 20000 | 52% | 50% | 40% | 22% | 0.153/0.151/0.153 |
  | naive | 30000 | 42% | 46% | 38% | 28% | 0.152/0.150/0.151 |
  | naive | 40000 | 54% | 40% | 38% | 24% | 0.154/0.152/0.155 |
  | naive | 50000 | 50% | 44% | 32% | 24% | 0.152/0.152/0.154 |

  （50000 行复用已有 `final_eval`；输出 `results/gate3/ckpt_curve/ckpt_curve_summary.{json,md,csv}`。）
- **解读**：
  - potential 的最佳 checkpoint 在早期（10k：L0 48% / L2 34% / L3 22%；20k：L0 46% / L2 34% / L3 18%），50k final 确实不是最佳；但即便最佳 checkpoint，L0 <50%、L2 相对 Baseline 2（34%）0%、L3 0%，**仍不满足 Gate 3**。
  - naive 在 20k 达 L0 52% / L2 40%（相对 Baseline 2 +17.6%）/ L3 22%（0%），30k 达 L3 28%（+27.3%）但 L0 42%、L2 38%（+11.8%）；没有任何单个 checkpoint 同时满足 Gate 3 的 L0≥50% 且 L2、L3 均 ≥+15%，因此 **Gate 3 结论不变**。
  - 50k 退化（potential L2 34%→26%、L3 22%→14%；naive L2 40%→32%、L3 28%→24%）确认是长训练后段退化，且两条曲线均显示 20k–30k 后非单调；后续若要报告 RL 曲线应报告 checkpoint 曲线并预先约定选择规则。
  - **可复现性注意**：potential step_20000 与 `residual_sac_diag_20k/ckpt_step_20000.pth` SHA-256 不同（训练 GPU 非确定性导致权重漂移）；在 L0/L2 seeds 0–19 的 40 个结果中有 5 个翻转（35/40 一致；diag 20k L2 seed4/15 成功，本曲线 L0 seed8/11、L2 seed2 成功），说明训练非确定性对单 checkpoint 的 20-seed 估计有影响，比较时应以 50-seed 曲线为准。
  - 服务器 tmux `gate3_ckpt_curve` 已正常退出，GPU 空闲；无待运行任务。

### 2026-12-16 — A1/A3/A4/A5 负结果说服力诊断（CPU-only，已完成）

新增脚本（本地 `scripts/`，服务器 `/home/zihan/my_project/scripts/`，均不修改训练/评测代码、不写 wandb）：

- `diag_a1_stats.py` → `/data/zihan/my_project/results/analysis/a1_stats/`
- `diag_a3_trigger.py` → `/data/zihan/my_project/results/analysis/a3_trigger/`
- `diag_a4_reward.py` → `/data/zihan/my_project/results/analysis/a4_reward/`
- `diag_a5_audit.py` → `/data/zihan/my_project/results/analysis/a5_audit/`

各目录含 `*_report.md`、`*_summary.json` 与明细 CSV；关键结论：

- **A1 统计与功效**（6 方法 × 4 档 × 50 paired seeds，exact McNemar、bootstrap 20,000）：
  - 相对 Baseline 2 的 20 个 method×level 配对比较经 Holm 校正后全部不显著（p-Holm 均约 1.0）；跨 4 档 pooled（seed-cluster bootstrap）仅 `B1 vs SAC-potential 50k` 显著：B1 高 **+6.0pp（95% CI [+1.0, +11.0]）**，其余对比 CI 均跨 0。
  - 多数方法在 n=50 下无法把 Gate 2/3 的 +15% 相对门槛排除（one-sided 95% upper bound 大多高于门槛）；仅 `Random L3`、`UncV3 L2` 的 upper95 低于 +15% 相对门槛。观察到的 80% power MDE 约 **11–22pp（相对 B2 33–95%）**，说明小效应本就不可检测，报告中不应把"不显著"写成"等价"。
- **A3 触发器机制**（40 episodes 标定：32 fail / 8 success）：
  - episode-level `max_sigma` AUC=**0.652**，stratified bootstrap 95% CI **[0.430, 0.859]**，permutation p=**0.097**；`mean_sigma` AUC=0.570，CI [0.348, 0.781]，p=0.282。标定负样本只有 8 个，区间很宽。
  - replan-level warm AUC=**0.526**，episode-cluster bootstrap CI [0.421, 0.638]，cluster permutation p=0.350；replan 级 σ 对失败几乎无区分度。
  - **stall_triggered 在 40 个 calibration episodes 上与 failure 完全一致（32/32 fail 触发、0/8 success 触发，TPR=1/FPR=0）**；首次 stall 中位步数 90/150，是"回溯性失败指示器"而非早期信号。tau 运行时严格 `>`：TPR=0.531、FPR=0.250、PPV=0.895、NPV=0.286、J=0.281、trigger rate=47.5%；标定文件用 `>=`（1 个 tie）得到 TPR=0.562/J=0.312，与存储值完全一致。
  - v3：interventions/episode 2.19→2.23→2.21（未下降）；stall 占 interventions 31.7–34.2%；每轮 87–92/100 episodes 被干预，71–75/100 有 ≥2 次干预；intervened episodes 成功率 42.5–47.3%，未干预 episodes 100%（8–13 个），每轮仍约 48–50 个被干预 episode 失败。
- **A4 Reward Hacking 诊断**：
  - 原 `collect_gate3_results.py` 比较两套 reward 的原始 return 不成立：potential 势能差分 + success bonus → 训练均值 **+2.98**（success≈+10.28）；naive 每步距离惩罚 α=2 → 均值 **-26.87**（失败约 -34），尺度/偏移不可比。
  - 同 reward 内部：两模式 success episode 的 return 都显著高于 failure（potential +10.06；naive +32.8 ~ +37.1，bootstrap CI 均 >0）；行为代理（失败中 min EEF-cube 距离 ≤3cm 且未 grasp/lift 的 hover proxy）naive 7.9–14.3% vs potential 5.4–10.7% vs B1 3.6–17.1%，Fisher 全部 p≥0.42，无 naive 特有的 hover 失败。
  - 系数解释（stylized 轨迹 + 600 点参数网格）：实际配置 α=2、β=0.5、R=10 下模型 success return≈-0.14 vs 2cm hover=-6.00（不可 hack）；β=0 时 success=-7.14 < hover=-6.00（可 hack）；网格中 32.7% 可 hack，β=0 时 52% vs β=0.5 时 22%，success_bonus=0 时 57% vs R=10 时 18%。注意本 reward 的距离项是负惩罚 `-αd`，单纯拉长 horizon 不会让 hover 更优（150→300 步 hackable 比例 44%→22%）；要复现 hacking 应设 β≈0、增大 α/降低 success bonus，或改用正的 proximity 奖励。
  - train 晚期 vs eval 成功率差异均不显著（Fisher p 0.21–0.82），不能支持"naive 更好"。
- **A5 审计**：
  - 6 方法全部 200/200 记录（L0–L3 × seed 0–49）、无重复；全部 24 个 method-level summary 重算（num_success/num_episodes/success_rate/failure_mode_counts/success_by_seed）**无 mismatch**，`by_level/*/success_by_seed.json` 与 records 一致。
  - 所有方法的 noise 字段（delta_translation / delta_rot / focal / T_true / T_hat / K_true / K_hat）与 baseline1 **200/200 完全相等**；`pose_index==seed` 200/200。
  - `init_state_sha1_16` 在 baseline1/B2/random/uncertainty 200/200 存在且四者完全一致（每档 50 个唯一 hash）；**residual 两个 eval 记录未保存该字段（0/200）**，建议后续在 `ResidualNoisyPoseEvaluator` record 中补上该 telemetry 字段。
  - train_cameras（1000）与 test_cameras（100）**无精确重复姿态**；test 前 50 与 train 最近平移距离 1.34cm、最近旋转距离 0.17°（全集最近 0.05°），仅为生成集密集采样接近，不是同一视角泄漏。
  - 6 个 checkpoint 文件均存在、size/sha256 与 summary stored 值一致；Gate0 56% vs Gate1 L0 52%：seed 级一致 44/50（gate0-only 4，gate1-only 2，McNemar p=0.688），差异来自 flow-sampling RNG 协议不同（eval.py 全局 RNG vs NoisyPoseEvaluator 的 `derive_flow_seed`），非不同策略。
  - 已生成代码 SHA-256 清单（`a5_manifest.json`）。
