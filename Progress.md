# 项目进度记录（Progress）

> 更新规则：每个阶段完成后在此记录改动、运行命令、结果与待办。不执行 `git commit` / `git push`，待人工查核后手动提交。

## 基本信息

- 项目：面向噪声相机位姿的 VLA 在线后训练与闭环纠错
- 上游仓库：`ripl/CamPoseOpensource`
- 仓库根：`/home/zihan-wang/my_project`（代码平铺，文档同仓）
- 训练服务器：`miroc-server`（2×RTX 5090）— 由用户手动配置
- 代码管理：私有镜像仓库 `ay94wzh/my_project`（`origin` 私有；`upstream` 指向上游 `ripl/CamPoseOpensource`）

## 工作约定

1. 本机只做编码；训练与长评测在 `miroc-server` 执行。
2. 不执行 `git commit` / `git push`；阶段完成后更新本文件，由用户查核后手动提交。
3. 本文件位于仓库根目录 `/home/zihan-wang/my_project/Progress.md`，与代码同仓；不自动提交，由用户查核后手动 commit。
4. 所有评测遵循 50 配对种子（seed 0–49）与 `test_cameras.json` 前 50 个视角。

## 当前状态（2026-12-07）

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
- [ ] 用户查核并提交三份文档（`Proposal.md` / `Project Design Plan.md` / `Progress.md`）
- [ ] 用户手动配置 `miroc-server`：conda 环境、子模块、demos、wandb
- [ ] 服务器环境核验：`nvidia-smi`、`python policy_robosuite/train.py --help`、demo 文件完整性
- [ ] Gate 0：复现 `SmolVLA + Plücker` 在 `LiftRand` 上的离线基线
- [ ] Gate 1：实现 `pose_noise.py` / `eval_noisy_pose.py`，产出 L0–L3 退化曲线与失败分类
- [ ] Gate 2：实现 `expert_wrapper.py` / `dagger_loop.py`，完成 3 轮 DAgger 与消融
- [ ] Gate 3：实现 `reward_shaping.py` / `residual_sac.py`，完成在线训练与 Reward Hacking 消融
- [ ] Day 9：`Pick Place Can (Rand)` 跨任务验证
- [ ] Day 10：3 张核心图 + 2 组恢复 GIF + README / 面试材料

## 阶段记录

### 2026-12-07 — 项目初始化

- 完成计划与代码结构梳理。
- 确定工作流：本地编码 → 私有镜像仓库 → `miroc-server` 训练 → 更新本文件 → 用户查核后手动提交。
- 未修改仓库内任何文件内容。
- 建立私有镜像仓库：`origin` → `ay94wzh/my_project`（PRIVATE），`upstream` → `ripl/CamPoseOpensource`；已推送 `main`。
- 将仓库根从 `CamPoseOpensource/` 提升至 `/home/zihan-wang/my_project`；三份文档现位于仓库根目录，处于未跟踪状态，等待用户查核后手动提交。
