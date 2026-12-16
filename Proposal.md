1. 该laptop用于coding.
2. 使用远程服务器 miroc-server进行训练，含有2张RTX5090. 
3. 训练完成后不要git commit, 应该更新Progress.md，待我查核后手动commit.
4. ckpt 与 data 都在远程服务器上
5. ckpt储存的路径： /data/zihan/my_project

# notice
1. Residual SAC 的推理吞吐瓶颈：RoboSuite 是单进程 CPU 仿真，如果每一步环境交互都让冻结的 SmolVLM2 重新做一次视觉编码提取 $z_t$，在 20k–50k 步的在线训练中会被 VLM 前向推理严重拖慢。工程上建议在 chunk 边界缓存 $z_t$（每 $K$ 步更新一次视觉特征），中间单步仅用高频本体状态 $s_t$ 和当前步的 $a_{\text{base}}$ 驱动 Residual MLP；或者把视觉特征缓存进 Replay Buffer，避免每次 SAC update 重新过 VLM 骨干。
2. Reward Hacking 消融的可控复现：在 LiftRand 这种短程任务里，naive_dense 如果抓取奖励 $\beta$ 设得太大，可能直接学成正常抓取；设得太小又可能完全学不会接近物体。想稳定复现“贴近物体原地悬停刷分”的经典现象，可以把距离项系数 $\alpha$ 调高、同时适当拉长单 episode 最大步数，让“悬停吃满每步接近分”的期望回报高于“冒险抓取但可能碰飞物体”的回报。