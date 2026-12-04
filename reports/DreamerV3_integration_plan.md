# DreamerV3 接口设计草案

本文件是 E00/E01 之后的接口设计。依据公开 [DreamerV3 论文](https://arxiv.org/abs/2301.04104) 与 [作者公开仓库](https://github.com/danijar/dreamerv3)。本轮执行 PyTorch SuperMimic 的独立实验，DreamerV3 的 JAX/RSSM 运行兼容性留给单独的集成验证。

1. 联合 Replay 每条轨迹以同一环境时钟存 `(episode_id, t)`、逐 agent 物理 rep/aux、动作、本体观测、参考帧、context、agent_mask 和终止/截断。稳定 ID 或 mask 用于实体加入/退出，采样时保持联合时序与单机器人历史。
2. Imagination 允许 `[H,B,N,A]` 的开环输入，也应预留逐步调用 Actor 的闭环输入。保存 `[H+1,B,N,*]` 的物理状态和可选 RSSM 记忆，明确 rollout reset 与时变 mask 的梯度语义。
3. Actor 使用各自的 10 帧 proprio 和局部任务目标，可附加由相邻机器人形成的关系特征。Critic 可用中心化聚合、有效 agent mask 和共享任务上下文，配合局部部署。
4. RSSM 仍管理因果历史、不完全观测与随机驱动的残差。将原物理模型用作确定性先验，先对照纯 RSSM、纯物理显状态和带随机残差的混合版本；通过损失和重建检查防止两个动态模型互相重复覆盖。
5. SuperMimic 的解析动作梯度要求整条 Actor→动作→物理→任务收益位于同一 autograd 系统。直接将 Torch tensor 转给 JAX 只能建立数据交换。候选方案是在同一后端复现动力学并做权重、精度、状态和梯度等价测试，或在原 PyTorch 图内执行解析损失，再将任务层定义移植。
6. DreamerV3 原有 Actor 更新与 SuperMimic 的解析 BPTT 采用独立对照。明确 action/pathwise 梯度、优势权重、baseline 与 latent/critic 的 stop-gradient 位置；验证 JAX 复现前将两种梯度实验保持独立。
7. 先做 N=1 的日志回放与训练目标一致性，再逐个加入局部观测、联合价值和真实交互；每步核对数据布局、优化器梯度、已知任务、模型误差与可重复性。
