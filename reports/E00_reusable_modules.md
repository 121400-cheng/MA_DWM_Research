# E00 多智能体复用边界

源码根为 /home/zhu/supermimic_ws/supermimic/src/supermimic。

| 组件 | 复用方式 | 约束 |
|---|---|---|
| `Dynamics.forward`，models.py:86 | 直接调用原始实例，保留 normalizer、动作仿射、BF16 CUDA autocast 和解析积分 | 每行是一台同构机器人。原模型只见独立个体输入。 |
| `MaxCoordRepresentation`，representations.py:596 | 保留 rep 与 aux 两字段，初始 full_state 通过原函数编码 | G1 刚体顺序、29 关节、根 WXYZ 约定与原场景绑定。 |
| `SimContext`，sim_context.py:156 | 原尺度下显式传入逐 agent context | 读取真实环境时由实体命名、DR 字段与旧环境绑定。 |
| `StateRepresentation.compute_actor_sensor`，representations.py:346 | 保留原传感器、上一动作、IK 及上下文 | Actor 的历史由调用方逐 agent 保存。Dynamics 自身没有隐状态或历史。 |
| `WorldModelEnv`，envs/world_model_env.py:67–186 | 用于 N=1 原奖励、参考时间、历史和 Actor-Critic 对照 | 属于参考动作任务层。E01 不假设这些规则等同于任意群体任务。 |
| `ReplayBuffer`，replay_buffer.py:15–96 | 参考窗口切片、因果历史和终止标志的语义 | 旧 buffer 按独立仿真 env，联合序列需要保留同步时刻和 agent id。 |

现有 `TrainConfig.num_envs` 与 GPU vector env 的首维都是独立环境。E01 的显式 B,N 两轴可映射到同构预测批次。单个真实场景多台机器人之间的接触仍需不同的仿真和模型设计。原 checkpoint 可用于纯张量预测，但必须先按锁定源码和相容 G1 环境实例化表示与上下文。权重文件本身不描述整套机器人和任务配置。
