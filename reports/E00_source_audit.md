# E00 SuperMimic 源码审计

执行源位于 WSL。原始 Windows 研究层在 D:/supermimic，使用时保留现有已提交和未跟踪内容。Git HEAD、分支、状态、SHA256 和使用位置记录在 [provenance.json](../source_audit/provenance.json)。运行时导入路径指向实际检出的代码，模型训练登记来自原 run 的离线配置和日志。阅读依据如下。

| 项目 | 实际文件及行号 | 实现与观察 |
|---|---|---|
| 训练与回放入口 | /home/zhu/supermimic_ws/supermimic/src/supermimic/scripts/train.py:42 `main`，同目录 play.py:45 `play`。/home/zhu/supermimic_ws/play_local.py | 训练入口解析任务、参考动作和设备，再建立环境和 Runner。本地播放入口读取本地权重。 |
| 观测与状态 | /home/zhu/supermimic_ws/supermimic/src/supermimic/tasks/env_cfgs.py:125、145、203 | MaxCoord 环境提供 actor 传感器、full_state 和参考 goal。观察分组与训练模型状态分开。 |
| 动力学 | /home/zhu/supermimic_ws/supermimic/src/supermimic/models.py:46、82、86 `Dynamics`，representations.py:596、650 `MaxCoordRepresentation` | 网络预测速度增量，积分器和坐标变换得到下一状态。 |
| 仿真 | /home/zhu/supermimic_ws/mjlab_research/src/mjlab/envs/manager_based_rl_env.py:269、387 `ManagerBasedRlEnv.step`，/home/zhu/supermimic_ws/mjlab_research/src/mjlab/sim/sim.py:498 `Simulation.step` | MuJoCo Warp 并行环境，动作管理器和物理子步生成下一真实状态。原 runner 从这些环境收集 transition。 |
| 参考运动 | /home/zhu/supermimic_ws/mjlab_research/src/mjlab/tasks/tracking/mdp/commands.py:57、77，/home/zhu/supermimic_ws/motions/walk1_subject1.npz | MotionLoader 读取参考序列。E00 使用单动作训练的本地输入文件。动作参考进入 policy goal、想象 reward/termination，动力学 MLP 不接收参考。 |
| 数据与 replay | /home/zhu/supermimic_ws/supermimic/src/supermimic/runners/supermimic_runner.py:322、339、519、574，replay_buffer.py:15、54、96 | ReplayBuffer 以每个 env 为轴存状态、动作、前一动作、参考时间、结束标志、历史传感器和 sim_ctx。动力学用连续回放窗口，策略用因果历史抽样。 |
| 预测训练与损失 | /home/zhu/supermimic_ws/supermimic/src/supermimic/learners/wm_learner.py:78、108、145、169 | 按已记录动作自回归；窗口为 8 时比较 7 个后继。按状态通道组用 nominal error 的平方倒数加权 MSE。 |
| 想象轨迹和奖励 | /home/zhu/supermimic_ws/supermimic/src/supermimic/envs/world_model_env.py:67、84、125、132、153、186，representations.py:410 | 由 replay 恢复物理表示、历史和参考帧。原生解析奖励与软终止，推进参考帧和 proprio 历史。 |
| Actor & Critic | /home/zhu/supermimic_ws/supermimic/src/supermimic/models.py:104、190；runners/supermimic_runner.py:174、425；learners/policy_learner.py:149、165、173 | Actor 由 goal encoder、32 维 tanh latent、共享 decoder 构成。Critic 的特权输入连接表示状态、参考 goal 与 sim_ctx，生成价值标量。 |
| BPTT 与解析梯度 | /home/zhu/supermimic_ws/supermimic/src/supermimic/learners/policy_learner.py:83、99、165，learner_utils.py:39 | PyTorch autograd 经过展开的想象动力学和解析奖励函数，Critic 边界估值提供 bootstrap。 |
| checkpoint | /home/zhu/supermimic_ws/supermimic/src/supermimic/runners/supermimic_runner.py:89、99、106、651 | world_model.pt 是 Dynamics 与 SimContext 的 state_dict，Actor 和 Critic 分离，构造模型结构后 strict load。 |

Q1–Q3 的真实维度和集成过程见 [模型结构](E00_model_architecture.md)。Q4–Q6 见 [梯度链](E00_gradient_chain.md)。Q7–Q11 见 [模块复用](E00_reusable_modules.md)。Q12 见 [现有实验](E00_existing_experiments.md)。E00 实测数据、参数量、精度和归一化统计以 [summary.json](../experiments/E00/summary.json) 为准。
