# E00 策略梯度链

源码根为 /home/zhu/supermimic_ws/supermimic/src/supermimic。

1. `learners/policy_learner.py:83–87` 冻结 Dynamics 与表示层的参数。冻结参数保留动作到预测输出的导数。 `envs/world_model_env.py:67–81` 对 replay 初始 rep、aux 和前一动作 detach。
2. `learners/policy_learner.py:99–126` 调用 Actor 的 rollout 前向。 `models.py:190–203` 将任务 goal 编码，经 tanh 与归一化观测历史拼接、解码为原始动作。
3. `envs/world_model_env.py:84–122` 调用 `Dynamics.forward`，由 `models.py:82–98` 的归一化与 MLP、`representations.py:650–735` 的姿态积分通到下一物理状态。动作可沿传感器合成与历史移位影响后续 Actor 和奖励。
4. `representations.py:410–441` 调用 `utils/tracking_reward.py:41` 的运动跟踪奖励。高度与倾角使用 `WorldModelEnv._compute_term_prob` 的绝对值、最大值及 sigmoid（132–151）。梯度链有 joint-limit、分段代数和 IK 数值稳定处理，交界处存在非光滑或代理导数。
5. 原生 BPTT 包含折扣奖励、survival masking、Actor 辅助项及 Critic bootstrap。 `learners/policy_learner.py:165–171` 冻结 Critic 参数并限制价值得分，梯度仍可沿 Critic 的输入传播。Critic 的 GAE target 使用 no-grad。 `learner_utils.py:39` 执行 backward 和梯度裁剪。 `models.py:205–230` 的跨任务 latent BC 使用 stop-grad anchor。
6. 离散部分包括 replay 采样、slot 分配、动作参考整数帧索引，以及帧边界 searchsorted（`envs/world_model_env.py:153–161`）。真实 Warp 采样由 Runner 在 inference_mode 中运行（`runners/supermimic_runner.py:519`），不跨真实仿真器反传。 `utils/analytic_ik.py:28–38` 使用显式阻尼代理导数。噪声种子须在原生想象对照前重置。

E00 记录原始动作梯度及 5 步 Actor-Critic 目标的 Actor 梯度。该短探针使用原生想象环境、折扣、survival 和 bootstrap，并保存动作、历史、参考 goal、奖励、终止和 Critic 输入。实际训练想象时域由原配置确定。
