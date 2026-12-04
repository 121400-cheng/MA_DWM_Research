# E00 世界模型与策略结构

以 `MaxCoord-G1 / proprio / history_length=10` 为基线。本节中源码路径都以 /home/zhu/supermimic_ws/supermimic/src/supermimic 为根。

- `representations.py:596,641,646` 的 `MaxCoordRepresentation` 以骨盆为第 0 个刚体。14 个刚体的世界位置 42、WXYZ 四元数 56、线速度 42、角速度 42 共 182。模型表示 rep 为 214，其中 14×(3+6+3+3) 加根高度和重力方向共 4。aux 为根世界位置 3 和世界四元数 4。传入函数的是 rep、aux、29 维 raw 动作及 33 维归一化 sim_ctx。
- `models.py:31,46,82,86` 的 `Dynamics.forward` 归一化 rep 与仿射变换后的 joint setpoint。MLP 总输入 276，隐藏层 2048×3，线性层后 LayerNorm 和 GELU。输出 84，为 14×3 的局部线速度增量及 14×3 的局部角速度增量。CUDA MLP 的原生 autocast 为 BF16，结果回转为 FP32。aux 参与积分。
- `representations.py:650–740` 的 `apply_prediction` 加速度增量、以子步系数加权的姿态速度更新刚体位姿，用旋转积分和坐标变换写入新根系，得下一步 aux 7 和 rep 214。这里是神经增量与解析积分结合的动力学。
- `sim_context.py:58,102,133,156,189` 的摩擦、基座 COM 偏移和编码器偏差为 1+3+29。它们按同构场景中机器人自身保存。参考运动、接触点和接触力没有作为 Dynamics 输入。摩擦条件和仿真 transition 可以间接提供接触动力学信息。
- `representations.py:322,346,385` 的 proprio 一帧包含 29 关节位置、29 关节速度、3 角速度、3 投影重力、29 上次动作，共 93，10 帧 930。想象由 `utils/analytic_ik.py:100` 的机器人解析 IK 支持传感器。Actor decoder 接 930+32，输出关节动作 29。
- `envs/world_model_env.py:125` Critic 连接 rep 214、参考 goal 670、context 33，总宽 917。 `runners/supermimic_runner.py:63–79,438` 定义 actor/critic 隐藏层和默认的 ActorCritic Learner。

[实测尺寸、参数量、环境版本、设备与归一化范围](../experiments/E00/summary.json) · [完整冻结张量](../experiments/E00/fixture.pt)
