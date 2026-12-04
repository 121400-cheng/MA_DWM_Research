# E00 / E01 验收报告

结论：E00 和 E01 的预设正式检查通过。研究实现已停在 E01，供人工审查。

## E00 原始单机冻结

原项目在 Windows 的研究层为 `11c325176ff26913c29669e048bd594834df4f99`。WSL 运行源为 `5fb92297ab4fe3d86629d9f0c635334791bb0d5f`，mjlab 仿真源码为 `379c55e88b1dec73f93943e524a879b2ebbf45c5`。运行后复核三份 Git HEAD、状态和 62 项来源 SHA256，均等于执行前记录。

使用 6,000 步 G1 单走路已有权重，固定 8 个均匀展开的参考起点和 32 个控制步。严格加载 actor、critic、world model 及原归一化统计量。动作梯度范数 **0.36739**，5 步原生想象评估的 Actor 梯度范数 **4.19601**。相同动作下 1、8、32 步的全身平均预测位置误差分别为 **0.175、0.513、4.320 cm**，初始表示还原的位置通过对齐检查。归一化的完整张量与状态、动作、参考、仿真真值、模型预测和种子一起保存在冻结样本中。

[原始训练配置](../configs/original_single_agent_training.json) · [冻结数据](../experiments/E00/fixture.pt) · [维度与指标](../experiments/E00/summary.json) · [SHA256 和来源](../source_audit/provenance.json) · [运行后复核](../source_audit/post_run_verification.json)

## E01 正式测试

| 检查 | 验收结果 |
|---|---|
| B0 vs B2 N=1，同权重 RTX 5060 | **25/25**。开环单步和 32 步 rep/aux、Actor 动作、模型损失、动作梯度及 Actor 梯度的最大误差为 0。5 步闭环中间量的最大绝对误差为 **2.524e-7**，动作和 Actor 梯度余弦均为 1。 |
| B1 vs B2，B=2，N=1/2/3/5/8 | **40/40**。CPU FP64 上逐个调用与合批调用的被检查预测逐位相等，单 agent 状态或动作扰动未传到别的 agent。参数恒定为 **9,144,404**。 |
| 排列、mask 和参考对应 | **42/42**。状态、边、消息和参考一起重排时保持等变。失活实体保持原状态，动作梯度为零。N=1 无邻居消息。 |
| 跨 agent 动力学动作 Jacobian | **103/103** 个完整的 221×29 块。84 个非对角块最大绝对值均为 **0**。 |
| 新群体收益梯度，B2 vs B3 | H=1/2/5、3 组 epsilon 共 **9/9** 正式项通过。最小余弦 **0.9999955**，最大相对误差 **0.38855%**，有效坐标符号一致率 100%。H=10/20 的 **6/6** 探索性项也通过。 |
| 群体收益与动力学分离 | B3 相对于 B2 改变了控制子空间里的收益梯度，全动作梯度对三台机器人均非零。两种模型的物理预测差为 **0**。 |
| 单步性能 | N=8 时原生逐个调用中位数 **25.62 ms**，共享合批 **2.95 ms**，约 **8.69 倍**。测量包含同步和调用开销，GPU、B、热身及重复次数见 CSV 与配置。 |
| 产物回归 | **4/4**，校验冻结 fixture 和权重 SHA256、数值记录覆盖、协议摘要及七张图。 |

G2 的完整中心差分覆盖预定 9 维控制子空间。G3 尚未执行，原因见 [失败分析](E01_failure_analysis.md)。联合场景的物理接触、协同 Actor 训练及 DreamerV3 集成均留待后续研究。

## 原始数据与图

- [单机严格等价 CSV](E01_single_agent_equivalence.csv) · [批量一致性 CSV](E01_multi_agent_consistency.csv) · [排列与 mask CSV](E01_permutation.csv)
- [群体梯度 CSV](E01_gradient_validation.csv) · [跨机器人 Jacobian CSV](E01_cross_agent_jacobian.csv) · [扩展性能 CSV](E01_scalability.csv)
- [01 单机等价](../experiments/E01/figures/01_single_agent_equivalence.png) · [02 多步误差](../experiments/E01/figures/02_multistep_prediction_error.png)
- [03 梯度余弦](../experiments/E01/figures/03_gradient_cosine_similarity.png) · [04 梯度相对误差](../experiments/E01/figures/04_gradient_relative_error.png) · [05 跨机器人 Jacobian](../experiments/E01/figures/05_cross_agent_jacobian.png)
- [06 延迟](../experiments/E01/figures/06_runtime_vs_agent_number.png) · [07 CUDA 分配](../experiments/E01/figures/07_memory_vs_agent_number.png)
- [正式运行日志](../experiments/E01/run.log) · [验收状态](../experiments/E01/status.json) · [回归测试](../experiments/E01/regression.log) · [DreamerV3 设计](DreamerV3_integration_plan.md)
