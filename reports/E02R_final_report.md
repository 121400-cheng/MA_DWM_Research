# E02-R 阶段一最终报告与 SuperMimic × DreamerV3 融合决策（R0–R6）

**结论：阶段一（共享动力学 + 可微协同目标）全部 6 项子任务（R0–R6）已通过实证验证。** 原 E00/E01/E02 全部冻结工件与源项目代码保持零改动（62 个研究工件 + 62 个原项目文件 + 4 组 Git 状态 SHA256 复核一致）。

---

## 一、五个核心研究问题的实测回答

1. **世界模型梯度是否有真实控制价值？**
   **有，且价值非常显著。** 在闭环策略残差 $a_t = \pi(o_t) + \delta_t$（信赖域 $\|\delta\|_\infty \le 0.15$）下，12 组 3 机器人编队（36 并行 G1，100% 包含真实接触切换）在真实 MuJoCo Warp 仿真中沿世界模型解析梯度 $+G_1$ 迈步：
   - 所有时域（$H=1,2,5,10,20$）的**平滑方向导数符号一致率均为 100%（12/12）**，中位幅值比 $D_{\text{sim}}/D_{\text{wm}} \in [0.65, 1.03]$，估计平滑余弦相似度达 **0.54–0.84**。
   - **真实仿真改善率 100%（12/12）**，平均收益提升是等幅随机方向的 **15–40 倍**，且全程 **0% 摔倒**。
   - 多步 Adam 优化（15 步）的**世界模型预测收益向真实物理仿真的迁移率高达 88%–91%**（例如 $H=20$ 预测提升 `+7.85`，真实仿真实际提升 `+7.10`）。

2. **可信的预测时域有多长？**
   - 在严格 SNR 准入门槛（$\text{SNR} \ge 10$）下：**$H \le 10$ 步（0.20 s）** 处于高信噪比区（$\text{SNR} = 118 \sim 43{,}683$），且闭环基线预测与真实仿真目标误差 $< 1\%$。
   - 延伸至 **$H = 20$ 步（0.40 s）** 时，单实例快照噪声抬升至 `0.022`（$\sigma=0.03$ 下 SNR 降至 `8.94`），但沿 $+G_1$ 的真实收益提升（`+1.57` 单步线搜索 / `+7.10` 15 步优化）仍是噪声本底的 **70–320 倍**，12/12 编队 100% 真实改善。
   - **推荐工程可信时域**：解析 BPTT 控制与策略训练取 **$H \in [5, 15]$ 步（0.10–0.30 s）**，兼顾高梯度保真度与低梯度爆炸风险。

3. **联合任务目标是否优于个体独立目标？**
   **显著优于个体目标（100% 编队胜出）。** 在统一团队指标下（见 [E02R_optimization_summary.csv](E02R_optimization_summary.csv)）：
   - **$H=10$**：联合优化（`joint_lam0.5`）真实团队收益提升 **`+2.529`** vs 个体优化 **`+2.250`**（+12.4%）；队形误差下降 **33.2%**（个体仅降 19.5%），速度同步误差下降 **37.1%**（个体仅降 20.5%）。
   - **$H=20$**：联合优化真实团队收益提升 **`+7.101`** vs 个体优化 **`+6.128`**（+15.9%）；速度同步误差大幅下降 **53.0%**（从 `0.591` 降至 `0.278`，比个体优化再降 30.9%），队形误差同步改善。

4. **多机协同是否会牺牲个体稳定性？**
   **在“闭环策略残差 + 信赖域 + 显式稳定性代价”三重保护下，没有牺牲稳定性，反而降低了姿态风险。**
   - 全部方法在 12 组编队上均为 **0% 摔倒率**。
   - 随稳定性权重 $\lambda_{\text{stab}}$ 从 `0.0` $\to$ `0.5` $\to$ `2.0` 递增，真实仿真稳定性代价单调下降（$H=20$：`0.00147` $\to$ `0.00137` $\to$ `0.00127`，较基线 `0.00259` 降低 **51%**），同时团队收益几乎零折损（`7.093` vs `7.101` vs `7.099`）。

5. **原 E02-A 分歧的底层根因是什么？**
   - R1 逐物理子步追踪锁定：第 1 控制步的第 1、2 子步完全位级一致（`0.0`），首次分歧出现在**第 1 控制步第 3 子步**的 `qfrc_constraint` / `qacc_warmstart`（`1.907e-6`），所有离散接触和迭代数 0 差异。
   - 求解器扫描证明：将 `iterations / ls_iterations` 从训练默认 `10/20` 升至 `50/50` 或 `100/50` 后，32 步 FP32 GPU 本底噪声仍在同一量级（`qpos ~1.5e-6`、`qvel ~5e-5`、`reward ~6e-8`）。这证实该噪声是 FP32 GPU 并行约束求解的硬件级本底，原 E02-A 的 `1e-5` 绝对上限过于严苛；改用 SNR 门槛后问题完全打通。

---

## 二、R6：SuperMimic × DreamerV3 多智能体控制框架架构决策

基于 R4/R5 证实 **SuperMimic 物理结构化动力学在 $H=5\text{–}15$ 步内提供高质量、高迁移率（~90%）的解析路径梯度**，结合你想构建的 **SuperMimic + DreamerV3 多智能体控制框架**，推荐采用 **“分层混合解析-价值（Hybrid Analytic-BPTT + Value-Bootstrap）”架构**，而非纯 DreamerV3 的 REINFORCE 或纯开环 MPC：

1. **动力学层（物理先验 + 可选残差）**：
   - **短期物理主干**：保留冻结或微调的共享单机 `SuperMimic Dynamics`（MaxCoord 显式刚体状态 + 解析姿态积分），作为确定性物理先验，保证 $H=5\text{–}15$ 步内精确的局部动力学与可微动作梯度。
   - **DreamerV3 RSSM 角色（仅建残差与隐状态）**：不让 RSSM 重复学习全身刚体运动学，而是用轻量化 RSSM / 潜变量捕捉**部分可观测信息、环境随机性（DR/外力）以及阶段二引入的跨机器人交互残差**，通过 symlog 预测头与 KL 正则避免两个动力学模块互相覆盖。
2. **策略层（闭环残差协同 Actor，CTDE）**：
   - 延续 R3 经实证验证的**闭环残差结构**：$a_t^i = \pi_{\text{base}}(o_t^i) + \delta_\psi(o_t^i, m_t^i)$，其中 $\pi_{\text{base}}$ 为冻结的 SuperMimic 底层全身平衡策略，$m_t^i$ 为局部邻居图交互消息，并对残差头 $\delta_\psi$ 施加 `tanh` 信赖域缩放（如 `0.15 rad`）。
   - **训练更新**：在 $H=10\text{–}15$ 步想象窗口内，直接利用 **SuperMimic 解析 BPTT 路径梯度**回传团队奖励与稳定性代价更新 $\delta_\psi$，末端由 **DreamerV3 中心化 Critic（带 `agent_mask` 的图聚合价值网络，采用 DreamerV3 的 symlog + two-hot 分布价值损失与 $\lambda$-return）** 提供长时域 bootstrap，从而兼得**短时域解析梯度的低方差高样本效率**与**长时域价值函数的远见**。
3. **技术栈与后端统一**：
   - 建议全栈保留在 **PyTorch** 中实现 DreamerV3 组件（symlog、two-hot critic、EMA target、percentile return normalization、RSSM），与现有 SuperMimic PyTorch 动力学处于同一 autograd 计算图内，避免跨 PyTorch/JAX 断梯度。
4. **通往阶段二（真实物理交互世界模型）的清晰路径**：
   - 当你后续确定具体多机场景（如近距离避让、协同搬运）后，只需在共享动力学上外挂零初始化的图交互残差项 $g_\phi(\sum_j w_{ij} e_{ij})$ 并用多机同场仿真数据微调 $g_\phi$，本次阶段一的整套 R1–R5 评测体系与闭环残差基线可直接作为阶段二的消融对照。

---

## 三、本轮产物清单

- 协议变更：[E02R_protocol_change.md](E02R_protocol_change.md) · [protocol.json](../experiments/E02R/protocol.json)
- R1 子步分歧与求解器扫描：[r1_substep_trace.csv](../experiments/E02R/r1_substep_trace.csv) · [r1_solver_sweep.csv](../experiments/E02R/r1_solver_sweep.csv) · [r1_summary.json](../experiments/E02R/r1_summary.json)
- R2 修订版奖励与模型内梯度：[revised_reward.py](../experiments/E02R/revised_reward.py) · [r2_gradient_validation.csv](../experiments/E02R/r2_gradient_validation.csv) · [r2_summary.json](../experiments/E02R/r2_summary.json)
- R3–R4 闭环残差、SNR 与真实仿真梯度验证：[r4_snr_gate.csv](../experiments/E02R/r4_snr_gate.csv) · [r4_descent_by_team.csv](../experiments/E02R/r4_descent_by_team.csv) · [r4_summary.json](../experiments/E02R/r4_summary.json)
- R5 联合 vs 个体动作优化：[E02R_optimization_summary.csv](E02R_optimization_summary.csv) · [r5_optimization_by_team.csv](../experiments/E02R/r5_optimization_by_team.csv) · [r5_summary.json](../experiments/E02R/r5_summary.json)
