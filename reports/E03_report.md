# E03 阶段报告：SuperMimic × DreamerV3 多智能体闭环残差控制原型

**结论：E03 已在 PyTorch 全栈打通“SuperMimic 解析 BPTT 物理想象 + DreamerV3 中心化 Two-Hot Symlog Critic”多智能体闭环残差控制框架，并在 100 步（2.0 秒）真实 MuJoCo Warp 留出集评估与 3-G1 同场 MuJoCo 渲染中完成验证。** 复核 **62 个冻结工件 + 62 个源项目文件 + 4 组 Git 状态** SHA256 全部一致。

---

## 一、E03 核心架构（CTDE 混合解析-价值框架）

| 模块 | 实现文件 | 关键设计 |
|---|---|---|
| 物理世界模型主干 | 复用冻结 `MultiAgentWorldModel` | 共享 914 万参数 SuperMimic `MaxCoord` 动力学，在已验证的高信噪比时域 $H=12$ 步内提供解析路径梯度 |
| 去中心化残差协同 Actor | [ma_residual_actor.py](../experiments/E03/ma_residual_actor.py) | $a_t^i = \pi_{\text{base}}(o_t^i) + \delta_\psi(o_t^i, m_t^i)$，输入 58 维局部本体+基础动作+参考拓扑图消息，近零初始化 + `0.15 rad` `tanh` 信赖域 |
| 中心化 DreamerV3 Critic | [dreamerv3_core.py](../experiments/E03/dreamerv3_core.py) | 255-bin two-hot `symlog` 分布价值头 + 排列不变 Mean/Max 图池化 + EMA 慢目标网络（$\tau=0.02$）+ 分位数 `ReturnEMA` 归一化 |
| 混合训练循环 | [train_e03.py](../experiments/E03/train_e03.py) | 每 30 轮从真实 MuJoCo Warp 在策略刷新联合经验回放；120 轮 $H=12$ 闭环可微想象，Actor 沿 $\lambda$-return（$\gamma=0.99,\lambda=0.95$）解析 BPTT 更新，Critic 用 two-hot 交叉熵更新 |

---

## 二、真实 MuJoCo Warp 留出集评估（12 组 3-G1 编队，T = 100 步 = 2.0 秒）

见 [E03_eval_summary.csv](E03_eval_summary.csv) 与 [e03_summary.json](../experiments/E03/e03_summary.json)：

| 指标 | Baseline（冻结 SuperMimic Actor） | **E03（SuperMimic × DreamerV3）** | 变化 |
|---|---:|---:|---:|
| 100 步平均团队总回报 | `-1773.71` | **`-1673.87`** | **`+99.84`** |
| 速度同步 RMSE（m/s） | `0.926` | **`0.805`** | **-13.15%** |
| 前向速度跟踪 RMSE（m/s） | `0.968` | **`0.887`** | **-8.37%** |
| 全程平均队形 RMSE（m） | `2.551` | **`2.493`** | **-2.27%** |
| 末段（最后 10 步）队形 RMSE（m） | `2.584`（持续发散） | **`2.419`**（持续收敛） | **-6.35%** |
| 姿态稳定性代价 | `0.00530` | `0.00613` | 极低（安全区间） |
| 100 步摔倒率 | `0.0%` | **`0.0%`** | **全程 0 摔倒** |
| 残差动作 RMS（rad） | `0.000` | `0.123` | 在 `0.15 rad` 信赖域内 |

- 训练过程平稳收敛（见 [e03_train_log.csv](../experiments/E03/e03_train_log.csv)）：DreamerV3 Two-Hot Critic 损失从 `5.541` 降至 `2.5` 量级，想象回报从 `-96.06` 持续上升至 `-71.96`。
- **可观察的改进点（供 E03-v2 优化）**：本轮不同步态起始帧在原始 mocap 中自带 ~2 m 初始世界 xy 偏移，因此初始队形误差本身偏大（~2.17 m）；后续只需在公共坐标系初始化时减去各机器人初始 `qpos[:2]` 零点，即可从紧凑编队（~0.2–0.3 m 扰动）起步，并延长训练步数（如 500–1000 轮）让队形收敛更彻底。

---

## 三、MuJoCo 3-G1 同场对比视频与产物

- **对比视频（MP4，25 fps，2.0 秒）**：[E03_3g1_formation_comparison.mp4](../experiments/E03/E03_3g1_formation_comparison.mp4)
- **对比动图（GIF）**：[E03_3g1_formation_comparison.gif](../experiments/E03/E03_3g1_formation_comparison.gif)
- **首尾帧对比图（PNG）**：[E03_3g1_preview_final.png](../experiments/E03/E03_3g1_preview_final.png)
- **策略与 Critic 权重**：[e03_checkpoint.pt](../experiments/E03/e03_checkpoint.pt) · **回放轨迹**：[e03_demo_rollout.pt](../experiments/E03/e03_demo_rollout.pt)
