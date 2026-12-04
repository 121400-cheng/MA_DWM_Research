# E04 阶段报告：分层速度指令协同控制（SuperMimic 全向速度底座 × DreamerV3 中心化 Critic）

**结论：将多智能体协同控制接口从“29 维底层关节残差（E03）”升级为“3 维高层全向速度指令 $[v_x, v_y, \omega_z]$（E04）”后，实现了突破性的编队汇聚与防碰撞协同效果。** 复核 **62 个冻结工件 + 62 个原项目文件 + 4 组 Git 状态** SHA256 全部一致。

---

## 一、核心架构（端到端可微分层 CTDE）

$$\pi_\psi^{\text{hi}}(o_t^i, m_t^i) \xrightarrow{\text{3D } [v_x, v_y, \omega_z]} \text{冻结 SuperMimic 全向速度底座} \xrightarrow{\text{29D 关节}} \text{冻结 SuperMimic 动力学} \xrightarrow{s_{t+1}} \text{协同收益} + V_{\bar\phi}^{\text{DreamerV3}}$$

- **SE(2) 局部航向坐标系图特征**：将队形偏移、邻居相对速度与防碰撞排斥向量旋转到各机器人自身偏航角坐标系下（19 维特征），实现平移、旋转与智能体排列等变。
- **全链可微解析 BPTT（$H=12$）+ DreamerV3 Two-Hot Symlog 中心化 Critic**：梯度直接穿过冻结的 `RLVelocityMultiEncoderAE` 与 `Dynamics` 更新去中心化高层策略，末端由 DreamerV3 255-bin two-hot 中心化图 Critic 提供 $\lambda$-return bootstrap。
- **物理安全与零摔倒**：高层指令限定在底座安全区间内（$v_x \in [0.15, 1.25]\text{ m/s}$，$v_y \in [-0.40, 0.40]\text{ m/s}$，$\omega_z \in [-0.60, 0.60]\text{ rad/s}$），彻底避免与底层平衡控制器对抗。

---

## 二、真实 MuJoCo Warp 200 步（4.0 秒）留出集实测对比

见 [E04_eval_summary.csv](E04_eval_summary.csv) 与 [e04_summary.json](../experiments/E04/e04_summary.json)：

| 指标（8 组 3-G1 编队均值，T = 4.0 s） | Baseline（恒定巡航 `[0.70, 0, 0]`） | **E04（分层 SuperMimic × DreamerV3）** | 变化 |
|---|---:|---:|---:|
| 200 步团队总回报 | `-848.73` | **`-192.79`** | **`+655.94`（代价降 77.3%）** |
| 初始队形 RMSE（m） | `0.728` | `0.727` | 相同大幅打散起点 |
| 全程平均队形 RMSE（m） | `0.829`（持续发散） | **`0.346`** | **-58.2%** |
| **末段（最后 20 步）队形 RMSE（m）** | `0.965` | **`0.138`** | **-85.7%** |
| **末段速度同步 RMSE（m/s）** | `0.132` | **`0.076`** | **-42.2%** |
| 末段最小机间距离（m） | `0.773`（进入红线预警） | **`1.032`**（精准贴合理想间距） | **+0.259 m** |
| 200 步摔倒率 | `0.0%` | **`0.0%`** | **全程 0 摔倒** |

---

## 三、4.0 秒 MuJoCo 3-G1 同场对比视频与产物

- **对比视频（MP4，25 fps，4.0 秒）**：[E04_3g1_hierarchical_formation.mp4](../experiments/E04/E04_3g1_hierarchical_formation.mp4)
- **对比动图（GIF）**：[E04_3g1_hierarchical_formation.gif](../experiments/E04/E04_3g1_hierarchical_formation.gif)
- **三时刻对比预览图（t=0 / 2.0 / 4.0s）**：[E04_3g1_preview.png](../experiments/E04/E04_3g1_preview.png)
- **模型权重与回放轨迹**：[e04_checkpoint.pt](../experiments/E04/e04_checkpoint.pt) · [e04_demo_rollout.pt](../experiments/E04/e04_demo_rollout.pt)
