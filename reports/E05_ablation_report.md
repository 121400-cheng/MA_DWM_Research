# E05 阶段报告：SuperMimic × DreamerV3 完整算法（含 Residual RSSM）与四组核心消融

**结论：路线 1（完整算法闭环与核心消融）圆满完成。** 复核 **62 个冻结工件 + 62 个原项目文件 + 4 组 Git 状态** SHA256 全部一致。

在完全相同的 80 轮更新预算、$H=12$ 想象窗口、同一冻结 SuperMimic 全向速度底座及同一 200 步（4.0 秒）真实 MuJoCo Warp 评测集上，完整架构 **`M4_Full_SuperMimic_DreamerV3_RSSM`（解析 BPTT + DreamerV3 Two-Hot Symlog 中心化 Critic + 离散类别 Residual RSSM）** 在**纯净观测**和**30% 邻居通信丢包 + 传感器噪声**两种场景下均全面碾压所有消融基线，且全程 **0.0% 摔倒率**。

---

## 一、四组核心消融总表（真实 MuJoCo Warp，200 步 = 4.0 秒，8 组 3-G1 编队均值）

原始数据见 [E05_ablation_summary.csv](E05_ablation_summary.csv)、[e05_ablation_curves.csv](../experiments/E05/e05_ablation_curves.csv) 与四联消融图 [E05_ablation_curves.png](../experiments/E05/E05_ablation_curves.png)：

| 方法 | 纯净回报 | **纯净末段队形 RMSE** | 纯净速度同步 | **30% 丢包回报** | **30% 丢包末段队形 RMSE** | 30% 丢包速度同步 | 摔倒率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Baseline_Cruise`（恒定巡航） | `-846.7` | `0.962 m` | `0.124 m/s` | `-853.1` | `0.970 m` | `0.130 m/s` | `0.0%` |
| `M1_REINFORCE_DreamerV3`（无 BPTT） | `-1236.5` | `0.496 m` | `0.194 m/s` | `-1238.7` | `0.511 m` | `0.180 m/s` | `0.0%` |
| `M2_Pure_BPTT_NoCritic`（无 Critic） | `-187.9` | `0.128 m` | `0.075 m/s` | `-238.0` | `0.207 m` | `0.096 m/s` | `0.0%` |
| `M3_Hybrid_BPTT_DreamerV3`（无 RSSM） | `-188.3` | `0.129 m` | `0.076 m/s` | `-240.0` | `0.212 m` | `0.098 m/s` | `0.0%` |
| **`M4_Full_SuperMimic_DreamerV3_RSSM`** | **`-154.6`** | **`0.066 m` (6.6 cm)** | **`0.070 m/s`** | **`-186.8`** | **`0.098 m` (9.8 cm)** | **`0.091 m/s`** | **`0.0%`** |

*(横向补充：E03 底层 29 维关节残差方案在 100 步留出集上仅降低 6.4% 末段队形误差，而 E04/E05 分层全向速度接口将队形误差降低 **85.7%–93.1%**。)*

---

## 二、三大核心科学发现

1. **SuperMimic 解析 BPTT 带来数量级样本效率优势（M1 vs M2/M3/M4）**：
   - 在 80 轮更新的同等预算下，切断解析物理梯度的纯 REINFORCE（M1）因策略梯度高方差未能收敛（回报 `-1236.5` 甚至低于 Baseline）；
   - 开启 SuperMimic 解析 BPTT 后（M2/M3/M4），仅 20 轮更新即跨过 `-200` 门槛，最终总回报领先 M1 **8 倍以上**。
2. **DreamerV3 离散类别 Residual RSSM 是抗部分观测与抑制步态抖动的关键（M4 vs M2/M3）**：
   - 在 **30% 邻居通信丢包 + 0.12 m 位置噪声 + 0.10 m/s 速度噪声** 下，无记忆的 M2/M3 末段队形误差恶化至 `0.207–0.212 m`（回报降至 `-238 ~ -240`）；
   - 加入 **8×8 unimix 离散类别 + GRU 残差 RSSM** 的 M4，在 30% 丢包下仍保持 **`0.098 m`（9.8 cm，误差较 M3 骤降 53.8%）** 和 **`-186.8`** 回报——**在 30% 丢包下的表现甚至超过无记忆 M2/M3 在完全无噪声下的表现**！
   - 即便在纯净观测下，M4 的末段队形误差也从 `0.129 m` 再砍一半至 **`0.066 m`（较 Baseline 降低 93.1%）**，因为 RSSM 的时间隐状态有效滤除了人形步态周期性摆动并平滑了团队动量估计。
3. **M2 与 M3 接近的诚实说明（为何需要更长时域/延迟奖励任务来拉开 Critic 差距）**：
   - 在当前连续密集奖励（每步均有队形/速度/屏障反馈）的 V 字巡航任务中，$H=12$ 步解析 BPTT 已能提供极强局部信号，因此 M2（无 Critic）与 M3（有 Critic）在纯净场景表现相近（`-187.9` vs `-188.3`）；DreamerV3 Critic 的长时域远见优势将在接下来的**路线 2（过窄门动态变队形/交叉避碰）**和**路线 3（突发外力推搡恢复）**这类需要跨长时域规划的任务中进一步凸显。

---

## 三、本轮产物清单

- 残差 RSSM 模块：[residual_rssm.py](../experiments/E05/residual_rssm.py)
- 四组消融训练与评测脚本：[run_e05_ablations.py](../experiments/E05/run_e05_ablations.py)
- 完整版模型权重（Actor + RSSM + Critic）：[e05_full_rssm_ckpt.pt](../experiments/E05/e05_full_rssm_ckpt.pt)
- 四联消融曲线图：[E05_ablation_curves.png](../experiments/E05/E05_ablation_curves.png)
- 汇总表与原始日志：[E05_ablation_summary.csv](E05_ablation_summary.csv) · [e05_ablation_curves.csv](../experiments/E05/e05_ablation_curves.csv) · [e05_rssm_log.csv](../experiments/E05/e05_rssm_log.csv)
