# E02-A 仿真状态与可重放性审计

E02 使用冻结 SuperMimic G1 的 WSL MuJoCo Warp 运行时。原训练和评估权重不重写。E00/E01 清单和前后验证见 [冻结清单](../experiments/E02_A/freeze_manifest.json)。原路径根为 /home/zhu/supermimic_ws；Warp 源位于其 supermimic/.venv/lib/python3.13/site-packages/mujoco_warp/_src。

| 审计项 | 实际接口与本次处理 |
|---|---|
| qpos、qvel、act、ctrl、time | Warp `types.py` 的 `Data` 为逐 world 数组。 `io.py:3072` 的 `reset_data` 清零或恢复默认值。记录非零宽度字段。参考 qpos/qvel 用 mjlab 原方法写入。 |
| warm-start、外力、执行器 | Warp `Data.qacc_warmstart`、`qfrc_applied`、`xfrc_applied`，及非空 `act_dot` 进入重放记录。GPU `Simulation.reset` 调用 Warp reset，随后通过相同的控制前缀重算 solver warm-start。 |
| 接触、约束、GPU | Warp `types.py:2361` 的 Contact 定义包括距离、margin、世界 ID、碰撞几何对和约束地址。记录 dist < includemargin 的顺序无关几何摘要（计数和两个整数矩）、nefc 与 solver_niter。矩摘要不等同于逐点接触力、法向或缓存快照。使用实际安装的 Warp 版本，同一批大小、设备与场景。 |
| 控制器及观测历史 | `mjlab_research/src/mjlab/managers/action_manager.py:140,152` 重置和推进 action、prev_action、prev_prev_action。 `mjlab_research/src/mjlab/envs/manager_based_rl_env.py:359,581` 重置观测与相关 manager；actor 历史在产生动作带时按原 proprio 路径重建。后续循环回放同一固定动作带。 |
| 参考相位 | `mjlab_research/src/mjlab/tasks/tracking/mdp/commands.py:446,539,751` 提供原始参考状态写入、帧设置和标量重置入口；批量复用同样两步。原生参考边界分支及相位跳转保留。 |
| RNG、环境计数器 | `ManagerBasedRlEnv.reset(seed=...)` 经原 seed API 重新设置流程，保留同一环境初始化的 startup DR；重新初始化显式计数器并验证 episode length、相位、结局及控制历史。随机性控制依赖固定初始化和完整前缀。 |

考察三种恢复路线：

1. 完整快照。Warp 原生代码公开了 reset 和内部状态数组。逐个写 qpos/qvel 不会恢复原生 manager、求解器、机械约束和随机状态的全部组合。本阶段的快照是供比较的观测数据。
2. 冷起点到目标时刻的确定性重放。使用真实 G1 环境，固定参考起点与 6 步控制前缀，持久化动作带。比较 1/2/5/10/20/32 步，从多个接触相位和参考边界重放；在独立预检后锁定量化阈值。
3. 参考后端。CPU MuJoCo 的状态序列化资料用于理解 API，同一模型在 CPU 和 Warp 上的状态转移需要单独校验，本阶段使用 Warp 的真实轨迹。

[MuJoCo Warp 官方文档](https://mujoco.readthedocs.io/en/latest/mjwarp/) · [MuJoCo 状态与可复现性文档](https://mujoco.readthedocs.io/en/latest/computation/index.html)
