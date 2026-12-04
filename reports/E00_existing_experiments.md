# E00 现有实验与冻结选择

使用 /home/zhu/supermimic_ws/supermimic/logs/SuperMimic-MaxCoord-G1/2026-11-24_21-31-13 的单走路 checkpoint。原始训练记录位于 /home/zhu/supermimic_ws/supermimic/wandb/offline-run-20261124_213113-lphhjuyz。记录显示 512 并行环境，WM batch 512、10 批、窗口 8，policy batch 512、时域 32，replay ratio 32，history 10，motion slot 1.0。运行循环配置为 6001 次，最后一次保存对应索引 6000。E00 使用八个固定的评估起点，原 checkpoint 与原算法，关闭仿真 actor observation corruption 以控制测量，原想象传感器噪声以固定 seed 重放。

| 证据 | 内容 |
|---|---|
| D:/supermimic/results/prediction.json、prediction.csv | 原单走路检查点的 12 段直走与 12 段转向同动作序列对照。第 32 步全身位置误差约 4.67 cm、3.90 cm。 |
| D:/supermimic/results/five-skills-eval.json 与 WSL 的 2026-11-26_08-42-39 | 五动作检查点存在。已有评估为每条 1000 帧，起身回报 0.7841、误差 5.71 cm，走路 0.9653、2.86 cm。该覆盖范围为既有脚本选出的窗口。 |
| D:/supermimic/results/velocity-{original,trained,rl,joint}/velocity.json | 保存速度分支的既有仿真评估数据。日志和模型分支来自原项目的扩展脚本。 |
| D:/supermimic/results/sim2sim、loco4d、locomanip、sim2real_opt2、blind_terrain_opt3 | 保留既有应力测试和扩展报告，相关现有支线没有在 E00 重新执行。 |
| D:/supermimic 的 Git 状态，/home/zhu/supermimic_ws/supermimic 的 Git 状态 | Windows 研究层与 WSL 运行源是两份不同检出记录，分别见来源映射。盲地形脚本与其未跟踪产物留在原项目。 |

[冻结结果及精度](../experiments/E00/summary.json) · [来源映射](../source_audit/provenance.json)
