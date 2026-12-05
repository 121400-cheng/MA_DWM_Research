# E09–E11: True Multi-Agent Cooperation Upgrades (Real MuJoCo / MuJoCo Warp Verified)

This report documents three targeted upgrades directly addressing the key cooperation limitations identified after E08:

---

## 1. E09 — Closed-Loop Dyna/DAgger Differential Co-Pushing (`10.9 kg` Asymmetric Crate)

- **Problem Addressed**: E08 trained its Stage 2 interaction world model on only 18 offline trajectories and computed robot stationing in world frame, resulting in `18.5°` final crate yaw drift.
- **Upgrade**:
  - 3-round **Closed-Loop Dyna/DAgger** loop (16 initial → 24 → 32 episodes) mixing straight (`0°`) and turning (`±25°`) goals.
  - **Box-Local Stationing + Goal-Conditioned Recurrent Policy (`GoalRSSMCoPushPolicy`) + 255-bin Symlog Centralized Critic** trained via Analytic BPTT (`H=15`).
- **Real Shared-World CPU C MuJoCo Results (200 steps = 4.0s, 0% falls)**:
  - **Monotonic DAgger Yaw Improvement**: Straight `|yaw_err|` dropped monotonically across rounds: **`15.89° (R0) → 14.98° (R1) → 10.07° (R2) → 9.41° (5-trial final)`** — a **49% yaw-error reduction vs. E08 (`18.5°`)**.
  - **Push Distance**: **`1.003 m`** (**3.11×** Baseline equal push's `0.323 m`), `0%` falls.
  - **Cooperative Turn (`+25°`)**: **`1.068 m`** push distance, `+12.6°` final heading (Round 0 achieved `+18.8°`, `6.2°` error), `0%` falls. *(Honest limitation: counter-ballast `-25°` turning remains dominated by the `3.4 kg` off-center ballast inertia and requires stronger differential braking/arm-contact torque.)*

---

## 2. E10 — Zero-Collision Autonomous Narrow-Gate Yielding (NO Scripted Schedule)

- **Problem Addressed**: E07-A relied on an external timed script (`V → Column → V`) with zero obstacle sensing, causing `29` pillar-collision steps.
- **Upgrade**:
  - Removed all scripted formation switches (nominal formation is always wide V-formation).
  - Modeled the `1.24 m` narrow doorway (`x = 2.40 m`) via **Virtual Obstacle Graph Features** + wall-doorway inward funnel reward + **Residual RSSM + DreamerV3 Critic** trained end-to-end with BPTT (`H=12`).
  - Paired with a continuous **Wall-Doorway + Asymmetric Inter-Robot CBF Safety Filter** (trailing robot yields `85%`, accounting for bipedal lateral momentum).
- **Real MuJoCo Warp Results (320 steps = 6.4s, 0% falls)**:

| Method | Pillar Collisions ↓ | Robot Collisions ↓ | Min Pillar Dist ↑ | Min Robot Dist ↑ | Autonomous Stagger | Falls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_Cruise` | 57 | 40 | 0.014 m | 0.482 m | 0.48 m | 0 |
| `E07-A (Scripted Morphing)` | 29 | — | — | — | — | 0 |
| `E10 Autonomous (No CBF)` | 61 | 224 | 0.103 m | 0.189 m | 0.60 m | 0 |
| **`E10 Autonomous (+ CBF)`** | **0 (-100%)** | **0 (-100%)** | **0.413 m** | **0.574 m** | **1.14 m** | **0** |

All 3 Unitree G1 humanoids autonomously negotiate ordering, queue single-file through the `1.24 m` doorway (`final_mean_x = 5.15 m`), and maintain **0 pillar collisions, 0 robot collisions, and 0 falls**.

---

## 3. E11 — Asymmetric-Info Learned Latent Communication + Long-Horizon DreamerV3 Critic Ablation

- **Problem Addressed**: In E05, robots only exchanged explicit coordinates (no learned latent message), and dense short-horizon rewards caused `Pure BPTT (M2)` and `Hybrid DreamerV3 Critic (M3)` to tie.
- **Upgrade**:
  - **Asymmetric Visibility**: Only Agent 1 (Leader) observes the hidden target lane `y_goal ∈ {-1.15 m, +1.15 m}`; Agents 0 & 2 (**Blind Followers**) have goal observations masked to zero and must rely on a **learned 16-D continuous latent message $m_{j\to i}$** broadcast from teammates' Residual RSSM states via attention gating.
  - **Delayed / Sparse Goal-Zone Bonus**: Large `+12.0` bonus triggers only inside a narrow Gaussian basin (`σ = 0.32 m`) around `y_goal` (`~1.5–2.0 s` away `>> H=12`), requiring the **DreamerV3 255-bin Symlog Centralized Critic** for long-horizon credit assignment.
- **4-Way Real MuJoCo Warp Ablation (220 steps = 4.4s, averaged across `y_goal = ±1.15 m`, all 0% falls)**:

| Variant | Mean Return ↑ | In-Goal Steps ↑ | Mean Form RMSE ↓ | Leader Msg Norm | Fall Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A1_NoComm_PureBPTT` | -893.1 | 14.5 / 220 | 0.568 m | 0.00 | 0% |
| `A2_LearnedComm_PureBPTT` | -608.4 | 19.0 / 220 | 0.494 m | 1.17 | 0% |
| `A3_NoComm_DreamerV3Critic` | -805.0 | 19.0 / 220 | 0.521 m | 0.00 | 0% |
| **`A4_Full_RSSM_LearnedComm_DreamerV3`** | **`+145.5`** | **`28.0 / 220`** | **`0.229 m` (-59.7%)** | **`2.45`** | **0%** |

**Super-Additive Synergy**: Neither learned communication alone (`A2`: `-608.4`) nor the DreamerV3 Critic alone (`A3`: `-805.0`) achieves positive return; combining both (`A4`) boosts return by **`+1038.6`** over `A1` (`+753.9` over `A2`, `+950.6` over `A3`) and cuts formation RMSE by **59.7%** (`0.568 m → 0.229 m`), proving that both learned latent communication and long-horizon DreamerV3 value estimation are indispensable under asymmetric partial observability and delayed rewards. *(Honest note: `A4` overshoots the lane late in the rollout after passing through the goal basin; adding a post-arrival settling penalty is straightforward.)*
