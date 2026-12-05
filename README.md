# MA-DWM: Multi-Agent Humanoid World Model & Cooperative Control (SuperMimic × DreamerV3)

[![Unitree G1](https://img.shields.io/badge/Robot-Unitree%20G1%20(29--DoF)-blue)]()
[![Simulator](https://img.shields.io/badge/Physics-MuJoCo%20%2F%20MuJoCo%20Warp-green)]()
[![Experiments](https://img.shields.io/badge/Verified-E00%E2%80%93E11%20Real%20Sim-orange)]()

> **Bridging pretrained single-humanoid dynamics world models ([SuperMimic](https://github.com/NVlabs/SuperMimic)) with DreamerV3-style latent imagination (Residual RSSM + 255-bin Symlog Centralized Graph Critic) for zero-shot scalable multi-humanoid cooperative control and shared-physics contact interaction.**

---

## Highlights & Visual Demos

All rollouts below are executed in **real MuJoCo / MuJoCo Warp physics** (not open-loop imagination) with **0% falls** across E04–E08.

| Task | Visual Rollout (Real MuJoCo / Warp) | Key Quantitative Result |
| :--- | :---: | :--- |
| **E04: 3-G1 Hierarchical Velocity Formation** | ![E04 3-G1 Formation](assets/gifs/E04_3g1_velocity_formation.gif) | Final Formation RMSE `0.965 m → 0.138 m` (**-85.7%**), Vel Sync `-42.2%`, **0% falls** |
| **E06: Zero-Shot `-130 N` Leader Push Recovery** | ![E06 Push Recovery](assets/gifs/E06_3g1_push_recovery.gif) | Final Recovered RMSE `0.490 m → 0.030 m` (**-93.9%**), teammates slow to `0.517 m/s` to wait, **0% falls** |
| **E07-A: Zero-Shot `1.24 m` Narrow-Gate Morphing** | ![E07A Narrow Gate](assets/gifs/E07A_3g1_narrow_gate.gif) | V → Single-File → V online morphing; gate RMSE **-47%**, pillar contacts `52 → 29` (**-44%**), **0 falls** |
| **E07-B: Zero-Shot $N=3 \to 6$ Scalability** | ![E07B 6-G1 Scale](assets/gifs/E07B_6g1_zero_shot_scale.gif) | Frozen 3-G1 policy deployed to **6-G1 Double Chevron**: Final RMSE **`0.046 m` (-95.3%)**, **0/6 falls** |
| **E08: Stage 2 Shared-Physics 2-G1 Heavy Box Pushing** | ![E08 2-G1 Box](assets/gifs/E08_2g1_shared_box_pushing.gif) | Single `MjData` 10.9 kg asymmetric crate (12–15 contacts); 15-step WM robot pos error **-80.5%**, real push distance **`2.79×`**, **0% falls** |
| **E09: Closed-Loop Dyna/DAgger Differential Co-Pushing** | ![E09 DAgger Co-Push](assets/gifs/E09_2g1_dagger_copush.gif) | 3-round DAgger + box-local stationing: push **`1.003 m` (3.11× Baseline)**, yaw error cut **-49% vs E08 (`18.5° → 9.41°`)**, `+25°` cooperative turn, **0% falls** |
| **E10: Autonomous 0-Collision Narrow-Gate Yielding** | ![E10 Autonomous Gate](assets/gifs/E10_autonomous_narrow_gate.gif) | **NO scripted formation switch!** Virtual-obstacle graph + Residual RSSM + Wall-Doorway CBF: pillar collisions **`57/29 → 0` (-100%)**, robot collisions **`40 → 0`**, stagger **`1.14 m`**, **0 falls** |
| **E11: Asymmetric-Info Learned 16D Comm + DreamerV3 Critic** | ![E11 Learned Comm](assets/gifs/E11_asymmetric_learned_comm.gif) | Blind followers infer hidden lane from Leader's learned 16-D RSSM message: Return **`-893.1 → +145.5` (+1038.6)**, Form RMSE **-59.7%**, **0% falls** |

*(Full-resolution `.mp4` videos are available under [`assets/videos/`](assets/videos/).)*

---

## System Architecture

```mermaid
flowchart LR
    subgraph Env["Real Physics (MuJoCo / MuJoCo Warp)"]
        S["N × Unitree G1 States (+ Shared Object in Stage 2)"]
    end

    subgraph Comm["SE(2) Local Relative Graph + Partial Observability"]
        G["Body-Frame Relative Offsets & Neighbor Velocities (30% Dropout + Noise)"]
    end

    subgraph HighLevel["DreamerV3-Style Multi-Agent Brain (Trainable)"]
        RSSM["Residual RSSM\n(GRU h_t + Stochastic z_t, Free-Bits KL)"]
        Actor["Shared-Weight High-Level Actor\nu_i = [vx, vy, wz]"]
        Critic["255-Bin Symlog Two-Hot\nCentralized Graph Critic + ReturnEMA"]
    end

    subgraph LowLevel["Frozen SuperMimic Priors (Differentiable)"]
        VelActor["Frozen Omnidirectional Velocity Actor\n(29-DoF Joint Targets)"]
        WM["Frozen Single-Agent Dynamics WM\n(+ Stage 2 Residual Graph Interaction WM in E08)"]
    end

    S --> G --> RSSM
    RSSM --> Actor --> VelActor --> WM
    WM -->|"Analytic BPTT Imagination (H=12)"| Critic
    Critic -->|"Lambda-Return + Analytic Gradients"| Actor
    VelActor -->|"Real Execution"| Env
```

### Core Design Choices
1. **Hierarchical Differentiable Interface (E03 → E04)**: Joint-level residuals (`29-DoF`) either suffer from world-model exploitation (`trust_inf = 0.22 rad → 20% falls`) or fight the frozen mocap tracker (`0.12 rad → -6.35%` RMSE). Switching to body-frame 3D velocity commands `[vx, vy, wz]` through a frozen omnidirectional velocity actor unlocks `-85.7%` RMSE with `0%` falls.
2. **Analytic BPTT + Residual RSSM + DreamerV3 Critic (E05)**: Coupling analytic gradients through the world model with a Residual RSSM (gracefully falling back to latent prior under packet loss) and a 255-bin symlog centralized graph critic yields strong sample efficiency and partial-observability robustness.
3. **Permutation-Invariant SE(2) Graph Sharing (E06–E07)**: Agent-wise weight sharing in local heading frames enables zero-shot deployment from $N=3$ to $N=6$ humanoids and emergent leader-wait recovery under `-130 N` external impulses.
4. **Stage 2 Shared-Physics Contact Interaction (E08)**: Overlays a learned multi-agent-to-object graph interaction residual world model on top of frozen single-humanoid dynamics inside a single CPU C MuJoCo `MjData` with 12–15 concurrent robot-box contacts.

---

## Core Ablation Study (E05)

4-way ablation (80 policy updates, imagination horizon $H=12$, evaluated over 200 real MuJoCo Warp steps under **Clean** vs. **Partial Observability: 30% comm-dropout + 0.12 m pos / 0.10 m/s vel noise**):

![E05 Ablation Curves](assets/figures/E05_ablation_curves.png)

| Variant | Clean Return ↑ | Clean Final RMSE ↓ | PO (30% Drop + Noise) Return ↑ | PO Final RMSE ↓ | Fall Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Baseline_Cruise` | -846.7 | 0.962 m | -853.1 | 0.970 m | 0% |
| `M1_REINFORCE_DreamerV3` (No BPTT) | -1236.5 | 0.496 m | -1238.7 | 0.511 m | 0% |
| `M2_Pure_BPTT_NoCritic` | -187.9 | 0.128 m | -238.0 | 0.207 m | 0% |
| `M3_Hybrid_BPTT_DreamerV3` (No RSSM) | -188.3 | 0.129 m | -240.0 | 0.212 m | 0% |
| **`M4_Full_SuperMimic_DreamerV3_RSSM`** | **-154.6** | **0.066 m (-93.1%)** | **-186.8** | **0.098 m (-53.8% vs M3)** | **0%** |

> **Honest Note on M2 vs. M3**: On this dense-reward, short-horizon ($H=12$) formation task, analytic BPTT already captures most immediate shaping gradients, so adding the 255-bin symlog critic alone yields similar scores to pure BPTT; the major leap comes from **Residual RSSM (`M4`)**, which cuts partially-observable error by **53.8%** and halves clean steady-state error (`0.129 m → 0.066 m`).

---

## Complete Research Progression (E00–E08)

| Stage | Focus | Key Verified Result (Real MuJoCo / Warp) | Report |
| :--- | :--- | :--- | :--- |
| **E00–E01** | Single-G1 Freeze + Shared `MultiAgentWorldModel` | 62 frozen SHA256 artifacts; internal G1/G2 gradient cosine `0.9999955` | [reports/](reports/) |
| **E02-A / E02R** | FP32 GPU Replay Diagnostics & Gradient Transfer | Pinpointed Step 1 Substep 3 `qfrc_constraint = 1.907e-6` FP32 floor; SNR gate (`118–43,683`); fixed-topology reward (45/45 grad checks); **100% (12/12) sign agreement**, **88–91%** WM→Sim transfer | [E02R_final_report.md](reports/E02R_final_report.md) |
| **E03 / E03-v2** | Joint-Level Residual Control + DreamerV3 Core | `trust_inf=0.22` → 20% falls (WM exploitation); `0.12` → 0% falls but only `-6.35%` RMSE due to mocap fighting | [E03_report.md](reports/E03_report.md) |
| **E04** | Hierarchical Omnidirectional Velocity Interface | Return `-848.7 → -192.8`, Final RMSE **`0.965 → 0.138 m` (-85.7%)**, 0% falls | [E04_report.md](reports/E04_report.md) |
| **E05** | Residual RSSM + 4-Way Core Ablation | Clean RMSE **`0.066 m` (-93.1%)**, PO RMSE **`0.098 m` (-53.8% vs M3)**, 0% falls | [E05_ablation_report.md](reports/E05_ablation_report.md) |
| **E06** | Zero-Shot `-130 N` Leader Impulse Recovery | Recovered RMSE **`0.030 m` (-93.9%)**, `min_dist = 1.022 m`, 0% falls | [E06_E07_robustness_generalization.md](reports/E06_E07_robustness_generalization.md) |
| **E07-A / B** | Zero-Shot Narrow Gate & $N=3 \to 6$ Scale | Gate contacts **-44%** (0 falls); 6-G1 RMSE **`0.046 m` (-95.3%)** (0/6 falls) | [E06_E07_robustness_generalization.md](reports/E06_E07_robustness_generalization.md) |
| **E08** | Stage 2 Shared-Physics 2-G1 + 10.9 kg Crate | 15-step WM error: robot pos **-80.5%**, vel **-77.3%**, box pos **-35.7%**, yaw **-22.7%**; real push **`2.79×`**, 0% falls | [E08_stage2_interaction_report.md](reports/E08_stage2_interaction_report.md) |
| **E09** | Closed-Loop Dyna/DAgger Differential Co-Pushing | 3-round DAgger: push **`1.003 m` (3.11×)**, yaw error **`18.5° → 9.41°` (-49% vs E08)**, cooperative `+25°` turn, **0% falls** | [E09_E11_cooperation_upgrades.md](reports/E09_E11_cooperation_upgrades.md) |
| **E10** | Autonomous 0-Collision Narrow-Gate Yielding (+CBF) | Removed scripted morphing; Virtual-Obstacle Graph + RSSM + CBF: **`0` pillar collisions (-100%)**, **`0` robot collisions**, stagger **`1.14 m`**, **0 falls** | [E09_E11_cooperation_upgrades.md](reports/E09_E11_cooperation_upgrades.md) |
| **E11** | Asymmetric-Info Learned 16D Comm + DreamerV3 Critic | Blind followers + sparse goal ablation: **`A4` (`+145.5`)** crushes `NoComm` (`-893.1`), `Comm-Only` (`-608.4`), `Critic-Only` (`-805.0`); Form RMSE **`-59.7%`**, **0% falls** | [E09_E11_cooperation_upgrades.md](reports/E09_E11_cooperation_upgrades.md) |

---

## Repository Structure

```text
MA_DWM_Research_GitHub/
├── adapters/                  # SuperMimic G1 & world-model adapter layer
├── assets/
│   ├── figures/               # Diagnostic plots, ablation curves, and multi-frame previews
│   ├── gifs/                  # Web-optimized inline GIFs (< 4 MB each)
│   └── videos/                # Full-resolution MP4 rollouts (E04, E06, E07A, E07B, E08)
├── configs/                   # Experiment configuration files
├── evaluation/                # Trajectory replay, metrics, and consistency checks
├── experiments/
│   ├── E00/ .. E02_A/         # Baseline freeze & GPU replay diagnostics
│   ├── E02R/                  # Substep solver sweep, revised reward, SNR & transfer tests
│   ├── E03/ & E03_v2/         # PyTorch DreamerV3 primitives & joint-residual control
│   ├── E04/                   # Hierarchical velocity-command multi-agent control
│   ├── E05/                   # Residual RSSM & 4-way ablation suite
│   ├── E06/                   # Zero-shot external push recovery
│   ├── E07/                   # Zero-shot narrow-gate morphing & N=3->6 scalability
│   └── E08/                   # Stage 2 single-world 2-G1 + heavy crate interaction WM
├── models/                    # Shared MultiAgentWorldModel & GraphInteractionModel
├── reports/                   # Detailed markdown reports & CSV summary tables (E02R–E08)
├── tests/                     # Unit & gradient consistency tests
├── run_e00.py                 # Stage 0 single-agent verification entrypoint
└── run_e01.py                 # Stage 1 multi-agent world model verification entrypoint
```

---

## Reproduction Notes

1. **External Pretrained Weights**: Pretrained SuperMimic Unitree G1 checkpoints (`world_model.pt`, `actor_rl_vel.pt`) and local `.pt` training checkpoints are intentionally excluded from this repository via `.gitignore`. To re-run training or simulation scripts, install the [SuperMimic](https://github.com/NVlabs/SuperMimic) environment (PyTorch + MuJoCo / MuJoCo Warp) and point the checkpoint paths in `configs/` or the corresponding `experiments/E*/` scripts to your local SuperMimic weights.
2. **Running Key Experiments**:
   ```bash
   # E05: 4-way core ablation (Clean & Partial Observability)
   python experiments/E05/run_e05_ablations.py

   # E06: Zero-shot -130 N external push recovery
   python experiments/E06/run_e06_push_recovery.py

   # E07: Zero-shot narrow gate (E07-A) & N=3->6 scalability (E07-B)
   python experiments/E07/run_e07_generalization.py

   # E08: Stage 2 shared-world 2-G1 heavy box interaction world model
   python experiments/E08/run_e08_stage2_interaction.py
   ```

---

## License & Acknowledgments

Built upon the [SuperMimic](https://github.com/NVlabs/SuperMimic) Unitree G1 dynamics world model and inspired by [DreamerV3](https://danijar.com/project/dreamerv3/) (symlog two-hot distributional critic, ReturnEMA, and free-bits RSSM).
