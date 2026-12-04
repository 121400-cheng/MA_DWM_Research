"""Plot E05 4-way ablation learning curves, Clean vs Partial-Observability bars, and RSSM loss."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    curves = list(csv.DictReader((HERE / "e05_ablation_curves.csv").open()))
    summary = json.loads((HERE / "e05_summary.json").read_text())["final_table"]
    rssm_rows = list(csv.DictReader((HERE / "e05_rssm_log.csv").open()))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    plt.rcParams["font.size"] = 10

    colors = {
        "M1_REINFORCE_DreamerV3": "#d95f02",
        "M2_Pure_BPTT_NoCritic": "#7570b3",
        "M3_Hybrid_BPTT_DreamerV3": "#1b9e77",
        "M4_Full_SuperMimic_DreamerV3_RSSM": "#e7298a",
    }
    labels = {
        "M1_REINFORCE_DreamerV3": "M1: REINFORCE (No BPTT)",
        "M2_Pure_BPTT_NoCritic": "M2: Pure BPTT (No Critic)",
        "M3_Hybrid_BPTT_DreamerV3": "M3: Hybrid BPTT + Critic",
        "M4_Full_SuperMimic_DreamerV3_RSSM": "M4: Full (+ Residual RSSM)",
    }

    # Panel A: Clean Real-Sim Return vs Updates
    ax = axes[0, 0]
    base_ret = next(r["clean_return"] for r in summary if r["method"] == "Baseline_Cruise")
    ax.axhline(base_ret, color="gray", linestyle="--", linewidth=1.2, label="Baseline (Cruise)")
    for m, col in colors.items():
        pts = [r for r in curves if r["method"] == m]
        xs = [int(r["update"]) for r in pts]
        ys = [float(r["clean_return"]) for r in pts]
        ax.plot(xs, ys, marker="o", linewidth=2.2, color=col, label=labels[m])
    ax.set_title("A. Real-Sim Return vs Training Updates (Clean)")
    ax.set_xlabel("Imagination Updates")
    ax.set_ylabel("200-Step Team Return (higher is better)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    # Panel B: Final Formation RMSE — Clean vs 30% Comm-Dropout Partial Observability
    ax = axes[0, 1]
    order = [
        "Baseline_Cruise",
        "M1_REINFORCE_DreamerV3",
        "M2_Pure_BPTT_NoCritic",
        "M3_Hybrid_BPTT_DreamerV3",
        "M4_Full_SuperMimic_DreamerV3_RSSM",
    ]
    short = ["Baseline", "M1\nREINFORCE", "M2\nPure BPTT", "M3\nHybrid", "M4\nFull+RSSM"]
    clean_f = [next(r["clean_final_form_m"] for r in summary if r["method"] == m) for m in order]
    po_f = [next(r["po_final_form_m"] for r in summary if r["method"] == m) for m in order]
    x = np.arange(len(order))
    w = 0.36
    ax.bar(x - w / 2, clean_f, width=w, color="#2b8cbe", label="Clean Obs")
    ax.bar(x + w / 2, po_f, width=w, color="#f03b20", alpha=0.85, label="30% Comm Dropout + Noise")
    for i, (c, p) in enumerate(zip(clean_f, po_f)):
        ax.text(i - w / 2, c + 0.02, f"{c:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w / 2, p + 0.02, f"{p:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_ylabel("Final Formation RMSE (m, lower is better)")
    ax.set_title("B. Formation Accuracy: Clean vs Partial Observability")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel C: Partial-Observability Return vs Updates
    ax = axes[1, 0]
    base_po = next(r["po_return"] for r in summary if r["method"] == "Baseline_Cruise")
    ax.axhline(base_po, color="gray", linestyle="--", linewidth=1.2, label="Baseline (Cruise)")
    for m, col in colors.items():
        pts = [r for r in curves if r["method"] == m]
        xs = [int(r["update"]) for r in pts]
        ys = [float(r["po_return"]) for r in pts]
        ax.plot(xs, ys, marker="s", linewidth=2.2, color=col, label=labels[m])
    ax.set_title("C. Real-Sim Return under 30% Comm Dropout + Sensor Noise")
    ax.set_xlabel("Imagination Updates")
    ax.set_ylabel("200-Step Team Return (higher is better)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    # Panel D: Residual RSSM Convergence (M4)
    ax = axes[1, 1]
    u_r = [int(r["update"]) for r in rssm_rows]
    rec = [float(r["rec_loss"]) for r in rssm_rows]
    kl = [float(r["kl_dyn"]) for r in rssm_rows]
    ax.plot(u_r, rec, color="#1f78b4", linewidth=2.0, label="Symlog Team-Belief Recon Loss")
    ax.set_xlabel("Training Updates")
    ax.set_ylabel("Reconstruction MSE (symlog)", color="#1f78b4")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(u_r, kl, color="#e31a1c", linewidth=1.8, linestyle="--", label="Categorical KL (dyn)")
    ax2.set_ylabel("KL Divergence (nats)", color="#e31a1c")
    ax.set_title("D. M4 Residual RSSM Belief & KL Convergence")
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, fontsize=8, loc="upper right")

    fig.suptitle("E05: SuperMimic x DreamerV3 Multi-Agent Core Ablation Study (Real MuJoCo Warp, 200 Steps)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = HERE / "E05_ablation_curves.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved plot: {out_path}", flush=True)


if __name__ == "__main__":
    main()
