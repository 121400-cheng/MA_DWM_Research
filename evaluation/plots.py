"""Publication-ready plots from persisted E00/E01 numerical results."""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save(fig, location, name):
    fig.tight_layout()
    fig.savefig(location / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def render(root, n1, consistency, gradients, jacobian, profile):
    out = root / "experiments/E01/figures"
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.4, 7))
    names = [row["quantity"] for row in n1]
    ax.barh(names, [row["max_abs"] for row in n1], color="#28649a")
    ax.axvline(1e-6, color="#aa4d34", linestyle="--", linewidth=1, label="N=1 abs tolerance")
    ax.invert_yaxis()
    ax.set(xlabel="Maximum absolute error (native units)", title="N=1 | Original vs shared wrapper")
    ax.legend()
    save(fig, out, "01_single_agent_equivalence")

    e00 = json.loads((root / "experiments/E00/summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    error = e00["body_position_error_cm"]
    axes[0].plot(list(map(int, error)), list(error.values()), "o-", color="#28649a")
    axes[0].set(xlabel="Horizon (steps)", ylabel="Mean body position error (cm)",
                title="E00 world model vs MuJoCo Warp")
    relevant = [row for row in consistency if row["quantity"] == "rep"]
    for n in sorted({r["agents"] for r in relevant}):
        selected = [r for r in relevant if r["agents"] == n]
        axes[1].plot([r["horizon"] for r in selected], [r["max_abs"] for r in selected],
                      marker="o", label=f"N={n}")
    axes[1].set(xlabel="Horizon (steps)", ylabel="Max absolute representation error",
                title="E01 batch vs serial (CPU FP64)")
    axes[1].legend()
    save(fig, out, "02_multistep_prediction_error")

    for filename, metric, ylabel in (("03_gradient_cosine_similarity", "cosine", "Cosine similarity"),
                                      ("04_gradient_relative_error", "relative_error", "Relative L2 error")):
        fig, ax = plt.subplots(figsize=(7.2, 3.9))
        for epsilon in sorted({r["epsilon"] for r in gradients}, reverse=True):
            rows = [r for r in gradients if r["epsilon"] == epsilon]
            ax.plot([r["horizon"] for r in rows], [r[metric] for r in rows],
                    marker="o", label=f"epsilon = {epsilon:g}")
        ax.axvspan(8, 20.5, alpha=0.10, color="gray", label="Exploratory horizons")
        if metric == "relative_error":
            ax.set_yscale("log")
        ax.set(xlabel="Horizon (steps)", ylabel=ylabel, title="Team reward | Autograd vs central differences")
        ax.legend()
        save(fig, out, filename)

    max_n = max(row["agents"] for row in jacobian)
    matrix = np.zeros((max_n, max_n))
    for row in jacobian:
        if row["agents"] == max_n:
            matrix[row["target"], row["source"]] = row["max_abs"]
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, label="Max absolute derivative")
    ax.set(xlabel="Action agent", ylabel="Next-state agent",
           title="Full one-step Jacobian | Max of each 221×29 block",
           xticks=range(max_n), yticks=range(max_n))
    save(fig, out, "05_cross_agent_jacobian")

    for filename, metric, ylabel, scale in (
        ("06_runtime_vs_agent_number", "median_ms", "Median latency (ms)", 1),
        ("07_memory_vs_agent_number", "peak_incremental_allocated_bytes",
         "Peak incremental CUDA allocation (MiB)", 1 / 2**20),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 3.9))
        for method, name in (("B0_B1_native_loop", "Serial native"), ("B2_shared_batch", "Shared batch")):
            rows = [r for r in profile if r["method"] == method]
            ax.plot([r["agents"] for r in rows], [r[metric]*scale for r in rows], marker="o", label=name)
        ax.set(xlabel="Agents (B=1)", ylabel=ylabel, title="RTX 5060 | One dynamics step",
               xticks=sorted({r["agents"] for r in profile}))
        ax.legend()
        save(fig, out, filename)

