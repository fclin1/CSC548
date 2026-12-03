import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("figures", exist_ok=True)


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


if os.path.exists("results/suite_b_n_scaling.csv"):
    rows_b = load_csv("results/suite_b_n_scaling.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=300)

    for ax, n_val, title in [
        (ax1, 1000000, "N = 1,000,000 Points"),
        (ax2, 5000000, "N = 5,000,000 Points"),
    ]:
        sub_n = {r["impl"]: r for r in rows_b if int(r["N"]) == n_val}

        stages = ["cuda_naive", "cuda_shmem", "cuda_device"]
        stage_labels = ["Stage 1\nNaive (AoS)", "Stage 2\nPadded SoA", "Stage 3\nOpt Device"]

        assign_times = [float(sub_n[s]["assign_ms"]) / float(sub_n[s]["iters_run"]) if s in sub_n else 0.0 for s in stages]
        update_times = [float(sub_n[s]["update_ms"]) / float(sub_n[s]["iters_run"]) if s in sub_n else 0.0 for s in stages]
        xfer_times = [float(sub_n[s]["xfer_ms"]) / float(sub_n[s]["iters_run"]) if s in sub_n else 0.0 for s in stages]

        x = np.arange(len(stages))
        width = 0.52

        ax.bar(x, assign_times, width, label="Assignment Kernel", color="#E69F00", edgecolor="black", alpha=0.88)
        ax.bar(x, update_times, width, bottom=assign_times, label="Centroid Update", color="#56B4E9", edgecolor="black", alpha=0.88)
        bottoms = np.array(assign_times) + np.array(update_times)
        ax.bar(x, xfer_times, width, bottom=bottoms, label="PCIe D2H/H2D Transfers", color="#D55E00", edgecolor="black", alpha=0.88)

        totals = np.array(assign_times) + np.array(update_times) + np.array(xfer_times)
        ax.set_ylim(0, totals.max() * 1.14)
        for i, total in enumerate(totals):
            ax.text(i, total + (totals.max() * 0.025), f"{total:.2f} ms", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(stage_labels, fontsize=10, fontweight="bold")
        ax.set_ylabel("Execution Time per Iteration (ms)", fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    ax1.legend(loc="upper right", frameon=True, fontsize=9.5)
    plt.suptitle("Per-Iteration Execution Time Breakdown across GPU Optimization Stages\n(UCI SUSY, D=18, K=32, I=20)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig("figures/time_breakdown.png", dpi=300)
    plt.savefig("figures/time_breakdown.pdf")
    plt.close()
    print("Generated figures/time_breakdown.{png,pdf}")
