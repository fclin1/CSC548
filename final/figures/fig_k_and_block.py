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


colors = {
    "kmeans_seq": "#000000",
    "cuda_naive": "#E69F00",
    "cuda_shmem": "#56B4E9",
    "cuda_device": "#009E73",
}

# --- Plot 1: scaling_vs_k ---
if os.path.exists("results/suite_d_k_sweep.csv"):
    rows_d = load_csv("results/suite_d_k_sweep.csv")
    k_vals = sorted({int(r["K"]) for r in rows_d})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.9), dpi=300)

    for impl, label in [
        ("kmeans_seq", "Serial CPU Baseline"),
        ("cuda_naive", "Stage 1: Naive (AoS)"),
        ("cuda_shmem", "Stage 2: Padded SoA"),
        ("cuda_device", "Stage 3: Vectorized float4"),
    ]:
        sub = {int(r["K"]): r for r in rows_d if r["impl"] == impl}
        ms_list = [float(sub[k]["ms_per_iter"]) if k in sub else np.nan for k in k_vals]
        gflops_list = [float(sub[k]["gflops"]) if k in sub else np.nan for k in k_vals]

        ax1.plot(k_vals, ms_list, marker="o", linewidth=2.1, markersize=5.5, label=label, color=colors[impl])
        ax2.plot(k_vals, gflops_list, marker="s", linewidth=2.1, markersize=5.5, label=label, color=colors[impl])

    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.axvline(x=33, color="#D55E00", linestyle="--", alpha=0.85, linewidth=1.6, label="Roofline Ridge (K≈33)")
        ax.axvline(x=323, color="#0072B2", linestyle=":", alpha=0.85, linewidth=1.8, label="Path B Switch (K=323)")
        ax.axvline(x=682, color="#CC79A7", linestyle="-.", alpha=0.85, linewidth=1.6, label="48 KB Cliff (K=682)")
        ax.grid(True, which="both", linestyle=":", alpha=0.6)
        ax.set_xlabel("Number of Clusters K", fontsize=11, fontweight="bold")

    ax1.set_yscale("log")
    ax1.set_ylabel("Execution Time per Iteration (ms)", fontsize=11, fontweight="bold")
    ax1.set_title("(a) Latency per Iteration vs. Cluster Count K", fontsize=11, fontweight="bold")

    ax2.set_ylim(0, 740)
    ax2.set_ylabel("Compute Rate (GFLOP/s)", fontsize=11, fontweight="bold")
    ax2.set_title("(b) Effective Compute Rate vs. Cluster Count K", fontsize=11, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax2.legend(by_label.values(), by_label.keys(), loc="upper left", ncol=2, frameon=True, fontsize=8.3)

    plt.suptitle("Cluster Count K Scaling & Architectural Cliff Analysis\n(UCI SUSY, N=1M, D=18, I=20)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("figures/scaling_vs_k.png", dpi=300)
    plt.savefig("figures/scaling_vs_k.pdf")
    plt.close()
    print("Generated figures/scaling_vs_k.{png,pdf}")

# --- Plot 2: block_size_tuning ---
if os.path.exists("results/suite_e_block_and_dim.csv"):
    rows_e = load_csv("results/suite_e_block_and_dim.csv")
    sub_bs = [r for r in rows_e if int(r["D"]) == 18 and "susy" in r["dataset"]]

    if sub_bs:
        fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
        bs_vals = sorted({int(r["block_size"]) for r in sub_bs})

        for impl, label in [
            ("cuda_naive", "Stage 1: Naive (AoS)"),
            ("cuda_shmem", "Stage 2: Padded SoA"),
            ("cuda_device", "Stage 3: Vectorized float4"),
        ]:
            sub = {int(r["block_size"]): r for r in sub_bs if r["impl"] == impl}
            gflops = [float(sub[bs]["gflops"]) if bs in sub else np.nan for bs in bs_vals]
            ax.plot(bs_vals, gflops, marker="o", linewidth=2.2, markersize=6.5, label=label, color=colors[impl])

        ax.set_xticks(bs_vals)
        ax.set_ylim(0, 345)
        ax.set_xlabel("CUDA Thread Block Size (Threads per Block)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Compute Rate (GFLOP/s)", fontsize=11, fontweight="bold")
        ax.set_title("CUDA Thread Block Size Optimization\n(UCI SUSY, N=5M, D=18, K=32, I=20)", fontsize=12, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", frameon=True, fontsize=9.5)
        plt.tight_layout()
        plt.savefig("figures/block_size_tuning.png", dpi=300)
        plt.savefig("figures/block_size_tuning.pdf")
        plt.close()
        print("Generated figures/block_size_tuning.{png,pdf}")

# --- Plot 3: dim_scaling (Suite E2: Synthetic N=1M, K=32, D in {8,16,32,64}) ---
if os.path.exists("results/suite_e_block_and_dim.csv"):
    rows_e = load_csv("results/suite_e_block_and_dim.csv")
    sub_dim = [r for r in rows_e if r["dataset"] == "synthetic"]

    if sub_dim:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=300)
        d_vals = sorted({int(r["D"]) for r in sub_dim})
        seq_map = {int(r["D"]): r for r in sub_dim if r["impl"] == "kmeans_seq"}

        for impl, label in [
            ("kmeans_seq", "Serial CPU Baseline"),
            ("cuda_naive", "Stage 1: Naive (AoS)"),
            ("cuda_shmem", "Stage 2: Padded SoA"),
            ("cuda_device", "Stage 3: Vectorized float4"),
        ]:
            sub = {int(r["D"]): r for r in sub_dim if r["impl"] == impl}
            gflops = [float(sub[d]["gflops"]) if d in sub else np.nan for d in d_vals]
            ax1.plot(d_vals, gflops, marker="s", linewidth=2.1, markersize=6.0, label=label, color=colors[impl])

            if impl != "kmeans_seq":
                speedups = [
                    float(seq_map[d]["total_compute_ms"]) / float(sub[d]["total_compute_ms"])
                    if (d in sub and d in seq_map)
                    else np.nan
                    for d in d_vals
                ]
                ax2.plot(d_vals, speedups, marker="o", linewidth=2.1, markersize=6.0, label=label, color=colors[impl])

        ax1.set_xticks(d_vals)
        ax1.set_ylim(0, 325)
        ax1.set_xlabel("Dimensionality D (Features)", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Compute Rate (GFLOP/s)", fontsize=11, fontweight="bold")
        ax1.set_title("(a) Compute Throughput vs. Dimensionality D", fontsize=11, fontweight="bold")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="upper right", frameon=True, fontsize=8.8)

        ax2.axhline(y=6.0, color="#D55E00", linestyle="--", linewidth=1.8, label="Ideal 6-Core CPU Bound (6x)")
        ax2.set_xticks(d_vals)
        ax2.set_ylim(0, 45)
        ax2.set_xlabel("Dimensionality D (Features)", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Speedup over Serial CPU ($T_{seq} / T_{GPU}$)", fontsize=11, fontweight="bold")
        ax2.set_title("(b) Speedup vs. Dimensionality D", fontsize=11, fontweight="bold")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="lower right", bbox_to_anchor=(0.98, 0.16), frameon=True, fontsize=8.8)

        plt.suptitle("Performance Scaling across Dimensionality D\n(Synthetic Gaussian Clusters, N=1M, K=32, I=20)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig("figures/dim_scaling.png", dpi=300)
        plt.savefig("figures/dim_scaling.pdf")
        plt.close()
        print("Generated figures/dim_scaling.{png,pdf}")
