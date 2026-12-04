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

# --- Plot 1: speedup_vs_n ---
if os.path.exists("results/suite_b_n_scaling.csv"):
    rows_b = load_csv("results/suite_b_n_scaling.csv")
    seq_map = {int(r["N"]): r for r in rows_b if r["impl"] == "kmeans_seq"}
    n_vals = sorted({int(r["N"]) for r in rows_b})

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)

    for impl, label in [
        ("cuda_naive", "Stage 1: Naive (AoS Global)"),
        ("cuda_shmem", "Stage 2: Padded SoA + ShMem"),
        ("cuda_device", "Stage 3: Vectorized float4 + On-Device"),
    ]:
        impl_map = {int(r["N"]): r for r in rows_b if r["impl"] == impl}
        speedups = [
            float(seq_map[n]["total_compute_ms"]) / float(impl_map[n]["total_compute_ms"])
            if (n in impl_map and n in seq_map)
            else np.nan
            for n in n_vals
        ]
        ax.plot(n_vals, speedups, marker="o", linewidth=2.3, markersize=6.5, label=label, color=colors[impl])

    # Also plot Stage 3 end-to-end speedup (including AoS->SoA transpose + H2D setup)
    dev_map = {int(r["N"]): r for r in rows_b if r["impl"] == "cuda_device"}
    e2e_speedups = [
        (float(seq_map[n]["setup_ms"]) + float(seq_map[n]["total_compute_ms"]))
        / (float(dev_map[n]["setup_ms"]) + float(dev_map[n]["total_compute_ms"]))
        for n in n_vals
    ]
    ax.plot(
        n_vals,
        e2e_speedups,
        marker="^",
        linestyle=":",
        linewidth=2.0,
        markersize=6.0,
        label="Stage 3 End-to-End (incl. Setup + H2D)",
        color="#0072B2",
    )

    # 6x multicore i5-9600K theoretical upper bound line
    ax.axhline(y=6.0, color="#D55E00", linestyle="--", linewidth=1.9, label="Ideal 6-Core CPU Bound (6x)")

    ax.set_xscale("log")
    ax.set_ylim(0, 45)
    ax.set_xlabel("Problem Size N (UCI SUSY points)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Speedup over Serial Baseline ($T_{seq} / T_{GPU}$)", fontsize=11, fontweight="bold")
    ax.set_title("Strong Scaling & Speedup vs. Problem Size N\n(UCI SUSY, D=18, K=32, I=20)", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.6)
    plt.tight_layout()
    plt.savefig("figures/speedup_vs_n.png", dpi=300)
    plt.savefig("figures/speedup_vs_n.pdf")
    plt.close()
    print("Generated figures/speedup_vs_n.{png,pdf}")

# --- Plot 2: gpu_saturation ---
if os.path.exists("results/suite_c_gpu_saturation.csv"):
    rows_c = load_csv("results/suite_c_gpu_saturation.csv")
    sub_c1 = [r for r in rows_c if r["impl"] == "cuda_device" and "susy" in r["dataset"]]

    if sub_c1:
        fig, ax1 = plt.subplots(figsize=(7.2, 4.6), dpi=300)
        ax2 = ax1.twinx()

        n_pts = np.array([int(r["N"]) for r in sub_c1], dtype=float)
        gflops = np.array([float(r["gflops"]) for r in sub_c1], dtype=float)
        iters = np.array([float(r["iters_run"]) for r in sub_c1], dtype=float)
        tot_ms = np.array([float(r["total_compute_ms"]) for r in sub_c1], dtype=float)
        pts_per_sec = (n_pts * iters) / (tot_ms * 1e-3)

        line1 = ax1.plot(n_pts, gflops, marker="s", color="#009E73", linewidth=2.3, markersize=6.5, label="Compute Rate (GFLOP/s)")
        line2 = ax2.plot(n_pts, pts_per_sec / 1e6, marker="^", color="#CC79A7", linewidth=2.1, linestyle="-.", markersize=6.5, label="Throughput (Million Pts/s)")

        # Mark 1 SM wave across 28 SMs (28 * 256 * 4 = 28,672 points) and L2 spill
        ax1.axvline(x=28672, color="#0072B2", linestyle="--", alpha=0.75, linewidth=1.5)
        ax1.text(28672 * 1.12, 92, "28 blocks (1/SM)\n1.97 MiB < 2.75 MiB L2", color="#0072B2", fontsize=8.8, fontweight="bold")

        ax1.set_xscale("log")
        ax1.set_xlabel("Problem Size N (Points)", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Compute Throughput (GFLOP/s)", fontsize=11, fontweight="bold", color="#009E73")
        ax2.set_ylabel("Point Throughput (M Pts/s)", fontsize=11, fontweight="bold", color="#CC79A7")
        ax1.set_title("GPU Grid Saturation & Scaling Across SM Waves\n(GTX 1080 Ti: 28 SMs, 256 threads/block, float4)", fontsize=12, fontweight="bold")
        ax1.grid(True, which="both", linestyle=":", alpha=0.6)

        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc="lower right", frameon=True, fontsize=9.5)

        plt.tight_layout()
        plt.savefig("figures/gpu_saturation.png", dpi=300)
        plt.savefig("figures/gpu_saturation.pdf")
        plt.close()
        print("Generated figures/gpu_saturation.{png,pdf}")
