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


# Hardware limits
GPU_PEAK_GFLOPS = 11340.0   # GTX 1080 Ti Ref Boost FP32 GFLOP/s (1.582 GHz)
GPU_PEAK_BW = 484.0         # GTX 1080 Ti GDDR5X GB/s
CPU_PEAK_GFLOPS = 118.4     # i5-9600K 1 Core Base (3.70 GHz) AVX2 FP32 GFLOP/s
CPU_PEAK_BW = 42.7          # DDR4-2666 2-ch GB/s

GPU_RIDGE_POINT = GPU_PEAK_GFLOPS / GPU_PEAK_BW  # ~23.43 FLOP/byte
CPU_RIDGE_POINT = CPU_PEAK_GFLOPS / CPU_PEAK_BW  # ~2.77 FLOP/byte

colors = {
    "kmeans_seq": "#000000",
    "cuda_naive": "#E69F00",
    "cuda_shmem": "#56B4E9",
    "cuda_device": "#009E73",
}

fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=300)

ai_range = np.logspace(-1, 3, 500)

gpu_roof = np.minimum(GPU_PEAK_GFLOPS, GPU_PEAK_BW * ai_range)
ax.plot(ai_range, gpu_roof, color="#009E73", linewidth=2.5, label=f"GTX 1080 Ti Roofline ({GPU_PEAK_GFLOPS:.0f} GFLOP/s, {GPU_PEAK_BW:.0f} GB/s)")

cpu_roof = np.minimum(CPU_PEAK_GFLOPS, CPU_PEAK_BW * ai_range)
ax.plot(ai_range, cpu_roof, color="#555555", linestyle="--", linewidth=1.8, label=f"Intel i5-9600K 1-Core Base ({CPU_PEAK_GFLOPS:.1f} GFLOP/s, {CPU_PEAK_BW:.1f} GB/s)")

if os.path.exists("results/suite_d_k_sweep.csv"):
    rows_d = load_csv("results/suite_d_k_sweep.csv")
    D = 18

    for impl, label, marker in [
        ("kmeans_seq", "Serial Baseline", "x"),
        ("cuda_naive", "Stage 1: Naive (AoS)", "v"),
        ("cuda_shmem", "Stage 2: Padded SoA", "^"),
        ("cuda_device", "Stage 3: Vectorized float4", "o"),
    ]:
        sub = [r for r in rows_d if r["impl"] == impl]
        if sub:
            k_arr = np.array([float(r["K"]) for r in sub])
            ai_arr = (3.0 * k_arr * D) / (4.0 * (D + 1.0))
            gflops_arr = np.array([float(r["gflops"]) for r in sub])
            ax.scatter(ai_arr, gflops_arr, color=colors[impl], marker=marker, s=68, label=f"Measured: {label}", zorder=5)

ax.axvline(x=GPU_RIDGE_POINT, color="#009E73", linestyle=":", alpha=0.75, linewidth=1.4)
ax.text(GPU_RIDGE_POINT * 1.12, 1250, f"GPU Ridge\n{GPU_RIDGE_POINT:.2f} FLOP/B", color="#009E73", fontsize=9.2, fontweight="bold")

ax.axvline(x=CPU_RIDGE_POINT, color="#555555", linestyle=":", alpha=0.75, linewidth=1.4)
ax.text(CPU_RIDGE_POINT * 0.36, 1.3, f"CPU Ridge\n{CPU_RIDGE_POINT:.2f} FLOP/B", color="#555555", fontsize=9.0)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.1, 1000)
ax.set_ylim(0.5, 25000)

ax.set_xlabel("Arithmetic Intensity (FLOP/byte)", fontsize=11, fontweight="bold")
ax.set_ylabel("Attained Performance (GFLOP/s)", fontsize=11, fontweight="bold")
ax.set_title("Empirical Roofline Model: Intel Core i5-9600K vs. NVIDIA GTX 1080 Ti\n(K-Means Clustering on UCI SUSY across K ∈ [8, 1024])", fontsize=12, fontweight="bold")
ax.grid(True, which="both", linestyle=":", alpha=0.6)
ax.legend(loc="upper left", frameon=True, fontsize=8.8)

plt.tight_layout()
plt.savefig("figures/roofline.png", dpi=300)
plt.savefig("figures/roofline.pdf")
plt.close()
print("Generated figures/roofline.{png,pdf}")
