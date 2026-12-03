# Parallel K-Means Clustering on NVIDIA GPUs in Pure ISO C11 and CUDA

**Author:** Frank Lin (`fclin@ncsu.edu`)  
**Affiliation:** Department of Computer Science, North Carolina State University  
**Course:** CSC 548: Parallel Systems (Fall 2026)  
**Instructor:** Jiajia Li  

---

## Abstract

We accelerate K-Means clustering on an NVIDIA GTX 1080 Ti GPU (Pascal GP102) and measure it against a compiler-optimized Pure ISO C11 serial baseline (`kmeans_seq`). Profiling the baseline with GNU `gprof` on the 5M-point, 18-feature UCI SUSY dataset shows that Euclidean distance assignment consumes **97.13%** of total runtime. We build three CUDA implementations to remove bottlenecks one step at a time: (1) a naive global-memory Array-of-Structures (AoS) offload with host centroid updates (`cuda_naive`), (2) a 128-float Padded Structure-of-Arrays (SoA) layout with tiled shared-memory centroid broadcasts (`cuda_shmem`), and (3) a fully on-device kernel with `float4` loads, 4-way register reuse, two-tier atomic reductions, `__shfl_down_sync` warp-shuffle convergence, and pinned asynchronous streams (`cuda_device`). On 20-iteration UCI SUSY runs, Stage 3 runs **36.02x** faster than the serial baseline at $N = 1\text{M}$ (**232.3 GFLOP/s**) and **33.06x**–**39.96x** faster at $N = 5\text{M}$ (up to **257.0 GFLOP/s**), beating the $6\times$ ideal ceiling of the 6-core host CPU by over $5.5\times$. At $K = 1024$, two-pass shared-memory tiling reaches **584.4 GFLOP/s**. Eight automated test groups and a full 5M-point check pass within tolerance ($\le 3.03 \times 10^{-5}$ relative centroid $L_2$ error and $\ge 99.9936\%$ label agreement).

---

## 1. Problem Formulation

K-Means clustering partitions $N$ points $X = \{x_0, \dots, x_{N-1}\} \subset \mathbb{R}^D$ into $K$ clusters defined by centroids $M = \{\mu_0, \dots, \mu_{K-1}\} \subset \mathbb{R}^D$. Using iterative alternating assignment and centroid updates, each step $t$ executes:

1. **Assignment:** Each point $i$ selects its nearest centroid by squared Euclidean distance, breaking exact ties deterministically by lowest cluster index $c$:
   $$a_i^{(t)} = \arg\min_{c \in \{0, \dots, K-1\}} \sum_{d=0}^{D-1} \left( x_{i,d} - \mu_{c,d}^{(t)} \right)^2$$
   Each coordinate executes 1 subtraction, 1 multiplication, and 1 addition ($3NKD$ FLOPs total) with no cross-point dependencies.

2. **Centroid Update:** Each centroid moves to the mean of its assigned points; empty clusters keep their previous coordinates to prevent division by zero or `NaN`s:
   $$\mu_{c,d}^{(t+1)} = \frac{1}{n_c^{(t)}} \sum_{i : a_i^{(t)} = c} x_{i,d} \quad (n_c^{(t)} > 0), \qquad \mu_{c,d}^{(t+1)} = \mu_{c,d}^{(t)} \quad (n_c^{(t)} = 0)$$

Per iteration, total work is $F_{\text{iter}} = ND(3K + 1) + KD$ FLOPs over effective data volume $B_{\text{iter}} = 4(ND + N + KD)$ bytes. On **UCI SUSY** ($N = 5{,}000{,}000$ collision events, $D = 18$ kinematic features: 8 low-level and 10 high-level), clustering with $K = 32$ over $I = 20$ iterations executes **174.6 billion FLOPs** ($8.73 \times 10^9$ FLOPs/iter) and streams $380.0\text{ MB}$ of point and assignment data per pass. When centroids fit in GPU shared memory, assignment operational intensity is $\text{AI}_{\text{assign}} = \frac{3KD}{4(D+1)} \approx 0.7105K\text{ FLOP/byte}$ for $D=18$, spanning both memory-bound and compute-bound Roofline regimes as $K$ increases.

---

## 2. Serial Baseline & Profiling

We built a single-threaded serial reference (`kmeans_seq`) in strict ISO C11 compiled with `gcc -O3 -std=c11 -march=native`, using 64-byte aligned row-major AoS storage (`posix_memalign`) for AVX2 vectorization and `CLOCK_MONOTONIC` timers. Profiling an instrumented build (`-pg -fno-inline`) with GNU `gprof` on $N=1\text{M}$ SUSY points ($D=18, K=32, I=10$, 20 kernel calls) confirms where runtime goes:

| Function | `gprof` Time | `gprof` % | `-O3` Wall (ms) | Share |
| :--- | ---: | ---: | ---: | ---: |
| `kmeans_cpu_assign` | 5.42 s | 97.13% | 2,667.93 | 97.9% |
| `kmeans_cpu_update` | 0.12 s | 2.15% | 57.57 | 2.1% |
| `validate_dataset` | 0.04 s | 0.72% | — | — |
| **Total Compute** | **5.58 s** | **100.00%** | **2,725.50** | **100.0%** |

Distance evaluation takes **97.13%** of profiled CPU time ($6.406\text{ GFLOP/s}$). By Amdahl's Law, leaving centroid updates and validation ($2.87\%$) serial on the host caps total speedup at $1 / 0.0287 \approx 34.8\times$ (even lower once PCIe copies are added), so full GPU execution is required.

---

## 3. Progressive CUDA Design

A shared C11 driver (`src/main_cuda.c`) calls three C-style CUDA backends via `extern "C"`:

1. **Stage 1 (`cuda_naive`):** 1 thread/point on row-major AoS (`points_aos[i * D + d]`), uncoalesced $72$-byte warp strides, and per-iteration D2H labels + CPU update + H2D centroids.
2. **Stage 2 (`cuda_shmem`):** Keeps host updates identical to isolate kernel improvements. Uses 128-float Padded SoA ($N_{\text{pad}} = \lceil N / 128 \rceil \times 128$, 100% coalesced 128-byte DRAM reads) and bank-conflict-free shared-memory centroid broadcasts, automatically tiling in chunks of $k_{\text{tile}} = \min(K, \lfloor 12{,}288 / D \rfloor) = 682$ on Pascal's 48 KB/block shared memory limit.
3. **Stage 3 (`cuda_device`):** Runs `float4` 4-point thread coarsening (`LDG.E.128`, $4\times$ centroid register reuse, tail guards), two-tier on-device accumulation (Path A shared-memory atomics for $K \cdot D + K \le 6{,}144$ floats / $K \le 323$, Path B direct global atomics above), and `__shfl_down_sync` warp-shuffle convergence inside `normalize_centroids_kernel` ($32\times$ fewer global atomics) on pinned async streams (`0.000 ms` per-iteration PCIe). Compiled with `--fmad=false` for IEEE-754 rounding parity and `static` kernels for pure C linkage.

---

## 4. Experimental Setup & Verification

Benchmarks ran on Ubuntu 24.04.1 LTS (WSL2) with an **Intel Core i5-9600K** (6 cores, 3.70 GHz base, 128.0 GFLOP/s 1-core peak, 41.6 GB/s, ridge 3.08 FLOP/byte) and an **NVIDIA GTX 1080 Ti** (Pascal GP102, 28 SMs / 3,584 cores, 1.582 GHz boost, 11,340 GFLOP/s, 484.0 GB/s, 48 KB SMEM/block, 2.75 MB L2, ridge 23.43 FLOP/byte), using `gcc 13.3.0` and `nvcc 12.0.140`. Each run executes 1 warmup + 5 trials (0/3 for large serial $N$, 2 trials for serial Suite D), reporting medians via `qsort`. Because `nvprof` CUPTI counters fail under WSL2 on Pascal (signal 139), timing uses `cudaEventElapsedTime` and `CLOCK_MONOTONIC`, isolating `io_ms` and `setup_ms` from `total_compute_ms`.

All 8 automated test groups (`tests/run_tests.sh`) and the 5M SUSY gate pass (`centroid_rel_l2 = 3.030e-5`, `max_abs = 1.954e-4`, **99.9936%** label match at $823.53\text{ ms}$ / $212.01\text{ GFLOP/s}$).

---

## 5. Results & Performance Analysis

### 5.1 Strong Scaling ($N = 100\text{K}$ to $5\text{M}$, UCI SUSY)
| $N$ | `seq` (ms) | `naive` (ms) | `shmem` (ms) | `device` Setup (ms) | `device` Comp (ms) | `device` GF/s | Comp Spd | E2E Spd |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 551.25 | 104.51 | 24.86 | 10.82 | 18.07 | 193.28 | 30.51× | 19.09× |
| 500,000 | 2,735.84 | 526.77 | 138.09 | 50.73 | 85.67 | 203.82 | 31.94× | 20.07× |
| 1,000,000 | 5,415.62 | 857.16 | 277.42 | 102.24 | 150.35 | 232.26 | **36.02×** | **21.45×** |
| 2,500,000 | 13,540.56 | 1,700.44 | 639.85 | 247.32 | 381.38 | 228.90 | 35.50× | **21.54×** |
| 5,000,000 | 27,154.64 | 3,028.52 | 1,298.03 | 501.58 | 821.46 | 212.55 | 33.06× | 20.54× |

![Speedup vs N](../figures/speedup_vs_n.png)

### 5.2 SM Saturation & Breakdown
Stage 3 peaks at $N=28{,}672$ (**253.84 GFLOP/s**, $145.40\text{ M pts/s}$) when 28 blocks fill all 28 SMs inside the 2.75 MB L2 cache, then holds $208$–$223\text{ GFLOP/s}$ beyond L2 spill and runs $N=10\text{M}$ synthetic points in $1{,}592.40\text{ ms}$ ($219.29\text{ GFLOP/s}$). In 10-iteration profiling ($N=1\text{M}$), Stage 3 reaches **38.99×** ($69.86\text{ ms}$, $249.93\text{ GFLOP/s}$), eliminating the 44.1% CPU/PCIe stall exposed in Stage 2 (`time_breakdown.png`).

![GPU Saturation](../figures/gpu_saturation.png)
![Time Breakdown](../figures/time_breakdown.png)

### 5.3 Cluster Count $K$, Roofline, Block Size & Dimensionality
Across $K \in [8, 1024]$ (`scaling_vs_k.png`, `roofline.png`), Stage 3 moves from memory-bound ($168.58\text{ GFLOP/s}$, $28.47\text{ GB/s}$ at $K=8$) past the ridge point ($K \approx 33$), switches from Path A to Path B ($K > 323$) to hit **560.10 GFLOP/s** at $K=512$, and crosses the 48 KB two-pass tiling threshold ($K=682$) cleanly to peak at **584.39 GFLOP/s** ($K=1024$). In Suite E (`block_size_tuning.png`, `dim_scaling.png`), Stage 3 peaks at `block_size=256` (**256.96 GFLOP/s**, $679.49\text{ ms}$, **39.96×** at 5M) and reaches **39.10×** speedup at $D=64$.

![Scaling vs K](../figures/scaling_vs_k.png)
![Roofline](../figures/roofline.png)
![Block Size Tuning](../figures/block_size_tuning.png)
![Dim Scaling](../figures/dim_scaling.png)

---

## 6. Conclusions & Future Work

Profiling confirmed distance evaluation dominates serial K-Means ($97.13\%$ via `gprof`). Replacing AoS with padded SoA and shared-memory broadcasts sped up assignment by $4.6\times$–$8.2\times$, and moving reductions and convergence checks onto the GPU removed per-iteration PCIe barriers to reach **33.06×–39.96×** speedup on 5M SUSY points and **584.4 GFLOP/s** at $K=1024$. Future work includes GEMM-based distance evaluation for Tensor Cores, GPU-side AoS-to-SoA transposition, and multi-GPU MPI reductions.
