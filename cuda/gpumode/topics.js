// GPU Fundamentals catalog. Explanations and code are my own study notes;
// links point to official documentation and GPU MODE lecture material.
(function () {
  const LEC = "https://github.com/gpu-mode/lectures";
  const L = (n, title, folder) => ({
    t: `GPU MODE Lecture ${n}: ${title}`,
    u: folder ? `${LEC}/tree/main/lecture_${String(n).padStart(3, "0")}` : `${LEC}#lecture-${n}-${title.toLowerCase().replace(/[^a-z0-9 -]/g, "").replace(/ /g, "-")}`,
  });
  const PG = { t: "CUDA C++ Programming Guide", u: "https://docs.nvidia.com/cuda/cuda-programming-guide/" };
  const BP = { t: "CUDA C++ Best Practices Guide", u: "https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/" };
  const PERF = { t: "NVIDIA GPU Performance Background", u: "https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html" };
  const NCU = { t: "Nsight Compute documentation", u: "https://docs.nvidia.com/nsight-compute/NsightCompute/index.html" };
  const PTX = { t: "PTX ISA reference", u: "https://docs.nvidia.com/cuda/parallel-thread-execution/" };
  const CUTLASS = { t: "CUTLASS / CuTe (NVIDIA)", u: "https://github.com/NVIDIA/cutlass" };

  window.GM_TOPICS = [
    {
      id: "gpu-arch", level: "Beginner", title: "GPU architecture: SMs, warps, threads and blocks",
      explain: "A CUDA GPU is an array of Streaming Multiprocessors (SMs). You launch a grid of thread blocks; each block is scheduled onto one SM and stays there until it finishes. Inside the SM, threads execute in groups of 32 called warps, which issue one instruction at a time for all active lanes (SIMT). Each SM keeps many warps resident and switches between them every cycle to hide latency.",
      why: "Latency hiding depends on having enough independent warps. Block size, registers per thread and shared memory per block decide how many fit on an SM, and a grid with fewer blocks than SMs leaves hardware idle.",
      code: `__global__ void whoami(int* out) {
  int tid  = blockIdx.x * blockDim.x + threadIdx.x; // global thread index
  int warp = threadIdx.x / 32;                       // warp within the block
  int lane = threadIdx.x % 32;                       // lane within the warp
  out[tid] = (warp << 8) | lane;
}
// 4 blocks x 256 threads = 1024 threads = 32 warps
whoami<<<4, 256>>>(d_out);`,
      formulas: ["global index = blockIdx.x · blockDim.x + threadIdx.x", "warps per block = ⌈blockDim / 32⌉", "waves = ⌈blocks / (SMs × resident blocks per SM)⌉"],
      docs: [PG, PERF],
      lectures: [L(2, "Recap Ch. 1-3 from the PMPP book", true), L(4, "Intro to Compute and Memory Architecture", true), L(37, "Introduction to SASS & GPU Microarchitecture", true)],
    },
    {
      id: "cuda-basics", level: "Beginner", title: "CUDA programming fundamentals",
      explain: "Host code allocates device memory, copies data, launches kernels asynchronously on a stream and synchronizes. A kernel is a function every thread executes; because the grid is rounded up, kernels bounds-check their index. Errors are asynchronous: launch errors show up in cudaGetLastError, execution errors at the next synchronization. GPU MODE problems are PyTorch-hosted, so kernels are usually written in Triton or as inline CUDA compiled with torch.utils.cpp_extension.load_inline.",
      why: "Early performance bugs are often host-side: synchronous copies, launch overhead, or timing a kernel without synchronizing first (which measures the launch, not the work).",
      code: `__global__ void add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];            // guard the tail
}

int threads = 256;
int blocks  = (n + threads - 1) / threads;  // ceil-div
add<<<blocks, threads>>>(d_a, d_b, d_c, n);
cudaError_t launch = cudaGetLastError();    // launch-configuration errors
cudaDeviceSynchronize();                    // execution errors surface here`,
      formulas: ["blocks = ⌈n / threads⌉", "measure with CUDA events or synchronize before reading the clock"],
      docs: [PG, BP, { t: "PyTorch C++/CUDA extensions (load_inline)", u: "https://pytorch.org/docs/stable/cpp_extension.html" }],
      lectures: [L(1, "Profiling and Integrating CUDA kernels in PyTorch", true), L(3, "Getting Started With CUDA", true), L(5, "Going Further with CUDA for Python Programmers", true)],
    },
    {
      id: "mem-hierarchy", level: "Beginner", title: "GPU memory hierarchy",
      explain: "Registers (private per thread, fastest) → shared memory and L1 (per SM, on-chip; shared memory is managed by the programmer) → L2 (shared by all SMs) → global memory in HBM or GDDR (largest, highest latency). Data moves between levels in fixed-size units (32-byte sectors for global memory), so the cost of an access depends on how many sectors it touches, not how many bytes you use.",
      why: "Most kernels are limited by how often they touch DRAM. Optimizing usually means moving reuse closer to the cores: load a value from global memory once and reuse it many times from shared memory or registers.",
      code: `// a 1D stencil: each input is read by 3 threads, so stage it in shared memory once
__global__ void blur3(const float* __restrict__ x, float* y, int n) {
  __shared__ float s[256 + 2];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int t = threadIdx.x + 1;
  s[t] = (i < n) ? x[i] : 0.f;                               // global -> shared
  if (threadIdx.x == 0)              s[0]     = (i > 0)     ? x[i - 1] : 0.f; // halo
  if (threadIdx.x == blockDim.x - 1) s[t + 1] = (i + 1 < n) ? x[i + 1] : 0.f;
  __syncthreads();
  if (i < n) y[i] = (s[t - 1] + s[t] + s[t + 1]) / 3.f;      // 3 reads, all on-chip
}
// launch with 256 threads per block`,
      formulas: ["time ≥ bytes moved at a level / bandwidth of that level", "effective bandwidth = (bytes read + bytes written) / kernel time"],
      docs: [PG, BP, PERF],
      lectures: [L(4, "Intro to Compute and Memory Architecture", true), L(8, "CUDA Performance Checklist", true)],
    },
    {
      id: "coalescing", level: "Beginner", title: "Memory coalescing and bandwidth",
      explain: "When the 32 threads of a warp access global memory, the hardware merges their addresses into as few 32-byte sectors as possible. If consecutive lanes read consecutive 4-byte words, a warp request needs 4 sectors (128 bytes) and every fetched byte is used. Strided or scattered access fetches whole sectors to use a few bytes of each.",
      why: "For a bandwidth-bound kernel, speed is set by useful bytes ÷ fetched bytes. Fixing the access pattern (structure-of-arrays layouts, transposing through shared memory, 16-byte vector loads) is often the largest single improvement.",
      code: `int i = blockIdx.x * blockDim.x + threadIdx.x;

// coalesced: lane k reads element base + k -> 4 sectors per warp (fp32)
float v = x[i];

// strided: lane k reads base + k*stride -> up to 32 sectors per warp
float w = x[i * stride];

// vectorized: 16 bytes per thread, fewer load instructions (needs 16-byte alignment)
float4 q = reinterpret_cast<const float4*>(x)[i];`,
      formulas: ["efficiency = bytes used / bytes fetched", "fp32 with stride s: efficiency ≈ 1/s for s ≤ 8, then 12.5% (one 4-byte word per 32-byte sector)", "fp16 vector add of N elements: bytes moved = 3 · 2N"],
      docs: [BP, { t: "How to Access Global Memory Efficiently (NVIDIA blog)", u: "https://developer.nvidia.com/blog/how-access-global-memory-efficiently-cuda-c-kernels/" }],
      lectures: [L(8, "CUDA Performance Checklist", true), L(4, "Intro to Compute and Memory Architecture", true)],
    },
    {
      id: "smem-banks", level: "Intermediate", title: "Shared memory and bank conflicts",
      explain: "Shared memory is divided into 32 banks, each 4 bytes wide; successive 32-bit words map to successive banks. In a single warp request, if two lanes access different addresses in the same bank, the accesses serialize: an n-way conflict takes n passes. Lanes reading the same address get a broadcast, which is free.",
      why: "Tiled kernels (transpose, matmul, convolution) run out of shared memory, and a 32-way conflict can make it slower than going to L2. Padding each row by one element, or swizzling the index, removes the conflict.",
      code: `__shared__ float tile[32][32 + 1];   // +1 padding: column reads hit 32 different banks
int tx = threadIdx.x, ty = threadIdx.y;   // 32 x 32 thread block
int bx = blockIdx.x,  by = blockIdx.y;
tile[ty][tx] = in[(by * 32 + ty) * n + bx * 32 + tx];  // coalesced row read
__syncthreads();
out[(bx * 32 + ty) * n + by * 32 + tx] = tile[tx][ty]; // transposed read, conflict-free`,
      formulas: ["bank = (byte address / 4) mod 32", "column access with row width W words → conflict degree = gcd(W, 32)", "W = 32 → 32-way conflict; W = 33 → none"],
      docs: [PG, { t: "Using Shared Memory in CUDA C/C++ (NVIDIA blog)", u: "https://developer.nvidia.com/blog/using-shared-memory-cuda-cc/" }, { t: "An Efficient Matrix Transpose in CUDA C/C++ (NVIDIA blog)", u: "https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/" }],
      lectures: [L(8, "CUDA Performance Checklist", true), L(4, "Intro to Compute and Memory Architecture", true)],
    },
    {
      id: "divergence-occupancy", level: "Intermediate", title: "Warp divergence and occupancy",
      explain: "If lanes of a warp take different branches, the warp executes both paths with inactive lanes masked off, so divergence costs the sum of the paths. Occupancy is resident warps per SM divided by the hardware maximum; it is capped by registers per thread, shared memory per block and block size.",
      why: "Occupancy is a means, not a goal: you need enough warps in flight to hide memory latency, but kernels with lots of instruction-level parallelism (GEMMs) often run best at low occupancy with many registers. Divergence matters in data-dependent code such as histograms, sorting and ragged batches.",
      code: `// divergent: even and odd lanes of the same warp take different paths
if (threadIdx.x % 2 == 0) a(); else b();
// warp-uniform: whole warps take the same path, no divergence
if ((threadIdx.x / 32) % 2 == 0) a(); else b();

// how many 256-thread blocks of this kernel fit on one SM?
int blocksPerSM;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, my_kernel, 256, 0);`,
      formulas: ["occupancy = active warps per SM / max warps per SM", "register limit: warps ≤ registers per SM / (registers per thread × 32)", "Little's law: bytes in flight needed = bandwidth × latency"],
      docs: [BP, NCU],
      lectures: [L(8, "CUDA Performance Checklist", true)],
    },
    {
      id: "roofline", level: "Intermediate", title: "Roofline model and arithmetic intensity",
      explain: "Arithmetic intensity I is FLOPs divided by bytes moved from DRAM. Attainable performance is min(peak compute, I × peak bandwidth). The ridge point I* = peak FLOP/s ÷ peak bandwidth separates memory-bound kernels (left) from compute-bound ones (right). The 'speed of light' tables in GPU MODE problem statements are this calculation.",
      why: "It tells you which optimizations can help before you write code. A memory-bound kernel will not get faster from Tensor Cores; it needs fewer bytes (fusion, lower precision, better reuse). A compute-bound one needs faster math units or less wasted work.",
      code: `def roofline(flops, bytes_moved, peak_flops, peak_bw):
    intensity = flops / bytes_moved            # FLOP per byte
    attainable = min(peak_flops, intensity * peak_bw)
    return intensity, flops / attainable       # lower-bound runtime in seconds

# fp16 vector add, N elements: 1 FLOP per element, 3 x 2 bytes per element
N = 16384 * 16384
# fill in your GPU's datasheet peaks (FLOP/s, bytes/s)
print(roofline(N, 6 * N, peak_flops=PEAK_FLOPS, peak_bw=PEAK_BW))`,
      formulas: ["I = FLOPs / bytes", "P = min(P_peak, I · BW_peak)", "I* = P_peak / BW_peak", "GEMM M×N×K: FLOPs = 2MNK, ideal bytes = s·(MK + KN + MN) for element size s"],
      docs: [{ t: "Williams, Waterman, Patterson: Roofline (CACM 2009)", u: "https://doi.org/10.1145/1498765.1498785" }, PERF, NCU],
      lectures: [L(8, "CUDA Performance Checklist", true)],
    },
    {
      id: "nsight", level: "Intermediate", title: "Nsight Systems and Nsight Compute",
      explain: "Nsight Systems (nsys) records a timeline of CPU threads, CUDA API calls, kernels, copies and the gaps between them; use it first to find which kernel or idle gap matters. Nsight Compute (ncu) profiles individual kernels: achieved DRAM, L2 and shared-memory throughput, SM utilization, occupancy, warp stall reasons, roofline position and source-level hotspots.",
      why: "Profiling turns guesses into evidence. 'Memory-bound at 85% of DRAM peak' means only moving fewer bytes can help; 'mostly stalled on long scoreboard' points to latency rather than bandwidth.",
      code: `# timeline of the whole run
nsys profile -o timeline --trace=cuda,nvtx python bench.py

# detailed metrics for one launch of one kernel
ncu --set full -k regex:my_kernel -c 1 -o report python bench.py
# open report.ncu-rep: GPU Speed Of Light, Memory Workload Analysis, Warp State Statistics`,
      formulas: ["% of peak = achieved throughput / peak throughput", "well-overlapped kernel time ≈ max(compute time, memory time)"],
      docs: [{ t: "Nsight Systems user guide", u: "https://docs.nvidia.com/nsight-systems/UserGuide/index.html" }, NCU, { t: "GPU MODE: Nsight Compute profiling in reference-kernels", u: "https://github.com/gpu-mode/reference-kernels/blob/main/docs/ncu-profiling.md" }],
      lectures: [L(1, "Profiling and Integrating CUDA kernels in PyTorch", true), L(16, "On Hands profiling", false)],
    },
    {
      id: "reductions", level: "Intermediate", title: "Parallel reductions and scan",
      explain: "Reduce N values with a tree: each thread first accumulates several elements serially, warps combine with shuffle instructions, and blocks combine through shared memory followed by a second pass or atomics. Scan (prefix sum) uses the same up-sweep and down-sweep structure and underlies stream compaction, sorting and histograms.",
      why: "Reductions appear in softmax, normalization layers, losses, quantization scales and histograms. They are memory-bound: the goal is reading every byte once at full bandwidth while keeping synchronization overhead small.",
      code: `__device__ float warpSum(float v) {
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_down_sync(0xffffffff, v, off);   // register-to-register, no shared memory
  return v;                                       // lane 0 holds the warp total
}

__global__ void sum(const float* x, float* out, int n) {   // *out must start at 0
  float v = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    v += x[i];                                    // grid-stride: many elements per thread
  v = warpSum(v);
  __shared__ float partial[32];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  if (lane == 0) partial[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = (lane < blockDim.x / 32) ? partial[lane] : 0.f;
    v = warpSum(v);
    if (lane == 0) atomicAdd(out, v);             // one atomic per block; order is nondeterministic
  }
}`,
      formulas: ["tree depth = ⌈log₂ N⌉ steps, work = N − 1 additions", "floating-point error bound: O(log N · ε) for a tree vs O(N · ε) for a serial sum"],
      docs: [{ t: "Harris: Optimizing Parallel Reduction in CUDA (NVIDIA)", u: "https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf" }, { t: "CUB (CCCL) documentation", u: "https://nvidia.github.io/cccl/unstable/cub/" }, { t: "GPU Gems 3, ch. 39: Parallel Prefix Sum (Scan)", u: "https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda" }],
      lectures: [L(9, "Reductions", true), L(20, "Scan Algorithm", false), L(24, "Scan at the Speed of Light", false)],
    },
    {
      id: "matmul-tiling", level: "Intermediate", title: "Matrix multiplication and tiling",
      explain: "A naive GEMM reads every input element K times from global memory. Tiling loads a tile of A and a tile of B into shared memory once per step, then every thread computes from on-chip data. Production kernels add more levels: block tile in shared memory → warp tile → per-thread register tile, with double-buffered loads.",
      why: "Tiling raises arithmetic intensity from 0.25 FLOP/byte (fp32, naive) to roughly T/4 for a T×T tile, moving GEMM from memory-bound to compute-bound. Attention, MoE layers and convolutions (via implicit GEMM) are all GEMM variants.",
      code: `#define T 32
__global__ void sgemm_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
  __shared__ float As[T][T], Bs[T][T];
  int row = blockIdx.y * T + threadIdx.y, col = blockIdx.x * T + threadIdx.x;
  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += T) {
    As[threadIdx.y][threadIdx.x] = (row < M && k0 + threadIdx.x < K) ? A[row * K + k0 + threadIdx.x] : 0.f;
    Bs[threadIdx.y][threadIdx.x] = (k0 + threadIdx.y < K && col < N) ? B[(k0 + threadIdx.y) * N + col] : 0.f;
    __syncthreads();
    for (int k = 0; k < T; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();
  }
  if (row < M && col < N) C[row * N + col] = acc;
}
// launch: dim3 block(T, T); dim3 grid(ceil(N / T), ceil(M / T));`,
      formulas: ["FLOPs = 2·M·N·K", "per K-step: (BM + BN)·BK elements loaded for 2·BM·BN·BK FLOPs", "fp32 square tile T: intensity ≈ 2T³ / (8T²) = T/4 FLOP/byte"],
      docs: [{ t: "NVIDIA Matrix Multiplication Background", u: "https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html" }, CUTLASS],
      lectures: [L(15, "CUTLASS", false), L(57, "CuTE", true)],
    },
    {
      id: "triton", level: "Intermediate", title: "Triton programming",
      explain: "Triton is a Python DSL in which you write the computation for one program instance (a block) operating on tiles of values. The compiler handles the mapping to threads, coalescing, shared-memory staging and much of the Tensor Core usage; you choose tile sizes, masking and loop structure.",
      why: "It allows fast iteration on fused, memory-bound and GEMM-like kernels, and many GPU MODE submissions and production kernels are written in it. Knowing what Triton automates tells you what you would have to do by hand in CUDA, and where it may fall short.",
      code: `import torch, triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n                          # guard the tail
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

def add(x, y):
    out = torch.empty_like(x)
    n = x.numel()
    add_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)
    return out`,
      formulas: ["programs launched = ⌈n / BLOCK⌉", "tuning space: BLOCK sizes × num_warps × num_stages"],
      docs: [{ t: "Triton tutorials", u: "https://triton-lang.org/main/getting-started/tutorials/index.html" }, { t: "triton.language reference", u: "https://triton-lang.org/main/python-api/triton.language.html" }],
      lectures: [L(14, "Practitioner's Guide to Triton", true), L(29, "Triton Internals", true), L(104, "Gluon: Tile-Based GPU Programming with Low-Level Control", true)],
    },
    {
      id: "fusion", level: "Intermediate", title: "Kernel fusion",
      explain: "Running each operation as its own kernel writes every intermediate result to DRAM and reads it back, and pays a launch per operation. Fusion computes the chain in registers inside one kernel: bias + activation + residual + quantization in a GEMM epilogue, or softmax inside attention.",
      why: "For memory-bound chains, runtime is roughly bytes moved, so fusing k elementwise operations can cut traffic close to k-fold. torch.compile, Liger Kernel and FlashAttention are all forms of fusion.",
      code: `@triton.jit
def bias_gelu_residual(x_ptr, b_ptr, r_ptr, out_ptr, n, cols, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m) + tl.load(b_ptr + offs % cols, mask=m)
    g = 0.5 * x * (1 + tl.erf(x * 0.7071067811865476))      # exact GELU, in registers
    tl.store(out_ptr + offs, g + tl.load(r_ptr + offs, mask=m), mask=m)
# unfused PyTorch (x + b -> gelu -> + r) runs 3 kernels and writes 2 intermediates to DRAM`,
      formulas: ["unfused traffic ≈ Σ over ops (bytes read + bytes written)", "fused traffic ≈ inputs read once + output written once"],
      docs: [{ t: "PyTorch torch.compile", u: "https://pytorch.org/docs/stable/torch.compiler.html" }, CUTLASS],
      lectures: [L(18, "Fused Kernels", true), L(28, "Liger Kernel", false), L(79, "Mirage (MPK): Compiling LLMs into Mega Kernels", true)],
    },
    {
      id: "cuda-graphs", level: "Intermediate", title: "CUDA Graphs",
      explain: "Every kernel launch costs CPU and driver time, on the order of microseconds. A CUDA Graph records a sequence of kernels and copies once (for example via stream capture) and replays the whole dependency graph with a single launch. Shapes and pointers are fixed at capture time, so frameworks capture one graph per shape bucket or update node parameters.",
      why: "In LLM decoding the kernels are small and the GPU can sit idle between launches; graphs remove most CPU launch overhead and are standard in vLLM, SGLang and TensorRT-LLM. Microsecond-scale benchmarks are sensitive to this.",
      code: `cudaStream_t s; cudaStreamCreate(&s);
cudaGraph_t graph; cudaGraphExec_t exec;

cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
for (int l = 0; l < layers; ++l)
  layer_kernel<<<grid, block, 0, s>>>(buf, l);   // recorded, not executed
cudaStreamEndCapture(s, &graph);
cudaGraphInstantiate(&exec, graph, 0);           // CUDA 12 signature

for (int step = 0; step < steps; ++step)
  cudaGraphLaunch(exec, s);                      // one launch replays every kernel
cudaStreamSynchronize(s);`,
      formulas: ["launch-bound when Σ kernel time < launches × per-launch overhead", "graph savings ≈ (launches − 1) × per-launch overhead"],
      docs: [PG, { t: "Getting Started with CUDA Graphs (NVIDIA blog)", u: "https://developer.nvidia.com/blog/cuda-graphs/" }, { t: "PyTorch CUDA Graphs", u: "https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs" }],
      lectures: [],
    },
    {
      id: "tensor-cores", level: "Advanced", title: "Tensor Cores",
      explain: "Tensor Cores execute small matrix multiply-accumulate operations per instruction (a warp-level WMMA tile is 16×16×16) at far higher throughput than the regular FP32 pipes, for low-precision inputs (FP16, BF16, TF32, INT8, FP8, and FP4/FP6 on Blackwell) with higher-precision accumulation. They are programmed through WMMA, PTX mma / wgmma (Hopper) / tcgen05 (datacenter Blackwell), or libraries such as CUTLASS/CuTe and Triton's tl.dot.",
      why: "On recent GPUs most of the peak FLOPs exist only on Tensor Cores. Using them shifts the bottleneck to feeding operands: asynchronous copies, TMA, and swizzled shared-memory layouts become the real work.",
      code: `#include <mma.h>
using namespace nvcuda;
// one warp computes a 16x16 tile: C = A (fp16, row-major) x B (fp16, col-major), fp32 accumulate
__global__ void wmma_tile(const half* A, const half* B, float* C) {
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.0f);
  wmma::load_matrix_sync(a, A, 16);
  wmma::load_matrix_sync(b, B, 16);
  wmma::mma_sync(c, a, b, c);
  wmma::store_matrix_sync(C, c, 16, wmma::mem_row_major);
}`,
      formulas: ["one 16×16×16 MMA = 2·16·16·16 = 8192 FLOPs", "speed of light = max(FLOPs / Tensor Core peak, bytes / DRAM bandwidth)"],
      docs: [PG, PTX, CUTLASS],
      lectures: [L(23, "Tensor Cores", false), L(36, "CUTLASS and Flash Attention 3", true), L(86, "Introduction to CuTeDSL (for NVIDIA competition)", false)],
    },
    {
      id: "precision", level: "Advanced", title: "FP16, BF16, FP8 and quantization",
      explain: "Number formats trade range for precision. FP16 has 5 exponent and 10 mantissa bits; BF16 has 8 and 7 (FP32's range, less precision). FP8 comes as E4M3 (max 448) and E5M2 (max 57344). FP4 E2M1 (max 6) is used with block scales: MXFP4 shares one E8M0 scale per 32 elements, NVFP4 one FP8 E4M3 scale per 16 elements plus a per-tensor FP32 scale. Quantization maps x to round(x / s) with a scale chosen per tensor, channel, token group or block.",
      why: "Halving the bits halves the bytes moved and, on Tensor Cores, roughly doubles peak throughput, so precision is a lever for both memory-bound and compute-bound kernels. The price is error: scale granularity and accumulation precision decide accuracy. Several GPU MODE problems (fp8_quant, the NVFP4 and MXFP4 sets) are about exactly this trade-off.",
      code: `import torch
def quantize_fp8_per_group(x, group=128, eps=1e-10):
    g = x.view(x.shape[0], -1, group)                          # [rows, groups, group]
    scale = g.abs().amax(dim=-1, keepdim=True).clamp(min=eps) / 448.0
    q = (g / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view_as(x), scale.squeeze(-1)                    # dequant: q.float() * scale`,
      formulas: ["value = (−1)^s · 2^(e − bias) · 1.m", "scale s = max|x| / Q_max; x_q = clamp(round(x / s))", "Q_max: E4M3 = 448, E5M2 = 57344, E2M1 = 6", "bytes per element: FP32 4, BF16/FP16 2, FP8 1, FP4 0.5 (+ scales)"],
      docs: [{ t: "Transformer Engine: FP8 primer (NVIDIA)", u: "https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html" }, { t: "Micikevicius et al.: FP8 Formats for Deep Learning", u: "https://arxiv.org/abs/2209.05433" }, { t: "OCP Microscaling (MX) Formats specification v1.0", u: "https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf" }, { t: "Introducing NVFP4 (NVIDIA blog)", u: "https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/" }],
      lectures: [L(7, "Advanced Quantization", false), L(30, "Quantized training", true), L(34, "Low Bit Triton Kernels", false), L(84, "Numerics and AI", true)],
    },
    {
      id: "flashattention", level: "Advanced", title: "FlashAttention",
      explain: "Standard attention writes the N×N score matrix S = QKᵀ to DRAM. FlashAttention tiles Q, K and V into on-chip blocks and computes softmax incrementally with an online softmax: a running max m and running sum ℓ are rescaled as each new key block arrives, so S never leaves on-chip memory. FlashAttention-2 improves work partitioning across warps; FlashAttention-3 uses Hopper's asynchronous features (warp specialization, TMA, wgmma) and FP8.",
      why: "It turns attention from quadratic DRAM traffic into a compute-bound kernel. The same online-softmax trick reappears in decode kernels (split-K / flash-decoding) and in MLA kernels like the ones in GPU MODE competitions.",
      code: `# online softmax over key blocks for one query row q (NumPy-style pseudocode)
m, l, acc = -inf, 0.0, zeros(d)
for Kb, Vb in blocks(K, V):
    s = q @ Kb.T * scale                  # scores for this block only
    m_new = max(m, s.max())
    p = exp(s - m_new)
    l = l * exp(m - m_new) + p.sum()       # rescale the old sum
    acc = acc * exp(m - m_new) + p @ Vb    # rescale the old output
    m = m_new
out = acc / l`,
      formulas: ["softmax(x)ᵢ = exp(xᵢ − m) / Σⱼ exp(xⱼ − m), m = max x", "ℓ' = ℓ · e^(m − m') + Σ e^(s − m')", "HBM accesses: standard Θ(Nd + N²) vs FlashAttention Θ(N²d² / M), M = on-chip memory size"],
      docs: [{ t: "Dao et al.: FlashAttention (2022)", u: "https://arxiv.org/abs/2205.14135" }, { t: "Dao: FlashAttention-2 (2023)", u: "https://arxiv.org/abs/2307.08691" }, { t: "Shah et al.: FlashAttention-3 (2024)", u: "https://arxiv.org/abs/2407.08608" }],
      lectures: [L(12, "Flash Attention", true), L(36, "CUTLASS and Flash Attention 3", true), L(40, "Flash Infer", false)],
    },
    {
      id: "hopper-blackwell", level: "Advanced", title: "Hopper and Blackwell architecture",
      explain: "Hopper (H100/H200, sm_90) added thread block clusters with distributed shared memory, the Tensor Memory Accelerator (TMA) for asynchronous bulk tensor copies, warpgroup MMA (wgmma) issued by four warps together, and FP8 Tensor Cores. Datacenter Blackwell (B200, sm_100) adds 5th-generation Tensor Cores with FP4/FP6 and block-scaled formats, Tensor Memory (TMEM) that holds MMA accumulators, single-thread-issued tcgen05 instructions and two-SM cooperative MMA. Workstation Blackwell (sm_120, e.g. RTX PRO cards) supports the new low-precision formats but has a different MMA path, so B200 kernels do not port as-is; check the tuning guides.",
      why: "Peak performance on these GPUs needs an asynchronous pipeline: a producer warp issues TMA loads into a multi-stage shared-memory ring while consumer warps issue MMAs, synchronized with mbarriers (warp specialization). Ampere-style kernels leave most of the Tensor Core throughput unused.",
      code: `// warp-specialized pipeline: structure only, not a complete kernel
// producer warp
for (int k = 0; k < K_TILES; ++k) {
  wait(empty[s]);                          // is the slot free?
  tma_load(smem_A[s], smem_B[s], full[s]); // async bulk copy, signals full[s]
  s = (s + 1) % STAGES;
}
// consumer warpgroup
for (int k = 0; k < K_TILES; ++k) {
  wait(full[s]);                           // has the data landed?
  mma_async(acc, smem_A[s], smem_B[s]);    // wgmma (Hopper) / tcgen05.mma (Blackwell)
  release(empty[s]);                       // once the MMA has consumed the slot
  s = (s + 1) % STAGES;
}`,
      formulas: ["stages needed ≈ load latency / time to consume one stage", "speed of light = max(FLOPs / Tensor Core peak, bytes / DRAM bandwidth)"],
      docs: [{ t: "NVIDIA Hopper Tuning Guide", u: "https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html" }, { t: "NVIDIA Blackwell Tuning Guide", u: "https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html" }, PTX, CUTLASS],
      lectures: [L(36, "CUTLASS and Flash Attention 3", true), L(57, "CuTE", true), L(86, "Introduction to CuTeDSL (for NVIDIA competition)", false)],
    },
    {
      id: "multi-gpu", level: "Advanced", title: "Multi-GPU communication and NCCL",
      explain: "NCCL implements collectives (all-reduce, all-gather, reduce-scatter, all-to-all, broadcast) over NVLink/NVSwitch inside a node and InfiniBand or RoCE across nodes, using ring and tree algorithms. Tensor parallelism wraps GEMMs in all-reduce or reduce-scatter/all-gather; expert parallelism (MoE) uses all-to-all dispatch and combine. Overlapping communication with computation, for example a GEMM fused with reduce-scatter, hides it.",
      why: "At scale, inference and training time is often communication time. Knowing algorithm vs bus bandwidth, the latency-bound small-message regime vs the bandwidth-bound large-message regime, and how to overlap tells you whether a faster kernel will matter at all.",
      code: `import os, torch, torch.distributed as dist
dist.init_process_group("nccl")              # launch: torchrun --nproc-per-node=8 this.py
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
rank = dist.get_rank()
x = torch.full((1 << 20,), float(rank), device="cuda")
dist.all_reduce(x, op=dist.ReduceOp.SUM)     # every rank now holds 0 + 1 + ... + 7
torch.cuda.synchronize()`,
      formulas: ["ring all-reduce time ≈ 2(p − 1)/p · S/B + 2(p − 1)·α", "all-reduce bus bandwidth = algorithm bandwidth × 2(p − 1)/p", "S = bytes, B = link bandwidth, p = ranks, α = per-step latency"],
      docs: [{ t: "NCCL user guide", u: "https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html" }, { t: "nccl-tests: performance metrics explained", u: "https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md" }, { t: "torch.distributed", u: "https://pytorch.org/docs/stable/distributed.html" }],
      lectures: [L(17, "GPU Collective Communication (NCCL)", true), L(67, "NCCL & NVSHMEM", false), L(78, "Iris: Multi-GPU Programming in Triton", true), L(13, "Ring Attention", true)],
    },
  ];
})();
