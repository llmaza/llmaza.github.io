// CUDA & COSMOS / Experiment 03 / Stage E03: memory-latency, ILP and TLP microbenchmarks (sm_120).
// New code only; the N-body kernels (src/nbody.cu, src/e00..e02) are not modified.
//
// Every latency measurement is a *dependent* chain: the address of load k+1 is the value returned by load k,
// so loads cannot overlap. Loads and clock reads are inline PTX `asm volatile` (not removable, not reordered
// relative to each other); SASS is checked by benchmarks/e03_analyze.py. Timing: clock64 (SM cycles) and
// %globaltimer (ns). The final clock read does not wait for the last load's data, so each sample may
// under-count by at most one load latency out of L (L >= 2048 loads per sample: <= 0.05% error).
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) \
    throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(e_)); } while (0)

namespace {
// ---------------------------------------------------------------- device helpers
__device__ __forceinline__ uint64_t clk() { uint64_t c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory"); return c; }
__device__ __forceinline__ uint64_t gtm() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }

// Global 64-bit pointer load with a PTX cache operator.
// OP: 0 default, 1 .ca, 2 .cg, 3 .cs, 4 .lu, 5 .cv, 6 .nc
template <int OP> __device__ __forceinline__ uint64_t ldg(uint64_t p) {
    uint64_t v;
    if constexpr (OP == 0) asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    else if constexpr (OP == 1) asm volatile("ld.global.ca.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    else if constexpr (OP == 2) asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    else if constexpr (OP == 3) asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    else if constexpr (OP == 4) asm volatile("ld.global.lu.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    else if constexpr (OP == 5) asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    else asm volatile("ld.global.nc.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
const char* kOpName[] = {"default", "ca", "cg", "cs", "lu", "cv", "nc"};

// ---------------------------------------------------------------- 1. control kernels
// clock overhead: two back-to-back clock reads
__global__ void k_ctrl_clock(int reps, uint64_t* cyc) {
    for (int r = 0; r < reps; ++r) { uint64_t a = clk(); uint64_t b = clk(); if (threadIdx.x == 0) cyc[r] = b - a; }
}
// dependent ALU chains, 8 ops per loop iteration, L ops per sample
// OP: 0 add.u64, 1 add.f32, 2 mul.f32, 3 fma.f32, 4 rsqrt.approx.f32 (non-FTZ, as in the N-body kernels), 5 rsqrt.approx.ftz.f32
template <int OP> __global__ void k_ctrl_alu(int L, int reps, uint64_t* cyc, uint64_t* ns, float* sink) {
    uint64_t u = threadIdx.x + 1; float f = 1.0001f + threadIdx.x * 1e-6f;
    const float a = 0.9999f, b = 1e-7f;
    for (int r = 0; r < reps; ++r) {
        uint64_t t0 = clk(), n0 = gtm();
#pragma unroll 1
        for (int i = 0; i < L; i += 8) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if constexpr (OP == 0) asm volatile("add.u64 %0, %0, 1;" : "+l"(u));
                else if constexpr (OP == 1) asm volatile("add.rn.f32 %0, %0, %1;" : "+f"(f) : "f"(b));
                else if constexpr (OP == 2) asm volatile("mul.rn.f32 %0, %0, %1;" : "+f"(f) : "f"(a));
                else if constexpr (OP == 3) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f) : "f"(a), "f"(b));
                else if constexpr (OP == 4) asm volatile("rsqrt.approx.f32 %0, %0;" : "+f"(f));
                else asm volatile("rsqrt.approx.ftz.f32 %0, %0;" : "+f"(f));
            }
        }
        uint64_t t1 = clk(), n1 = gtm();
        if (threadIdx.x == 0) { cyc[r] = t1 - t0; ns[r] = n1 - n0; }
    }
    sink[threadIdx.x] = f + float(u);
}

// ---------------------------------------------------------------- 2/3/4. global pointer chase
// One thread (or a full warp on the same chain = broadcast). `warm` untimed loads first, then `reps`
// samples of L loads each, continuing along the same cycle.
template <int OP> __global__ void k_chase(uint64_t start, int warm, int L, int reps, uint64_t* cyc, uint64_t* ns, uint64_t* sink) {
    uint64_t p = start;
#pragma unroll 1
    for (int i = 0; i < warm; ++i) p = ldg<OP>(p);
    for (int r = 0; r < reps; ++r) {
        uint64_t t0 = clk(), n0 = gtm();
#pragma unroll 1
        for (int i = 0; i < L; i += 8) {
            p = ldg<OP>(p); p = ldg<OP>(p); p = ldg<OP>(p); p = ldg<OP>(p);
            p = ldg<OP>(p); p = ldg<OP>(p); p = ldg<OP>(p); p = ldg<OP>(p);
        }
        uint64_t t1 = clk(), n1 = gtm();
        if (threadIdx.x == 0) { cyc[r] = t1 - t0; ns[r] = n1 - n0; }
    }
    sink[threadIdx.x] = p;
}

// ---------------------------------------------------------------- 2. shared-memory chains
// Shared array of 32-bit shared-window addresses (VEC=1) or of uint4 whose .x is the next address (VEC=4).
// init holds byte offsets of the successor; the kernel rebases them to absolute shared addresses.
// starts[lane] = byte offset where each lane starts (all equal = broadcast; distinct = per-lane chains).
template <int VEC> __global__ void k_shared(const uint32_t* init, int nelem, const uint32_t* starts, int L, int reps,
                                            uint64_t* cyc, uint64_t* ns, uint32_t* sink) {
    extern __shared__ __align__(16) uint32_t sh[];
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(sh));
    for (int i = threadIdx.x; i < nelem; i += blockDim.x) {
        if constexpr (VEC == 1) sh[i] = base + init[i];
        else { sh[4 * i] = base + init[i]; sh[4 * i + 1] = 0; sh[4 * i + 2] = 0; sh[4 * i + 3] = 0; }
    }
    __syncthreads();
    uint32_t p = base + starts[threadIdx.x];
    uint32_t acc = 0;   // consumes .y/.z/.w so ptxas keeps the 128-bit load (off the dependency chain)
    for (int r = 0; r < reps; ++r) {
        uint64_t t0 = clk(), n0 = gtm();
#pragma unroll 1
        for (int i = 0; i < L; i += 8) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if constexpr (VEC == 1) asm volatile("ld.shared.u32 %0, [%0];" : "+r"(p) :: "memory");
                else { uint32_t a, b, c, d; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(p) : "memory"); p = a; acc ^= b ^ c ^ d; }
            }
        }
        uint64_t t1 = clk(), n1 = gtm();
        if (threadIdx.x == 0) { cyc[r] = t1 - t0; ns[r] = n1 - n0; }
    }
    sink[threadIdx.x] = p ^ acc;
}

// ---------------------------------------------------------------- 5. ILP: K independent chains in one thread
template <int K> __global__ void k_ilp_global(const uint64_t* starts, int warm, int L, int reps, uint64_t* cyc, uint64_t* sink) {
    uint64_t p[K];
#pragma unroll
    for (int k = 0; k < K; ++k) p[k] = starts[k];
#pragma unroll 1
    for (int i = 0; i < warm; ++i) {   // warm: chains are spaced nodes/K apart, so K*warm = nodes covers the cycle once
#pragma unroll
        for (int k = 0; k < K; ++k) p[k] = ldg<0>(p[k]);
    }
    for (int r = 0; r < reps; ++r) {
        uint64_t t0 = clk();
#pragma unroll 1
        for (int i = 0; i < L; i += 4) {
#pragma unroll
            for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int k = 0; k < K; ++k) p[k] = ldg<0>(p[k]);
        }
        uint64_t t1 = clk();
        if (threadIdx.x == 0) cyc[r] = t1 - t0;
    }
    uint64_t s = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) s ^= p[k];
    sink[threadIdx.x] = s;
}
template <int K> __global__ void k_ilp_shared(const uint32_t* init, int nelem, const uint32_t* starts, int L, int reps, uint64_t* cyc, uint32_t* sink) {
    extern __shared__ __align__(16) uint32_t sh[];
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(sh));
    for (int i = threadIdx.x; i < nelem; i += blockDim.x) sh[i] = base + init[i];
    __syncthreads();
    uint32_t p[K];
#pragma unroll
    for (int k = 0; k < K; ++k) p[k] = base + starts[k];
    for (int r = 0; r < reps; ++r) {
        uint64_t t0 = clk();
#pragma unroll 1
        for (int i = 0; i < L; i += 4) {
#pragma unroll
            for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int k = 0; k < K; ++k) asm volatile("ld.shared.u32 %0, [%0];" : "+r"(p[k]) :: "memory");
        }
        uint64_t t1 = clk();
        if (threadIdx.x == 0) cyc[r] = t1 - t0;
    }
    uint32_t s = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) s ^= p[k];
    sink[threadIdx.x] = s;
}

// ---------------------------------------------------------------- 6. TLP: W warps on one SM, one chain per warp
// All lanes of a warp follow the same chain (broadcast, like the N-body j-loads). One block -> one SM.
// Per rep: __syncthreads, each warp records its own [t0, t1] (clock64 is per SM, so warps are comparable).
__global__ void k_tlp_global(const uint64_t* starts, int warm, int L, int reps, uint64_t* t01, uint64_t* sink) {
    const int w = threadIdx.x / 32, W = blockDim.x / 32;
    uint64_t p = starts[w];
#pragma unroll 1
    for (int i = 0; i < warm; ++i) p = ldg<0>(p);
    for (int r = 0; r < reps; ++r) {
        __syncthreads();
        uint64_t t0 = clk();
#pragma unroll 1
        for (int i = 0; i < L; i += 8) {
            p = ldg<0>(p); p = ldg<0>(p); p = ldg<0>(p); p = ldg<0>(p);
            p = ldg<0>(p); p = ldg<0>(p); p = ldg<0>(p); p = ldg<0>(p);
        }
        uint64_t t1 = clk();
        if ((threadIdx.x & 31) == 0) { t01[2 * (r * W + w)] = t0; t01[2 * (r * W + w) + 1] = t1; }
    }
    sink[threadIdx.x] = p;
}
__global__ void k_tlp_shared(const uint32_t* init, int nelem, const uint32_t* starts, int L, int reps, uint64_t* t01, uint32_t* sink) {
    extern __shared__ __align__(16) uint32_t sh[];
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(sh));
    for (int i = threadIdx.x; i < nelem; i += blockDim.x) sh[i] = base + init[i];
    __syncthreads();
    const int w = threadIdx.x / 32, W = blockDim.x / 32;
    uint32_t p = base + starts[w];
    for (int r = 0; r < reps; ++r) {
        __syncthreads();
        uint64_t t0 = clk();
#pragma unroll 1
        for (int i = 0; i < L; i += 8) {
#pragma unroll
            for (int k = 0; k < 8; ++k) asm volatile("ld.shared.u32 %0, [%0];" : "+r"(p) :: "memory");
        }
        uint64_t t1 = clk();
        if ((threadIdx.x & 31) == 0) { t01[2 * (r * W + w)] = t0; t01[2 * (r * W + w) + 1] = t1; }
    }
    sink[threadIdx.x] = p;
}

// ---------------------------------------------------------------- N-body-like streams
// Global: float4 array; element i's (.x,.y) hold the 64-bit address of element (i + s) mod N. Loaded with
// ld.global.nc.v4.u32 (the naive kernel's LDG.E.128.CONSTANT), one warp, all lanes on the same address.
// Pass 1 and pass 2 (N/s loads each) are timed separately within one launch.
__global__ void k_stream_global(uint64_t start, int count, uint64_t* cyc, uint64_t* ns, uint64_t* sink) {
    uint64_t p = start;
    uint32_t acc = 0;   // consumes .z/.w so ptxas keeps the 128-bit load (off the dependency chain)
    for (int pass = 0; pass < 2; ++pass) {
        uint64_t t0 = clk(), n0 = gtm();
#pragma unroll 1
        for (int i = 0; i < count; i += 4) {   // count is a multiple of 4 (checked on the host)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t a, b, c, d;
                asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p) : "memory");
                p = (uint64_t(b) << 32) | a; acc ^= c ^ d;
            }
        }
        uint64_t t1 = clk(), n1 = gtm();
        if (threadIdx.x == 0) { cyc[pass] = t1 - t0; ns[pass] = n1 - n0; }
    }
    sink[threadIdx.x] = p ^ acc;
}
// L2 flush: stream-read a large buffer with the whole GPU.
__global__ void k_flush(const uint4* buf, size_t n, uint32_t* sink) {
    uint32_t s = 0;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) { uint4 v = buf[i]; s ^= v.x ^ v.w; }
    if (s == 0x12345678u) sink[0] = s;
}
__global__ void k_build(char* base, const uint64_t* off, const uint32_t* next, size_t nodes) {
    size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (i < nodes) *reinterpret_cast<uint64_t*>(base + off[i]) = reinterpret_cast<uint64_t>(base + off[next[i]]);
}

// ---------------------------------------------------------------- host helpers
std::string jarr(const std::vector<double>& v) {
    std::ostringstream o; o.precision(7); o << '[';
    for (size_t i = 0; i < v.size(); ++i) o << (i ? "," : "") << v[i];
    return o.str() + ']';
}
std::string g_tag;   // --tag: repeat label inserted into every JSON line
void append(const std::string& path, const std::string& line) {
    std::ofstream f(path, std::ios::app); if (!f) throw std::runtime_error("cannot write " + path);
    f << (g_tag.empty() ? line : "{\"tag\":\"" + g_tag + "\"," + line.substr(1)) << '\n';
}
template <class T> std::vector<T> dl(const T* d, size_t n) { std::vector<T> h(n); CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
template <class T> T* up(const std::vector<T>& h) { T* d; CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(T))); CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
struct Dev { template <class T> T* get(size_t n) { void* p; CUDA_CHECK(cudaMalloc(&p, n * sizeof(T))); ptrs.push_back(p); return static_cast<T*>(p); }
             ~Dev() { for (void* p : ptrs) cudaFree(p); } std::vector<void*> ptrs; };

// Sattolo's algorithm: a uniformly random single cycle over n nodes. Returns next[] and the visiting order.
void random_cycle(size_t n, uint64_t seed, std::vector<uint32_t>& next, std::vector<uint32_t>& order) {
    order.resize(n); std::iota(order.begin(), order.end(), 0u);
    std::mt19937_64 g(seed);
    for (size_t i = n - 1; i > 0; --i) { std::uniform_int_distribution<size_t> d(0, i - 1); std::swap(order[i], order[d(g)]); }
    next.assign(n, 0);
    for (size_t i = 0; i < n; ++i) next[order[i]] = order[(i + 1) % n];
}

// Build a chase buffer of ws bytes. Patterns:
//   random  : one node per 128 B line, all lines, random cycle
//   seq     : one node per 128 B line, all lines, in address order (stride 128 B)
//   page64k : one node per 64 KiB region (random 128 B-aligned offset inside it), random cycle
//   page2m  : one node per 2 MiB region (random 128 B-aligned offset inside it), random cycle
struct Chase { char* base = nullptr; size_t ws = 0, nodes = 0; std::vector<uint64_t> off; std::vector<uint32_t> order; };
Chase build_chase(size_t ws, const std::string& pattern, uint64_t seed) {
    Chase c; c.ws = ws;
    size_t stride = pattern == "page64k" ? (64u << 10) : pattern == "page2m" ? (2u << 20) : 128;
    c.nodes = ws / stride;
    if (c.nodes < 2) throw std::runtime_error("working set too small for pattern");
    std::mt19937_64 g(seed ^ 0x9e3779b97f4a7c15ULL);
    c.off.resize(c.nodes);
    for (size_t i = 0; i < c.nodes; ++i) c.off[i] = i * stride + (stride > 128 ? (g() % (stride / 128)) * 128 : 0);
    std::vector<uint32_t> next;
    if (pattern == "seq") { next.resize(c.nodes); c.order.resize(c.nodes); for (size_t i = 0; i < c.nodes; ++i) { next[i] = uint32_t((i + 1) % c.nodes); c.order[i] = uint32_t(i); } }
    else random_cycle(c.nodes, seed, next, c.order);
    CUDA_CHECK(cudaMalloc(&c.base, ws));
    uint64_t* doff = up(c.off); uint32_t* dnext = up(next);
    k_build<<<unsigned((c.nodes + 255) / 256), 256>>>(c.base, doff, dnext, c.nodes);
    CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(doff); cudaFree(dnext);
    return c;
}
// L2 flush: stream-read 256 MiB (4x the 64 MiB L2) of unrelated data with the whole GPU before a launch, so that
// lines touched by an earlier launch (another op, K or W) cannot be hits in the next one.
struct Flusher {
    uint4* buf = nullptr; uint32_t* s = nullptr; size_t n = (size_t(256) << 20) / 16;
    Flusher() { CUDA_CHECK(cudaMalloc(&buf, n * 16)); CUDA_CHECK(cudaMalloc(&s, 4)); CUDA_CHECK(cudaMemset(buf, 1, n * 16)); }
    ~Flusher() { cudaFree(buf); cudaFree(s); }
    void operator()() { k_flush<<<82 * 8, 256>>>(buf, n, s); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize()); }
};
uint64_t node_addr(const Chase& c, size_t order_pos) { return reinterpret_cast<uint64_t>(c.base + c.off[c.order[order_pos % c.nodes]]); }

std::vector<double> per(const std::vector<uint64_t>& c, double div) { std::vector<double> v; for (auto x : c) v.push_back(double(x) / div); return v; }
std::vector<size_t> parse_sizes(const std::string& s) {
    std::vector<size_t> v; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) {
        double x = std::stod(t); char u = t.back();
        v.push_back(size_t(x * (u == 'K' ? 1024.0 : u == 'M' ? 1048576.0 : 1.0)));
    }
    return v;
}
std::vector<int> parse_ints(const std::string& s) { std::vector<int> v; std::stringstream ss(s); std::string t; while (std::getline(ss, t, ',')) v.push_back(std::stoi(t)); return v; }

// ---------------------------------------------------------------- modes
void mode_control(int launches, const std::string& out) {
    Dev d; const int L = 4096, R = 31;
    auto* cyc = d.get<uint64_t>(R); auto* ns = d.get<uint64_t>(R); auto* fs = d.get<float>(32);
    for (int l = 0; l < launches; ++l) {
        k_ctrl_clock<<<1, 1>>>(R, cyc); CUDA_CHECK(cudaDeviceSynchronize());
        append(out, "{\"stage\":\"E03\",\"bench\":\"control_clock\",\"launch\":" + std::to_string(l) + ",\"cycles\":" + jarr(per(dl(cyc, R), 1)) + "}");
        const char* names[] = {"iadd64", "fadd", "fmul", "ffma", "rsqrt_nonftz", "rsqrt_ftz"};
        for (int op = 0; op < 6; ++op) {
            switch (op) {
                case 0: k_ctrl_alu<0><<<1, 1>>>(L, R, cyc, ns, fs); break;
                case 1: k_ctrl_alu<1><<<1, 1>>>(L, R, cyc, ns, fs); break;
                case 2: k_ctrl_alu<2><<<1, 1>>>(L, R, cyc, ns, fs); break;
                case 3: k_ctrl_alu<3><<<1, 1>>>(L, R, cyc, ns, fs); break;
                case 4: k_ctrl_alu<4><<<1, 1>>>(L, R, cyc, ns, fs); break;
                default: k_ctrl_alu<5><<<1, 1>>>(L, R, cyc, ns, fs); break;
            }
            CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
            auto c = dl(cyc, R), n = dl(ns, R);
            append(out, std::string("{\"stage\":\"E03\",\"bench\":\"control_alu\",\"op\":\"") + names[op] + "\",\"launch\":" + std::to_string(l) +
                   ",\"L\":" + std::to_string(L) + ",\"cycles_per_op\":" + jarr(per(c, L)) + ",\"ns_per_op\":" + jarr(per(n, L)) + "}");
        }
    }
    std::printf("control done\n");
}

template <int OP> void run_chase(uint64_t start, int warm, int L, int R, int threads, uint64_t* cyc, uint64_t* ns, uint64_t* sink) {
    k_chase<OP><<<1, threads>>>(start, warm, L, R, cyc, ns, sink);
}
void chase_dispatch(int op, uint64_t start, int warm, int L, int R, int threads, uint64_t* cyc, uint64_t* ns, uint64_t* sink) {
    switch (op) {
        case 0: run_chase<0>(start, warm, L, R, threads, cyc, ns, sink); break;
        case 1: run_chase<1>(start, warm, L, R, threads, cyc, ns, sink); break;
        case 2: run_chase<2>(start, warm, L, R, threads, cyc, ns, sink); break;
        case 3: run_chase<3>(start, warm, L, R, threads, cyc, ns, sink); break;
        case 4: run_chase<4>(start, warm, L, R, threads, cyc, ns, sink); break;
        case 5: run_chase<5>(start, warm, L, R, threads, cyc, ns, sink); break;
        default: run_chase<6>(start, warm, L, R, threads, cyc, ns, sink); break;
    }
    CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
}

// Working-set sweep.
void mode_sweep(const std::string& pattern, const std::vector<int>& ops, const std::vector<size_t>& sizes, int launches, int threads, const std::string& out) {
    Dev d; const int L = 4096, R = 31; Flusher flush;
    auto* cyc = d.get<uint64_t>(R); auto* ns = d.get<uint64_t>(R); auto* sink = d.get<uint64_t>(32);
    for (size_t ws : sizes) {
        Chase c;
        try { c = build_chase(ws, pattern, 1000 + ws); } catch (const std::exception& e) { std::printf("skip %s %zu: %s\n", pattern.c_str(), ws, e.what()); continue; }
        // nodes <= 2^20 (<= 128 MiB random): warm = one full traversal (steady state of a cyclic walk).
        // larger: warm = 16384 loads, and every launch starts at a fresh position of the cycle.
        const bool full = c.nodes <= (1u << 20);
        const int warm = int(full ? c.nodes : 16384);
        size_t cursor = 0;
        for (int op : ops)
            for (int l = 0; l < launches; ++l) {
                uint64_t start = node_addr(c, full ? size_t(l) * 7919 : cursor);
                cursor += size_t(warm) + size_t(R) * L;
                flush();
                chase_dispatch(op, start, warm, L, R, threads, cyc, ns, sink);
                auto cc = dl(cyc, R), nn = dl(ns, R);
                std::ostringstream j;
                j << "{\"stage\":\"E03\",\"bench\":\"chase\",\"pattern\":\"" << pattern << "\",\"op\":\"" << kOpName[op] << "\",\"ws_bytes\":" << ws
                  << ",\"nodes\":" << c.nodes << ",\"threads\":" << threads << ",\"launch\":" << l << ",\"warm_loads\":" << warm << ",\"L\":" << L
                  << ",\"cycles_per_load\":" << jarr(per(cc, L)) << ",\"ns_per_load\":" << jarr(per(nn, L)) << "}";
                append(out, j.str());
            }
        std::vector<double> v = per(dl(cyc, R), L); std::sort(v.begin(), v.end());
        std::printf("%-8s ws=%10zu nodes=%9zu  last-op median %.1f cycles/load\n", pattern.c_str(), ws, c.nodes, v[v.size() / 2]);
        CUDA_CHECK(cudaFree(c.base));
    }
}

// Shared-memory chains. Variants: lds32 one thread random; lds32 warp broadcast random; lds32 warp, 32 distinct
// conflict-free chains (lane l uses only words with index = l mod 32); lds128 warp broadcast sequential (tile-like).
void mode_shared(int launches, const std::string& out) {
    Dev d; const int L = 4096, R = 31;
    auto* cyc = d.get<uint64_t>(R); auto* ns = d.get<uint64_t>(R); auto* sink = d.get<uint32_t>(32);
    struct V { std::string name; int vec, threads; bool distinct, seq; int nelem; };
    const V vs[] = {{"lds32_1thread_random", 1, 1, false, false, 1024}, {"lds32_warp_broadcast_random", 1, 32, false, false, 1024},
                    {"lds32_warp_distinct_conflictfree", 1, 32, true, false, 1024}, {"lds128_warp_broadcast_seq_tile256", 4, 32, false, true, 256},
                    {"lds128_1thread_seq_tile256", 4, 1, false, true, 256}};
    for (const auto& v : vs) {
        std::vector<uint32_t> init(v.nelem), starts(32, 0);
        const uint32_t esz = v.vec == 1 ? 4 : 16;
        if (v.distinct) {   // per lane: cycle over its own 32 words (indices lane, lane+32, ...)
            const int per_lane = v.nelem / 32;
            for (int lane = 0; lane < 32; ++lane) {
                std::vector<uint32_t> nx, ord; random_cycle(per_lane, 50 + lane, nx, ord);
                for (int k = 0; k < per_lane; ++k) init[k * 32 + lane] = (nx[k] * 32 + lane) * esz;
                starts[lane] = lane * esz;
            }
        } else if (v.seq) { for (int i = 0; i < v.nelem; ++i) init[i] = ((i + 1) % v.nelem) * esz; }
        else { std::vector<uint32_t> nx, ord; random_cycle(v.nelem, 7, nx, ord); for (int i = 0; i < v.nelem; ++i) init[i] = nx[i] * esz; }
        uint32_t* dinit = up(init); uint32_t* dst = up(starts);
        for (int l = 0; l < launches; ++l) {
            const size_t smem = size_t(v.nelem) * esz;
            if (v.vec == 1) k_shared<1><<<1, v.threads, smem>>>(dinit, v.nelem, dst, L, R, cyc, ns, sink);
            else k_shared<4><<<1, v.threads, smem>>>(dinit, v.nelem, dst, L, R, cyc, ns, sink);
            CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
            std::ostringstream j;
            j << "{\"stage\":\"E03\",\"bench\":\"shared\",\"variant\":\"" << v.name << "\",\"threads\":" << v.threads << ",\"elem_bytes\":" << esz
              << ",\"nelem\":" << v.nelem << ",\"launch\":" << l << ",\"L\":" << L << ",\"cycles_per_load\":" << jarr(per(dl(cyc, R), L))
              << ",\"ns_per_load\":" << jarr(per(dl(ns, R), L)) << "}";
            append(out, j.str());
        }
        std::vector<double> x = per(dl(cyc, R), L); std::sort(x.begin(), x.end());
        std::printf("%-36s median %.2f cycles/load\n", v.name.c_str(), x[x.size() / 2]);
        cudaFree(dinit); cudaFree(dst);
    }
}

template <int K> void ilp_g(const Chase& c, int L, int R, uint64_t* cyc, uint64_t* sink) {
    std::vector<uint64_t> st(K); for (int k = 0; k < K; ++k) st[k] = node_addr(c, size_t(k) * (c.nodes / K));
    const int warm = c.nodes <= 65536 ? int(c.nodes / K) : 256;   // <= 8 MiB: one full traversal after the flush
    uint64_t* dst = up(st); k_ilp_global<K><<<1, 1>>>(dst, warm, L, R, cyc, sink); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize()); cudaFree(dst);
}
template <int K> void ilp_s(const uint32_t* dinit, int nelem, const std::vector<uint32_t>& order, int L, int R, uint64_t* cyc, uint32_t* sink) {
    std::vector<uint32_t> st(K); for (int k = 0; k < K; ++k) st[k] = order[size_t(k) * (nelem / K)] * 4;
    uint32_t* dst = up(st); k_ilp_shared<K><<<1, 1, nelem * 4>>>(dinit, nelem, dst, L, R, cyc, sink); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize()); cudaFree(dst);
}
void mode_ilp(const std::vector<size_t>& sizes, int launches, const std::string& out) {
    Dev d; const int L = 2048, R = 31; Flusher flush;
    auto* cyc = d.get<uint64_t>(R); auto* sink = d.get<uint64_t>(32); auto* sink32 = d.get<uint32_t>(32);
    const int Ks[] = {1, 2, 4, 8};
    auto emit = [&](const std::string& target, size_t ws, int K, int l) {
        std::ostringstream j;
        j << "{\"stage\":\"E03\",\"bench\":\"ilp\",\"target\":\"" << target << "\",\"ws_bytes\":" << ws << ",\"K\":" << K << ",\"launch\":" << l
          << ",\"L\":" << L << ",\"cycles_per_iteration\":" << jarr(per(dl(cyc, R), L)) << "}";
        append(out, j.str());
    };
    for (size_t ws : sizes) {
        Chase c = build_chase(ws, "random", 4242 + ws);
        for (int K : Ks) for (int l = 0; l < launches; ++l) {
            flush();
            if (K == 1) ilp_g<1>(c, L, R, cyc, sink); else if (K == 2) ilp_g<2>(c, L, R, cyc, sink); else if (K == 4) ilp_g<4>(c, L, R, cyc, sink); else ilp_g<8>(c, L, R, cyc, sink);
            emit("global_random", ws, K, l);
        }
        std::printf("ilp global ws=%zu done\n", ws);
        CUDA_CHECK(cudaFree(c.base));
    }
    const int nelem = 4096;   // 16 KiB of 32-bit nodes
    std::vector<uint32_t> nx, ord; random_cycle(nelem, 99, nx, ord);
    std::vector<uint32_t> init(nelem); for (int i = 0; i < nelem; ++i) init[i] = nx[i] * 4;
    uint32_t* dinit = up(init);
    for (int K : Ks) for (int l = 0; l < launches; ++l) {
        if (K == 1) ilp_s<1>(dinit, nelem, ord, L, R, cyc, sink32); else if (K == 2) ilp_s<2>(dinit, nelem, ord, L, R, cyc, sink32);
        else if (K == 4) ilp_s<4>(dinit, nelem, ord, L, R, cyc, sink32); else ilp_s<8>(dinit, nelem, ord, L, R, cyc, sink32);
        emit("shared_random", size_t(nelem) * 4, K, l);
    }
    cudaFree(dinit);
    std::printf("ilp shared done\n");
}

void mode_tlp(const std::vector<size_t>& sizes, const std::vector<int>& warps, int launches, const std::string& out) {
    Dev d; const int L = 2048, R = 15; Flusher flush;
    auto* t01 = d.get<uint64_t>(2 * R * 32); auto* sink = d.get<uint64_t>(1024); auto* sink32 = d.get<uint32_t>(1024);
    auto emit = [&](const std::string& target, size_t ws, int W, int l) {
        auto t = dl(t01, size_t(2) * R * W);
        std::vector<double> agg, perwarp;
        for (int r = 0; r < R; ++r) {
            uint64_t mn = UINT64_MAX, mx = 0;
            for (int w = 0; w < W; ++w) { uint64_t a = t[2 * (r * W + w)], b = t[2 * (r * W + w) + 1]; mn = std::min(mn, a); mx = std::max(mx, b); perwarp.push_back(double(b - a) / L); }
            agg.push_back(double(W) * L / double(mx - mn));
        }
        std::ostringstream j;
        j << "{\"stage\":\"E03\",\"bench\":\"tlp\",\"target\":\"" << target << "\",\"ws_bytes\":" << ws << ",\"warps\":" << W << ",\"launch\":" << l
          << ",\"L\":" << L << ",\"loads_per_cycle_per_sm\":" << jarr(agg) << ",\"per_warp_cycles_per_load\":" << jarr(perwarp) << "}";
        append(out, j.str());
    };
    for (size_t ws : sizes) {
        Chase c = build_chase(ws, "random", 777 + ws);
        for (int W : warps) {
            std::vector<uint64_t> st(W); for (int w = 0; w < W; ++w) st[w] = node_addr(c, size_t(w) * (c.nodes / W));
            uint64_t* dst = up(st);
            for (int l = 0; l < launches; ++l) {
                flush();
                k_tlp_global<<<1, 32 * W>>>(dst, c.nodes <= 65536 ? int(c.nodes / W) : 256, L, R, t01, sink); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
                emit("global_random", ws, W, l);
            }
            cudaFree(dst);
        }
        std::printf("tlp global ws=%zu done\n", ws);
        CUDA_CHECK(cudaFree(c.base));
    }
    const int nelem = 8192;   // 32 KiB
    std::vector<uint32_t> nx, ord; random_cycle(nelem, 123, nx, ord);
    std::vector<uint32_t> init(nelem); for (int i = 0; i < nelem; ++i) init[i] = nx[i] * 4;
    uint32_t* dinit = up(init);
    for (int W : warps) {
        std::vector<uint32_t> st(W); for (int w = 0; w < W; ++w) st[w] = ord[size_t(w) * (nelem / W)] * 4;
        uint32_t* dst = up(st);
        for (int l = 0; l < launches; ++l) {
            k_tlp_shared<<<1, 32 * W, nelem * 4>>>(dinit, nelem, dst, L, R, t01, sink32); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
            emit("shared_random", size_t(nelem) * 4, W, l);
        }
        cudaFree(dst);
    }
    cudaFree(dinit);
    std::printf("tlp shared done\n");
}

// N-body-like streams: N float4 elements, chain step s elements (s = 1: 16 B, the N-body pattern; s = 8: one load
// per 128 B line). Conditions: after_flush (256 MiB read before each launch) and back_to_back (no flush; the
// previous launch read the same data, as in the E00-E02 benchmark loops).
void mode_stream(const std::vector<int>& ns_list, int launches, const std::string& out) {
    Dev d;
    auto* cyc = d.get<uint64_t>(2); auto* nsd = d.get<uint64_t>(2); auto* sink = d.get<uint64_t>(32); Flusher flush;
    for (int n : ns_list)
        for (int s : {1, 8}) {
            std::vector<uint64_t> off(n); std::vector<uint32_t> next(n);
            for (int i = 0; i < n; ++i) { off[i] = size_t(i) * 16; next[i] = uint32_t((i + s) % n); }
            char* base; CUDA_CHECK(cudaMalloc(&base, size_t(n) * 16)); CUDA_CHECK(cudaMemset(base, 0, size_t(n) * 16));
            uint64_t* doff = up(off); uint32_t* dnext = up(next);
            k_build<<<(n + 255) / 256, 256>>>(base, doff, dnext, n); CUDA_CHECK(cudaDeviceSynchronize());
            cudaFree(doff); cudaFree(dnext);
            const int count = n / s;
            if (count % 4) throw std::runtime_error("stream count must be a multiple of 4");
            for (const char* cond : {"after_flush", "back_to_back"}) {
                std::vector<double> p1, p2, n1, n2;
                for (int l = 0; l < launches; ++l) {
                    if (std::string(cond) == "after_flush") flush();
                    k_stream_global<<<1, 32>>>(reinterpret_cast<uint64_t>(base), count, cyc, nsd, sink);
                    CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
                    auto c = dl(cyc, 2), t = dl(nsd, 2);
                    p1.push_back(double(c[0]) / count); p2.push_back(double(c[1]) / count); n1.push_back(double(t[0]) / count); n2.push_back(double(t[1]) / count);
                }
                std::ostringstream j;
                j << "{\"stage\":\"E03\",\"bench\":\"nbody_stream_global\",\"n\":" << n << ",\"step_elems\":" << s << ",\"step_bytes\":" << s * 16
                  << ",\"condition\":\"" << cond << "\",\"loads_per_pass\":" << count << ",\"pass1_cycles_per_load\":" << jarr(p1)
                  << ",\"pass2_cycles_per_load\":" << jarr(p2) << ",\"pass1_ns_per_load\":" << jarr(n1) << ",\"pass2_ns_per_load\":" << jarr(n2) << "}";
                append(out, j.str());
                std::sort(p1.begin(), p1.end()); std::sort(p2.begin(), p2.end());
                std::printf("stream N=%6d step=%3dB %-12s pass1 %.1f  pass2 %.1f cycles/load (median)\n", n, s * 16, cond, p1[p1.size() / 2], p2[p2.size() / 2]);
            }
            cudaFree(base);
        }
}

void mode_deviceinfo(const std::string& out) {
    cudaDeviceProp p{}; CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    int clk_khz = 0, mclk_khz = 0, bus = 0;
    cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0); cudaDeviceGetAttribute(&mclk_khz, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, 0);
    std::ostringstream j;
    j << "{\"stage\":\"E03\",\"kind\":\"deviceinfo\",\"name\":\"" << p.name << "\",\"cc\":\"" << p.major << "." << p.minor << "\",\"sm_count\":" << p.multiProcessorCount
      << ",\"l2_bytes\":" << p.l2CacheSize << ",\"persisting_l2_max\":" << p.persistingL2CacheMaxSize << ",\"smem_per_sm\":" << p.sharedMemPerMultiprocessor
      << ",\"smem_per_block_optin\":" << p.sharedMemPerBlockOptin << ",\"clock_rate_khz_attr\":" << clk_khz << ",\"mem_clock_khz_attr\":" << mclk_khz
      << ",\"mem_bus_bits\":" << bus << ",\"global_l1_cache_supported\":" << p.globalL1CacheSupported << ",\"local_l1_cache_supported\":" << p.localL1CacheSupported << "}";
    append(out, j.str()); std::printf("%s\n", j.str().c_str());
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string mode, out = "results/e03/raw.jsonl", pattern = "random", sizes = "16K", ops = "0", warps = "1,2,4,8,16,32", ns = "1024,8192,16384,100000";
        int launches = 3, threads = 1;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
            if (a == "--mode") mode = next(); else if (a == "--out") out = next(); else if (a == "--pattern") pattern = next();
            else if (a == "--sizes") sizes = next(); else if (a == "--ops") ops = next(); else if (a == "--warps") warps = next();
            else if (a == "--ns") ns = next(); else if (a == "--launches") launches = std::stoi(next()); else if (a == "--threads") threads = std::stoi(next());
            else if (a == "--tag") g_tag = next();
            else throw std::runtime_error("unknown argument " + a);
        }
        if (mode == "deviceinfo") mode_deviceinfo(out);
        else if (mode == "control") mode_control(launches, out);
        else if (mode == "shared") mode_shared(launches, out);
        else if (mode == "sweep") mode_sweep(pattern, parse_ints(ops), parse_sizes(sizes), launches, threads, out);
        else if (mode == "ilp") mode_ilp(parse_sizes(sizes), launches, out);
        else if (mode == "tlp") mode_tlp(parse_sizes(sizes), parse_ints(warps), launches, out);
        else if (mode == "stream") mode_stream(parse_ints(ns), launches, out);
        else throw std::runtime_error("unknown mode " + mode);
    } catch (const std::exception& e) { std::fprintf(stderr, "ERROR: %s\n", e.what()); return 1; }
    return 0;
}
