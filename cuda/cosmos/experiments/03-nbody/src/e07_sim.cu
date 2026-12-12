// CUDA & COSMOS / Experiment 03 / Stage E07: GPU-resident kick-drift-kick leapfrog and numerical conservation.
//
// Force kernels are reused unchanged from earlier stages (separate TUs, see e07.mk):
//   e00  E00 gravity_naive (self-check, no FTZ)        e04  E04 tiled, FTZ (t_e04 from src/e05_kernels.cu)
//   e04d E04 tiled, default FTZ (src/e04_kernels_default.cu)   k8  E05 t_k8u16 (FTZ)   p32  E06 cn_p32 (FTZ)
//   f64  FP64 tiled force + potential kernel defined here (diagnostics, reference, pure-integration control)
// State precision is a controlled variable: f32 (float4 positions/velocities, the production path) or f64 (double4
// state; FP32 kernels read a float copy of the positions written by the drift kernel).
//
// KDK step: v += (dt/2) a; x += dt v; a = F(x); v += (dt/2) a.  One force evaluation per step.
// Energy: E = sum 1/2 m v^2 + 1/2 sum_i m_i phi_i, phi_i = -sum_{j != i} m_j / sqrt(r_ij^2 + eps^2) (softened potential
// consistent with the force), evaluated in FP64 from the state. Units: G = 1.
#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) { \
    throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(err_)); }} while (0)

// ------------------------------------------------------------------ reused kernels (other TUs, unchanged sources)
namespace e05_api { int find(const std::string& name); void launch(int id, int grid, int block, const float4* p, float4* a, int n, float eps2); }
namespace e06_api { int find(const std::string& name); void launch(int id, int grid, int block, const float4* pos, float4* a, int n, float eps2); }
namespace k_default { void launch(bool tiled, int grid, int block, size_t smem, const float4* p, float4* a, int n, float eps2); }
void e00k_launch(int grid, int block, const float4* p, float4* a, int n, float eps2);

namespace {
constexpr float kSoft = 0.02f;
const float kEps2f = kSoft * kSoft;                                        // as in every earlier stage
const double kEps2d = static_cast<double>(kSoft) * static_cast<double>(kSoft);  // as in the E00 FP64 reference
constexpr int kB = 256;
const double kPi = 3.14159265358979323846;

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
double unix_now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

// ------------------------------------------------------------------ device code (harness)
__global__ void force_f64(const double4* __restrict__ p, double4* __restrict__ a, int n, double eps2) {
    __shared__ double4 tile[kB];
    const int i = blockIdx.x * kB + threadIdx.x;
    const bool act = i < n;
    const double4 me = act ? p[i] : make_double4(0, 0, 0, 0);
    double ax = 0, ay = 0, az = 0, phi = 0;
    for (int base = 0; base < n; base += kB) {
        const int jl = base + threadIdx.x;
        if (jl < n) tile[threadIdx.x] = p[jl];
        __syncthreads();
        const int cnt = min(kB, n - base);
        if (act) {
            for (int k = 0; k < cnt; ++k) {
                if (base + k == i) continue;
                const double4 o = tile[k];
                const double dx = o.x - me.x, dy = o.y - me.y, dz = o.z - me.z;
                const double r2 = dx * dx + dy * dy + dz * dz + eps2;
                const double inv = 1.0 / sqrt(r2);
                const double s = o.w * inv * inv * inv;
                ax += dx * s; ay += dy * s; az += dz * s;
                phi -= o.w * inv;
            }
        }
        __syncthreads();
    }
    if (act) a[i] = make_double4(ax, ay, az, phi);
}
__global__ void to_f64(const float4* __restrict__ p, double4* __restrict__ q, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float4 v = p[i]; q[i] = make_double4(v.x, v.y, v.z, v.w); }
}
// FP32 state (same arithmetic as kick_drift / finish_kick in src/nbody.cu, with h = 0.5f * dt precomputed)
__global__ void kd32(float4* __restrict__ p, float4* __restrict__ v, const float4* __restrict__ a, int n, float h, float dt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 x = p[i], u = v[i];
    const float4 g = a[i];
    u.x += h * g.x; u.y += h * g.y; u.z += h * g.z;
    x.x += dt * u.x; x.y += dt * u.y; x.z += dt * u.z;
    p[i] = x; v[i] = u;
}
__global__ void k32(float4* __restrict__ v, const float4* __restrict__ a, int n, float h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 u = v[i];
    const float4 g = a[i];
    u.x += h * g.x; u.y += h * g.y; u.z += h * g.z;
    v[i] = u;
}
// FP64 state; AT = float4 (FP32 force kernel) or double4 (FP64 force kernel). Writes the float copy the kernels read.
template <class AT>
__global__ void kd64(double4* __restrict__ p, double4* __restrict__ v, const AT* __restrict__ a, float4* __restrict__ pf,
                     int n, double h, double dt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double4 x = p[i], u = v[i];
    const AT g = a[i];
    u.x += h * double(g.x); u.y += h * double(g.y); u.z += h * double(g.z);
    x.x += dt * u.x; x.y += dt * u.y; x.z += dt * u.z;
    p[i] = x; v[i] = u;
    pf[i] = make_float4(float(x.x), float(x.y), float(x.z), float(x.w));
}
template <class AT>
__global__ void k64(double4* __restrict__ v, const AT* __restrict__ a, int n, double h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double4 u = v[i];
    const AT g = a[i];
    u.x += h * double(g.x); u.y += h * double(g.y); u.z += h * double(g.z);
    v[i] = u;
}

int blocks(int n) { return (n + kB - 1) / kB; }

// ------------------------------------------------------------------ initial conditions
struct IC {
    std::vector<float4> p, v;  // p.w = mass
    double period = 0;         // two-body / figure-eight period, else 0
    double omega = 0;          // two-body angular frequency
};
void com_shift(std::vector<std::array<double, 7>>& b) {  // x y z vx vy vz m
    double M = 0, c[6] = {0, 0, 0, 0, 0, 0};
    for (auto& q : b) { M += q[6]; for (int k = 0; k < 6; ++k) c[k] += q[6] * q[k]; }
    for (auto& q : b) for (int k = 0; k < 6; ++k) q[k] -= c[k] / M;
}
IC to_ic(const std::vector<std::array<double, 7>>& b) {
    IC ic;
    for (auto& q : b) {
        ic.p.push_back(make_float4(float(q[0]), float(q[1]), float(q[2]), float(q[6])));
        ic.v.push_back(make_float4(float(q[3]), float(q[4]), float(q[5]), 0.f));
    }
    return ic;
}
void iso(std::mt19937_64& rng, double r, double out[3]) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double z = 2 * u(rng) - 1, ph = 2 * kPi * u(rng), s = std::sqrt(std::max(0.0, 1 - z * z));
    out[0] = r * s * std::cos(ph); out[1] = r * s * std::sin(ph); out[2] = r * z;
}
IC make_ic(const std::string& wl, int n, uint64_t seed) {
    std::vector<std::array<double, 7>> b;
    if (wl == "twobody") {
        const double w = std::pow(1.0 + kEps2d, -0.75);
        const float vc = float(0.5 * w);
        IC ic;
        ic.p = {make_float4(-0.5f, 0.f, 0.f, 0.5f), make_float4(0.5f, 0.f, 0.f, 0.5f)};
        ic.v = {make_float4(0.f, -vc, 0.f, 0.f), make_float4(0.f, vc, 0.f, 0.f)};
        ic.omega = w; ic.period = 2 * kPi / w;
        return ic;
    }
    if (wl == "figure8") {  // Chenciner & Montgomery (2000); initial conditions as tabulated by Simo; G = m = 1
        const double x1 = 0.97000436, y1 = -0.24308753, vx3 = -0.93240737, vy3 = -0.86473146;
        b = {{x1, y1, 0, -vx3 / 2, -vy3 / 2, 0, 1}, {-x1, -y1, 0, -vx3 / 2, -vy3 / 2, 0, 1}, {0, 0, 0, vx3, vy3, 0, 1}};
        IC ic = to_ic(b); ic.period = 6.32591398; return ic;
    }
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    if (wl == "plummer") {  // Aarseth, Henon & Wielen (1974); Henon units (G = M = 1, E = -1/4); mass cut at 0.999
        const double rs = 3 * kPi / 16, vs = std::sqrt(16 / (3 * kPi));
        for (int i = 0; i < n; ++i) {
            double X; do { X = u(rng); } while (X < 1e-10 || X > 0.999);
            const double r = 1.0 / std::sqrt(std::pow(X, -2.0 / 3.0) - 1.0);
            double q, y; do { q = u(rng); y = 0.1 * u(rng); } while (y > q * q * std::pow(1 - q * q, 3.5));
            const double ve = std::sqrt(2.0) * std::pow(1 + r * r, -0.25);
            double x[3], v[3]; iso(rng, r * rs, x); iso(rng, q * ve * vs, v);
            b.push_back({x[0], x[1], x[2], v[0], v[1], v[2], 1.0 / n});
        }
        com_shift(b); return to_ic(b);
    }
    if (wl == "collapse") {  // uniform sphere R = 1, M = 1, at rest (cold)
        for (int i = 0; i < n; ++i) {
            double x, y, z; do { x = 2 * u(rng) - 1; y = 2 * u(rng) - 1; z = 2 * u(rng) - 1; } while (x * x + y * y + z * z > 1);
            b.push_back({x, y, z, 0, 0, 0, 1.0 / n});
        }
        com_shift(b); for (auto& q : b) { q[3] = q[4] = q[5] = 0; }
        return to_ic(b);
    }
    throw std::runtime_error("unknown workload " + wl);
}

// ------------------------------------------------------------------ host-side state and diagnostics
struct HostState { int n; std::vector<double> x, v, m; };  // x, v: 3n
struct Diag {
    double t = 0, T = 0, W = 0, E = 0, P[3] = {0, 0, 0}, L[3] = {0, 0, 0}, com[3] = {0, 0, 0}, sum_mv = 0, sum_mrv = 0;
    double max_r = 0, lagr[7] = {0}, force_rel_l2 = -1, force_max_rel = -1, net_force_ratio = -1;
    long n_sub = 0;
    std::vector<double> dens;
    uint64_t hash = 0;
};
const double kLagrF[7] = {0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9};
const int kDensBins = 32;
double dens_edge(int k) { return std::pow(10.0, -2.5 + 4.0 * k / kDensBins); }  // 10^-2.5 .. 10^1.5

uint64_t fnv(const void* d, size_t bytes, uint64_t h = 1469598103934665603ULL) {
    const unsigned char* c = static_cast<const unsigned char*>(d);
    for (size_t i = 0; i < bytes; ++i) { h ^= c[i]; h *= 1099511628211ULL; }
    return h;
}

// Kinematic diagnostics + potential energy from phi (FP64). phi[i] per particle.
void kinematics(const HostState& s, const std::vector<double>& phi, Diag& d, bool profile) {
    const int n = s.n;
    long double T = 0, W = 0, M = 0, P[3] = {0, 0, 0}, L[3] = {0, 0, 0}, C[3] = {0, 0, 0}, smv = 0, smrv = 0;
    long nsub = 0;
    for (int i = 0; i < n; ++i) {
        const double m = s.m[i], *x = &s.x[3 * i], *v = &s.v[3 * i];
        const double v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        T += 0.5L * m * v2; W += 0.5L * m * phi[i]; M += m;
        const double r[3] = {x[1] * v[2] - x[2] * v[1], x[2] * v[0] - x[0] * v[2], x[0] * v[1] - x[1] * v[0]};
        for (int k = 0; k < 3; ++k) { P[k] += m * v[k]; L[k] += m * r[k]; C[k] += m * x[k]; }
        smv += m * std::sqrt(v2); smrv += m * std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        for (int k = 0; k < 3; ++k) {
            const float fx = float(x[k]), fv = float(v[k]);
            if ((fx != 0 && std::fabs(fx) < 1.17549435e-38f) || (fv != 0 && std::fabs(fv) < 1.17549435e-38f)) ++nsub;
        }
        if (m != 0 && std::fabs(float(m)) < 1.17549435e-38f) ++nsub;
    }
    d.T = double(T); d.W = double(W); d.E = double(T + W);
    for (int k = 0; k < 3; ++k) { d.P[k] = double(P[k]); d.L[k] = double(L[k]); d.com[k] = double(C[k] / M); }
    d.sum_mv = double(smv); d.sum_mrv = double(smrv); d.n_sub = nsub;
    std::vector<std::pair<double, double>> rm(n);
    for (int i = 0; i < n; ++i) {
        double r2 = 0;
        for (int k = 0; k < 3; ++k) { const double q = s.x[3 * i + k] - d.com[k]; r2 += q * q; }
        rm[i] = {std::sqrt(r2), s.m[i]};
    }
    d.max_r = 0; for (auto& q : rm) d.max_r = std::max(d.max_r, q.first);
    if (!profile) return;
    std::sort(rm.begin(), rm.end());
    long double cum = 0; int f = 0;
    for (int i = 0; i < n && f < 7; ++i) { cum += rm[i].second; while (f < 7 && cum >= kLagrF[f] * M) d.lagr[f++] = rm[i].first; }
    d.dens.assign(kDensBins, 0.0);
    for (auto& q : rm) {
        if (q.first < dens_edge(0) || q.first >= dens_edge(kDensBins)) continue;
        const int k = std::min(kDensBins - 1, int((std::log10(q.first) + 2.5) / 4.0 * kDensBins));
        d.dens[k] += q.second;
    }
}

// ------------------------------------------------------------------ CPU FP64 reference integrator
struct CpuSim {
    int n; std::vector<double> x, v, m, a, phi;
    explicit CpuSim(const IC& ic) : n(int(ic.p.size())), x(3 * n), v(3 * n), m(n), a(3 * n), phi(n) {
        for (int i = 0; i < n; ++i) {
            x[3 * i] = ic.p[i].x; x[3 * i + 1] = ic.p[i].y; x[3 * i + 2] = ic.p[i].z; m[i] = ic.p[i].w;
            v[3 * i] = ic.v[i].x; v[3 * i + 1] = ic.v[i].y; v[3 * i + 2] = ic.v[i].z;
        }
        force();
    }
    void force() {
#pragma omp parallel for schedule(static) if (n >= 256)
        for (int i = 0; i < n; ++i) {
            double ax = 0, ay = 0, az = 0, ph = 0;
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                const double dx = x[3 * j] - x[3 * i], dy = x[3 * j + 1] - x[3 * i + 1], dz = x[3 * j + 2] - x[3 * i + 2];
                const double r2 = dx * dx + dy * dy + dz * dz + kEps2d;
                const double inv = 1.0 / std::sqrt(r2), s = m[j] * inv * inv * inv;
                ax += dx * s; ay += dy * s; az += dz * s; ph -= m[j] * inv;
            }
            a[3 * i] = ax; a[3 * i + 1] = ay; a[3 * i + 2] = az; phi[i] = ph;
        }
    }
    void step(double dt) {
        const double h = 0.5 * dt;
        for (int k = 0; k < 3 * n; ++k) { v[k] += h * a[k]; x[k] += dt * v[k]; }
        force();
        for (int k = 0; k < 3 * n; ++k) v[k] += h * a[k];
    }
    HostState state() const { return HostState{n, x, v, m}; }
};

// ------------------------------------------------------------------ GPU simulation
struct Gpu {
    std::string kernel; bool st64; int n;
    float4 *p = nullptr, *v = nullptr, *a = nullptr;
    double4 *pd = nullptr, *vd = nullptr, *ad = nullptr, *dq = nullptr, *dr = nullptr, *dr2 = nullptr;
    int id = -1;
    size_t state_bytes = 0, diag_bytes = 0;
    Gpu(const std::string& k, bool s64, int nn) : kernel(k), st64(s64), n(nn) {
        if (kernel == "f64" && !st64) throw std::runtime_error("f64 kernel requires FP64 state");
        if (kernel == "e04") id = e05_api::find("t_e04");
        else if (kernel == "k8") id = e05_api::find("t_k8u16");
        else if (kernel == "p32") id = e06_api::find("cn_p32");
        else if (kernel != "e00" && kernel != "e04d" && kernel != "f64") throw std::runtime_error("unknown kernel " + kernel);
        const size_t f4 = size_t(n) * sizeof(float4), d4 = size_t(n) * sizeof(double4);
        CUDA_CHECK(cudaMalloc(&p, f4)); CUDA_CHECK(cudaMalloc(&v, f4)); CUDA_CHECK(cudaMalloc(&a, f4));
        state_bytes = 3 * f4;
        if (st64) {
            CUDA_CHECK(cudaMalloc(&pd, d4)); CUDA_CHECK(cudaMalloc(&vd, d4)); state_bytes += 2 * d4;
            if (kernel == "f64") { CUDA_CHECK(cudaMalloc(&ad, d4)); state_bytes += d4; }
        }
    }
    void alloc_diag() {
        if (dq) return;
        const size_t d4 = size_t(n) * sizeof(double4);
        CUDA_CHECK(cudaMalloc(&dq, d4)); CUDA_CHECK(cudaMalloc(&dr, d4)); CUDA_CHECK(cudaMalloc(&dr2, d4));
        diag_bytes = 3 * d4;
    }
    ~Gpu() { for (void* q : {(void*)p, (void*)v, (void*)a, (void*)pd, (void*)vd, (void*)ad, (void*)dq, (void*)dr, (void*)dr2}) if (q) cudaFree(q); }
    void upload(const IC& ic) {
        const size_t f4 = size_t(n) * sizeof(float4);
        CUDA_CHECK(cudaMemcpy(p, ic.p.data(), f4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(v, ic.v.data(), f4, cudaMemcpyHostToDevice));
        if (st64) {
            std::vector<double4> hp(n), hv(n);
            for (int i = 0; i < n; ++i) {
                hp[i] = make_double4(ic.p[i].x, ic.p[i].y, ic.p[i].z, ic.p[i].w);
                hv[i] = make_double4(ic.v[i].x, ic.v[i].y, ic.v[i].z, 0);
            }
            CUDA_CHECK(cudaMemcpy(pd, hp.data(), n * sizeof(double4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(vd, hv.data(), n * sizeof(double4), cudaMemcpyHostToDevice));
        }
        force();
    }
    void force() {
        if (kernel == "f64") force_f64<<<blocks(n), kB>>>(pd, ad, n, kEps2d);
        else if (kernel == "e00") e00k_launch(blocks(n), kB, p, a, n, kEps2f);
        else if (kernel == "e04" || kernel == "k8") e05_api::launch(id, blocks(n), kB, p, a, n, kEps2f);
        else if (kernel == "e04d") k_default::launch(true, blocks(n), kB, size_t(kB) * sizeof(float4), p, a, n, kEps2f);
        else if (kernel == "p32") e06_api::launch(id, int((size_t(n) * 32 + kB - 1) / kB), kB, p, a, n, kEps2f);
    }
    void kick_drift(double dt) {
        if (!st64) kd32<<<blocks(n), kB>>>(p, v, a, n, 0.5f * float(dt), float(dt));
        else if (kernel == "f64") kd64<double4><<<blocks(n), kB>>>(pd, vd, ad, p, n, 0.5 * dt, dt);
        else kd64<float4><<<blocks(n), kB>>>(pd, vd, a, p, n, 0.5 * dt, dt);
    }
    void kick(double dt) {
        if (!st64) k32<<<blocks(n), kB>>>(v, a, n, 0.5f * float(dt));
        else if (kernel == "f64") k64<double4><<<blocks(n), kB>>>(vd, ad, n, 0.5 * dt);
        else k64<float4><<<blocks(n), kB>>>(vd, a, n, 0.5 * dt);
    }
    void step(double dt) { kick_drift(dt); force(); kick(dt); }
    // Download state (exact conversion to double) and its bit hash.
    HostState state(uint64_t* hash) const {
        HostState s{n, std::vector<double>(3 * n), std::vector<double>(3 * n), std::vector<double>(n)};
        if (st64) {
            std::vector<double4> hp(n), hv(n);
            CUDA_CHECK(cudaMemcpy(hp.data(), pd, n * sizeof(double4), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hv.data(), vd, n * sizeof(double4), cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) {
                s.x[3 * i] = hp[i].x; s.x[3 * i + 1] = hp[i].y; s.x[3 * i + 2] = hp[i].z; s.m[i] = hp[i].w;
                s.v[3 * i] = hv[i].x; s.v[3 * i + 1] = hv[i].y; s.v[3 * i + 2] = hv[i].z;
            }
            if (hash) { *hash = fnv(hp.data(), n * sizeof(double4)); *hash = fnv(hv.data(), n * sizeof(double4), *hash); }
        } else {
            std::vector<float4> hp(n), hv(n);
            CUDA_CHECK(cudaMemcpy(hp.data(), p, n * sizeof(float4), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hv.data(), v, n * sizeof(float4), cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) {
                s.x[3 * i] = hp[i].x; s.x[3 * i + 1] = hp[i].y; s.x[3 * i + 2] = hp[i].z; s.m[i] = hp[i].w;
                s.v[3 * i] = hv[i].x; s.v[3 * i + 1] = hv[i].y; s.v[3 * i + 2] = hv[i].z;
            }
            if (hash) { *hash = fnv(hp.data(), n * sizeof(float4)); *hash = fnv(hv.data(), n * sizeof(float4), *hash); }
        }
        return s;
    }
    // FP64 diagnostics: potential of the state; force error of the FP32 kernel at the positions it last read.
    void diag(Diag& d, bool profile, double* gpu_ms) {
        alloc_diag();
        cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0));
        const double4* src = pd;
        if (!st64) { to_f64<<<blocks(n), kB>>>(p, dq, n); src = dq; }
        force_f64<<<blocks(n), kB>>>(src, dr, n, kEps2d);
        const bool ferr = kernel != "f64";
        if (ferr && st64) { to_f64<<<blocks(n), kB>>>(p, dq, n); force_f64<<<blocks(n), kB>>>(dq, dr2, n, kEps2d); }
        CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1)); if (gpu_ms) *gpu_ms = ms;
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        CUDA_CHECK(cudaGetLastError());
        std::vector<double4> r(n);
        CUDA_CHECK(cudaMemcpy(r.data(), dr, n * sizeof(double4), cudaMemcpyDeviceToHost));
        std::vector<double> phi(n); for (int i = 0; i < n; ++i) phi[i] = r[i].w;
        HostState s = state(&d.hash);
        kinematics(s, phi, d, profile);
        if (ferr) {
            std::vector<double4> ref(n);
            if (st64) CUDA_CHECK(cudaMemcpy(ref.data(), dr2, n * sizeof(double4), cudaMemcpyDeviceToHost)); else ref = r;
            std::vector<float4> ha(n);
            CUDA_CHECK(cudaMemcpy(ha.data(), a, n * sizeof(float4), cudaMemcpyDeviceToHost));
            long double num = 0, den = 0, net[3] = {0, 0, 0}, sm = 0; double mx = 0;
            for (int i = 0; i < n; ++i) {
                const double ex = ha[i].x - ref[i].x, ey = ha[i].y - ref[i].y, ez = ha[i].z - ref[i].z;
                const double e2 = ex * ex + ey * ey + ez * ez, r2 = ref[i].x * ref[i].x + ref[i].y * ref[i].y + ref[i].z * ref[i].z;
                num += e2; den += r2; if (r2 > 0) mx = std::max(mx, std::sqrt(e2 / r2));
                const double m = s.m[i];
                net[0] += m * ha[i].x; net[1] += m * ha[i].y; net[2] += m * ha[i].z;
                sm += m * std::sqrt(double(ha[i].x) * ha[i].x + double(ha[i].y) * ha[i].y + double(ha[i].z) * ha[i].z);
            }
            d.force_rel_l2 = den > 0 ? double(std::sqrt(num / den)) : 0;
            d.force_max_rel = mx;
            d.net_force_ratio = sm > 0 ? double(std::sqrt(net[0] * net[0] + net[1] * net[1] + net[2] * net[2]) / sm) : 0;
        }
    }
    void snapshot(const std::string& path, long step, double t) const {
        std::vector<float4> hp(n);
        CUDA_CHECK(cudaMemcpy(hp.data(), p, n * sizeof(float4), cudaMemcpyDeviceToHost));
        std::vector<float> xyz(3 * size_t(n));
        for (int i = 0; i < n; ++i) { xyz[3 * i] = hp[i].x; xyz[3 * i + 1] = hp[i].y; xyz[3 * i + 2] = hp[i].z; }
        std::ofstream f(path, std::ios::binary);
        const char magic[8] = {'E', '0', '7', 'S', 'N', 'A', 'P', '1'};
        const int32_t nn = n; const int64_t st = step;
        f.write(magic, 8); f.write(reinterpret_cast<const char*>(&nn), 4); f.write(reinterpret_cast<const char*>(&st), 8);
        f.write(reinterpret_cast<const char*>(&t), 8);
        f.write(reinterpret_cast<const char*>(xyz.data()), xyz.size() * sizeof(float));
        if (!f) throw std::runtime_error("snapshot write failed: " + path);
    }
};

// ------------------------------------------------------------------ CLI / JSON
std::map<std::string, std::string> parse(int argc, char** argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0) throw std::runtime_error("bad argument " + k);
        a[k.substr(2)] = argv[i + 1];
    }
    return a;
}
std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) out.push_back(t);
    return out;
}
std::string get(const std::map<std::string, std::string>& a, const std::string& k, const std::string& def) {
    auto it = a.find(k); return it == a.end() ? def : it->second;
}
// "0.005" or "T/64" (fraction of the workload period)
double parse_time(const std::string& s, double period) {
    if (s.size() > 2 && s[0] == 'T' && s[1] == '/') return period / std::stod(s.substr(2));
    if (!s.empty() && s.back() == 'T') return period * std::stod(s.substr(0, s.size() - 1));
    return std::stod(s);
}
std::string jnum(double x) {
    if (!std::isfinite(x)) return "null";
    std::ostringstream o; o << std::setprecision(17) << x; return o.str();
}
std::string jarr(const double* x, int k) {
    std::string s = "["; for (int i = 0; i < k; ++i) { if (i) s += ","; s += jnum(x[i]); } return s + "]";
}
struct Out {
    std::ofstream f;
    explicit Out(const std::string& path) : f(path, std::ios::app) { if (!f) throw std::runtime_error("cannot open " + path); }
    void line(const std::string& s) { f << s << "\n"; f.flush(); }
};
std::string hex(uint64_t h) { char b[20]; std::snprintf(b, sizeof b, "%016llx", (unsigned long long)h); return b; }

struct RunTag { std::string wl, kernel, state, dt_label; int n; uint64_t seed; double dt; };
std::string tag_json(const RunTag& r) {
    std::ostringstream o;
    o << "\"wl\":\"" << r.wl << "\",\"n\":" << r.n << ",\"seed\":" << r.seed << ",\"kernel\":\"" << r.kernel
      << "\",\"state\":\"" << r.state << "\",\"dt\":" << jnum(r.dt) << ",\"dt_label\":\"" << r.dt_label << "\"";
    return o.str();
}
std::string diag_json(const RunTag& r, long step, const Diag& d, double E0, const std::string& extra) {
    std::ostringstream o;
    o << "{\"type\":\"diag\"," << tag_json(r) << ",\"step\":" << step << ",\"t\":" << jnum(d.t) << ",\"E\":" << jnum(d.E)
      << ",\"T\":" << jnum(d.T) << ",\"W\":" << jnum(d.W) << ",\"dE_rel\":" << jnum((d.E - E0) / std::fabs(E0))
      << ",\"virial\":" << jnum(d.W != 0 ? 2 * d.T / std::fabs(d.W) : 0) << ",\"P\":" << jarr(d.P, 3) << ",\"L\":" << jarr(d.L, 3)
      << ",\"com\":" << jarr(d.com, 3) << ",\"sum_mv\":" << jnum(d.sum_mv) << ",\"sum_mrv\":" << jnum(d.sum_mrv)
      << ",\"max_r\":" << jnum(d.max_r) << ",\"n_subnormal\":" << d.n_sub << ",\"lagr\":" << jarr(d.lagr, 7)
      << ",\"force_rel_l2\":" << jnum(d.force_rel_l2) << ",\"force_max_rel\":" << jnum(d.force_max_rel)
      << ",\"net_force_ratio\":" << jnum(d.net_force_ratio) << ",\"hash\":\"" << hex(d.hash) << "\"";
    if (!d.dens.empty()) o << ",\"dens\":" << jarr(d.dens.data(), kDensBins);
    o << extra << "}";
    return o.str();
}

// ------------------------------------------------------------------ sweep mode
struct CpuRef { std::vector<long> steps; std::vector<HostState> states; };
double rms_rel(const HostState& a, const HostState& b, bool vel, const double com[3]) {
    long double num = 0, den = 0;
    for (int i = 0; i < a.n; ++i) for (int k = 0; k < 3; ++k) {
        const double q = vel ? a.v[3 * i + k] - b.v[3 * i + k] : a.x[3 * i + k] - b.x[3 * i + k];
        const double r = vel ? b.v[3 * i + k] : b.x[3 * i + k] - com[k];
        num += q * q; den += r * r;
    }
    return den > 0 ? double(std::sqrt(num / den)) : double(std::sqrt(num));
}
struct TwoBodyPhase { double prev = 0, unwrapped = 0; bool init = false; };
std::string twobody_extra(const HostState& s, double t, double omega, TwoBodyPhase& ph) {
    const double rx = s.x[3] - s.x[0], ry = s.x[4] - s.x[1], rz = s.x[5] - s.x[2];
    const double ang = std::atan2(ry, rx);
    if (!ph.init) { ph.prev = ang; ph.unwrapped = ang; ph.init = true; }
    double dA = ang - ph.prev; while (dA > kPi) dA -= 2 * kPi; while (dA < -kPi) dA += 2 * kPi;
    ph.unwrapped += dA; ph.prev = ang;
    const double rad = std::sqrt(rx * rx + ry * ry + rz * rz);
    std::ostringstream o;
    o << ",\"phase_err\":" << jnum(ph.unwrapped - omega * t) << ",\"sep_err\":" << jnum(rad - 1.0);
    return o.str();
}

void mode_sweep(const std::map<std::string, std::string>& a) {
    const std::string wl = get(a, "wl", "plummer");
    const int n = std::stoi(get(a, "n", wl == "twobody" ? "2" : wl == "figure8" ? "3" : "1024"));
    const uint64_t seed = std::stoull(get(a, "seed", "1"));
    const IC ic = make_ic(wl, n, seed);
    const int N = int(ic.p.size());
    const auto kernels = split(get(a, "kernels", "e00,e04,e04d,k8,p32"));
    const auto states = split(get(a, "states", "f32"));
    const auto dts = split(get(a, "dts", "0.005"));
    const double tend = parse_time(get(a, "tend", "1"), ic.period);
    const std::string diag_s = get(a, "diag-dt", "0.1"), snap_s = get(a, "snap-dt", "0");
    const bool cpu_ref = get(a, "cpu-ref", "0") == "1";
    const bool profile = N >= 1000;
    const std::string snapdir = get(a, "snapdir", ""), snapkern = get(a, "snap-kernel", "e04"), snapdt = get(a, "snap-dts", "");
    Out out(get(a, "out", "e07_sweep.jsonl"));
    for (const auto& dts_label : dts) {
        const double dt = parse_time(dts_label, ic.period);
        const long nsteps = std::lround(tend / dt);
        const long dev = std::max(1L, std::lround(parse_time(diag_s, ic.period) / dt));
        const double snap_dt = parse_time(snap_s, ic.period);
        const long sev = snap_dt > 0 ? std::max(1L, std::lround(snap_dt / dt)) : 0;
        CpuRef ref;
        if (cpu_ref) {
            RunTag tg{wl, "cpu", "f64", dts_label, N, seed, dt};
            CpuSim c(ic); TwoBodyPhase ph; double E0 = 0;
            const double t0 = now_s();
            for (long st = 0; st <= nsteps; ++st) {
                if (st > 0) c.step(dt);
                if (st % dev == 0 || st == nsteps) {
                    Diag d; d.t = st * dt; HostState hs = c.state();
                    kinematics(hs, c.phi, d, profile);
                    if (st == 0) E0 = d.E;
                    ref.steps.push_back(st); ref.states.push_back(hs);
                    std::string extra = wl == "twobody" ? twobody_extra(hs, d.t, ic.omega, ph) : "";
                    out.line(diag_json(tg, st, d, E0, extra));
                }
            }
            std::ostringstream o; o << "{\"type\":\"run\"," << tag_json(tg) << ",\"steps\":" << nsteps << ",\"wall_s\":" << jnum(now_s() - t0) << "}";
            out.line(o.str());
        }
        for (const auto& st_name : states) for (const auto& kn : kernels) {
            if (kn == "f64" && st_name != "f64") continue;
            RunTag tg{wl, kn, st_name, dts_label, N, seed, dt};
            Gpu g(kn, st_name == "f64", N);
            g.upload(ic);
            CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaGetLastError());
            const bool snap = sev > 0 && !snapdir.empty() && kn == snapkern && st_name == "f32" &&
                              (snapdt.empty() || snapdt == dts_label);
            double t_steps = 0, t_diag = 0, t_snap = 0, diag_gpu = 0; long n_diag = 0, n_snap = 0; size_t ri = 0;
            double E0 = 0; TwoBodyPhase ph;
            for (long st = 0; st <= nsteps; ++st) {
                if (st > 0) {
                    // run until the next diagnostic/snapshot boundary in one timed segment
                    long next = nsteps;
                    next = std::min(next, (st / dev + ((st % dev) ? 1 : 0)) * dev);
                    if (sev) next = std::min(next, (st / sev + ((st % sev) ? 1 : 0)) * sev);
                    next = std::max(next, st);
                    const double s0 = now_s();
                    for (long q = st; q <= next; ++q) g.step(dt);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    t_steps += now_s() - s0;
                    st = next;
                }
                CUDA_CHECK(cudaGetLastError());
                if (st % dev == 0 || st == nsteps) {
                    const double s0 = now_s();
                    Diag d; d.t = st * dt; double gm = 0;
                    g.diag(d, profile, &gm);
                    diag_gpu += gm * 1e-3;
                    if (st == 0) E0 = d.E;
                    std::string extra;
                    if (wl == "twobody" || cpu_ref) {
                        HostState hs = g.state(nullptr);
                        if (wl == "twobody") extra += twobody_extra(hs, d.t, ic.omega, ph);
                        if (cpu_ref) {
                            while (ri < ref.steps.size() && ref.steps[ri] < st) ++ri;
                            if (ri < ref.steps.size() && ref.steps[ri] == st)
                                extra += ",\"dx_rms_rel\":" + jnum(rms_rel(hs, ref.states[ri], false, d.com)) +
                                         ",\"dv_rms_rel\":" + jnum(rms_rel(hs, ref.states[ri], true, d.com));
                        }
                    }
                    out.line(diag_json(tg, st, d, E0, extra));
                    t_diag += now_s() - s0; ++n_diag;
                }
                if (snap && (st % sev == 0 || st == nsteps)) {
                    const double s0 = now_s();
                    char name[512];
                    std::string lab = dts_label; std::replace(lab.begin(), lab.end(), '/', '_');
                    std::snprintf(name, sizeof name, "%s/%s_n%d_%s_dt%s_s%07ld.bin", snapdir.c_str(), wl.c_str(), N, kn.c_str(), lab.c_str(), st);
                    g.snapshot(name, st, st * dt);
                    t_snap += now_s() - s0; ++n_snap;
                }
            }
            std::ostringstream o;
            o << "{\"type\":\"run\"," << tag_json(tg) << ",\"steps\":" << nsteps << ",\"t_steps_s\":" << jnum(t_steps)
              << ",\"steps_per_s\":" << jnum(nsteps / std::max(t_steps, 1e-12)) << ",\"t_diag_s\":" << jnum(t_diag)
              << ",\"t_diag_gpu_s\":" << jnum(diag_gpu) << ",\"n_diag\":" << n_diag << ",\"t_snap_s\":" << jnum(t_snap)
              << ",\"n_snap\":" << n_snap << ",\"state_bytes\":" << g.state_bytes << ",\"diag_bytes\":" << g.diag_bytes
              << ",\"unix\":" << jnum(unix_now()) << "}";
            out.line(o.str());
            std::cerr << "[sweep] " << wl << " n=" << N << " seed=" << seed << " " << kn << "/" << st_name << " dt=" << dts_label
                      << " steps=" << nsteps << " t_steps=" << t_steps << "s diag=" << t_diag << "s\n";
        }
    }
}

// ------------------------------------------------------------------ correctness checks
void mode_check(const std::map<std::string, std::string>& a) {
    Out out(get(a, "out", "e07_check.jsonl"));
    bool all = true;
    auto record = [&](const std::string& name, double value, double tol) {
        const bool pass = std::isfinite(value) && value <= tol; all = all && pass;
        out.line("{\"type\":\"check\",\"name\":\"" + name + "\",\"value\":" + jnum(value) + ",\"tol\":" + jnum(tol) +
                 ",\"pass\":" + (pass ? "true" : "false") + "}");
        std::cerr << (pass ? "PASS " : "FAIL ") << name << " " << value << " (tol " << tol << ")\n";
    };
    struct W { std::string wl; int n; };
    const std::vector<W> ws = {{"twobody", 2}, {"figure8", 3}, {"plummer", 1}, {"plummer", 257}, {"plummer", 1024},
                               {"collapse", 1000}, {"collapse", 4096}};
    for (const auto& w : ws) {
        const IC ic = make_ic(w.wl, w.n, 7);
        const int N = int(ic.p.size());
        CpuSim c(ic);  // FP64 CPU force and potential
        // GPU FP64 kernel vs CPU FP64
        Gpu g("f64", true, N); g.upload(ic); CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double4> ga(N);
        CUDA_CHECK(cudaMemcpy(ga.data(), g.ad, N * sizeof(double4), cudaMemcpyDeviceToHost));
        double ea = 0, na = 0, ep = 0, np = 0;
        for (int i = 0; i < N; ++i) {
            for (int k = 0; k < 3; ++k) { const double r = (&ga[i].x)[k] - c.a[3 * i + k]; ea += r * r; na += c.a[3 * i + k] * c.a[3 * i + k]; }
            ep += (ga[i].w - c.phi[i]) * (ga[i].w - c.phi[i]); np += c.phi[i] * c.phi[i];
        }
        const std::string tag = w.wl + "_n" + std::to_string(N);
        record("f64_gpu_vs_cpu_force_" + tag, na > 0 ? std::sqrt(ea / na) : std::sqrt(ea), 1e-13);
        record("f64_gpu_vs_cpu_potential_" + tag, np > 0 ? std::sqrt(ep / np) : std::sqrt(ep), 1e-13);
        // each FP32 kernel vs CPU FP64 (initial force)
        for (const std::string kn : {"e00", "e04", "e04d", "k8", "p32"}) {
            Gpu q(kn, false, N); q.upload(ic); CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaGetLastError());
            std::vector<float4> fa(N);
            CUDA_CHECK(cudaMemcpy(fa.data(), q.a, N * sizeof(float4), cudaMemcpyDeviceToHost));
            double e = 0, nn = 0;
            for (int i = 0; i < N; ++i) for (int k = 0; k < 3; ++k) {
                const double r = (&fa[i].x)[k] - c.a[3 * i + k]; e += r * r; nn += c.a[3 * i + k] * c.a[3 * i + k];
            }
            record("f32_" + kn + "_vs_cpu_force_" + tag, nn > 0 ? std::sqrt(e / nn) : std::sqrt(e), 2e-5);
        }
        // one KDK step: GPU f64 vs CPU f64 (same dt)
        const double dt = 1e-3;
        g.step(dt); c.step(dt); CUDA_CHECK(cudaDeviceSynchronize());
        HostState hs = g.state(nullptr); const double com[3] = {0, 0, 0};
        record("f64_gpu_vs_cpu_one_step_x_" + tag, rms_rel(hs, c.state(), false, com), 1e-13);
    }
    out.line(std::string("{\"type\":\"check_summary\",\"all_pass\":") + (all ? "true" : "false") + "}");
    std::cerr << (all ? "ALL CHECKS PASS\n" : "SOME CHECKS FAILED\n");
}

// ------------------------------------------------------------------ performance mode (no diagnostics in timed loops)
void mode_perf(const std::map<std::string, std::string>& a) {
    Out out(get(a, "out", "e07_perf.jsonl"));
    const auto ns = split(get(a, "ns", "1024,16384,100000"));
    auto kernels = split(get(a, "kernels", "e00,e04,e04d,k8,p32"));
    const int rep = std::stoi(get(a, "rep", "0"));
    const double dt = std::stod(get(a, "dt", "0.005"));
    const std::string snapdir = get(a, "snapdir", "/tmp");
    std::map<int, int> steps_for = {{1024, 5000}, {16384, 2000}, {100000, 300}};
    for (const auto& kv : split(get(a, "steps", ""))) { auto c = kv.find(':'); steps_for[std::stoi(kv.substr(0, c))] = std::stoi(kv.substr(c + 1)); }
    std::rotate(kernels.begin(), kernels.begin() + (rep % kernels.size()), kernels.end());
    for (const auto& ns_s : ns) {
        const int n = std::stoi(ns_s);
        const IC ic = make_ic("plummer", n, 1);
        const int S = steps_for.count(n) ? steps_for[n] : 1000;
        const int Sph = std::min(S, 300);
        for (const auto& kn : kernels) {
            size_t f0 = 0, f1 = 0, tot = 0;
            CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaMemGetInfo(&f0, &tot));
            auto g = std::make_unique<Gpu>(kn, false, n);
            CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaMemGetInfo(&f1, &tot));
            // warm-up
            g->upload(ic); for (int s = 0; s < 20; ++s) g->step(dt);
            CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaGetLastError());
            // (a) plain: S steps, events at start/end only; end-to-end includes upload + initial force + final download
            cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
            const double w0 = now_s();
            g->upload(ic);
            CUDA_CHECK(cudaEventRecord(e0));
            for (int s = 0; s < S; ++s) g->step(dt);
            CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
            const double w_loop_end = now_s();
            { uint64_t h; HostState hs = g->state(&h); (void)hs; }
            const double w1 = now_s();
            float loop_ms = 0; CUDA_CHECK(cudaEventElapsedTime(&loop_ms, e0, e1));
            // (b) phased: events between launches
            g->upload(ic);
            std::vector<cudaEvent_t> ev(4 * Sph);
            for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));
            for (int s = 0; s < Sph; ++s) {
                CUDA_CHECK(cudaEventRecord(ev[4 * s]));
                g->kick_drift(dt); CUDA_CHECK(cudaEventRecord(ev[4 * s + 1]));
                g->force(); CUDA_CHECK(cudaEventRecord(ev[4 * s + 2]));
                g->kick(dt); CUDA_CHECK(cudaEventRecord(ev[4 * s + 3]));
            }
            CUDA_CHECK(cudaEventSynchronize(ev.back()));
            std::vector<double> pkd, pf, pk;
            for (int s = 0; s < Sph; ++s) {
                float m1, m2, m3;
                CUDA_CHECK(cudaEventElapsedTime(&m1, ev[4 * s], ev[4 * s + 1]));
                CUDA_CHECK(cudaEventElapsedTime(&m2, ev[4 * s + 1], ev[4 * s + 2]));
                CUDA_CHECK(cudaEventElapsedTime(&m3, ev[4 * s + 2], ev[4 * s + 3]));
                pkd.push_back(m1); pf.push_back(m2); pk.push_back(m3);
            }
            for (auto& e : ev) cudaEventDestroy(e);
            auto med = [](std::vector<double> x) { std::sort(x.begin(), x.end()); return x[x.size() / 2]; };
            auto mean = [](const std::vector<double>& x) { double s = 0; for (double q : x) s += q; return s / x.size(); };
            // (c) diagnostic cost (FP64 potential + D2H + host reductions), 3 samples
            std::vector<double> dtot, dgpu;
            for (int r = 0; r < 3; ++r) { Diag d; double gm = 0; const double s0 = now_s(); g->diag(d, true, &gm); dtot.push_back(now_s() - s0); dgpu.push_back(gm * 1e-3); }
            // (d) snapshot output cost (D2H + conversion + write), 3 samples
            std::vector<double> sn;
            for (int r = 0; r < 3; ++r) { const double s0 = now_s(); g->snapshot(snapdir + "/e07_perf_snap.bin", 0, 0.0); sn.push_back(now_s() - s0); }
            CUDA_CHECK(cudaGetLastError());
            const double step_ms = loop_ms / S;
            std::ostringstream o;
            o << "{\"type\":\"perf\",\"rep\":" << rep << ",\"n\":" << n << ",\"kernel\":\"" << kn << "\",\"dt\":" << jnum(dt)
              << ",\"steps\":" << S << ",\"loop_ms\":" << jnum(loop_ms) << ",\"step_ms\":" << jnum(step_ms)
              << ",\"steps_per_s\":" << jnum(1e3 / step_ms) << ",\"interactions_per_s\":" << jnum(double(n) * n * 1e3 / step_ms)
              << ",\"end_to_end_s\":" << jnum(w1 - w0) << ",\"host_loop_s\":" << jnum(w_loop_end - w0)
              << ",\"phase_steps\":" << Sph << ",\"kd_ms_med\":" << jnum(med(pkd)) << ",\"force_ms_med\":" << jnum(med(pf))
              << ",\"kick_ms_med\":" << jnum(med(pk)) << ",\"kd_ms_mean\":" << jnum(mean(pkd)) << ",\"force_ms_mean\":" << jnum(mean(pf))
              << ",\"kick_ms_mean\":" << jnum(mean(pk)) << ",\"diag_s_med\":" << jnum(med(dtot)) << ",\"diag_gpu_s_med\":" << jnum(med(dgpu))
              << ",\"snap_s_med\":" << jnum(med(sn)) << ",\"mem_alloc_bytes\":" << (f0 - f1) << ",\"state_bytes\":" << g->state_bytes
              << ",\"diag_bytes\":" << g->diag_bytes << ",\"unix\":" << jnum(unix_now()) << "}";
            out.line(o.str());
            std::cerr << "[perf] rep " << rep << " n=" << n << " " << kn << " step " << step_ms << " ms, force " << med(pf) << " ms\n";
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
    }
}

void mode_soak(const std::map<std::string, std::string>& a) {
    const double sec = std::stod(get(a, "sec", "10"));
    const int n = 100000;
    const IC ic = make_ic("plummer", n, 1);
    Gpu g("e04", false, n); g.upload(ic);
    const double t0 = now_s();
    while (now_s() - t0 < sec) { for (int i = 0; i < 20; ++i) g.force(); CUDA_CHECK(cudaDeviceSynchronize()); }
}

void mode_deviceinfo(const std::map<std::string, std::string>& a) {
    Out out(get(a, "out", "deviceinfo.jsonl"));
    cudaDeviceProp p; CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    int rt = 0, drv = 0; cudaRuntimeGetVersion(&rt); cudaDriverGetVersion(&drv);
    cudaFuncAttributes fa; CUDA_CHECK(cudaFuncGetAttributes(&fa, force_f64));
    std::ostringstream o;
    o << "{\"type\":\"deviceinfo\",\"name\":\"" << p.name << "\",\"cc\":\"" << p.major << "." << p.minor << "\",\"sms\":" << p.multiProcessorCount
      << ",\"global_mem\":" << p.totalGlobalMem << ",\"runtime\":" << rt << ",\"driver\":" << drv
      << ",\"force_f64_regs\":" << fa.numRegs << ",\"force_f64_local\":" << fa.localSizeBytes << ",\"omp_threads\":" << omp_get_max_threads() << "}";
    out.line(o.str());
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const auto a = parse(argc, argv);
        const std::string mode = get(a, "mode", "sweep");
        if (mode == "sweep") mode_sweep(a);
        else if (mode == "check") mode_check(a);
        else if (mode == "perf") mode_perf(a);
        else if (mode == "soak") mode_soak(a);
        else if (mode == "deviceinfo") mode_deviceinfo(a);
        else throw std::runtime_error("unknown mode " + mode);
        CUDA_CHECK(cudaDeviceSynchronize());
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
