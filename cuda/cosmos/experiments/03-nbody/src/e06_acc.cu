// CUDA & COSMOS / Experiment 03 / Stage E06: cooperative force calculation (P threads per target, warp shuffles).
// Derived from src/e05_acc.cu (left unchanged), which itself reuses the src/e04_ftz.cu helpers verbatim. New here:
// a kernel registry over the E06 cooperative kernels (src/e06_kernels.cu) and the E05/E04 kernels (src/e05_kernels.cu,
// linked unchanged), grid = ceil(N*P/B), effective K (= P for cooperative kernels) for the bitwise groups, and the
// CPU K-lane emulation extended to K = 32.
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
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) { \
    throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(err_)); }} while (0)

namespace {
constexpr float kSoftening = 0.02f;   // identical to src/nbody.cu
using Vec3d = std::array<double, 3>;

// ---------------------------------------------------------------- inputs
// Identical to generate_positions() in src/nbody.cu: uniform in [-1,1]^3, m = 1/N, seed 42.
std::vector<float4> generate_positions(int n, uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float4> p(n);
    for (auto& b : p) b = make_float4(u(rng), u(rng), u(rng), 1.0f / n);
    return p;
}

// ---------------------------------------------------------------- CPU implementations
// FP64 reference: same arithmetic and j-order as reference_acceleration() in src/nbody.cu.
inline Vec3d fp64_one(const std::vector<float4>& p, size_t i, double eps2) {
    double ax = 0, ay = 0, az = 0;
    for (size_t j = 0; j < p.size(); ++j) {
        if (i == j) continue;
        double dx = static_cast<double>(p[j].x) - p[i].x;
        double dy = static_cast<double>(p[j].y) - p[i].y;
        double dz = static_cast<double>(p[j].z) - p[i].z;
        double d2 = dx * dx + dy * dy + dz * dz + eps2;
        double s = static_cast<double>(p[j].w) / (d2 * std::sqrt(d2));
        ax += dx * s; ay += dy * s; az += dz * s;
    }
    return {ax, ay, az};
}
std::vector<Vec3d> cpu_fp64(const std::vector<float4>& p, bool parallel) {
    const double eps2 = static_cast<double>(kSoftening) * kSoftening;
    std::vector<Vec3d> a(p.size());
    const long n = static_cast<long>(p.size());
    if (parallel) {
#pragma omp parallel for schedule(static)
        for (long i = 0; i < n; ++i) a[i] = fp64_one(p, i, eps2);
    } else {
        for (long i = 0; i < n; ++i) a[i] = fp64_one(p, i, eps2);
    }
    return a;
}

// FP32 scalar: precision-matched to the GPU (FP32 accumulation, sequential j order),
// but uses an IEEE 1/sqrtf where the GPU uses the approximate rsqrtf.
std::vector<float4> cpu_fp32_scalar(const std::vector<float4>& p) {
    const float eps2 = kSoftening * kSoftening;
    const size_t n = p.size();
    std::vector<float4> a(n);
    for (size_t i = 0; i < n; ++i) {
        float ax = 0.f, ay = 0.f, az = 0.f;
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            float dx = p[j].x - p[i].x, dy = p[j].y - p[i].y, dz = p[j].z - p[i].z;
            float r2 = dx * dx + dy * dy + dz * dz + eps2;
            float inv_r = 1.0f / std::sqrt(r2);
            float s = p[j].w * inv_r * inv_r * inv_r;
            ax += dx * s; ay += dy * s; az += dz * s;
        }
        a[i] = make_float4(ax, ay, az, 0.f);
    }
    return a;
}

// Stage E01 diagnostic (not a benchmark): FP32 scalar with IEEE 1/sqrtf like cpu_fp32_scalar, but the
// j sum is split over 8 partial accumulators (j mod 8), combined pairwise at the end. This imitates the
// lane-wise summation of an 8-wide SIMD reduction, to separate summation order from rsqrtf in the
// GPU-vs-OpenMP accuracy gap seen in E00.
std::vector<float4> cpu_fp32_scalar_8acc(const std::vector<float4>& p) {
    const float eps2 = kSoftening * kSoftening;
    const size_t n = p.size();
    std::vector<float4> a(n);
    for (size_t i = 0; i < n; ++i) {
        float ax[8] = {}, ay[8] = {}, az[8] = {};
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            float dx = p[j].x - p[i].x, dy = p[j].y - p[i].y, dz = p[j].z - p[i].z;
            float r2 = dx * dx + dy * dy + dz * dz + eps2;
            float inv_r = 1.0f / std::sqrt(r2);
            float s = p[j].w * inv_r * inv_r * inv_r;
            ax[j & 7] += dx * s; ay[j & 7] += dy * s; az[j & 7] += dz * s;
        }
        for (int w = 4; w >= 1; w /= 2)
            for (int l = 0; l < w; ++l) { ax[l] += ax[l + w]; ay[l] += ay[l + w]; az[l] += az[l + w]; }
        a[i] = make_float4(ax[0], ay[0], az[0], 0.f);
    }
    return a;
}

// FP32 multicore: OpenMP over targets, SIMD over sources on structure-of-arrays data.
// The i==j term is not skipped: with softening its contribution is exactly 0 (dx=dy=dz=0),
// which keeps the inner loop branch-free and vectorizable. The SIMD reduction changes the
// summation order relative to the scalar version.
struct SoA { std::vector<float> x, y, z, m; };
SoA to_soa(const std::vector<float4>& p) {
    SoA s; s.x.resize(p.size()); s.y.resize(p.size()); s.z.resize(p.size()); s.m.resize(p.size());
    for (size_t i = 0; i < p.size(); ++i) { s.x[i] = p[i].x; s.y[i] = p[i].y; s.z[i] = p[i].z; s.m[i] = p[i].w; }
    return s;
}
void cpu_fp32_omp(const SoA& s, std::vector<float4>& a) {
    const float eps2 = kSoftening * kSoftening;
    const long n = static_cast<long>(s.x.size());
    const float* __restrict__ X = s.x.data(); const float* __restrict__ Y = s.y.data();
    const float* __restrict__ Z = s.z.data(); const float* __restrict__ M = s.m.data();
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; ++i) {
        const float xi = X[i], yi = Y[i], zi = Z[i];
        float ax = 0.f, ay = 0.f, az = 0.f;
#pragma omp simd reduction(+:ax, ay, az)
        for (long j = 0; j < n; ++j) {
            float dx = X[j] - xi, dy = Y[j] - yi, dz = Z[j] - zi;
            float r2 = dx * dx + dy * dy + dz * dz + eps2;
            float inv_r = 1.0f / std::sqrt(r2);
            float sc = M[j] * inv_r * inv_r * inv_r;
            ax += dx * sc; ay += dy * sc; az += dz * sc;
        }
        a[i] = make_float4(ax, ay, az, 0.f);
    }
}

// ---------------------------------------------------------------- GPU kernels (separate translation units)
}  // namespace
namespace e05_api {
int count();
int find(const std::string& name);
const char* name(int id);
bool tiled(int id);
int k(int id);
int u(int id);
const void* fn(int id);
void launch(int id, int grid, int block, const float4* p, float4* a, int n, float eps2);
}
namespace e06_api {
int count();
int find(const std::string& name);
const char* name(int id);
bool tiled(int id);
int p(int id);
const void* fn(int id);
void launch(int id, int grid, int block, const float4* pos, float4* a, int n, float eps2);
}
namespace {

// One configuration: a kernel and a block size. src = 1: an E06 cooperative kernel (cn_pP naive, ct_pP tiled, P threads
// per target); src = 0: a kernel from src/e05_kernels.cu (t_e04/n_e04 = E04 kernels, t_kKuU/n_kKuU = E05 kernels).
// K() is the effective number of partial sums per coordinate (P for cooperative kernels), which fixes the summation
// order: configurations with equal K are expected to be bitwise identical (H0).
struct Cfg {
    int src; int id; int block;
    bool coop() const { return src == 1; }
    bool tiled() const { return coop() ? e06_api::tiled(id) : e05_api::tiled(id); }
    bool check() const { return false; }   // all kernels are branchless (no i == j check)
    int P() const { return coop() ? e06_api::p(id) : 1; }
    int K() const { return coop() ? e06_api::p(id) : e05_api::k(id); }
    int U() const { return coop() ? 4 : e05_api::u(id); }
    std::string kname() const { return coop() ? e06_api::name(id) : e05_api::name(id); }
    std::string variant() const { return kname(); }
    std::string name() const { return kname() + "_b" + std::to_string(block); }
    std::string impl() const { return "gpu_" + kname() + "_fp32_ftz"; }
    size_t smem() const { return tiled() ? size_t(block) * sizeof(float4) : 0; }
    const void* fn() const { return coop() ? e06_api::fn(id) : e05_api::fn(id); }
    int grid(int n) const { return static_cast<int>((static_cast<long long>(n) * P() + block - 1) / block); }
};
Cfg parse_cfg(const std::string& t) {
    auto c = t.find(':');
    if (c == std::string::npos) throw std::runtime_error("config must be KERNEL:B, got " + t);
    const std::string k = t.substr(0, c); int b = std::stoi(t.substr(c + 1));
    if (b < 32 || b > 1024 || b % 32) throw std::runtime_error("bad config " + t);
    int id = e06_api::find(k);
    if (id >= 0) return {1, id, b};
    return {0, e05_api::find(k), b};
}

struct Gpu {
    float4 *p = nullptr, *a = nullptr;
    float4 *hp = nullptr, *ha = nullptr;  // pinned host buffers
    int n = 0;
    size_t mem_before = 0, mem_after = 0, total = 0;
    explicit Gpu(int n_) : n(n_) {
        CUDA_CHECK(cudaMemGetInfo(&mem_before, &total));
        CUDA_CHECK(cudaMalloc(&p, n * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&a, n * sizeof(float4)));
        CUDA_CHECK(cudaMemGetInfo(&mem_after, &total));
        CUDA_CHECK(cudaMallocHost(&hp, n * sizeof(float4)));
        CUDA_CHECK(cudaMallocHost(&ha, n * sizeof(float4)));
    }
    ~Gpu() { cudaFree(p); cudaFree(a); cudaFreeHost(hp); cudaFreeHost(ha); }
    void launch(const Cfg& c) {
        if (c.coop()) e06_api::launch(c.id, c.grid(n), c.block, p, a, n, kSoftening * kSoftening);
        else e05_api::launch(c.id, c.grid(n), c.block, p, a, n, kSoftening * kSoftening);
        CUDA_CHECK(cudaGetLastError());
    }
};

std::vector<float4> gpu_forces(const std::vector<float4>& host, const Cfg& cfg) {
    Gpu g(static_cast<int>(host.size()));
    std::copy(host.begin(), host.end(), g.hp);
    CUDA_CHECK(cudaMemcpy(g.p, g.hp, host.size() * sizeof(float4), cudaMemcpyHostToDevice));
    g.launch(cfg);
    CUDA_CHECK(cudaMemcpy(g.ha, g.a, host.size() * sizeof(float4), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    return std::vector<float4>(g.ha, g.ha + host.size());
}

// ---------------------------------------------------------------- stats & JSON helpers
struct Stats { double median, p95, min, max, mean, stdev, p05; };
Stats stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto q = [&](double f) {  // linear interpolation quantile
        double pos = f * (v.size() - 1); size_t lo = static_cast<size_t>(pos);
        size_t hi = std::min(lo + 1, v.size() - 1); return v[lo] + (pos - lo) * (v[hi] - v[lo]); };
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    double var = 0; for (double x : v) var += (x - mean) * (x - mean);
    return {q(.5), q(.95), v.front(), v.back(), mean, v.size() > 1 ? std::sqrt(var / (v.size() - 1)) : 0.0, q(.05)};
}
std::string jarr(const std::vector<double>& v) {
    std::ostringstream o; o.precision(9); o << '[';
    for (size_t i = 0; i < v.size(); ++i) o << (i ? "," : "") << v[i];
    return o.str() + ']';
}
std::string jstats(const Stats& s) {
    std::ostringstream o; o.precision(9);
    o << "{\"median\":" << s.median << ",\"p95\":" << s.p95 << ",\"p05\":" << s.p05 << ",\"min\":" << s.min
      << ",\"max\":" << s.max << ",\"mean\":" << s.mean << ",\"stdev\":" << s.stdev << '}';
    return o.str();
}
double unix_now() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}
// Unix timestamps need millisecond resolution for telemetry alignment; precision(9) would round them to 10 s.
std::string jtime(double t) { char b[32]; std::snprintf(b, sizeof b, "%.3f", t); return b; }
void append_line(const std::string& path, const std::string& line) {
    std::ofstream f(path, std::ios::app);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << line << '\n';
}

// ---------------------------------------------------------------- error metrics
struct ErrReport { double max_abs, rel_l2, net_force_ratio; std::vector<double> rel; };
template <class Get>
ErrReport compare(const std::vector<float4>& p, const std::vector<Vec3d>& ref, Get get) {
    ErrReport r{0, 0, 0, {}};
    double e2 = 0, r2 = 0, net[3] = {0, 0, 0}, absm = 0;
    r.rel.reserve(p.size());
    for (size_t i = 0; i < p.size(); ++i) {
        Vec3d g = get(i);
        double d[3] = {g[0] - ref[i][0], g[1] - ref[i][1], g[2] - ref[i][2]};
        double en = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        double rn = std::sqrt(ref[i][0] * ref[i][0] + ref[i][1] * ref[i][1] + ref[i][2] * ref[i][2]);
        r.max_abs = std::max(r.max_abs, en);
        e2 += en * en; r2 += rn * rn;
        r.rel.push_back(en / std::max(rn, 1e-300));
        for (int k = 0; k < 3; ++k) { net[k] += p[i].w * g[k]; absm += std::abs(p[i].w * g[k]); }
    }
    r.rel_l2 = std::sqrt(e2 / std::max(r2, 1e-300));
    r.net_force_ratio = std::sqrt(net[0] * net[0] + net[1] * net[1] + net[2] * net[2]) / std::max(absm, 1e-300);
    return r;
}
std::string jerr(ErrReport e) {
    std::vector<double> v = e.rel; std::sort(v.begin(), v.end());
    auto q = [&](double f) { return v[static_cast<size_t>(f * (v.size() - 1))]; };
    // log10 histogram of per-particle relative error, bins [-12,-11) ... [-1,0), plus underflow/overflow
    std::vector<long> h(13, 0);
    for (double x : v) { int b = x <= 0 ? 0 : static_cast<int>(std::floor(std::log10(x))) + 12; h[std::clamp(b, 0, 12)]++; }
    std::ostringstream o; o.precision(6);
    o << "{\"max_abs\":" << e.max_abs << ",\"rel_l2\":" << e.rel_l2 << ",\"net_force_ratio\":" << e.net_force_ratio
      << ",\"per_particle_rel\":{\"p50\":" << q(.5) << ",\"p90\":" << q(.9) << ",\"p99\":" << q(.99)
      << ",\"p999\":" << q(.999) << ",\"max\":" << v.back() << "},\"log10_hist\":{\"edges_from\":-12,\"counts\":[";
    for (size_t i = 0; i < h.size(); ++i) o << (i ? "," : "") << h[i];
    o << "],\"note\":\"bin k counts errors in [10^(k-12),10^(k-11)); bin 0 also holds <=1e-12, bin 12 holds >=1\"}}";
    return o.str();
}

// ---------------------------------------------------------------- correctness tests
struct Check { std::string name; double value, tol; bool pass() const { return std::isfinite(value) && value <= tol; } };

// exact softened acceleration in long double from the same float inputs
std::vector<std::array<long double, 3>> exact(const std::vector<float4>& p) {
    const long double eps2 = static_cast<long double>(kSoftening) * kSoftening;
    std::vector<std::array<long double, 3>> a(p.size(), {0, 0, 0});
    for (size_t i = 0; i < p.size(); ++i)
        for (size_t j = 0; j < p.size(); ++j) {
            if (i == j) continue;
            long double d[3] = {(long double)p[j].x - p[i].x, (long double)p[j].y - p[i].y, (long double)p[j].z - p[i].z};
            long double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + eps2;
            long double s = (long double)p[j].w / (r2 * std::sqrt(r2));
            for (int k = 0; k < 3; ++k) a[i][k] += d[k] * s;
        }
    return a;
}

struct AllImpl { std::vector<Vec3d> f64; std::vector<float4> f32, omp32, gpu; };
AllImpl run_all(const std::vector<float4>& p, const Cfg& cfg) {
    AllImpl r; r.f64 = cpu_fp64(p, false); r.f32 = cpu_fp32_scalar(p);
    r.omp32.resize(p.size()); cpu_fp32_omp(to_soa(p), r.omp32); r.gpu = gpu_forces(p, cfg);
    return r;
}
// max over particles of |a_impl - a_exact| / |a_exact|
template <class Get>
double max_rel_vs_exact(const std::vector<std::array<long double, 3>>& ex, size_t n, Get get) {
    double m = 0;
    for (size_t i = 0; i < n; ++i) {
        Vec3d g = get(i);
        long double d2 = 0, r2 = 0;
        for (int k = 0; k < 3; ++k) { long double d = g[k] - ex[i][k]; d2 += d * d; r2 += ex[i][k] * ex[i][k]; }
        m = std::max(m, static_cast<double>(std::sqrt(d2 / r2)));
    }
    return m;
}
auto f4get(const std::vector<float4>& v) { return [&v](size_t i) { return Vec3d{v[i].x, v[i].y, v[i].z}; }; }
auto d3get(const std::vector<Vec3d>& v) { return [&v](size_t i) { return v[i]; }; }

// E00 checks, unchanged except that the GPU configuration is a parameter and every check name is
// prefixed with it (e.g. "tiled128/two_body/gpu_vs_exact"). CPU checks are repeated per configuration.
void analytic_checks_raw(const Cfg& cfg, std::vector<Check>& out) {
    const double T64 = 1e-13, T32 = 4e-6;
    auto per_impl = [&](const std::string& tag, const std::vector<float4>& p, auto extra) {
        auto ex = exact(p); auto r = run_all(p, cfg);
        out.push_back({tag + "/fp64_vs_exact", max_rel_vs_exact(ex, p.size(), d3get(r.f64)), T64});
        out.push_back({tag + "/fp32_scalar_vs_exact", max_rel_vs_exact(ex, p.size(), f4get(r.f32)), T32});
        out.push_back({tag + "/fp32_omp_vs_exact", max_rel_vs_exact(ex, p.size(), f4get(r.omp32)), T32});
        out.push_back({tag + "/gpu_vs_exact", max_rel_vs_exact(ex, p.size(), f4get(r.gpu)), T32});
        extra(r, ex);
    };
    // 1. Two particles, unequal masses, off-axis separation. Closed form:
    //    a1 = m2 (r2 - r1) / (|r2 - r1|^2 + eps^2)^(3/2),  a2 = -(m1/m2) a1.
    {
        std::vector<float4> p = {make_float4(-0.4f, 0.1f, 0.2f, 0.3f), make_float4(0.5f, -0.2f, 0.1f, 0.7f)};
        long double d[3] = {(long double)p[1].x - p[0].x, (long double)p[1].y - p[0].y, (long double)p[1].z - p[0].z};
        long double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + (long double)kSoftening * kSoftening;
        long double c = 1.0L / (r2 * std::sqrt(r2));
        std::vector<std::array<long double, 3>> closed = {{p[1].w * d[0] * c, p[1].w * d[1] * c, p[1].w * d[2] * c},
                                                          {-p[0].w * d[0] * c, -p[0].w * d[1] * c, -p[0].w * d[2] * c}};
        per_impl("two_body", p, [&](const AllImpl& r, const auto&) {
            out.push_back({"two_body/gpu_vs_closed_form", max_rel_vs_exact(closed, 2, f4get(r.gpu)), T32});
            out.push_back({"two_body/fp64_vs_closed_form", max_rel_vs_exact(closed, 2, d3get(r.f64)), T64});
            // Newton's third law: m1 a1 + m2 a2 = 0
            double n3 = 0, sc = 0;
            for (int k = 0; k < 3; ++k) { double v = p[0].w * (&r.gpu[0].x)[k] + p[1].w * (&r.gpu[1].x)[k]; n3 += v * v; sc += std::pow(p[0].w * (&r.gpu[0].x)[k], 2); }
            out.push_back({"two_body/gpu_third_law_residual", std::sqrt(n3 / sc), T32});
        });
    }
    // 2. Cube vertices (+-0.5)^3, equal masses: equal |a|, a anti-parallel to r, zero net force.
    // 3. Regular octahedron (+-0.7 on each axis): same symmetry checks.
    auto symmetric = [&](const std::string& tag, std::vector<float4> p) {
        per_impl(tag, p, [&](const AllImpl& r, const auto&) {
            double amin = 1e300, amax = 0, worst_angle = 0;
            for (size_t i = 0; i < p.size(); ++i) {
                double a[3] = {r.gpu[i].x, r.gpu[i].y, r.gpu[i].z}, x[3] = {p[i].x, p[i].y, p[i].z};
                double an = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]), xn = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
                amin = std::min(amin, an); amax = std::max(amax, an);
                double cosang = -(a[0] * x[0] + a[1] * x[1] + a[2] * x[2]) / (an * xn);
                worst_angle = std::max(worst_angle, std::acos(std::clamp(cosang, -1.0, 1.0)));
            }
            out.push_back({tag + "/gpu_magnitude_spread", (amax - amin) / amax, T32});
            out.push_back({tag + "/gpu_max_angle_from_center_rad", worst_angle, 1e-5});
            out.push_back({tag + "/gpu_net_force_ratio", compare(p, r.f64, f4get(r.gpu)).net_force_ratio, T32});
        });
    };
    { std::vector<float4> p; for (int s = 0; s < 8; ++s) p.push_back(make_float4(s & 1 ? .5f : -.5f, s & 2 ? .5f : -.5f, s & 4 ? .5f : -.5f, 1.f / 8)); symmetric("cube8", p); }
    { std::vector<float4> p; for (int ax = 0; ax < 3; ++ax) for (int sg = -1; sg <= 1; sg += 2) { float v[3] = {0, 0, 0}; v[ax] = .7f * sg; p.push_back(make_float4(v[0], v[1], v[2], 1.f / 6)); } symmetric("octahedron6", p); }
    // 4. Point-inversion-symmetric cloud: 512 random points and their negations (exact in float).
    //    Exact arithmetic gives a(-r) = -a(r); report max |a_i + a_i'| / |a_i| on the GPU.
    {
        auto half = generate_positions(512, 7);
        std::vector<float4> p(half);
        for (auto b : half) p.push_back(make_float4(-b.x, -b.y, -b.z, b.w));
        for (auto& b : p) b.w = 1.f / p.size();
        auto g = gpu_forces(p, cfg);
        double worst = 0;
        for (size_t i = 0; i < half.size(); ++i) {
            const float4 &a = g[i], &b = g[i + half.size()];
            double s = std::sqrt(std::pow((double)a.x + b.x, 2) + std::pow((double)a.y + b.y, 2) + std::pow((double)a.z + b.z, 2));
            double an = std::sqrt((double)a.x * a.x + (double)a.y * a.y + (double)a.z * a.z);
            worst = std::max(worst, s / an);
        }
        out.push_back({"inversion1024/gpu_max_antisymmetry_residual", worst, 1e-4});
        auto ex = exact(p);
        out.push_back({"inversion1024/gpu_vs_exact", max_rel_vs_exact(ex, p.size(), f4get(g)), 1e-4});
    }
    // 5. The parallel FP64 reference must equal the scalar FP64 reference bit-for-bit (same j order).
    {
        auto p = generate_positions(2048);
        auto a = cpu_fp64(p, false), b = cpu_fp64(p, true);
        double diff = 0; for (size_t i = 0; i < p.size(); ++i) for (int k = 0; k < 3; ++k) diff = std::max(diff, std::abs(a[i][k] - b[i][k]));
        out.push_back({"fp64_parallel_equals_scalar_n2048", diff, 0.0});
    }
}
void analytic_checks(const Cfg& cfg, std::vector<Check>& out) {
    std::vector<Check> raw; analytic_checks_raw(cfg, raw);
    for (auto& c : raw) out.push_back({cfg.name() + "/" + c.name, c.value, c.tol});
}

// Partial blocks / partial tiles: N not a multiple of the block size, N < block, N = 1.
// Metric: max_i |a_i - a_exact_i| / max_i |a_exact_i| (well defined when some |a_exact_i| is tiny);
// for N = 1 the exact answer is 0 and the metric is max |a|.
double max_err_norm_by_max(const std::vector<std::array<long double, 3>>& ex, const std::vector<float4>& g) {
    long double m = 0, emax = 0;
    for (size_t i = 0; i < g.size(); ++i) {
        long double d2 = 0, r2 = 0; const float* gv = &g[i].x;
        for (int k = 0; k < 3; ++k) { long double d = gv[k] - ex[i][k]; d2 += d * d; r2 += ex[i][k] * ex[i][k]; }
        m = std::max(m, std::sqrt(d2)); emax = std::max(emax, std::sqrt(r2));
    }
    return static_cast<double>(emax > 0 ? m / emax : m);
}
// Bitwise comparison of x, y, z (w is always 0 on output and is compared too), classified as:
// identical bits; signed-zero only (+0 vs -0); substantive (any other difference); non-finite (NaN/Inf in either).
struct BitCmp { size_t identical = 0, signed_zero = 0, substantive = 0, nonfinite = 0, neg_zero_a = 0, neg_zero_b = 0; };
BitCmp bitcmp(const std::vector<float4>& a, const std::vector<float4>& b) {
    BitCmp r;
    for (size_t i = 0; i < a.size(); ++i)
        for (int k = 0; k < 4; ++k) {
            float x = (&a[i].x)[k], y = (&b[i].x)[k];
            if (x == 0.f && std::signbit(x)) r.neg_zero_a++;
            if (y == 0.f && std::signbit(y)) r.neg_zero_b++;
            if (!std::isfinite(x) || !std::isfinite(y)) { r.nonfinite++; continue; }
            if (std::memcmp(&x, &y, sizeof(float)) == 0) r.identical++;
            else if (x == 0.f && y == 0.f) r.signed_zero++;
            else r.substantive++;
        }
    return r;
}
std::string jbit(const BitCmp& c) {
    std::ostringstream o;
    o << "{\"identical\":" << c.identical << ",\"signed_zero_only\":" << c.signed_zero << ",\"substantive\":" << c.substantive
      << ",\"nonfinite\":" << c.nonfinite << ",\"neg_zero_in_first\":" << c.neg_zero_a << ",\"neg_zero_in_second\":" << c.neg_zero_b << '}';
    return o.str();
}
// H0 bookkeeping: bitwise comparisons within each accumulator count K. The reference for K = 1 is t_e04 (E04 D) at
// the first block size listed; for every other K it is the first listed configuration with that K. Every other
// configuration is compared with its K's reference; `substantive` counts substantive + non-finite differences.
// "cross_k" compares each K's reference with the K = 1 reference (differences are expected there; not counted).
std::string group_report(const std::vector<Cfg>& cfgs, const std::vector<std::vector<float4>>& outs, size_t& substantive) {
    std::map<int, int> ref;
    for (size_t c = 0; c < cfgs.size(); ++c) if (cfgs[c].kname() == "t_e04" && !ref.count(1)) ref[1] = int(c);
    for (size_t c = 0; c < cfgs.size(); ++c) if (!ref.count(cfgs[c].K())) ref[cfgs[c].K()] = int(c);
    std::ostringstream o; o << "{\"within_k\":{"; bool first = true;
    for (size_t c = 0; c < cfgs.size(); ++c) {
        const int r = ref[cfgs[c].K()];
        if (int(c) == r) continue;
        BitCmp b = bitcmp(outs[c], outs[r]);
        substantive += b.substantive + b.nonfinite;
        o << (first ? "" : ",") << "\"" << cfgs[c].name() << "_vs_" << cfgs[r].name() << "\":" << jbit(b); first = false;
    }
    o << "},\"cross_k\":{"; first = true;
    for (const auto& [K, r] : ref) {
        if (K == 1 || !ref.count(1)) continue;
        o << (first ? "" : ",") << "\"K" << K << "_vs_K1\":" << jbit(bitcmp(outs[r], outs[ref[1]])); first = false;
    }
    return o.str() + "}}";
}

// FP64 reference plus S_i = sum_j |term_ij| (magnitude of each pair term). A floating-point sum's rounding error is
// bounded by a multiple of S_i, not of |a_i|, so |da_i| / S_i is the condition-normalized error, and S_i / |a_i|
// is the cancellation ratio (condition number of the sum). The acceleration uses the arithmetic of fp64_one
// statement for statement; the correctness suite checks that it equals cpu_fp64 bitwise.
struct Ref { std::vector<Vec3d> a; std::vector<double> S; };
Ref cpu_fp64_cond(const std::vector<float4>& p) {
    const double eps2 = static_cast<double>(kSoftening) * kSoftening;
    const long n = static_cast<long>(p.size());
    Ref r; r.a.resize(n); r.S.resize(n);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; ++i) {
        double ax = 0, ay = 0, az = 0, S = 0;
        for (long j = 0; j < n; ++j) {
            if (i == j) continue;
            double dx = static_cast<double>(p[j].x) - p[i].x;
            double dy = static_cast<double>(p[j].y) - p[i].y;
            double dz = static_cast<double>(p[j].z) - p[i].z;
            double d2 = dx * dx + dy * dy + dz * dz + eps2;
            double s = static_cast<double>(p[j].w) / (d2 * std::sqrt(d2));
            ax += dx * s; ay += dy * s; az += dz * s;
            S += std::sqrt(dx * dx + dy * dy + dz * dz) * std::abs(s);
        }
        r.a[i] = {ax, ay, az}; r.S[i] = S;
    }
    return r;
}
std::string jdist(std::vector<double> v) {
    if (v.empty()) return "null";
    std::sort(v.begin(), v.end());
    auto q = [&](double f) { return v[static_cast<size_t>(f * (v.size() - 1))]; };
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    std::ostringstream o; o.precision(6);
    o << "{\"p50\":" << q(.5) << ",\"p90\":" << q(.9) << ",\"p99\":" << q(.99) << ",\"max\":" << v.back() << ",\"mean\":" << mean << ",\"count\":" << v.size() << '}';
    return o.str();
}
// condition-normalized error |a_impl - a_fp64| / S_i over particles with S_i > 0
template <class Get>
std::string jcond(const Ref& ref, Get get) {
    std::vector<double> e;
    for (size_t i = 0; i < ref.a.size(); ++i) {
        if (!(ref.S[i] > 0)) continue;
        Vec3d g = get(i); double d2 = 0;
        for (int k = 0; k < 3; ++k) d2 += (g[k] - ref.a[i][k]) * (g[k] - ref.a[i][k]);
        e.push_back(std::sqrt(d2) / ref.S[i]);
    }
    return jdist(e);
}
std::string jcancel(const Ref& ref) {
    std::vector<double> c;
    for (size_t i = 0; i < ref.a.size(); ++i) {
        double an = std::sqrt(ref.a[i][0] * ref.a[i][0] + ref.a[i][1] * ref.a[i][1] + ref.a[i][2] * ref.a[i][2]);
        if (an > 0 && ref.S[i] > 0) c.push_back(ref.S[i] / an);
    }
    return jdist(c);
}
template <class Get>
std::string jfull(const std::vector<float4>& p, const Ref& ref, Get get) {
    return "{\"err\":" + jerr(compare(p, ref.a, get)) + ",\"cond\":" + jcond(ref, get) + '}';
}

// Stage E05 diagnostic (not a benchmark): FP32 scalar arithmetic as in cpu_fp32_scalar (IEEE 1/sqrt), with K
// partial accumulators assigned by j mod K and combined by the same balanced tree as the E05 GPU kernels.
// OpenMP over targets only, so the result is deterministic. K = 1 equals cpu_fp32_scalar (checked).
// (cpu_fp32_scalar_8acc, kept from E01, combines its 8 lanes as (l, l+4), (l, l+2), (l, l+1): a different tree.)
std::vector<float4> cpu_fp32_kacc(const std::vector<float4>& p, int K) {
    if (K < 1 || K > 32 || (K & (K - 1))) throw std::runtime_error("cpu_fp32_kacc: K must be a power of two <= 32");
    const float eps2 = kSoftening * kSoftening;
    const long n = static_cast<long>(p.size());
    std::vector<float4> a(n);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; ++i) {
        float ax[32] = {}, ay[32] = {}, az[32] = {};
        for (long j = 0; j < n; ++j) {
            if (i == j) continue;
            float dx = p[j].x - p[i].x, dy = p[j].y - p[i].y, dz = p[j].z - p[i].z;
            float r2 = dx * dx + dy * dy + dz * dz + eps2;
            float inv_r = 1.0f / std::sqrt(r2);
            float s = p[j].w * inv_r * inv_r * inv_r;
            const int q = static_cast<int>(j % K);
            ax[q] += dx * s; ay[q] += dy * s; az[q] += dz * s;
        }
        for (int w = 1; w < K; w *= 2)
            for (int r = 0; r < K; r += 2 * w) { ax[r] += ax[r + w]; ay[r] += ay[r + w]; az[r] += az[r + w]; }
        a[i] = make_float4(ax[0], ay[0], az[0], 0.f);
    }
    return a;
}
const int kCpuK[] = {1, 2, 4, 8, 16, 32};
std::string cpu_diag_block(const std::vector<float4>& p, const Ref& ref) {
    std::ostringstream o;
    std::vector<float4> om(p.size()); cpu_fp32_omp(to_soa(p), om);
    o << "\"cpu_fp32_omp\":" << jfull(p, ref, f4get(om));
    auto s8 = cpu_fp32_scalar_8acc(p);
    o << ",\"cpu_fp32_scalar_8acc\":" << jfull(p, ref, f4get(s8));
    for (int K : kCpuK) { auto c = cpu_fp32_kacc(p, K); o << ",\"cpu_fp32_kacc" << K << "\":" << jfull(p, ref, f4get(c)); }
    return o.str();
}

// ---------------------------------------------------------------- modes
void mode_correctness(const std::vector<int>& ns, const std::vector<Cfg>& cfgs, const std::string& out) {
    std::vector<Check> checks;
    for (const auto& c : cfgs) analytic_checks(c, checks);
    // E05 reference checks: the condition-tracking FP64 reference equals cpu_fp64 bitwise, and the CPU K-lane
    // emulation with K = 1 equals cpu_fp32_scalar bitwise.
    {
        auto p = generate_positions(2048);
        auto a = cpu_fp64(p, false); auto r = cpu_fp64_cond(p);
        double diff = 0; for (size_t i = 0; i < p.size(); ++i) for (int k = 0; k < 3; ++k) diff = std::max(diff, std::abs(a[i][k] - r.a[i][k]));
        checks.push_back({"fp64_cond_equals_fp64_reference_n2048", diff, 0.0});
        auto s = cpu_fp32_scalar(p); auto k1 = cpu_fp32_kacc(p, 1);
        BitCmp b = bitcmp(s, k1);
        checks.push_back({"cpu_kacc1_equals_cpu_fp32_scalar_n2048_substantive", double(b.substantive + b.nonfinite), 0.0});
    }
    // partial blocks / tiles / unroll remainders
    const std::vector<int> partial = {1, 2, 3, 15, 17, 31, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000, 1023, 1025};
    std::ostringstream pj; pj.precision(9);
    pj << "[";
    bool first = true;
    size_t substantive_total = 0;
    for (int n : partial) {
        auto p = generate_positions(n, 1000 + n);
        auto ex = exact(p);
        std::vector<std::vector<float4>> outs;
        for (const auto& c : cfgs) {
            auto g = gpu_forces(p, c);
            double e = max_err_norm_by_max(ex, g);
            checks.push_back({c.name() + "/partial_n" + std::to_string(n) + "/err_norm_by_max_vs_exact", e, 1e-5});
            outs.push_back(g);
        }
        pj << (first ? "" : ",") << "{\"n\":" << n << ",\"groups\":" << group_report(cfgs, outs, substantive_total) << '}';
        first = false;
    }
    pj << "]";
    // Coincident particles (as in E04).
    std::ostringstream cj; cj << "[";
    {
        auto half = generate_positions(256, 77);
        std::vector<float4> dup; for (auto b : half) { dup.push_back(b); dup.push_back(b); }
        for (auto& b : dup) b.w = 1.f / dup.size();
        std::vector<float4> same(64, make_float4(0.3f, -0.2f, 0.1f, 1.f / 64));
        std::vector<float4> two(2, make_float4(-0.45f, 0.25f, 0.6f, 0.5f));
        const std::pair<std::string, std::vector<float4>*> cases[] = {{"coincident_pairs512", &dup}, {"coincident_all64", &same}, {"coincident_two", &two}};
        bool fc = true;
        for (const auto& cs : cases) {
            auto& p = *cs.second; auto ex = exact(p);
            std::vector<std::vector<float4>> outs;
            for (const auto& c : cfgs) {
                auto g = gpu_forces(p, c);
                if (cs.first == "coincident_pairs512") checks.push_back({c.name() + "/" + cs.first + "/err_norm_by_max_vs_exact", max_err_norm_by_max(ex, g), 1e-5});
                else {
                    double m = 0; bool finite = true;
                    for (auto& v : g) { finite &= std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); m = std::max({m, (double)std::abs(v.x), (double)std::abs(v.y), (double)std::abs(v.z)}); }
                    checks.push_back({c.name() + "/" + cs.first + "/max_abs_accel_exact_zero", finite ? m : NAN, 0.0});
                }
                outs.push_back(g);
            }
            cj << (fc ? "" : ",") << "{\"case\":\"" << cs.first << "\",\"n\":" << p.size() << ",\"groups\":" << group_report(cfgs, outs, substantive_total) << '}';
            fc = false;
        }
    }
    cj << "]";
    std::ostringstream j; j.precision(9);
    bool all = true;
    j << "{\"stage\":\"E06\",\"kind\":\"correctness\",\"configs\":[";
    for (size_t i = 0; i < cfgs.size(); ++i) j << (i ? "," : "") << '"' << cfgs[i].name() << '"';
    j << "],\"checks\":[";
    for (size_t i = 0; i < checks.size(); ++i) {
        all &= checks[i].pass();
        j << (i ? "," : "") << "{\"name\":\"" << checks[i].name << "\",\"value\":" << checks[i].value << ",\"tol\":" << checks[i].tol
          << ",\"pass\":" << (checks[i].pass() ? "true" : "false") << '}';
        if (!checks[i].pass()) std::printf("%-62s %12.3e  tol %8.1e  FAIL\n", checks[i].name.c_str(), checks[i].value, checks[i].tol);
    }
    std::printf("analytic + partial-tile + reference checks: %zu, all pass: %s\n", checks.size(), all ? "yes" : "NO");
    std::printf("substantive within-K bitwise differences so far (partial tiles, coincident): %zu\n", substantive_total);
    j << "],\"partial_tile_bitwise\":" << pj.str() << ",\"coincident_bitwise\":" << cj.str() << ",\"sweep\":[";
    for (size_t k = 0; k < ns.size(); ++k) {
        int n = ns[k];
        auto p = generate_positions(n);
        double t0 = unix_now();
        auto ref = cpu_fp64_cond(p);
        j << (k ? "," : "") << "{\"n\":" << n << ",\"cancellation_ratio\":" << jcancel(ref) << ",\"gpu\":{";
        std::vector<std::vector<float4>> outs;
        for (size_t c = 0; c < cfgs.size(); ++c) {
            outs.push_back(gpu_forces(p, cfgs[c]));
            j << (c ? "," : "") << '"' << cfgs[c].name() << "\":" << jfull(p, ref, f4get(outs.back()));
        }
        size_t sub_n = 0;
        j << "},\"groups\":" << group_report(cfgs, outs, sub_n);
        substantive_total += sub_n;
        if (n <= 16384) j << "," << cpu_diag_block(p, ref);
        else { std::vector<float4> om(n); cpu_fp32_omp(to_soa(p), om); j << ",\"cpu_fp32_omp\":" << jfull(p, ref, f4get(om)) << ",\"cpu_scalar_skipped\":\"N > 16384 (cost)\""; }
        std::printf("N=%6d  substantive within-K bitwise differences: %zu", n, sub_n);
        for (size_t c = 0; c < cfgs.size(); ++c)
            if (cfgs[c].block == 256 && cfgs[c].coop() && cfgs[c].tiled())
                std::printf("  P%d %.3e", cfgs[c].P(), compare(p, ref.a, f4get(outs[c])).rel_l2);
        std::printf("  (%.1fs)\n", unix_now() - t0);
        j << '}';
        std::fflush(stdout);
    }
    j << "],\"substantive_bitwise_differences_total\":" << substantive_total << ",\"all_checks_pass\":" << (all ? "true" : "false") << '}';
    append_line(out, j.str());
    std::printf("substantive within-K bitwise differences (all inputs): %zu\n", substantive_total);
    if (!all) throw std::runtime_error("one or more correctness checks failed");
}

// ---------------------------------------------------------------- E05 challenge inputs
// Physical-ish and adversarial configurations chosen for cancellation, symmetry or dynamic range. `mirror`, when
// present, maps each particle to its point reflection through the origin (exact in float), so exact arithmetic
// gives a(mirror(i)) = -a(i) (equal masses within each mirrored pair).
struct Challenge { std::string name, note; std::vector<float4> p; std::vector<int> mirror; };
std::vector<float4> plummer(int n, float scale, float rmax, float3 c, uint32_t seed) {
    std::mt19937 rng(seed); std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<float4> p;
    while (static_cast<int>(p.size()) < n) {
        double X = u(rng); if (X <= 0) continue;
        double r = scale / std::sqrt(std::pow(X, -2.0 / 3.0) - 1.0);
        if (!(r <= rmax)) continue;
        double z = 2 * u(rng) - 1, ph = 2 * M_PI * u(rng), s = std::sqrt(1 - z * z);
        p.push_back(make_float4(float(c.x + r * s * std::cos(ph)), float(c.y + r * s * std::sin(ph)), float(c.z + r * z), 0.f));
    }
    return p;
}
std::vector<Challenge> challenge_inputs() {
    std::vector<Challenge> v;
    {   Challenge c{"lattice16", "16^3 regular lattice, spacing 2/15, centred on the origin, equal masses: exactly point-symmetric (mirror i <-> 4095-i); interior sums cancel strongly", {}, {}};
        const float h = 2.0f / 15;
        for (int x = 0; x < 16; ++x) for (int y = 0; y < 16; ++y) for (int z = 0; z < 16; ++z)
            c.p.push_back(make_float4((x - 7.5f) * h, (y - 7.5f) * h, (z - 7.5f) * h, 1.f / 4096));
        for (int i = 0; i < 4096; ++i) c.mirror.push_back(4095 - i);
        v.push_back(c); }
    {   Challenge c{"shell4096_interior64", "4096 shell particles at radius 1 (2048 Fibonacci points and their antipodes, mass 1/4096) plus 64 light interior test particles (32 in |x|<0.3 and their negations, mass 1e-6/64): shell-theorem cancellation inside", {}, {}};
        const int nf = 2048; const double ga = M_PI * (3.0 - std::sqrt(5.0));
        std::vector<float4> half;
        for (int k = 0; k < nf; ++k) { double z = 1.0 - (2.0 * k + 1.0) / nf, s = std::sqrt(1 - z * z), ph = ga * k;
            half.push_back(make_float4(float(s * std::cos(ph)), float(s * std::sin(ph)), float(z), 1.f / 4096)); }
        for (auto b : half) c.p.push_back(b);
        for (auto b : half) c.p.push_back(make_float4(-b.x, -b.y, -b.z, b.w));
        auto in = generate_positions(32, 11);
        for (auto b : in) c.p.push_back(make_float4(0.3f * b.x, 0.3f * b.y, 0.3f * b.z, 1e-6f / 64));
        for (int q = 0; q < 32; ++q) { auto b = c.p[4096 + q]; c.p.push_back(make_float4(-b.x, -b.y, -b.z, b.w)); }
        c.mirror.resize(c.p.size());
        for (int i = 0; i < nf; ++i) { c.mirror[i] = i + nf; c.mirror[i + nf] = i; }
        for (int q = 0; q < 32; ++q) { c.mirror[4096 + q] = 4128 + q; c.mirror[4128 + q] = 4096 + q; }
        v.push_back(c); }
    {   Challenge c{"plummer16384", "Plummer sphere, scale radius 0.1, truncated at r = 1, m = 1/N: dense core, wide range of |a|", plummer(16384, 0.1f, 1.0f, make_float3(0, 0, 0), 3), {}};
        for (auto& b : c.p) b.w = 1.f / 16384;
        v.push_back(c); }
    {   Challenge c{"two_clusters16384", "two Plummer spheres (8192 each, scale 0.1, truncated at r = 1) centred at x = -8 and x = +8: coordinate subtraction near 8 loses absolute precision (independent of K), and each sum mixes a large near term with a small far term", {}, {}};
        c.p = plummer(8192, 0.1f, 1.0f, make_float3(-8, 0, 0), 5);
        auto b2 = plummer(8192, 0.1f, 1.0f, make_float3(8, 0, 0), 6);
        c.p.insert(c.p.end(), b2.begin(), b2.end());
        for (auto& b : c.p) b.w = 1.f / 16384;
        v.push_back(c); }
    {   Challenge c{"inversion16384", "8192 standard uniform points and their negations, m = 1/16384: exact point symmetry (mirror i <-> i+8192)", {}, {}};
        auto half = generate_positions(8192, 21);
        for (auto b : half) c.p.push_back(b);
        for (auto b : half) c.p.push_back(make_float4(-b.x, -b.y, -b.z, b.w));
        for (auto& b : c.p) b.w = 1.f / 16384;
        for (int i = 0; i < 8192; ++i) c.mirror.push_back(i + 8192);
        for (int i = 0; i < 8192; ++i) c.mirror.push_back(i);
        v.push_back(c); }
    return v;
}
// Antisymmetry residual over mirrored pairs: rms = sqrt(sum |a_i + a_m(i)|^2 / sum |a_i|^2),
// max_norm = max |a_i + a_m(i)| / max |a_i|.
template <class Get>
std::string jantisym(const std::vector<int>& m, size_t n, Get get) {
    if (m.empty()) return "null";
    double num = 0, den = 0, mx = 0, amax = 0;
    for (size_t i = 0; i < n; ++i) {
        Vec3d a = get(i), b = get(m[i]); double s2 = 0, a2 = 0;
        for (int k = 0; k < 3; ++k) { s2 += (a[k] + b[k]) * (a[k] + b[k]); a2 += a[k] * a[k]; }
        num += s2; den += a2; mx = std::max(mx, std::sqrt(s2)); amax = std::max(amax, std::sqrt(a2));
    }
    std::ostringstream o; o.precision(6);
    o << "{\"rms\":" << std::sqrt(num / std::max(den, 1e-300)) << ",\"max_norm\":" << mx / std::max(amax, 1e-300) << '}';
    return o.str();
}
void mode_challenge(const std::vector<Cfg>& cfgs, const std::string& out) {
    for (const auto& ch : challenge_inputs()) {
        const double t0 = unix_now();
        const auto ref = cpu_fp64_cond(ch.p);
        std::vector<std::vector<float4>> outs;
        std::ostringstream j; j.precision(9);
        j << "{\"stage\":\"E06\",\"kind\":\"challenge\",\"case\":\"" << ch.name << "\",\"note\":\"" << ch.note << "\",\"n\":" << ch.p.size()
          << ",\"cancellation_ratio\":" << jcancel(ref) << ",\"fp64_antisymmetry\":" << jantisym(ch.mirror, ch.p.size(), d3get(ref.a)) << ",\"gpu\":{";
        for (size_t c = 0; c < cfgs.size(); ++c) {
            outs.push_back(gpu_forces(ch.p, cfgs[c]));
            const auto& g = outs.back();
            j << (c ? "," : "") << '"' << cfgs[c].name() << "\":{\"err\":" << jerr(compare(ch.p, ref.a, f4get(g))) << ",\"cond\":" << jcond(ref, f4get(g))
              << ",\"antisymmetry\":" << jantisym(ch.mirror, ch.p.size(), f4get(g)) << '}';
        }
        size_t sub = 0;
        j << "},\"groups\":" << group_report(cfgs, outs, sub) << ",\"substantive_within_k\":" << sub << "," << cpu_diag_block(ch.p, ref) << '}';
        append_line(out, j.str());
        std::printf("%-22s N=%5zu within-K substantive %zu ", ch.name.c_str(), ch.p.size(), sub);
        for (size_t c = 0; c < cfgs.size(); ++c)
            if (cfgs[c].block == 256 && cfgs[c].coop() && cfgs[c].tiled())
                std::printf(" P%d %.2e", cfgs[c].P(), compare(ch.p, ref.a, f4get(outs[c])).rel_l2);
        std::printf("  (%.1fs)\n", unix_now() - t0);
        std::fflush(stdout);
    }
}

// Interleaved benchmark: all configurations share one input and one set of buffers. Each round launches
// every configuration once; the starting configuration rotates every round (round r starts at r mod C),
// so each configuration occupies each position equally often and clock/power drift is shared.
void mode_bench_interleaved(int n, const std::vector<Cfg>& cfgs, int warmup, int reps, const std::string& out, const std::string& tag) {
    auto host = generate_positions(n);
    Gpu g(n);
    std::copy(host.begin(), host.end(), g.hp);
    cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const size_t bytes = size_t(n) * sizeof(float4);
    const size_t C = cfgs.size();
    cudaEvent_t e0, e1, e2, e3;
    for (auto* e : {&e0, &e1, &e2, &e3}) CUDA_CHECK(cudaEventCreate(e));
    CUDA_CHECK(cudaMemcpy(g.p, g.hp, bytes, cudaMemcpyHostToDevice));
    for (int w = 0; w < warmup; ++w) for (const auto& c : cfgs) g.launch(c);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<std::vector<double>> kern(C), e2e(C), h2d(C), d2h(C);
    double t_start = unix_now();
    for (int r = 0; r < reps; ++r)
        for (size_t q = 0; q < C; ++q) {
            const size_t c = (q + r) % C;
            CUDA_CHECK(cudaEventRecord(e0)); g.launch(cfgs[c]); CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1)); kern[c].push_back(ms);
        }
    double t_kern_end = unix_now();
    for (int r = 0; r < reps; ++r)
        for (size_t q = 0; q < C; ++q) {
            const size_t c = (q + r) % C;
            CUDA_CHECK(cudaEventRecord(e0));
            CUDA_CHECK(cudaMemcpyAsync(g.p, g.hp, bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaEventRecord(e1));
            g.launch(cfgs[c]);
            CUDA_CHECK(cudaEventRecord(e2));
            CUDA_CHECK(cudaMemcpyAsync(g.ha, g.a, bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaEventRecord(e3));
            CUDA_CHECK(cudaEventSynchronize(e3));
            float a, b, d; CUDA_CHECK(cudaEventElapsedTime(&a, e0, e3)); CUDA_CHECK(cudaEventElapsedTime(&b, e0, e1)); CUDA_CHECK(cudaEventElapsedTime(&d, e2, e3));
            e2e[c].push_back(a); h2d[c].push_back(b); d2h[c].push_back(d);
            if (!std::isfinite(g.ha[n / 2].x)) throw std::runtime_error("non-finite GPU result");
        }
    double t_end = unix_now();
    for (auto e : {e0, e1, e2, e3}) cudaEventDestroy(e);
    const double pairs = double(n) * (n - 1);   // useful interactions (j != i), the throughput metric for every variant
    std::string order;
    for (size_t c = 0; c < C; ++c) order += (c ? "," : "") + std::string("\"") + cfgs[c].name() + "\"";
    for (size_t c = 0; c < C; ++c) {
        const Cfg& cf = cfgs[c];
        cudaFuncAttributes fa{}; CUDA_CHECK(cudaFuncGetAttributes(&fa, cf.fn()));
        int bps = 0; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, cf.fn(), cf.block, cf.smem()));
        const int grid = cf.grid(n);
        const double theo = double(bps * cf.block) / prop.maxThreadsPerMultiProcessor;
        Stats sk = stats(kern[c]), se = stats(e2e[c]);
        std::ostringstream j; j.precision(9);
        const double executed = cf.check() ? pairs : double(n) * n;
        j << "{\"stage\":\"E06\",\"tag\":\"" << tag << "\",\"impl\":\"" << cf.impl() << "\",\"config\":\"" << cf.name() << "\",\"variant\":\"" << cf.variant()
          << "\",\"kind\":\"" << cf.kname() << "\",\"k\":" << cf.K() << ",\"p\":" << cf.P() << ",\"u\":" << cf.U() << ",\"coop\":" << (cf.coop() ? "true" : "false") << ",\"tiled\":" << (cf.tiled() ? "true" : "false") << ",\"self_check\":" << (cf.check() ? "true" : "false") << ",\"n\":" << n
          << ",\"block\":" << cf.block << ",\"tile\":" << (cf.tiled() ? cf.block : 0) << ",\"grid\":" << grid
          << ",\"useful_interactions\":" << pairs << ",\"executed_interactions\":" << executed
          << ",\"useful_ginteractions_per_s_median\":" << pairs / (sk.median * 1e6)
          << ",\"executed_ginteractions_per_s_median\":" << executed / (sk.median * 1e6)
          << ",\"warmup\":" << warmup << ",\"reps\":" << reps << ",\"interleaved_with\":[" << order << "],\"rotation\":\"round r starts at config r mod C\""
          << ",\"interactions\":" << pairs
          << ",\"kernel_ms\":" << jstats(sk) << ",\"e2e_ms\":" << jstats(se) << ",\"h2d_ms\":" << jstats(stats(h2d[c])) << ",\"d2h_ms\":" << jstats(stats(d2h[c]))
          << ",\"ginteractions_per_s_median\":" << pairs / (sk.median * 1e6)
          << ",\"kernel_samples_ms\":" << jarr(kern[c]) << ",\"e2e_samples_ms\":" << jarr(e2e[c])
          << ",\"regs_per_thread\":" << fa.numRegs << ",\"local_bytes_per_thread\":" << fa.localSizeBytes
          << ",\"static_smem_bytes\":" << fa.sharedSizeBytes << ",\"dynamic_smem_bytes\":" << cf.smem()
          << ",\"blocks_per_sm_theoretical\":" << bps << ",\"theoretical_occupancy\":" << theo
          << ",\"resident_capacity_blocks\":" << bps * prop.multiProcessorCount
          << ",\"grid_fill_of_resident_capacity\":" << grid / double(bps * prop.multiProcessorCount)
          << ",\"sm_count\":" << prop.multiProcessorCount << ",\"max_threads_per_sm\":" << prop.maxThreadsPerMultiProcessor
          << ",\"device_alloc_bytes\":" << 2 * bytes
          << ",\"t_start\":" << jtime(t_start) << ",\"t_kernel_end\":" << jtime(t_kern_end) << ",\"t_end\":" << jtime(t_end) << '}';
        append_line(out, j.str());
        std::printf("%-11s N=%6d kernel median %.4f ms p05 %.4f p95 %.4f  e2e %.4f ms  %.2f Ginter/s  regs=%d smem=%zu occ=%.2f\n",
                    cf.name().c_str(), n, sk.median, sk.p05, sk.p95, se.median, pairs / (sk.median * 1e6), fa.numRegs, cf.smem(), theo);
    }
}

// Heat soak: launch one configuration back-to-back for `seconds` so the sweep starts under sustained power/clock
// conditions. Not a measurement; only the launch count and duration are reported.
void mode_soak(int n, const Cfg& c, double seconds) {
    auto host = generate_positions(n);
    Gpu g(n);
    std::copy(host.begin(), host.end(), g.hp);
    CUDA_CHECK(cudaMemcpy(g.p, g.hp, size_t(n) * sizeof(float4), cudaMemcpyHostToDevice));
    double t0 = unix_now(); long launches = 0;
    while (unix_now() - t0 < seconds) { for (int k = 0; k < 10; ++k) g.launch(c); CUDA_CHECK(cudaDeviceSynchronize()); launches += 10; }
    std::printf("soak %s N=%d: %ld launches in %.1f s\n", c.name().c_str(), n, launches, unix_now() - t0);
}

// Device limits and occupancy-API results for every configuration, for the occupancy/grid-wave audit.
void mode_deviceinfo(const std::vector<Cfg>& cfgs, const std::string& out) {
    cudaDeviceProp p{}; CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    std::ostringstream j;
    j << "{\"stage\":\"E06\",\"kind\":\"deviceinfo\",\"name\":\"" << p.name << "\",\"cc\":\"" << p.major << "." << p.minor
      << "\",\"sm_count\":" << p.multiProcessorCount << ",\"max_threads_per_sm\":" << p.maxThreadsPerMultiProcessor
      << ",\"max_blocks_per_sm\":" << p.maxBlocksPerMultiProcessor << ",\"regs_per_sm\":" << p.regsPerMultiprocessor
      << ",\"regs_per_block\":" << p.regsPerBlock << ",\"smem_per_sm\":" << p.sharedMemPerMultiprocessor
      << ",\"smem_per_block\":" << p.sharedMemPerBlock << ",\"smem_per_block_optin\":" << p.sharedMemPerBlockOptin
      << ",\"reserved_smem_per_block\":" << p.reservedSharedMemPerBlock << ",\"l2_bytes\":" << p.l2CacheSize
      << ",\"warp_size\":" << p.warpSize << ",\"configs\":[";
    for (size_t c = 0; c < cfgs.size(); ++c) {
        cudaFuncAttributes fa{}; CUDA_CHECK(cudaFuncGetAttributes(&fa, cfgs[c].fn()));
        int bps = 0; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, cfgs[c].fn(), cfgs[c].block, cfgs[c].smem()));
        j << (c ? "," : "") << "{\"config\":\"" << cfgs[c].name() << "\",\"block\":" << cfgs[c].block << ",\"regs\":" << fa.numRegs
          << ",\"local_bytes\":" << fa.localSizeBytes << ",\"p\":" << cfgs[c].P() << ",\"dynamic_smem\":" << cfgs[c].smem() << ",\"blocks_per_sm\":" << bps
          << ",\"theoretical_occupancy\":" << double(bps * cfgs[c].block) / p.maxThreadsPerMultiProcessor << '}';
    }
    j << "]}";
    append_line(out, j.str());
    std::printf("%s\n", j.str().c_str());
}

// Sustained single-configuration window: one configuration back-to-back for `seconds`, so 100 ms telemetry can
// attribute power and SM clock to it. Reports launches and mean time per launch (wall clock / launches).
void mode_sustain(int n, const std::vector<Cfg>& cfgs, double seconds, const std::string& out, const std::string& tag) {
    auto host = generate_positions(n);
    Gpu g(n);
    std::copy(host.begin(), host.end(), g.hp);
    CUDA_CHECK(cudaMemcpy(g.p, g.hp, size_t(n) * sizeof(float4), cudaMemcpyHostToDevice));
    for (const auto& c : cfgs) {
        for (int w = 0; w < 3; ++w) g.launch(c);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        const double t0 = unix_now(); long launches = 0; float total_ms = 0;
        while (unix_now() - t0 < seconds) {
            CUDA_CHECK(cudaEventRecord(e0));
            for (int k = 0; k < 10; ++k) g.launch(c);
            CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
            float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1)); total_ms += ms; launches += 10;
        }
        const double t1 = unix_now();
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        const double per = total_ms / launches, pairs = double(n) * (n - 1);
        std::ostringstream j; j.precision(9);
        j << "{\"stage\":\"E06\",\"kind\":\"sustain\",\"tag\":\"" << tag << "\",\"config\":\"" << c.name() << "\",\"variant\":\"" << c.variant()
          << "\",\"n\":" << n << ",\"block\":" << c.block << ",\"seconds\":" << seconds << ",\"launches\":" << launches
          << ",\"mean_kernel_ms_event\":" << per << ",\"useful_ginteractions_per_s\":" << pairs / (per * 1e6)
          << ",\"t_start\":" << jtime(t0) << ",\"t_end\":" << jtime(t1) << '}';
        append_line(out, j.str());
        std::printf("sustain %-16s N=%6d %ld launches, mean %.4f ms, %.1f Ginter/s\n", c.name().c_str(), n, launches, per, pairs / (per * 1e6));
    }
}

std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) v.push_back(std::stoi(t));
    return v;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string mode = "correctness", out = "results/e06.jsonl", ns = "256,1024", configs = "", tag = "";
        int n = 4096, warmup = 5, reps = 30; double seconds = 10;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
            if (a == "--mode") mode = next();
            else if (a == "--n") n = std::stoi(next());
            else if (a == "--ns") ns = next();
            else if (a == "--configs") configs = next();
            else if (a == "--warmup") warmup = std::stoi(next());
            else if (a == "--reps") reps = std::stoi(next());
            else if (a == "--out") out = next();
            else if (a == "--tag") tag = next();
            else if (a == "--seconds") seconds = std::stod(next());
            else throw std::runtime_error("unknown argument " + a);
        }
        if (n < 2 || reps < 1 || warmup < 0) throw std::runtime_error("bad arguments");
        std::vector<Cfg> cfgs;
        if (configs.empty() || configs == "all") {
            // E06 family: every cooperative kernel at B = 64, 128, 256; external controls: E04 t_e04 / n_e04 and E05 K = 8
            // at every B; E05 K = 2, 4, 16 (Pareto points and H0 partners) at B = 256.
            for (int id = 0; id < e06_api::count(); ++id) for (int b : {64, 128, 256}) cfgs.push_back({1, id, b});
            for (const char* k : {"t_e04", "n_e04", "t_k8u16"}) for (int b : {64, 128, 256}) cfgs.push_back({0, e05_api::find(k), b});
            for (const char* k : {"t_k2u16", "t_k4u16", "t_k16u16"}) cfgs.push_back({0, e05_api::find(k), 256});
        } else { std::stringstream ss(configs); std::string t; while (std::getline(ss, t, ',')) cfgs.push_back(parse_cfg(t)); }
        if (mode == "list") { for (auto& c : cfgs) std::printf("%s\n", c.name().c_str()); }
        else if (mode == "correctness") mode_correctness(parse_list(ns), cfgs, out);
        else if (mode == "bench-gpu") mode_bench_interleaved(n, cfgs, warmup, reps, out, tag);
        else if (mode == "soak") mode_soak(n, cfgs.at(0), seconds);
        else if (mode == "deviceinfo") mode_deviceinfo(cfgs, out);
        else if (mode == "challenge") mode_challenge(cfgs, out);
        else if (mode == "sustain") mode_sustain(n, cfgs, seconds, out, tag);
        else throw std::runtime_error("unknown mode " + mode);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
