// CUDA & COSMOS / Experiment 03 / Stage E04: flush-to-zero (FTZ), 2x2 design.
// Derived from src/e02_selfcheck.cu (left unchanged). Kernels (bodies byte-identical to E02 variants B and D):
//   A naive_nc      : gravity_naive_nocheck, default FTZ (off)     -> src/e04_kernels_default.cu
//   B naive_nc_ftz  : the same source compiled with -ftz=true        -> src/e04_kernels_ftz.cu
//   C tiled_nc      : gravity_tiled_nocheck, default FTZ (off)
//   D tiled_nc_ftz  : the same source compiled with -ftz=true
// Only the -ftz flag differs between the two kernel translation units; no fast math, prec-div/prec-sqrt default.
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
namespace k_default {
void launch(bool tiled, int grid, int block, size_t smem, const float4* p, float4* a, int n, float eps2);
const void* fn(bool tiled);
}
namespace k_ftz {
void launch(bool tiled, int grid, int block, size_t smem, const float4* p, float4* a, int n, float eps2);
const void* fn(bool tiled);
}
namespace {

// kind: 0 = A naive_nc (default), 1 = B naive_nc_ftz, 2 = C tiled_nc (default), 3 = D tiled_nc_ftz
struct Cfg {
    int kind; int block;
    bool tiled() const { return kind >= 2; }
    bool ftz() const { return kind == 1 || kind == 3; }
    bool check() const { return false; }   // all E04 kernels are branchless (no i == j check)
    std::string kname() const { static const char* k[] = {"naive_nc", "naive_nc_ftz", "tiled_nc", "tiled_nc_ftz"}; return k[kind]; }
    std::string variant() const { static const char* v[] = {"A", "B", "C", "D"}; return v[kind]; }
    std::string name() const { return kname() + std::to_string(block); }
    std::string impl() const { static const char* m[] = {"gpu_naive_nocheck_fp32", "gpu_naive_nocheck_fp32_ftz", "gpu_tiled_nocheck_fp32", "gpu_tiled_nocheck_fp32_ftz"}; return m[kind]; }
    size_t smem() const { return tiled() ? size_t(block) * sizeof(float4) : 0; }
    const void* fn() const { return ftz() ? k_ftz::fn(tiled()) : k_default::fn(tiled()); }
};
Cfg parse_cfg(const std::string& t) {
    auto c = t.find(':');
    if (c == std::string::npos) throw std::runtime_error("config must be KIND:B, got " + t);
    std::string k = t.substr(0, c); int b = std::stoi(t.substr(c + 1));
    int kind = k == "naive_nc" ? 0 : k == "naive_nc_ftz" ? 1 : k == "tiled_nc" ? 2 : k == "tiled_nc_ftz" ? 3 : -1;
    if (kind < 0 || b < 32 || b > 1024 || b % 32) throw std::runtime_error("bad config " + t);
    return {kind, b};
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
        const int grid = (n + c.block - 1) / c.block;
        const float e2 = kSoftening * kSoftening;
        if (c.ftz()) k_ftz::launch(c.tiled(), grid, c.block, c.smem(), p, a, n, e2);
        else k_default::launch(c.tiled(), grid, c.block, c.smem(), p, a, n, e2);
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
// The four comparisons of the 2x2 design at one block size: B vs A, D vs C (FTZ effect), C vs A, D vs B (tiling).
std::string pair_report(const std::vector<Cfg>& cfgs, const std::vector<std::vector<float4>>& outs, size_t& substantive) {
    std::ostringstream o; o << '{'; bool first = true;
    auto find = [&](int kind, int b) -> int { for (size_t c = 0; c < cfgs.size(); ++c) if (cfgs[c].kind == kind && cfgs[c].block == b) return int(c); return -1; };
    for (const auto& c0 : cfgs) {
        if (c0.kind != 0) continue;
        const int b = c0.block;
        const std::pair<int, int> pairs[] = {{1, 0}, {3, 2}, {2, 0}, {3, 1}};
        const char* names[] = {"B_vs_A", "D_vs_C", "C_vs_A", "D_vs_B"};
        for (int q = 0; q < 4; ++q) {
            int x = find(pairs[q].first, b), y = find(pairs[q].second, b);
            if (x < 0 || y < 0) continue;
            BitCmp r = bitcmp(outs[x], outs[y]);
            substantive += r.substantive + r.nonfinite;
            o << (first ? "" : ",") << "\"" << names[q] << "_b" << b << "\":" << jbit(r); first = false;
        }
    }
    return o.str() + '}';
}

// ---------------------------------------------------------------- modes
void mode_correctness(const std::vector<int>& ns, const std::vector<Cfg>& cfgs, const std::string& out) {
    std::vector<Check> checks;
    for (const auto& c : cfgs) analytic_checks(c, checks);
    // partial blocks / tiles
    const std::vector<int> partial = {1, 2, 3, 31, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000, 1023, 1025};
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
        pj << (first ? "" : ",") << "{\"n\":" << n << ",\"pairs\":" << pair_report(cfgs, outs, substantive_total) << '}';
        first = false;
    }
    pj << "]";
    // Coincident particles. (1) 256 random points, each present twice (512 particles): coincident j != i pairs
    // contribute exactly 0 in every variant. (2) 64 particles at one point: the exact answer is 0 everywhere.
    // (3) two particles at the same point.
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
            cj << (fc ? "" : ",") << "{\"case\":\"" << cs.first << "\",\"n\":" << p.size() << ",\"pairs\":" << pair_report(cfgs, outs, substantive_total) << '}';
            fc = false;
        }
    }
    cj << "]";
    std::ostringstream j; j.precision(9);
    bool all = true;
    j << "{\"stage\":\"E04\",\"kind\":\"correctness\",\"configs\":[";
    for (size_t i = 0; i < cfgs.size(); ++i) j << (i ? "," : "") << '"' << cfgs[i].name() << '"';
    j << "],\"checks\":[";
    for (size_t i = 0; i < checks.size(); ++i) {
        all &= checks[i].pass();
        j << (i ? "," : "") << "{\"name\":\"" << checks[i].name << "\",\"value\":" << checks[i].value << ",\"tol\":" << checks[i].tol
          << ",\"pass\":" << (checks[i].pass() ? "true" : "false") << '}';
        if (!checks[i].pass() || checks[i].name.find("/two_body/gpu_vs_exact") != std::string::npos)
            std::printf("%-62s %12.3e  tol %8.1e  %s\n", checks[i].name.c_str(), checks[i].value, checks[i].tol, checks[i].pass() ? "PASS" : "FAIL");
    }
    std::printf("analytic + partial-tile checks: %zu, all pass: %s\n", checks.size(), all ? "yes" : "NO");
    j << "],\"partial_tile_bitwise\":" << pj.str() << ",\"coincident_bitwise\":" << cj.str() << ",\"sweep\":[";
    for (size_t k = 0; k < ns.size(); ++k) {
        int n = ns[k];
        auto p = generate_positions(n);
        double t0 = unix_now();
        auto ref = cpu_fp64(p, true);
        j << (k ? "," : "") << "{\"n\":" << n << ",\"gpu\":{";
        std::vector<std::vector<float4>> outs;
        for (size_t c = 0; c < cfgs.size(); ++c) {
            outs.push_back(gpu_forces(p, cfgs[c]));
            j << (c ? "," : "") << '"' << cfgs[c].name() << "\":" << jerr(compare(p, ref, f4get(outs.back())));
        }
        size_t sub_n = 0;
        j << "},\"pairs\":" << pair_report(cfgs, outs, sub_n);
        substantive_total += sub_n;
        std::printf("N=%6d  substantive bitwise differences across the 2x2 pairs (FTZ and tiling): %zu\n", n, sub_n);
        std::vector<float4> o(n); cpu_fp32_omp(to_soa(p), o);
        j << ",\"cpu_fp32_omp_vs_fp64\":" << jerr(compare(p, ref, f4get(o)));
        if (n <= 16384) {
            auto s = cpu_fp32_scalar(p); auto s8 = cpu_fp32_scalar_8acc(p);
            j << ",\"cpu_fp32_scalar_vs_fp64\":" << jerr(compare(p, ref, f4get(s)))
              << ",\"cpu_fp32_scalar_8acc_vs_fp64\":" << jerr(compare(p, ref, f4get(s8)));
        } else j << ",\"cpu_fp32_scalar_vs_fp64\":null,\"cpu_fp32_scalar_8acc_vs_fp64\":null,\"cpu_scalar_skipped\":\"N > 16384 (cost)\"";
        auto e = compare(p, ref, f4get(outs.back()));
        std::printf("N=%6d  %s vs fp64: rel_l2=%.3e max_abs=%.3e  (%.1fs)\n", n, cfgs.back().name().c_str(), e.rel_l2, e.max_abs, unix_now() - t0);
        j << '}';
        std::fflush(stdout);
    }
    j << "],\"substantive_bitwise_differences_total\":" << substantive_total << ",\"all_checks_pass\":" << (all ? "true" : "false") << '}';
    append_line(out, j.str());
    std::printf("substantive bitwise differences (all pairs, all inputs): %zu\n", substantive_total);
    if (!all) throw std::runtime_error("one or more correctness checks failed");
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
        const int grid = (n + cf.block - 1) / cf.block;
        const double theo = double(bps * cf.block) / prop.maxThreadsPerMultiProcessor;
        Stats sk = stats(kern[c]), se = stats(e2e[c]);
        std::ostringstream j; j.precision(9);
        const double executed = cf.check() ? pairs : double(n) * n;
        j << "{\"stage\":\"E04\",\"tag\":\"" << tag << "\",\"impl\":\"" << cf.impl() << "\",\"config\":\"" << cf.name() << "\",\"variant\":\"" << cf.variant()
          << "\",\"kind\":\"" << cf.kname() << "\",\"self_check\":" << (cf.check() ? "true" : "false") << ",\"n\":" << n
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
    j << "{\"stage\":\"E04\",\"kind\":\"deviceinfo\",\"name\":\"" << p.name << "\",\"cc\":\"" << p.major << "." << p.minor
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
          << ",\"dynamic_smem\":" << cfgs[c].smem() << ",\"blocks_per_sm\":" << bps
          << ",\"theoretical_occupancy\":" << double(bps * cfgs[c].block) / p.maxThreadsPerMultiProcessor << '}';
    }
    j << "]}";
    append_line(out, j.str());
    std::printf("%s\n", j.str().c_str());
}

void mode_bench_cpu(const std::string& impl, int n, int warmup, int reps, const std::string& out) {
    auto host = generate_positions(n);
    SoA soa = to_soa(host);
    std::vector<float4> buf(n);
    auto run = [&]() {
        if (impl == "cpu_fp64_scalar") { auto a = cpu_fp64(host, false); if (!std::isfinite(a[0][0])) throw std::runtime_error("nan"); }
        else if (impl == "cpu_fp32_scalar") { auto a = cpu_fp32_scalar(host); if (!std::isfinite(a[0].x)) throw std::runtime_error("nan"); }
        else if (impl == "cpu_fp32_omp") { cpu_fp32_omp(soa, buf); if (!std::isfinite(buf[0].x)) throw std::runtime_error("nan"); }
        else throw std::runtime_error("unknown impl " + impl);
    };
    for (int w = 0; w < warmup; ++w) run();
    double t_start = unix_now();
    std::vector<double> ms;
    for (int r = 0; r < reps; ++r) {
        auto a = std::chrono::steady_clock::now(); run(); auto b = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    Stats s = stats(ms);
    const double pairs = double(n) * (n - 1);
    std::ostringstream j; j.precision(9);
    j << "{\"stage\":\"E04\",\"impl\":\"" << impl << "\",\"n\":" << n << ",\"warmup\":" << warmup << ",\"reps\":" << reps
      << ",\"threads\":" << (impl == "cpu_fp32_omp" ? omp_get_max_threads() : 1) << ",\"interactions\":" << pairs
      << ",\"time_ms\":" << jstats(s) << ",\"ginteractions_per_s_median\":" << pairs / (s.median * 1e6)
      << ",\"samples_ms\":" << jarr(ms) << ",\"t_start\":" << jtime(t_start) << ",\"t_end\":" << jtime(unix_now()) << '}';
    append_line(out, j.str());
    std::printf("%-16s N=%6d median %.3f ms p95 %.3f  %.3f Ginter/s  threads=%d\n", impl.c_str(), n, s.median, s.p95,
                pairs / (s.median * 1e6), impl == "cpu_fp32_omp" ? omp_get_max_threads() : 1);
}


// ---------------------------------------------------------------- E04 diagnostic workloads (FTZ-sensitive by design)
// These are not physical workloads; they place subnormal values where FTZ acts. The FP64 reference
// (cpu_fp64: same float inputs, double arithmetic, no FTZ) is the truth for each case.
struct Diag { std::string name, note; std::vector<float4> p; };
std::vector<Diag> diagnostic_workloads() {
    std::vector<Diag> d;
    const std::pair<float, const char*> far[] = {{1e12f, "1e12"}, {3e12f, "3e12"}, {1e13f, "1e13"}, {1e14f, "1e14"}, {1e16f, "1e16"}};
    for (const auto& [D, label] : far)
        d.push_back({std::string("far_pair_r") + label,
                     "two unit masses at distance r; s = m*r^-3 is subnormal for ~2e12 < r < ~9e14 (r = 1e16: s underflows in both modes)",
                     {make_float4(0.f, 0.f, 0.f, 1.f), make_float4(D, 0.f, 0.f, 1.f)}});
    {   Diag x{"subnormal_offsets_1e-39", "32 particles whose coordinates are subnormal (k*1e-39): dx subnormal", {}};
        for (int k = 0; k < 32; ++k) x.p.push_back(make_float4(k * 1e-39f, (k % 5) * 2e-39f, (k % 3) * 3e-39f, 1.f / 32));
        d.push_back(x); }
    {   Diag x{"subnormal_masses_1e-39", "256 random positions in [-1,1]^3 with mass 1e-39 (subnormal input)", generate_positions(256, 5)};
        for (auto& b : x.p) b.w = 1e-39f;
        d.push_back(x); }
    for (float sc : {1e-20f, 1e-30f}) {
        Diag x{sc > 1e-25f ? "tiny_offsets_1e-20" : "tiny_offsets_1e-30",
               sc > 1e-25f ? "64 particles at k*1e-20: dx normal, dx^2 subnormal (absorbed by eps^2)" : "64 particles at k*1e-30: dx normal, dx^2 underflows to 0 in both modes", {}};
        for (int k = 0; k < 64; ++k) x.p.push_back(make_float4(k * sc, ((k * 7) % 13) * sc, ((k * 3) % 11) * sc, 1.f / 64));
        d.push_back(x); }
    {   Diag x{"near_coincident_ulp", "64 particles around (0.3,-0.2,0.1), each offset by k ulps per axis: dx ~ 3e-8..2e-6", {}};
        for (int k = 0; k < 64; ++k) {
            float px = 0.3f, py = -0.2f, pz = 0.1f;
            for (int u = 0; u < k; ++u) { px = std::nextafter(px, 1.f); py = std::nextafter(py, 1.f); pz = std::nextafter(pz, -1.f); }
            x.p.push_back(make_float4(px, py, pz, 1.f / 64));
        }
        d.push_back(x); }
    return d;
}
void mode_diagnostics(const std::vector<Cfg>& cfgs, const std::string& out) {
    for (const auto& dg : diagnostic_workloads()) {
        const auto ref = cpu_fp64(dg.p, false);
        std::vector<std::vector<float4>> outs;
        std::ostringstream j; j.precision(9);
        j << "{\"stage\":\"E04\",\"kind\":\"diagnostic\",\"case\":\"" << dg.name << "\",\"note\":\"" << dg.note << "\",\"n\":" << dg.p.size()
          << ",\"fp64_particle0\":[" << ref[0][0] << "," << ref[0][1] << "," << ref[0][2] << "],\"gpu\":{";
        for (size_t c = 0; c < cfgs.size(); ++c) {
            outs.push_back(gpu_forces(dg.p, cfgs[c]));
            const auto& g = outs.back();
            size_t zeroed = 0, subn = 0, nonzero_ref = 0;
            for (size_t i = 0; i < g.size(); ++i)
                for (int k = 0; k < 3; ++k) {
                    float v = (&g[i].x)[k];
                    if (ref[i][k] != 0.0) { nonzero_ref++; if (v == 0.f) zeroed++; }
                    if (std::fpclassify(v) == FP_SUBNORMAL) subn++;
                }
            auto e = compare(dg.p, ref, f4get(g));
            j << (c ? "," : "") << '"' << cfgs[c].name() << "\":{\"particle0\":[" << g[0].x << "," << g[0].y << "," << g[0].z
              << "],\"max_abs_vs_fp64\":" << e.max_abs << ",\"rel_l2_vs_fp64\":" << e.rel_l2 << ",\"components_nonzero_in_fp64\":" << nonzero_ref
              << ",\"components_zero_in_gpu_but_nonzero_in_fp64\":" << zeroed << ",\"subnormal_output_components\":" << subn << '}';
        }
        size_t sub = 0;
        j << "},\"pairs\":" << pair_report(cfgs, outs, sub) << ",\"substantive_differences_all_pairs\":" << sub << '}';
        append_line(out, j.str());
        std::printf("%-26s fp64 a0.x=%-12.4e", dg.name.c_str(), ref[0][0]);
        for (size_t c = 0; c < cfgs.size(); ++c) if (cfgs[c].block == cfgs[0].block) std::printf("  %s %.4e", cfgs[c].kname().c_str(), outs[c][0].x);
        std::printf("   substantive diffs (all pairs, all blocks): %zu\n", sub);
    }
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
        j << "{\"stage\":\"E04\",\"kind\":\"sustain\",\"tag\":\"" << tag << "\",\"config\":\"" << c.name() << "\",\"variant\":\"" << c.variant()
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
        std::string mode = "correctness", impl = "", out = "results/e04.jsonl", ns = "256,1024";
        std::string configs = "naive_nc:64,naive_nc:128,naive_nc:256,naive_nc_ftz:64,naive_nc_ftz:128,naive_nc_ftz:256,"
                              "tiled_nc:64,tiled_nc:128,tiled_nc:256,tiled_nc_ftz:64,tiled_nc_ftz:128,tiled_nc_ftz:256";
        std::string tag = "";
        int n = 4096, warmup = 5, reps = 30; double seconds = 10;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
            if (a == "--mode") mode = next();
            else if (a == "--impl") impl = next();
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
        std::vector<Cfg> cfgs; { std::stringstream ss(configs); std::string t; while (std::getline(ss, t, ',')) cfgs.push_back(parse_cfg(t)); }
        if (mode == "correctness") mode_correctness(parse_list(ns), cfgs, out);
        else if (mode == "bench-gpu") mode_bench_interleaved(n, cfgs, warmup, reps, out, tag);
        else if (mode == "soak") mode_soak(n, cfgs.at(0), seconds);
        else if (mode == "bench-cpu") mode_bench_cpu(impl, n, warmup, reps, out);
        else if (mode == "deviceinfo") mode_deviceinfo(cfgs, out);
        else if (mode == "diagnostics") mode_diagnostics(cfgs, out);
        else if (mode == "sustain") mode_sustain(n, cfgs, seconds, out, tag);
        else throw std::runtime_error("unknown mode " + mode);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
