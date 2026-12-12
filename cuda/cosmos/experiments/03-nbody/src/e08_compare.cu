// CUDA & COSMOS / Experiment 03 / Stage E08: external baseline (NVIDIA CUDA Samples nbody) under matched conditions,
// plus the collapse ejecta/recoil analysis.
// The E07 harness is reused unchanged by inclusion (its main() is renamed by the preprocessor and never called), so the
// initial conditions, the KDK kernels, the FP64 reference/diagnostics and the state hashes are exactly E07's.
#define main e07_sim_main_unused
#include "e07_sim.cu"
#undef main

namespace nv_api {
cudaError_t set_eps2(float eps2);
void force(int block, const float4* pos, float4* acc, int n);
void integrate(int block, float4* newPos, float4* oldPos, float4* vel, int n, float dt, float damping);
const void* force_fn();
const void* integrate_fn();
}  // namespace nv_api
namespace nvftz_api {  // same source, compiled with -ftz=true (M6)
cudaError_t set_eps2(float eps2);
void force(int block, const float4* pos, float4* acc, int n);
void integrate(int block, float4* newPos, float4* oldPos, float4* vel, int n, float dt, float damping);
const void* force_fn();
}  // namespace nvftz_api
namespace k_default { const void* fn(bool tiled); }
namespace e05_api { const void* fn(int id); bool tiled(int id); }
namespace e06_api { const void* fn(int id); int p(int id); bool tiled(int id); }
const void* e00k_fn();

namespace e08 {

// ------------------------------------------------------------------ force configurations
struct Cfg {
    std::string fam, kname;  // fam: e00 | e05 | e04d | e06 | nv | nvftz
    int block = 256, id = -1, P = 1;
    std::string name() const { return kname + "_b" + std::to_string(block); }
    int npad(int n) const { return (fam == "nv" || fam == "nvftz") ? ((n + block - 1) / block) * block : n; }
    size_t smem() const {
        if (fam == "nv" || fam == "nvftz") return size_t(block) * 4 * sizeof(float);
        if (fam == "e04d") return size_t(block) * sizeof(float4);
        if (fam == "e05") return e05_api::tiled(id) ? size_t(block) * sizeof(float4) : 0;
        if (fam == "e06") return e06_api::tiled(id) ? size_t(block) * sizeof(float4) : 0;
        return 0;
    }
    int grid(int n) const {
        if (fam == "e06") return int((size_t(n) * P + block - 1) / block);
        return (npad(n) + block - 1) / block;
    }
    const void* fn() const {
        if (fam == "nv") return nv_api::force_fn();
        if (fam == "nvftz") return nvftz_api::force_fn();
        if (fam == "e04d") return k_default::fn(true);
        if (fam == "e05") return e05_api::fn(id);
        if (fam == "e06") return e06_api::fn(id);
        return e00k_fn();
    }
    // n = number of real particles; nv reads npad(n) entries (zero-mass padding, adaptation M2)
    void launch(const float4* p, float4* a, int n) const {
        if (fam == "nv") nv_api::force(block, p, a, npad(n));
        else if (fam == "nvftz") nvftz_api::force(block, p, a, npad(n));
        else if (fam == "e04d") k_default::launch(true, grid(n), block, smem(), p, a, n, kEps2f);
        else if (fam == "e05") e05_api::launch(id, grid(n), block, p, a, n, kEps2f);
        else if (fam == "e06") e06_api::launch(id, grid(n), block, p, a, n, kEps2f);
        else e00k_launch(grid(n), block, p, a, n, kEps2f);
    }
};
Cfg parse_cfg(const std::string& s) {  // "t_e04:256", "cn_p32:128", "nv:256", "e00:256"
    Cfg c;
    const auto k = s.find(':');
    c.kname = s.substr(0, k);
    c.block = k == std::string::npos ? 256 : std::stoi(s.substr(k + 1));
    if (c.kname == "nv") c.fam = "nv";
    else if (c.kname == "nv_ftz") c.fam = "nvftz";
    else if (c.kname == "t_e04d") c.fam = "e04d";
    else if (c.kname == "e00") c.fam = "e00";
    else if (c.kname.rfind("cn_", 0) == 0 || c.kname.rfind("ct_", 0) == 0) {
        c.fam = "e06"; c.id = e06_api::find(c.kname);
        if (c.id < 0) throw std::runtime_error("unknown E06 kernel " + c.kname);
        c.P = e06_api::p(c.id);
    } else { c.fam = "e05"; c.id = e05_api::find(c.kname); }
    return c;
}
std::vector<Cfg> parse_cfgs(const std::string& s) { std::vector<Cfg> v; for (auto& q : split(s)) v.push_back(parse_cfg(q)); return v; }

// Identical expression to generate_positions() in src/e06_acc.cu / src/nbody.cu: uniform in [-1,1]^3, m = 1/N, seed 42.
std::vector<float4> cube_positions(int n, uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float4> p(n);
    for (auto& b : p) b = make_float4(u(rng), u(rng), u(rng), 1.0f / n);
    return p;
}
std::vector<float4> input_positions(const std::string& wl, int n) {
    if (wl == "cube") return cube_positions(n);
    return make_ic(wl, n, 1).p;
}

struct Stats { double median = 0, p05 = 0, p95 = 0, min = 0, max = 0, mean = 0; };
Stats stats(std::vector<double> x) {
    Stats s; if (x.empty()) return s;
    std::sort(x.begin(), x.end());
    auto q = [&](double f) { const double i = f * (x.size() - 1); const size_t a = size_t(i); const size_t b = std::min(a + 1, x.size() - 1); return x[a] + (i - a) * (x[b] - x[a]); };
    s.median = q(0.5); s.p05 = q(0.05); s.p95 = q(0.95); s.min = x.front(); s.max = x.back();
    double m = 0; for (double v : x) m += v; s.mean = m / x.size();
    return s;
}
std::string jstats(const Stats& s) {
    std::ostringstream o;
    o << "{\"median\":" << jnum(s.median) << ",\"p05\":" << jnum(s.p05) << ",\"p95\":" << jnum(s.p95) << ",\"min\":" << jnum(s.min)
      << ",\"max\":" << jnum(s.max) << ",\"mean\":" << jnum(s.mean) << "}";
    return o.str();
}
std::string jvec(const std::vector<double>& x) { return x.empty() ? "[]" : jarr(x.data(), int(x.size())); }

// FP64 reference forces (E07 force_f64, self term excluded) for the first n entries
std::vector<double4> ref_forces(const std::vector<float4>& hp, int n) {
    float4* p; double4 *q, *r;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(float4))); CUDA_CHECK(cudaMalloc(&q, n * sizeof(double4))); CUDA_CHECK(cudaMalloc(&r, n * sizeof(double4)));
    CUDA_CHECK(cudaMemcpy(p, hp.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    to_f64<<<blocks(n), kB>>>(p, q, n);
    force_f64<<<blocks(n), kB>>>(q, r, n, kEps2d);
    std::vector<double4> out(n);
    CUDA_CHECK(cudaMemcpy(out.data(), r, n * sizeof(double4), cudaMemcpyDeviceToHost));
    cudaFree(p); cudaFree(q); cudaFree(r);
    return out;
}
struct Acc { double rel_l2 = 0, max_rel = 0, net_ratio = 0; uint64_t hash = 0; };
Acc accuracy(const std::vector<float4>& a, const std::vector<double4>& ref, const std::vector<float4>& hp, int n) {
    Acc r; long double num = 0, den = 0, net[3] = {0, 0, 0}, sm = 0;
    std::vector<float> xyz(3 * size_t(n));
    for (int i = 0; i < n; ++i) {
        const double ex = a[i].x - ref[i].x, ey = a[i].y - ref[i].y, ez = a[i].z - ref[i].z;
        const double e2 = ex * ex + ey * ey + ez * ez, r2 = ref[i].x * ref[i].x + ref[i].y * ref[i].y + ref[i].z * ref[i].z;
        num += e2; den += r2; if (r2 > 0) r.max_rel = std::max(r.max_rel, std::sqrt(e2 / r2));
        const double m = hp[i].w;
        net[0] += m * a[i].x; net[1] += m * a[i].y; net[2] += m * a[i].z;
        sm += m * std::sqrt(double(a[i].x) * a[i].x + double(a[i].y) * a[i].y + double(a[i].z) * a[i].z);
        xyz[3 * i] = a[i].x; xyz[3 * i + 1] = a[i].y; xyz[3 * i + 2] = a[i].z;
    }
    r.rel_l2 = double(std::sqrt(num / den));
    r.net_ratio = double(std::sqrt(net[0] * net[0] + net[1] * net[1] + net[2] * net[2]) / sm);
    r.hash = fnv(xyz.data(), xyz.size() * sizeof(float));
    return r;
}

struct DevBuf {
    float4 *p = nullptr, *a = nullptr; int cap = 0;
    explicit DevBuf(int c) : cap(c) { CUDA_CHECK(cudaMalloc(&p, c * sizeof(float4))); CUDA_CHECK(cudaMalloc(&a, c * sizeof(float4))); }
    ~DevBuf() { cudaFree(p); cudaFree(a); }
    // real particles first, zero-mass padding at the origin after them (M2)
    void upload(const std::vector<float4>& hp) {
        std::vector<float4> h(cap, make_float4(0.f, 0.f, 0.f, 0.f));
        std::copy(hp.begin(), hp.end(), h.begin());
        CUDA_CHECK(cudaMemcpy(p, h.data(), cap * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(a, 0, cap * sizeof(float4)));
    }
};

std::string occupancy_json(const Cfg& c) {
    cudaFuncAttributes fa{}; CUDA_CHECK(cudaFuncGetAttributes(&fa, c.fn()));
    int bps = 0; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, c.fn(), c.block, c.smem()));
    cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::ostringstream o;
    o << "\"regs\":" << fa.numRegs << ",\"local_bytes\":" << fa.localSizeBytes << ",\"static_smem\":" << fa.sharedSizeBytes
      << ",\"dynamic_smem\":" << c.smem() << ",\"blocks_per_sm\":" << bps
      << ",\"theoretical_occupancy\":" << jnum(double(bps) * c.block / prop.maxThreadsPerMultiProcessor);
    return o.str();
}

// ------------------------------------------------------------------ mode force: accuracy + interleaved force-only timing
void mode_force(const std::map<std::string, std::string>& a) {
    const int n = std::stoi(get(a, "n", "16384"));
    const std::string wl = get(a, "wl", "cube");
    const auto cfgs = parse_cfgs(get(a, "configs", "t_e04:256,nv:256"));
    const int warmup = std::stoi(get(a, "warmup", "5")), reps = std::stoi(get(a, "reps", "30"));
    const std::string tag = get(a, "tag", "");
    Out out(get(a, "out", "e08_force.jsonl"));
    CUDA_CHECK(nv_api::set_eps2(kEps2f)); CUDA_CHECK(nvftz_api::set_eps2(kEps2f));
    const auto hp = input_positions(wl, n);
    int cap = n; for (auto& c : cfgs) cap = std::max(cap, c.npad(n));
    DevBuf b(cap); b.upload(hp);
    const auto ref = ref_forces(hp, n);
    const size_t C = cfgs.size();
    std::vector<Acc> acc(C);
    for (size_t c = 0; c < C; ++c) {
        CUDA_CHECK(cudaMemset(b.a, 0, cap * sizeof(float4)));
        cfgs[c].launch(b.p, b.a, n);
        CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaGetLastError());
        std::vector<float4> ha(n);
        CUDA_CHECK(cudaMemcpy(ha.data(), b.a, n * sizeof(float4), cudaMemcpyDeviceToHost));
        acc[c] = accuracy(ha, ref, hp, n);
    }
    std::vector<std::vector<double>> ms(C);
    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    for (int w = 0; w < warmup; ++w) for (auto& c : cfgs) c.launch(b.p, b.a, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    const double t0 = unix_now();
    for (int r = 0; r < reps; ++r)
        for (size_t q = 0; q < C; ++q) {
            const size_t c = (q + r) % C;
            CUDA_CHECK(cudaEventRecord(e0)); cfgs[c].launch(b.p, b.a, n); CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float m; CUDA_CHECK(cudaEventElapsedTime(&m, e0, e1)); ms[c].push_back(m);
        }
    const double t1 = unix_now();
    CUDA_CHECK(cudaGetLastError());
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    std::string order; for (size_t c = 0; c < C; ++c) order += (c ? "," : "") + std::string("\"") + cfgs[c].name() + "\"";
    for (size_t c = 0; c < C; ++c) {
        const Cfg& cf = cfgs[c];
        const Stats s = stats(ms[c]);
        const double useful = double(n) * (n - 1), executed = double(cf.npad(n)) * cf.npad(n);
        std::ostringstream o;
        o << "{\"type\":\"force\",\"tag\":\"" << tag << "\",\"wl\":\"" << wl << "\",\"n\":" << n << ",\"config\":\"" << cf.name()
          << "\",\"family\":\"" << cf.fam << "\",\"kernel\":\"" << cf.kname << "\",\"block\":" << cf.block << ",\"p\":" << cf.P
          << ",\"n_padded\":" << cf.npad(n) << ",\"grid\":" << cf.grid(n) << ",\"warmup\":" << warmup << ",\"reps\":" << reps
          << ",\"interleaved_with\":[" << order << "],\"kernel_ms\":" << jstats(s) << ",\"samples_ms\":" << jvec(ms[c])
          << ",\"useful_ginter_per_s\":" << jnum(useful / (s.median * 1e6))
          << ",\"nvidia_metric_ginter_per_s\":" << jnum(executed / (s.median * 1e6))
          << ",\"force_rel_l2\":" << jnum(acc[c].rel_l2) << ",\"force_max_rel\":" << jnum(acc[c].max_rel)
          << ",\"net_force_ratio\":" << jnum(acc[c].net_ratio) << ",\"acc_hash\":\"" << hex(acc[c].hash) << "\","
          << occupancy_json(cf) << ",\"t_start\":" << jnum(t0) << ",\"t_end\":" << jnum(t1) << "}";
        out.line(o.str());
        std::fprintf(stderr, "[force] %s N=%6d %-12s median %.4f ms  %.1f G/s  relL2 %.3e\n", wl.c_str(), n, cf.name().c_str(),
                     s.median, useful / (s.median * 1e6), acc[c].rel_l2);
    }
}

// ------------------------------------------------------------------ steppers (full simulation step)
// "kdk:<force cfg>"  E07 kick-drift-kick (kd32, force, k32), FP32 state; the NVIDIA force (M5) runs on the padded arrays.
// "nvfused:<B>"      the sample's integrateBodies: symplectic Euler, damping 1 (M4), ping-pong position buffers.
// "nvfusedftz:<B>"   the same, from the -ftz=true build (M6).
struct Stepper {
    std::string label; bool fused = false, ftz = false; Cfg cfg; int n = 0, np = 0;
    float4 *p = nullptr, *v = nullptr, *a = nullptr, *p2 = nullptr;
    Stepper(const std::string& s, int nn) : label(s), n(nn) {
        const auto k = s.find(':');
        const std::string kind = s.substr(0, k), rest = s.substr(k + 1);
        if (kind == "nvfused") { fused = true; cfg = parse_cfg("nv:" + rest); }
        else if (kind == "nvfusedftz") { fused = true; ftz = true; cfg = parse_cfg("nv_ftz:" + rest); }
        else if (kind == "kdk") cfg = parse_cfg(rest);
        else throw std::runtime_error("unknown stepper " + s);
        np = cfg.npad(n);
        for (float4** q : {&p, &v, &a, &p2}) CUDA_CHECK(cudaMalloc(q, np * sizeof(float4)));
    }
    ~Stepper() { for (float4* q : {p, v, a, p2}) cudaFree(q); }
    void upload(const IC& ic) {
        std::vector<float4> hp(np, make_float4(0, 0, 0, 0)), hv(np, make_float4(0, 0, 0, 0));
        std::copy(ic.p.begin(), ic.p.end(), hp.begin()); std::copy(ic.v.begin(), ic.v.end(), hv.begin());
        CUDA_CHECK(cudaMemcpy(p, hp.data(), np * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(v, hv.data(), np * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(a, 0, np * sizeof(float4)));
        if (!fused) cfg.launch(p, a, n);
    }
    void step(double dt) {
        if (fused) {
            if (ftz) nvftz_api::integrate(cfg.block, p2, p, v, np, float(dt), 1.0f);
            else nv_api::integrate(cfg.block, p2, p, v, np, float(dt), 1.0f);
            std::swap(p, p2); return;
        }
        const int m = np;
        kd32<<<blocks(m), kB>>>(p, v, a, m, 0.5f * float(dt), float(dt));
        cfg.launch(p, a, n);
        k32<<<blocks(m), kB>>>(v, a, m, 0.5f * float(dt));
    }
    int launches_per_step() const { return fused ? 1 : 3; }
};

void mode_step(const std::map<std::string, std::string>& a) {
    const int n = std::stoi(get(a, "n", "16384"));
    const auto labels = split(get(a, "steppers", "kdk:t_e04:256,nvfused:256"));
    const double dt = std::stod(get(a, "dt", "0.005"));
    const int rounds = std::stoi(get(a, "rounds", "5"));
    const std::string tag = get(a, "tag", "");
    int M = int(std::lround(4e11 / (double(n) * n))); M = std::max(20, std::min(5000, M));
    if (a.count("steps")) M = std::stoi(a.at("steps"));
    Out out(get(a, "out", "e08_step.jsonl"));
    CUDA_CHECK(nv_api::set_eps2(kEps2f)); CUDA_CHECK(nvftz_api::set_eps2(kEps2f));
    const IC ic = make_ic("plummer", n, 1);
    std::vector<std::unique_ptr<Stepper>> st;
    for (auto& l : labels) st.emplace_back(new Stepper(l, n));
    const size_t C = st.size();
    std::vector<std::vector<double>> ms(C);
    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    const double t0 = unix_now();
    for (int r = 0; r < rounds; ++r)
        for (size_t q = 0; q < C; ++q) {
            const size_t c = (q + r) % C;
            Stepper& s = *st[c];
            s.upload(ic);
            for (int w = 0; w < 3; ++w) s.step(dt);
            CUDA_CHECK(cudaEventRecord(e0));
            for (int k = 0; k < M; ++k) s.step(dt);
            CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
            float m; CUDA_CHECK(cudaEventElapsedTime(&m, e0, e1)); ms[c].push_back(m / M);
        }
    const double t1 = unix_now();
    CUDA_CHECK(cudaGetLastError());
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    for (size_t c = 0; c < C; ++c) {
        const Stats s = stats(ms[c]);
        std::ostringstream o;
        o << "{\"type\":\"step\",\"tag\":\"" << tag << "\",\"n\":" << n << ",\"stepper\":\"" << st[c]->label << "\",\"n_padded\":" << st[c]->np
          << ",\"dt\":" << jnum(dt) << ",\"steps_per_round\":" << M << ",\"rounds\":" << rounds
          << ",\"launches_per_step\":" << st[c]->launches_per_step() << ",\"step_ms\":" << jstats(s) << ",\"samples_ms\":" << jvec(ms[c])
          << ",\"steps_per_s\":" << jnum(1e3 / s.median) << ",\"useful_ginter_per_s\":" << jnum(double(n) * (n - 1) / (s.median * 1e6))
          << ",\"t_start\":" << jnum(t0) << ",\"t_end\":" << jnum(t1) << "}";
        out.line(o.str());
        std::fprintf(stderr, "[step] N=%6d %-18s median %.5f ms/step  %.1f steps/s\n", n, st[c]->label.c_str(), s.median, 1e3 / s.median);
    }
}

// ------------------------------------------------------------------ mode evolve: conservation with each integrator
// Uses an E07 Gpu object (kernel "e04", FP32 state) for storage and FP64 diagnostics. "kdk:t_e04:256" is exactly the E07
// path (g.step), so its state hashes must equal E07's. For the NVIDIA steppers the force error reported at a diagnostic
// is that of the NVIDIA force kernel at the current positions (computed into g.a before the diagnostic).
void mode_evolve(const std::map<std::string, std::string>& a) {
    const std::string wl = get(a, "wl", "plummer");
    const int n = std::stoi(get(a, "n", "16384"));
    const uint64_t seed = std::stoull(get(a, "seed", "1"));
    const auto labels = split(get(a, "integrators", "kdk:t_e04:256,kdk:nv:256,nvfused:256"));
    const auto dts = split(get(a, "dts", "0.005"));
    const double tend = std::stod(get(a, "tend", "10")), ddt = std::stod(get(a, "diag-dt", "0.2"));
    Out out(get(a, "out", "e08_evolve.jsonl"));
    CUDA_CHECK(nv_api::set_eps2(kEps2f)); CUDA_CHECK(nvftz_api::set_eps2(kEps2f));
    const IC ic = make_ic(wl, n, seed);
    for (const auto& dl : dts) for (const auto& lab : labels) {
        const double dt = std::stod(dl);
        const long nsteps = std::lround(tend / dt), dev = std::max(1L, std::lround(ddt / dt));
        const bool fused = lab.rfind("nvfused:", 0) == 0;
        const bool e07path = lab == "kdk:t_e04:256";
        Cfg fc = fused ? parse_cfg("nv:" + lab.substr(8)) : parse_cfg(lab.substr(4));
        if ((fc.fam == "nv" || fc.fam == "nvftz") && n % fc.block) throw std::runtime_error("evolve: N must be a multiple of the NVIDIA block size");
        if (!fused && !e07path && fc.fam != "nv" && fc.fam != "nvftz") throw std::runtime_error("evolve: use kdk:t_e04:256 or NVIDIA steppers");
        Gpu g("e04", false, n);
        g.upload(ic);
        float4* p2 = nullptr; if (fused) CUDA_CHECK(cudaMalloc(&p2, n * sizeof(float4)));
        if (!e07path) fc.launch(g.p, g.a, n);  // NVIDIA force at t = 0 (KDK needs it; for the fused step only diagnostic)
        RunTag tg{wl, lab, "f32", dl, n, seed, dt};
        double E0 = 0, t_steps = 0;
        for (long s = 0; s <= nsteps; ++s) {
            if (s > 0) {
                const double s0 = now_s();
                if (e07path) g.step(dt);
                else if (fused) { nv_api::integrate(fc.block, p2, g.p, g.v, n, float(dt), 1.0f); std::swap(g.p, p2); }
                else { g.kick_drift(dt); fc.launch(g.p, g.a, n); g.kick(dt); }
                if (s % dev == 0 || s == nsteps) { CUDA_CHECK(cudaDeviceSynchronize()); }
                t_steps += now_s() - s0;
            }
            if (s % dev == 0 || s == nsteps) {
                if (fused) fc.launch(g.p, g.a, n);
                CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaGetLastError());
                Diag d; d.t = s * dt; g.diag(d, true, nullptr);
                if (s == 0) E0 = d.E;
                out.line(diag_json(tg, s, d, E0, ""));
            }
        }
        if (p2) cudaFree(p2);
        std::ostringstream o;
        o << "{\"type\":\"run\"," << tag_json(tg) << ",\"steps\":" << nsteps << ",\"t_steps_s\":" << jnum(t_steps) << "}";
        out.line(o.str());
        std::fprintf(stderr, "[evolve] %s n=%d seed=%llu %s dt=%s done\n", wl.c_str(), n, (unsigned long long)seed, lab.c_str(), dl.c_str());
    }
}

// ------------------------------------------------------------------ mode padcheck (H0c): zero-mass padding is inert
void mode_padcheck(const std::map<std::string, std::string>& a) {
    Out out(get(a, "out", "e08_padcheck.jsonl"));
    CUDA_CHECK(nv_api::set_eps2(kEps2f)); CUDA_CHECK(nvftz_api::set_eps2(kEps2f));
    for (const std::string wl : {"cube", "plummer"}) for (int B : {64, 128, 256}) {
        const int n = 16384, extra = 256;
        const auto hp = input_positions(wl, n);
        DevBuf b(n + extra); b.upload(hp);  // padding = zero mass at the origin
        std::vector<float4> a1(n), a2(n);
        nv_api::force(B, b.p, b.a, n);
        CUDA_CHECK(cudaMemcpy(a1.data(), b.a, n * sizeof(float4), cudaMemcpyDeviceToHost));
        nv_api::force(B, b.p, b.a, n + extra);
        CUDA_CHECK(cudaMemcpy(a2.data(), b.a, n * sizeof(float4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaGetLastError());
        long diff = 0; for (int i = 0; i < n; ++i) diff += std::memcmp(&a1[i], &a2[i], sizeof(float4)) != 0;
        // one fused step, unpadded vs padded: positions/velocities of the real particles
        const IC ic = make_ic("plummer", n, 1);
        long sdiff = 0;
        {
            std::vector<float4> res[2];
            for (int pad = 0; pad < 2; ++pad) {
                const int m = n + pad * extra;
                Stepper s("nvfused:" + std::to_string(B), m);  // m is a multiple of B: no extra padding inside
                std::vector<float4> hp2(m, make_float4(0, 0, 0, 0)), hv2(m, make_float4(0, 0, 0, 0));
                std::copy(ic.p.begin(), ic.p.end(), hp2.begin()); std::copy(ic.v.begin(), ic.v.end(), hv2.begin());
                CUDA_CHECK(cudaMemcpy(s.p, hp2.data(), m * sizeof(float4), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(s.v, hv2.data(), m * sizeof(float4), cudaMemcpyHostToDevice));
                for (int k = 0; k < 10; ++k) s.step(0.005);
                res[pad].resize(2 * n);
                CUDA_CHECK(cudaMemcpy(res[pad].data(), s.p, n * sizeof(float4), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(res[pad].data() + n, s.v, n * sizeof(float4), cudaMemcpyDeviceToHost));
            }
            for (int i = 0; i < 2 * n; ++i) sdiff += std::memcmp(&res[0][i], &res[1][i], sizeof(float4)) != 0;
        }
        std::ostringstream o;
        o << "{\"type\":\"padcheck\",\"wl\":\"" << wl << "\",\"n\":" << n << ",\"padding\":" << extra << ",\"block\":" << B
          << ",\"force_entries_differing\":" << diff << ",\"fused_10_steps_entries_differing\":" << sdiff << "}";
        out.line(o.str());
        std::fprintf(stderr, "[padcheck] %s B=%d force diff %ld, 10 fused steps diff %ld\n", wl.c_str(), B, diff, sdiff);
    }
}

// ------------------------------------------------------------------ mode ejecta (H7): bound/unbound split, recoil
// Potential of the bound set: FP64 kernel on positions whose unbound masses are set to 0. Iterated to a fixed point.
struct Split {
    int iters = 0; long n_unbound = 0;
    double m_b = 0, m_u = 0, Pb[3] = {0, 0, 0}, Pu[3] = {0, 0, 0}, Xb[3] = {0, 0, 0}, Vb[3] = {0, 0, 0};
    double Tb = 0, Wb = 0, Q_b = 0, Q_all = 0, E_u = 0;
    double dc[3] = {0, 0, 0}, core_v[3] = {0, 0, 0}, core_r = 0, core_m = 0;
};
std::vector<double> potential(const HostState& s, const std::vector<char>* bound) {
    const int n = s.n;
    std::vector<double4> hp(n);
    for (int i = 0; i < n; ++i) hp[i] = make_double4(s.x[3 * i], s.x[3 * i + 1], s.x[3 * i + 2], (!bound || (*bound)[i]) ? s.m[i] : 0.0);
    double4 *q, *r;
    CUDA_CHECK(cudaMalloc(&q, n * sizeof(double4))); CUDA_CHECK(cudaMalloc(&r, n * sizeof(double4)));
    CUDA_CHECK(cudaMemcpy(q, hp.data(), n * sizeof(double4), cudaMemcpyHostToDevice));
    force_f64<<<blocks(n), kB>>>(q, r, n, kEps2d);
    std::vector<double4> out(n);
    CUDA_CHECK(cudaMemcpy(out.data(), r, n * sizeof(double4), cudaMemcpyDeviceToHost));
    cudaFree(q); cudaFree(r);
    std::vector<double> phi(n); for (int i = 0; i < n; ++i) phi[i] = out[i].w;
    return phi;
}
Split split_bound(const HostState& s) {
    const int n = s.n; Split o;
    std::vector<char> bound(n, 1);
    const auto phi_all = potential(s, nullptr);
    {   // total virial ratio (as in E07)
        long double T = 0, W = 0;
        for (int i = 0; i < n; ++i) { const double* v = &s.v[3 * i]; T += 0.5L * s.m[i] * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); W += 0.5L * s.m[i] * phi_all[i]; }
        o.Q_all = double(2 * T / std::fabs(W));
    }
    std::vector<double> phi = phi_all;
    double V[3] = {0, 0, 0};
    for (int it = 0; it < 30; ++it) {
        // bound-set COM velocity, then classify with the bound-set potential
        long double M = 0, P[3] = {0, 0, 0};
        for (int i = 0; i < n; ++i) if (bound[i]) { M += s.m[i]; for (int k = 0; k < 3; ++k) P[k] += s.m[i] * s.v[3 * i + k]; }
        for (int k = 0; k < 3; ++k) V[k] = double(P[k] / M);
        long changed = 0;
        for (int i = 0; i < n; ++i) {
            double v2 = 0; for (int k = 0; k < 3; ++k) { const double q = s.v[3 * i + k] - V[k]; v2 += q * q; }
            const char b = (0.5 * v2 + phi[i]) < 0;
            if (b != bound[i]) { bound[i] = b; ++changed; }
        }
        o.iters = it + 1;
        phi = potential(s, &bound);
        if (!changed) break;
    }
    long double Pb[3] = {0, 0, 0}, Pu[3] = {0, 0, 0}, Xb[3] = {0, 0, 0}, mb = 0, mu = 0, Tb = 0, Wb = 0, Eu = 0;
    for (int i = 0; i < n; ++i) {
        const double m = s.m[i];
        if (bound[i]) { mb += m; for (int k = 0; k < 3; ++k) { Pb[k] += m * s.v[3 * i + k]; Xb[k] += m * s.x[3 * i + k]; } }
        else { mu += m; ++o.n_unbound; for (int k = 0; k < 3; ++k) Pu[k] += m * s.v[3 * i + k];
               double v2 = 0; for (int k = 0; k < 3; ++k) v2 += s.v[3 * i + k] * s.v[3 * i + k]; Eu += m * (0.5 * v2 + phi_all[i]); }
    }
    for (int k = 0; k < 3; ++k) { o.Pb[k] = double(Pb[k]); o.Pu[k] = double(Pu[k]); o.Xb[k] = double(Xb[k] / mb); o.Vb[k] = double(Pb[k] / mb); }
    for (int i = 0; i < n; ++i) if (bound[i]) {
        double v2 = 0; for (int k = 0; k < 3; ++k) { const double q = s.v[3 * i + k] - o.Vb[k]; v2 += q * q; }
        Tb += 0.5L * s.m[i] * v2; Wb += 0.5L * s.m[i] * phi[i];
    }
    o.m_b = double(mb); o.m_u = double(mu); o.Tb = double(Tb); o.Wb = double(Wb); o.Q_b = double(2 * Tb / std::fabs(Wb)); o.E_u = double(Eu);
    // density centre of the bound set: shrinking spheres (start: bound COM, radius = max bound distance; shrink 2.5% per
    // iteration until < 1000 particles or 1% of the bound particles remain)
    double c[3] = {o.Xb[0], o.Xb[1], o.Xb[2]}, R = 0;
    for (int i = 0; i < n; ++i) if (bound[i]) { double r2 = 0; for (int k = 0; k < 3; ++k) { const double q = s.x[3 * i + k] - c[k]; r2 += q * q; } R = std::max(R, std::sqrt(r2)); }
    long nb = 0; for (int i = 0; i < n; ++i) nb += bound[i];
    const long stop = std::max(1000L, nb / 100);
    for (int it = 0; it < 1000; ++it) {
        long double cm[3] = {0, 0, 0}, M = 0; long cnt = 0;
        for (int i = 0; i < n; ++i) if (bound[i]) {
            double r2 = 0; for (int k = 0; k < 3; ++k) { const double q = s.x[3 * i + k] - c[k]; r2 += q * q; }
            if (r2 <= R * R) { M += s.m[i]; ++cnt; for (int k = 0; k < 3; ++k) cm[k] += s.m[i] * s.x[3 * i + k]; }
        }
        if (cnt == 0) break;
        for (int k = 0; k < 3; ++k) c[k] = double(cm[k] / M);
        if (cnt < stop) break;
        R *= 0.975;
    }
    for (int k = 0; k < 3; ++k) o.dc[k] = c[k];
    // core = the 10% of the bound mass nearest the density centre
    std::vector<std::pair<double, int>> rd;
    for (int i = 0; i < n; ++i) if (bound[i]) { double r2 = 0; for (int k = 0; k < 3; ++k) { const double q = s.x[3 * i + k] - c[k]; r2 += q * q; } rd.push_back({r2, i}); }
    std::sort(rd.begin(), rd.end());
    long double cmv[3] = {0, 0, 0}, cm = 0;
    for (auto& q : rd) { if (cm >= 0.1L * mb) break; cm += s.m[q.second]; for (int k = 0; k < 3; ++k) cmv[k] += s.m[q.second] * s.v[3 * q.second + k]; o.core_r = std::sqrt(q.first); }
    o.core_m = double(cm); for (int k = 0; k < 3; ++k) o.core_v[k] = double(cmv[k] / cm);
    return o;
}

void mode_ejecta(const std::map<std::string, std::string>& a) {
    const int n = std::stoi(get(a, "n", "100000"));
    const uint64_t seed = std::stoull(get(a, "seed", "1"));
    const double dt = std::stod(get(a, "dt", "0.001")), tend = std::stod(get(a, "tend", "4"));
    const double hdt = std::stod(get(a, "hash-dt", "0.1"));  // E07 diagnostic spacing: hashes recorded for comparison
    const auto times = split(get(a, "times", "1,1.5,2,2.5,3,3.5,4"));
    const std::string state = get(a, "state", "f32");
    Out out(get(a, "out", "e08_ejecta.jsonl"));
    const IC ic = make_ic("collapse", n, seed);
    Gpu g("e04", state == "f64", n);
    g.upload(ic);
    const long nsteps = std::lround(tend / dt), hev = std::max(1L, std::lround(hdt / dt));
    std::vector<long> an; for (auto& t : times) an.push_back(std::lround(std::stod(t) / dt));
    uint64_t h0; (void)g.state(&h0);
    double P0[3] = {0, 0, 0};
    {   HostState s0 = g.state(nullptr); for (int i = 0; i < n; ++i) for (int k = 0; k < 3; ++k) P0[k] += s0.m[i] * s0.v[3 * i + k]; }
    for (long s = 0; s <= nsteps; ++s) {
        if (s > 0) g.step(dt);
        const bool hstep = s % hev == 0 || s == nsteps, astep = std::find(an.begin(), an.end(), s) != an.end();
        if (!hstep && !astep) continue;
        CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaGetLastError());
        uint64_t h; HostState hs = g.state(&h);
        std::ostringstream o;
        o << "{\"type\":\"" << (astep ? "ejecta" : "hash") << "\",\"n\":" << n << ",\"seed\":" << seed << ",\"dt\":" << jnum(dt)
          << ",\"state\":\"" << state << "\",\"step\":" << s << ",\"t\":" << jnum(s * dt) << ",\"hash\":\"" << hex(h) << "\"";
        if (astep) {
            const Split q = split_bound(hs);
            double P[3] = {0, 0, 0}; for (int i = 0; i < n; ++i) for (int k = 0; k < 3; ++k) P[k] += hs.m[i] * hs.v[3 * i + k];
            double dP[3]; for (int k = 0; k < 3; ++k) dP[k] = P[k] - P0[k];
            o << ",\"iters\":" << q.iters << ",\"n_unbound\":" << q.n_unbound << ",\"m_bound\":" << jnum(q.m_b) << ",\"m_unbound\":" << jnum(q.m_u)
              << ",\"P_bound\":" << jarr(q.Pb, 3) << ",\"P_unbound\":" << jarr(q.Pu, 3) << ",\"dP_total\":" << jarr(dP, 3)
              << ",\"X_bound\":" << jarr(q.Xb, 3) << ",\"V_bound\":" << jarr(q.Vb, 3) << ",\"T_bound\":" << jnum(q.Tb) << ",\"W_bound\":" << jnum(q.Wb)
              << ",\"Q_bound\":" << jnum(q.Q_b) << ",\"Q_all\":" << jnum(q.Q_all) << ",\"E_unbound\":" << jnum(q.E_u)
              << ",\"density_centre\":" << jarr(q.dc, 3) << ",\"core_v\":" << jarr(q.core_v, 3) << ",\"core_r\":" << jnum(q.core_r)
              << ",\"core_m\":" << jnum(q.core_m);
            std::fprintf(stderr, "[ejecta] n=%d seed=%llu dt=%g t=%.2f unbound %.4f Q_b %.3f Q_all %.3f |Xb| %.4f\n", n, (unsigned long long)seed, dt, s * dt,
                         q.m_u, q.Q_b, q.Q_all, std::sqrt(q.Xb[0] * q.Xb[0] + q.Xb[1] * q.Xb[1] + q.Xb[2] * q.Xb[2]));
        }
        o << "}";
        out.line(o.str());
    }
}

// ------------------------------------------------------------------ mode deviceinfo
void mode_deviceinfo(const std::map<std::string, std::string>& a) {
    Out out(get(a, "out", "e08_deviceinfo.jsonl"));
    cudaDeviceProp p; CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    int rt = 0, drv = 0; cudaRuntimeGetVersion(&rt); cudaDriverGetVersion(&drv);
    std::ostringstream o;
    o << "{\"type\":\"deviceinfo\",\"name\":\"" << p.name << "\",\"cc\":\"" << p.major << "." << p.minor << "\",\"sms\":" << p.multiProcessorCount
      << ",\"max_threads_per_sm\":" << p.maxThreadsPerMultiProcessor << ",\"regs_per_sm\":" << p.regsPerMultiprocessor
      << ",\"smem_per_sm\":" << p.sharedMemPerMultiprocessor << ",\"runtime\":" << rt << ",\"driver\":" << drv << "}";
    out.line(o.str());
    for (const auto& c : parse_cfgs(get(a, "configs", "nv:256"))) {
        std::ostringstream q;
        q << "{\"type\":\"occupancy\",\"config\":\"" << c.name() << "\",\"family\":\"" << c.fam << "\",\"block\":" << c.block << "," << occupancy_json(c) << "}";
        out.line(q.str());
    }
    for (int B : {64, 128, 256}) {
        cudaFuncAttributes fa{}; CUDA_CHECK(cudaFuncGetAttributes(&fa, nv_api::integrate_fn()));
        int bps = 0; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, nv_api::integrate_fn(), B, size_t(B) * 16));
        std::ostringstream q;
        q << "{\"type\":\"occupancy\",\"config\":\"nv_integrateBodies_b" << B << "\",\"family\":\"nv\",\"block\":" << B << ",\"regs\":" << fa.numRegs
          << ",\"local_bytes\":" << fa.localSizeBytes << ",\"static_smem\":" << fa.sharedSizeBytes << ",\"dynamic_smem\":" << B * 16
          << ",\"blocks_per_sm\":" << bps << ",\"theoretical_occupancy\":" << jnum(double(bps) * B / p.maxThreadsPerMultiProcessor) << "}";
        out.line(q.str());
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
}  // namespace e08

int main(int argc, char** argv) {
    try {
        const auto a = parse(argc, argv);
        const std::string mode = get(a, "mode", "force");
        if (mode == "force") e08::mode_force(a);
        else if (mode == "step") e08::mode_step(a);
        else if (mode == "evolve") e08::mode_evolve(a);
        else if (mode == "padcheck") e08::mode_padcheck(a);
        else if (mode == "ejecta") e08::mode_ejecta(a);
        else if (mode == "deviceinfo") e08::mode_deviceinfo(a);
        else if (mode == "soak") e08::mode_soak(a);
        else throw std::runtime_error("unknown mode " + mode);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
