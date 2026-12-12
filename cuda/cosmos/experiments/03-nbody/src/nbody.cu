// CUDA & COSMOS / Experiment 03: Direct gravitational N-body.
// Stage 1: CPU reference, naive CUDA baseline, validation, leapfrog simulation.
// Stage 2: Write a shared-memory tiled kernel only AFTER profiling the baseline.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(err)); }} while(0)

namespace {
constexpr float kSoftening = 0.02f;
constexpr int kBlock = 256;

std::vector<float4> generate_positions(int n, uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float4> p(n);
    // Total mass=1; dimensionless gravitational constant G=1.
    for (auto &body : p) body = make_float4(u(rng), u(rng), u(rng), 1.0f / n);
    return p;
}

// Deliberately O(N^2), accumulate in FP64 as a trustworthy force reference.
std::vector<std::array<double, 3>> reference_acceleration(
    const std::vector<float4>& p, double softening = kSoftening) {
    const size_t n = p.size();
    std::vector<std::array<double, 3>> a(n, {0., 0., 0.});
    const double eps2 = softening * softening;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            double dx = static_cast<double>(p[j].x) - p[i].x;
            double dy = static_cast<double>(p[j].y) - p[i].y;
            double dz = static_cast<double>(p[j].z) - p[i].z;
            double d2 = dx*dx + dy*dy + dz*dz + eps2;
            double s = static_cast<double>(p[j].w) / (d2 * std::sqrt(d2));
            a[i][0] += dx * s;
            a[i][1] += dy * s;
            a[i][2] += dz * s;
        }
    }
    return a;
}

// One thread computes all forces on one particle; intentionally no shared-memory tile.
__global__ void gravity_naive(const float4* __restrict__ positions,
                              float4* __restrict__ acceleration,
                              int n, float eps2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 me = positions[i];
    float ax = 0.f, ay = 0.f, az = 0.f;
    for (int j = 0; j < n; ++j) {
        if (i == j) continue;
        const float4 other = positions[j];
        const float dx = other.x - me.x;
        const float dy = other.y - me.y;
        const float dz = other.z - me.z;
        const float r2 = dx*dx + dy*dy + dz*dz + eps2;
        const float inv_r = rsqrtf(r2);
        const float s = other.w * inv_r * inv_r * inv_r;
        ax += dx * s;
        ay += dy * s;
        az += dz * s;
    }
    acceleration[i] = make_float4(ax, ay, az, 0.f);
}

// Kick-drift-kick / velocity Verlet. GPU force kernel remains separately measurable.
__global__ void kick_drift(float4 *positions, float4 *velocities,
                           const float4 *acceleration, int n, float dt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = positions[i], v = velocities[i], a = acceleration[i];
    v.x += 0.5f * dt * a.x; v.y += 0.5f * dt * a.y; v.z += 0.5f * dt * a.z;
    p.x += dt * v.x; p.y += dt * v.y; p.z += dt * v.z;
    positions[i] = p;
    velocities[i] = v;
}

__global__ void finish_kick(float4 *velocities, const float4 *acceleration,
                            int n, float dt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 v = velocities[i], a = acceleration[i];
    v.x += 0.5f * dt * a.x; v.y += 0.5f * dt * a.y; v.z += 0.5f * dt * a.z;
    velocities[i] = v;
}

void launch_force(const float4 *p, float4 *a, int n) {
    gravity_naive<<<(n + kBlock - 1) / kBlock, kBlock>>>(p, a, n, kSoftening*kSoftening);
    CUDA_CHECK(cudaGetLastError());
}

struct DeviceBuffer {
    float4 *ptr = nullptr;
    explicit DeviceBuffer(size_t n) { CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), n*sizeof(float4))); }
    ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

void test_forces(int n) {
    auto host = generate_positions(n);
    auto expected = reference_acceleration(host);
    DeviceBuffer d_p(n), d_a(n);
    CUDA_CHECK(cudaMemcpy(d_p.ptr, host.data(), n*sizeof(float4), cudaMemcpyHostToDevice));
    launch_force(d_p.ptr, d_a.ptr, n);
    std::vector<float4> got(n);
    CUDA_CHECK(cudaMemcpy(got.data(), d_a.ptr, n*sizeof(float4), cudaMemcpyDeviceToHost));
    double error2=0., reference2=0., momentum[3]={0.,0.,0.}, abs_momentum=0.;
    for (int i=0; i<n; ++i) {
        const double g[3] = {got[i].x, got[i].y, got[i].z};
        for (int d=0; d<3; ++d) {
            double diff = g[d] - expected[i][d];
            error2 += diff*diff;
            reference2 += expected[i][d]*expected[i][d];
            momentum[d] += host[i].w * g[d];
            abs_momentum += std::abs(host[i].w * g[d]);
        }
    }
    const double rel_l2 = std::sqrt(error2 / std::max(reference2, 1e-30));
    const double momentum_ratio = std::sqrt(momentum[0]*momentum[0] + momentum[1]*momentum[1] + momentum[2]*momentum[2])
                               / std::max(abs_momentum, 1e-30);
    std::cout << "  N=" << n << "  force relative L2=" << rel_l2
              << "  normalized net force=" << momentum_ratio << "\n";
    if (!std::isfinite(rel_l2) || rel_l2 > 5e-4 || momentum_ratio > 5e-4)
        throw std::runtime_error("Force accuracy / momentum-symmetry check failed");
}

// Independent double-precision two-body leapfrog check for conservation of energy.
void test_two_body_orbit() {
    struct Body { double x, y, vx, vy; };
    const double eps2 = static_cast<double>(kSoftening)*kSoftening;
    const double omega = std::sqrt(2.0 / std::pow(1.0 + eps2, 1.5));
    Body a{-0.5, 0.0, 0.0, -omega*0.5}, b{0.5, 0.0, 0.0, omega*0.5};
    auto accelerations = [&](const Body &x, const Body &y) {
        const double dx = y.x-x.x, dy=y.y-x.y;
        const double d2 = dx*dx+dy*dy+eps2;
        const double scale = 1.0/(d2*std::sqrt(d2));
        return std::array<double,2>{dx*scale, dy*scale};
    };
    auto energy = [&]() {
        double dx=b.x-a.x, dy=b.y-a.y;
        return 0.5*(a.vx*a.vx+a.vy*a.vy+b.vx*b.vx+b.vy*b.vy)
                -1.0/std::sqrt(dx*dx+dy*dy+eps2);
    };
    const double e0 = energy();
    constexpr double dt=0.0005;
    for (int k=0; k<10000; ++k) {
        auto aa = accelerations(a,b), ab = accelerations(b,a);
        a.vx += 0.5*dt*aa[0]; a.vy += 0.5*dt*aa[1];
        b.vx += 0.5*dt*ab[0]; b.vy += 0.5*dt*ab[1];
        a.x += dt*a.vx; a.y += dt*a.vy;
        b.x += dt*b.vx; b.y += dt*b.vy;
        aa = accelerations(a,b); ab = accelerations(b,a);
        a.vx += 0.5*dt*aa[0]; a.vy += 0.5*dt*aa[1];
        b.vx += 0.5*dt*ab[0]; b.vy += 0.5*dt*ab[1];
    }
    const double drift = std::abs(energy()-e0)/std::max(std::abs(e0), 1e-30);
    std::cout << "  FP64 two-body leapfrog: relative energy drift=" << drift << "\n";
    if (!std::isfinite(drift) || drift > 1e-5)
        throw std::runtime_error("Two-body orbital energy conservation failed");
}

void test_gpu_two_body_orbit() {
    const float eps2 = kSoftening*kSoftening;
    const float omega = std::sqrt(2.f / std::pow(1.f + eps2, 1.5f));
    std::vector<float4> p = {make_float4(-0.5f, 0, 0, 1), make_float4(0.5f, 0, 0, 1)};
    std::vector<float4> v = {make_float4(0, -omega*.5f, 0, 0), make_float4(0, omega*.5f, 0, 0)};
    auto energy = [](const std::vector<float4>& q, const std::vector<float4>& vel) {
        double kinetic=0, potential=0;
        for (size_t i=0; i<q.size(); ++i) {
            kinetic += .5*q[i].w*(vel[i].x*vel[i].x + vel[i].y*vel[i].y + vel[i].z*vel[i].z);
            for (size_t j=i+1; j<q.size(); ++j) {
                double dx=static_cast<double>(q[j].x)-q[i].x;
                double dy=static_cast<double>(q[j].y)-q[i].y;
                double dz=static_cast<double>(q[j].z)-q[i].z;
                potential -= q[i].w*q[j].w/std::sqrt(dx*dx+dy*dy+dz*dz+kSoftening*kSoftening);
            }
        }
        return kinetic+potential;
    };
    const double start_energy = energy(p, v);
    DeviceBuffer d_p(2), d_v(2), d_a(2), d_next(2);
    CUDA_CHECK(cudaMemcpy(d_p.ptr, p.data(), 2*sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v.ptr, v.data(), 2*sizeof(float4), cudaMemcpyHostToDevice));
    launch_force(d_p.ptr, d_a.ptr, 2);
    float4* acc=d_a.ptr; float4* next_acc=d_next.ptr;
    constexpr float dt=0.001f;
    for (int step=0; step<4096; ++step) {
        kick_drift<<<1, kBlock>>>(d_p.ptr, d_v.ptr, acc, 2, dt);
        CUDA_CHECK(cudaGetLastError());
        launch_force(d_p.ptr, next_acc, 2);
        finish_kick<<<1, kBlock>>>(d_v.ptr, next_acc, 2, dt);
        CUDA_CHECK(cudaGetLastError());
        std::swap(acc, next_acc);
    }
    CUDA_CHECK(cudaMemcpy(p.data(), d_p.ptr, 2*sizeof(float4), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(v.data(), d_v.ptr, 2*sizeof(float4), cudaMemcpyDeviceToHost));
    const double drift = std::abs(energy(p,v)-start_energy)/std::max(std::abs(start_energy), 1e-30);
    std::cout << "  FP32 CUDA two-body leapfrog: relative energy drift=" << drift << "\n";
    if (!std::isfinite(drift) || drift > 5e-3)
        throw std::runtime_error("GPU two-body orbit energy conservation failed");
}

void run_tests() {
    std::cout << "Testing GPU forces against independent FP64 CPU reference:\n";
    for (int n : {2, 32, 257, 1024}) test_forces(n);
    test_two_body_orbit();
    test_gpu_two_body_orbit();
    std::cout << "PASS\n";
}

void cpu_benchmark(int n, int iters, const std::string &out) {
    if (iters < 1 || n > 8192) throw std::runtime_error("CPU reference benchmark requires 1<=iters and n<=8192");
    auto host = generate_positions(n);
    std::vector<double> samples;
    for (int k=0; k<iters; ++k) {
        auto start=std::chrono::steady_clock::now();
        auto a=reference_acceleration(host);
        auto end=std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(end-start).count());
        if (!std::isfinite(a[0][0])) throw std::runtime_error("Nonfinite CPU force");
    }
    std::sort(samples.begin(), samples.end());
    const double median=samples[samples.size()/2];
    const double gips=static_cast<double>(n)*(n-1)/(median*1e6);
    std::cout << "CPU scalar FP64 n=" << n << " median_ms=" << median
              << " Ginteractions/s=" << gips << "\n";
    if (!out.empty()) {
        const auto parent=std::filesystem::path(out).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        const bool exists=std::filesystem::exists(out) && std::filesystem::file_size(out)>0;
        std::ofstream f(out, std::ios::app);
        if (!exists) f << "kernel,n,iters,median_ms,ginteractions_per_s\n";
        f << "scalar_fp64," << n << ',' << iters << ',' << median << ',' << gips << '\n';
    }
}

void run_benchmark(int n, int warmup, int iters, const std::string &out) {
    if (iters < 1 || warmup < 0) throw std::runtime_error("iters >= 1 and warmup >= 0 required");
    auto host = generate_positions(n);
    DeviceBuffer d_p(n), d_a(n);
    CUDA_CHECK(cudaMemcpy(d_p.ptr, host.data(), n*sizeof(float4), cudaMemcpyHostToDevice));
    for (int i=0; i<warmup; ++i) launch_force(d_p.ptr, d_a.ptr, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<float> timings;
    for (int i=0; i<iters; ++i) {
        CUDA_CHECK(cudaEventRecord(start));
        launch_force(d_p.ptr, d_a.ptr, n);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms=0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        timings.push_back(ms);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::sort(timings.begin(), timings.end());
    const auto quantile = [&](double q) { return timings[static_cast<size_t>(q*(timings.size()-1))]; };
    const double median_ms = (timings.size()%2)
        ? timings[timings.size()/2]
        : 0.5*(timings[timings.size()/2-1]+timings[timings.size()/2]);
    const double pairs = static_cast<double>(n)*(n-1);
    const double gips = pairs/(median_ms*1e6); // 1e9 interactions/s, ms to s.
    std::cout << std::fixed << std::setprecision(4)
              << "kernel=naive n=" << n << " median_ms=" << median_ms
              << " p10_ms=" << quantile(.1) << " p90_ms=" << quantile(.9)
              << " Ginteractions/s=" << gips << "\n";
    if (!out.empty()) {
        const auto parent = std::filesystem::path(out).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        bool has_content = std::filesystem::exists(out) && std::filesystem::file_size(out)>0;
        std::ofstream file(out, std::ios::app);
        if (!file) throw std::runtime_error("Could not write benchmark CSV");
        if (!has_content) file << "kernel,n,warmup,iters,median_ms,p10_ms,p90_ms,ginteractions_per_s\n";
        file << std::setprecision(9) << "naive," << n << ',' << warmup << ',' << iters << ','
             << median_ms << ',' << quantile(.1) << ',' << quantile(.9) << ',' << gips << '\n';
    }
}

void snapshot_csv(std::ofstream& file, const float4* d_p, int n, int step, float dt, int sample) {
    std::vector<float4> positions(n);
    CUDA_CHECK(cudaMemcpy(positions.data(), d_p, n*sizeof(float4), cudaMemcpyDeviceToHost));
    // Evenly spaced identifiers, not only the first sample particles.
    for (int k=0; k<std::min(n,sample); ++k) {
        int i = static_cast<int>(static_cast<int64_t>(k)*n/std::min(n,sample));
        file << step << ',' << (step*dt) << ',' << i << ','
             << positions[i].x << ',' << positions[i].y << ',' << positions[i].z << '\n';
    }
}

void run_simulation(int n, int steps, float dt, int snapshot, int sample, const std::string &out) {
    if (steps < 1 || dt <= 0 || snapshot < 1 || sample < 1) throw std::runtime_error("Invalid simulation arguments");
    auto positions = generate_positions(n);
    std::vector<float4> velocities(n, make_float4(0,0,0,0));
    DeviceBuffer d_p(n), d_v(n), d_a(n), d_a_new(n);
    CUDA_CHECK(cudaMemcpy(d_p.ptr, positions.data(), n*sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v.ptr, velocities.data(), n*sizeof(float4), cudaMemcpyHostToDevice));
    const auto parent = std::filesystem::path(out).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream file(out);
    if (!file) throw std::runtime_error("Could not open simulation CSV");
    file << "step,time,id,x,y,z\n";
    snapshot_csv(file, d_p.ptr, n, 0, dt, sample);
    launch_force(d_p.ptr, d_a.ptr, n);
    int blocks = (n + kBlock - 1)/kBlock;
    float4* acc = d_a.ptr;
    float4* next_acc = d_a_new.ptr;
    for (int step=1; step<=steps; ++step) {
        kick_drift<<<blocks, kBlock>>>(d_p.ptr, d_v.ptr, acc, n, dt);
        CUDA_CHECK(cudaGetLastError());
        launch_force(d_p.ptr, next_acc, n);
        finish_kick<<<blocks, kBlock>>>(d_v.ptr, next_acc, n, dt);
        CUDA_CHECK(cudaGetLastError());
        std::swap(acc, next_acc);
        if (step%snapshot == 0 || step == steps) snapshot_csv(file, d_p.ptr, n, step, dt, sample);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::cout << "Saved " << out << " (" << n << " particles, " << steps << " leapfrog steps)\n";
    std::cout << "Note: cold uniform sphere is a toy initial condition, not an equilibrium galaxy.\n";
}

void usage() {
    std::cout << "Usage:\n"
              << "  ./build/nbody --mode test\n"
              << "  ./build/nbody --mode cpu-bench --n 1024 --iters 3\n"
              << "  ./build/nbody --mode bench --n 4096 --warmup 3 --iters 20\n"
              << "  ./build/nbody --mode simulate --n 1024 --steps 200 --dt 0.002 --snapshot 20\n";
}
}

int main(int argc, char **argv) {
    try {
        std::string mode = "test", out;
        int n=4096, iters=20, warmup=3, steps=200, snapshot=20, sample=512;
        float dt=0.002f;
        for (int i=1; i<argc; ++i) {
            std::string arg=argv[i];
            auto next = [&]() -> std::string {
                if (i+1 >= argc) throw std::runtime_error("Missing value for " + arg);
                return argv[++i];
            };
            if (arg == "--mode") mode=next();
            else if (arg == "--n") n=std::stoi(next());
            else if (arg == "--iters") iters=std::stoi(next());
            else if (arg == "--warmup") warmup=std::stoi(next());
            else if (arg == "--steps") steps=std::stoi(next());
            else if (arg == "--snapshot") snapshot=std::stoi(next());
            else if (arg == "--sample") sample=std::stoi(next());
            else if (arg == "--dt") dt=std::stof(next());
            else if (arg == "--out") out=next();
            else if (arg == "--help" || arg == "-h") { usage(); return 0; }
            else throw std::runtime_error("Unknown argument: " + arg);
        }
        if (n < 2 || n > 1000000) throw std::runtime_error("2 <= n <= 1,000,000 required");
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::cout << "GPU: " << prop.name << " (SM " << prop.major << '.' << prop.minor
                  << ", VRAM " << prop.totalGlobalMem/(1024*1024) << " MiB)\n";
        if (mode == "test") run_tests();
        else if (mode == "cpu-bench") cpu_benchmark(n, iters,
                      out.empty()? "results/cpu_benchmark.csv" : out);
        else if (mode == "bench") run_benchmark(n, warmup, iters,
                      out.empty()? "results/naive_benchmark.csv" : out);
        else if (mode == "simulate") run_simulation(n,steps,dt,snapshot,sample,
                      out.empty()? "results/trajectory.csv" : out);
        else throw std::runtime_error("Invalid mode: " + mode);
    } catch (const std::exception &e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
