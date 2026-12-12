# CUDA & Cosmos — 03: Simulate 100,000 gravitational particles

**Status:** Stages E00–E08 measured (2026-12-09 … 12-12); external baseline and final reproducibility review done (E08). Hardware-counter profiling blocked.
**Level:** Learn → Engineer
**Started:** 2026-12-09 · **Hardware:** NVIDIA RTX PRO 4500 Blackwell, 32 GB, compute capability 12.0 (verified 2026-12-09)
**Chapter:** 01 Building a Universe · [roadmap](../README.md) · [public page](index.html)

> Integrity rule: every number in sections 05–08 must link to a raw file in `results/` or `profiling/`.

## 01 Research question
Can shared-memory tiling accelerate a softened, direct, all-pairs gravitational N-body solver on an RTX 4500 without unacceptable force error?

In scope: the force evaluation kernel (FP32, CUDA), its correctness against an FP64 reference, and its scaling up to N = 100,000. Out of scope for now: tree codes (Barnes–Hut, FMM), multi-GPU, and physically realistic initial conditions.

## 02 Scientific and technical background
The acceleration of particle *i* is

a_i = G Σ_{j≠i} m_j (r_j − r_i) / (|r_j − r_i|² + ε²)^{3/2}

with G = 1, ε = 0.02, total mass 1 (m_j = 1/N), and initial positions sampled uniformly in the cube [−1, 1]³ (seed 42, `std::mt19937`).

- **Complexity:** direct evaluation costs O(N²). There are N(N−1) ordered interactions per force evaluation, about 1.0 × 10¹⁰ at N = 100,000.
- **Integrator:** leapfrog, kick-drift-kick (velocity Verlet):
  v_{n+½} = v_n + (Δt/2) a(x_n); x_{n+1} = x_n + Δt v_{n+½}; v_{n+1} = v_{n+½} + (Δt/2) a(x_{n+1}).
- **Energy (for conservation checks):** E = Σ_i ½ m_i |v_i|² − Σ_{i<j} m_i m_j / √(|r_j − r_i|² + ε²).
- **GPU concepts:** one thread per target particle; reuse of j-particle data through caches vs explicit shared-memory tiles; arithmetic intensity; `rsqrtf`; register pressure; occupancy.
- **Primary reference:** Nyland, Harris, Prins, *Fast N-Body Simulation with CUDA*, GPU Gems 3, ch. 31: <https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda>

## 03 Hypothesis and falsification criteria
*Written before measuring.*

**Hypothesis.** Reusing j-particle positions within each thread block through shared-memory tiling should improve performance at large N.

**Why it might fail.** Hardware caches may already supply the needed reuse to the naive kernel, or tiling may add synchronization cost or register pressure.

**Falsification criteria** (proposed; confirm before the first tiled measurement):
- At matched accuracy (the tiled kernel passes the same tests and tolerances as the naive one), the tiled kernel's median kernel time is **not** lower than the naive kernel's at the largest validated N.
- **Or** Nsight Compute shows that the naive kernel's j-loads are already served mostly from L1/L2, so that tiling cannot reduce DRAM traffic meaningfully.

### Stage E00 (naive baseline): hypotheses recorded 2026-12-09, before any E00 measurement
Scope: one force evaluation from a fixed snapshot, with no time integration. The only things known when these were written: 82 SMs, at most 1,536 resident threads per SM (48 warps), a 64 MB L2, a 3,090 MHz maximum SM clock (all from `nvidia-smi`/device properties), and a CPU quota of 13.6 cores (cgroup `cpu.max`) on an AMD EPYC 7513.

Reasoning: at block size 256, a full resident wave is 82 × 1,536 = 125,952 threads. **Every N in the sweep (≤ 100,000) is less than one wave**, and at N ≤ 16,384 (≤ 64 blocks) some SMs receive no block at all. The whole position array (16 B × N ≤ 1.6 MB) fits in L2, and all 32 lanes of a warp load the *same* j element each iteration (a broadcast).

- **H1 (scaling).** Interactions/s will rise with N across the whole sweep. It will not plateau before N = 100,000, because more resident warps mean better latency hiding.
  *Falsified if:* throughput at N = 32,768 is already within 5% of N = 100,000, or throughput at N = 16,384 is more than 0.8× that at N = 100,000.
- **H2 (bottleneck, indirect).** At large N the kernel is limited by instruction issue and latency hiding in the SMs (FP32 + MUFU rsqrt + loop overhead), not by DRAM bandwidth. Issue-bound ceiling: `interactions/s ≤ 32 × (82 SMs × 4 warp-instructions/clk × f_SM) / K`, where K is the number of SASS instructions per interaction in the inner loop (counted from the exported SASS) and f_SM is the SM clock sampled during the run.
  *Falsified (weakly; no hardware counters available) if:* N = 100,000 reaches less than 40% of this ceiling. That would mean something else (memory latency, occupancy, the tail of a partial wave) dominates.
- **H3 (CPU vs GPU).** The naive GPU kernel will be at least 10× faster than the OpenMP FP32 CPU baseline (13 threads, auto-vectorized) at every N ≥ 32,768.
  *Falsified if:* the speedup is below 10× at any of those N.
- **H4 (accuracy).** FP32 GPU accelerations will stay within relative L2 error 1e-4 of the FP64 reference at every N where FP64 is computed. The maximum per-particle relative error will grow with N.
  *Falsified if:* relative L2 exceeds 1e-4.
- **H5 (end-to-end).** At N ≤ 1,024, end-to-end time (H2D copy + kernel + D2H copy) will exceed 2× the kernel time. At N ≥ 32,768 it will be within 5% of the kernel time (O(N) transfer vs O(N²) compute).
  *Falsified if:* either bound fails.

### Stage E01 (shared-memory tiling): hypotheses recorded 2026-12-09, before any E01 code ran
Scope: same single force evaluation, inputs (seed 42, uniform cube, m = 1/N), ε = 0.02, FP32, `rsqrtf` expression, compiler flags (`e00.mk` flags; no fast math, no FTZ, no added `#pragma unroll`) and N sweep as E00.
- **Tiled kernel:** tile = block size B ∈ {64, 128, 256}. Each block cooperatively loads one coalesced float4 per thread into shared memory, synchronizes, and then every thread consumes the tile.
- **Same j order:** j still runs 0 … N−1 in order, and the `i == j` skip is kept.
- **Controls:** the naive kernel at the same three block sizes.
- **Interleaving:** all six configurations are timed in the same process, with the launch order rotated every round.

Known before running: E00 suggests the naive kernel is latency-bound at small N, and its j-loads are 16 B warp-broadcasts of an array that fits in L2.

- **H1 (tiling effect, primary).** Metric: `speedup_B = median t_naive(B) / median t_tiled(B)`, with interleaved timing at N = 65,536 and 100,000.
  - *Accepted (tiling helps) if* there is a B with speedup ≥ 1.05 at both N, and that B's tiled p95 is below its naive p05 at both N.
  - *Falsified if* speedup ≤ 1.00 for every B at both N, i.e. tiling never reduces kernel time at large N.
  - *Inconclusive* otherwise.
  - Also reported, without a verdict: best tiled vs best naive over all B.
  - *Prediction (not a criterion):* 1.1–1.5× at large N. Shared-memory loads should have lower and steadier latency than L1/L2 loads, and the 1 or 2 barriers per tile are cheap relative to B interactions.
- **H2 (gain grows with N).** For each B, speedup at N = 100,000 > speedup at N = 1,024.
  - *Falsified if* this fails for every B.
- **H3 (launch-configuration control).** The naive kernel at B = 64 will be ≥ 10% faster than at B = 256 at N = 16,384. With 256 blocks of 64 threads, the same 512 warps can spread over all 82 SMs instead of 64.
  - *Falsified if* naive B = 64 is ≤ 1.00× naive B = 256 at N = 16,384.
- **H4 (numerics).** The tiled output will be **bitwise identical** to the naive output at the same N, because the j order and the arithmetic expression are the same.
  - *Falsified if* any acceleration component differs.
  - Regardless of H4, every tiled configuration must pass all E00 correctness checks and tolerances before its timings count.
- **H5 (resources).**
  - Tiled registers within ±8 of the naive kernel's 40, no spills, dynamic shared memory exactly 16·B bytes per block.
  - Theoretical occupancy equal to the naive kernel's at the same B (shared memory not the limiter).
  - *Falsified if* any of these fails.

No Nsight Compute counters are available, so none of these will be explained as a measured DRAM, L1 or L2 effect.

### Stage E02 (self-interaction check, 2×2): hypotheses recorded 2026-12-10, before any E02 code ran
**Design.**

| | with the `i == j` check | without it |
|---|---|---|
| naive | **A** = `gravity_naive` | **B** = `gravity_naive_nocheck` |
| tiled | **C** = `gravity_tiled` | **D** = `gravity_tiled_nocheck` |

Each kernel runs at B ∈ {64, 128, 256}. Everything else is unchanged from E01: inputs, ε, FP32 expression, j order, compiler flags (no FTZ, no fast math), and D's partial-tile bound `min(B, N − base)`, so padded shared-memory slots are never read.

**Why removing the check is exact.** For j = i the displacement is computed from identical floats, so dx = dy = dz = +0 exactly. Then r² = ε² > 0, `rsqrtf(ε²)` is finite, and the term added is dx·s = ±0.
- Adding ±0 leaves any non-zero accumulator unchanged.
- It can only flip an accumulator that is exactly −0 to +0.
- So B and D should equal A and C bit for bit, except possibly for the sign of zero.

**Metrics.**
- *Useful* interactions = N(N−1) for every variant, used for interactions/s and all cross-variant comparisons.
- *Executed* interactions = N(N−1) for A and C, and N² for B and D (the self-term is computed).

Measurement: 12 configurations interleaved and rotated, 5 warm-ups and 30 repeats each, three complete sweep repeats. Each repeat starts with a heat soak at N = 100,000, so the large-N points run under the sustained power limit.

- **H1 (naive barely changes).** Prediction: |t(B)/t(A) − 1| < 2% for every block size at N ≥ 16,384, because the naive hot loop already has no per-interaction check (SASS, E00).
  - *Falsified if* B differs from A by ≥ 2% at any such (N, block size), in the same direction in all three repeats.
- **H2 (the check costs the tiled kernel time).** Speedup t(C)/t(D) ≥ 1.05 at N = 65,536 and 100,000.
  - *Accepted if* this holds for every block size.
  - *Falsified if* t(C)/t(D) ≤ 1.00 for every block size at both N.
  - *Partial* otherwise.
- **H3 (tiling after controlling for the check).** Metric: t(B)/t(D) at the same block size and N = 65,536 and 100,000.
  - *"Tiling beneficial" is accepted if* some block size has t(B)/t(D) ≥ 1.05 at both N, with D's p95 below B's p05 in all three repeats.
  - *"Still not beneficial" (the E01 conclusion stands) if* t(B)/t(D) ≤ 1.00 for every block size at both N.
  - *Inconclusive* otherwise.
  - Prediction (not a criterion): still not beneficial, since barriers and the tile-store path remain.
- **H4 (numerics).** B vs A and D vs C: 0 substantive bitwise differences; signed-zero differences allowed and counted separately.
  - *Falsified if* any finite non-zero value differs, or any NaN or Inf appears.
- **H5 (code generation).** D's main inner loop contains no per-interaction ISETP/BRA/BSSY/BSYNC, and needs ≤ 20 SASS instructions per interaction. B's hot loop is the same instruction sequence as A's.
  - *Falsified if* D keeps a per-interaction branch or exceeds 20 instructions per interaction.

As in E01, no cache, DRAM or shared-memory explanation will be stated as measured.

### Stage E03 (memory-latency and ILP microbenchmarks): hypotheses recorded 2026-12-10, before any E03 code ran
**Question.** Without Nsight Compute counters, can independent measurements explain why the check-free tiled kernel (D) beats the check-free naive kernel (B) with the same instruction count, especially at small N (2.1–3.1× at N = 1,024–16,384)?

**Method.** New code only (`src/e03_microbench.cu`); the N-body kernels are not touched.
- **Timing:** every measurement is a dependent load chain (each load's address is the previous load's result), timed with `clock64()` in SM cycles plus `%globaltimer` in ns, so the effective clock can be derived.
- **Code integrity:** loads are inline-PTX `asm volatile`, and the SASS is checked to confirm each load's address register is the previous load's destination.
- **Controls:** back-to-back clock reads, and dependent ALU chains (IADD, FADD, FMUL, FFMA, non-FTZ rsqrt as used by N-body, and FTZ rsqrt for the bare MUFU).
- **Statistics:** repeated launches, with distributions reported (median, p05, p95).

The labels L1, L2 and DRAM are used only as *candidate* interpretations of plateaus, never as measured facts.

- **H1 (shared vs global, warm).** The dependent LDS latency is lower than the dependent LDG latency from a small, warmed working set (≤ 16 KiB), for both 32-bit loads and 128-bit warp-broadcast loads (LDS.128 vs LDG.E.128.CONSTANT).
  - *Falsified if* LDS ≥ LDG in either comparison.
- **H2 (capacity transitions).** A random-line pointer chase from 4 KiB to 512 MiB shows at least two steps in latency, each a ≥ 1.5× increase. One should fall between 32 KiB and 512 KiB; another between 8 MiB and 128 MiB, around the 64 MiB L2.
  - *Falsified if* either window shows no ≥ 1.5× step.
  - TLB effects are separated with page-strided chases (one randomly offset line per 64 KiB or per 2 MiB, random order). Their *data* footprint stays small while their *page* footprint grows with the working set.
- **H3 (the N-body access pattern is slow on the global path).** For the naive kernel's exact pattern (sequential 16 B steps, read-only `ld.global.nc.v4`, all 32 lanes on the same address, one pass per launch), the mean dependent latency per load at N ≥ 1,024 is ≥ 2× the LDS.128 broadcast latency on a tile.
  - *Falsified if* < 1.5×.
- **H4 (ILP).** With K independent chains in one thread, time per iteration grows by < 1.5× from K = 1 to K = 4, for shared memory and for warm global working sets (loads overlap).
  - *Falsified if* it grows ≥ 3× (no overlap).
- **H5 (TLP).** For a chase that stays out of the first cache level (8 MiB working set), total loads per cycle on one SM grow by at least 4× from 1 to 8 warps.
  - *Falsified if* they grow < 2×.
- **H6 (link to E02, indirect).** At N = 8,192 with B = 128 (≤ 1 block of 4 warps per SM, about 1 warp per sub-partition), the measured per-iteration time difference B − D (4 interactions) lies within a factor of 2 of a model: mean global-load wait for the N-body stream minus LDS.128 latency.
  - The model's global-load wait is (first-touch-of-line latency + same-line hit latency) / 2, because 4 × 16 B = 64 B per iteration means two iterations share each 128 B line.
  - *Falsified if* the ratio is outside [0.5, 2].
  - Even if H6 holds, it is supporting evidence, not proof of the N-body bottleneck.

### Stage E04 (flush-to-zero): hypotheses recorded 2026-12-11, before any E04 code ran
**Question.** Does compiling the branchless kernels with `-ftz=true` (and nothing else changed) remove the FP32 subnormal handling, speed the kernels up, and leave the standard workload's results unchanged?

**Design.** A = naive without the check (E02 B), default FTZ (off); B = A with `-ftz=true`; C = tiled without the check (E02 D), default; D = C with `-ftz=true`. The kernel source is byte-identical in two translation units that differ only in `-ftz=true`; no `--use_fast_math`, and `-prec-div`/`-prec-sqrt` are left at their defaults.

**Why FTZ should be harmless for the standard workload (argument, to be tested):** r² ≥ ε² = 4·10⁻⁴, far above the FP32 normal minimum (1.18·10⁻³⁸), so `rsqrtf` never sees a subnormal. Other operations can still produce or consume subnormals: dx² when |dx| < 1.1·10⁻¹⁹, s = m·r⁻³ when r > about 2·10¹² for m = 1, subnormal inputs (coordinates or masses), and the products dx·s. FTZ flushes those to ±0. For positions in [−1, 1]³ and m = 1/N none of these should arise, except possibly dx² for nearly coincident particles, where ε² absorbs the term anyway.

Quantitative criteria (A/B and C/D compared at the same N and block size; speedup = t_default / t_ftz, median over 3 repeats):
- **H1 (code generation).** In the main inner loop of both kernels, FTZ removes exactly the `rsqrtf` denormal guard: per interaction 1 FSETP and 2 predicated FMUL (the 2²⁴ input scale and the 2¹² output scale). MUFU.RSQ stays, and the other FP32 instructions change only by gaining an `.FTZ` modifier. Instructions per interaction go from 19.25 to 16.25 (−15.6%). Registers do not increase (≤ 40), there are no spills, and theoretical occupancy is unchanged.
  - *Falsified if* any other instruction is added or removed in the hot loop, or the count is not 16.25 ± 0.25.
- **H2 (standard-workload numerics).** For every N (256–100,000), block size and E02 correctness input (analytic cases, partial tiles, coincident particles), FTZ outputs are bitwise identical to default outputs: 0 substantive and 0 signed-zero differences. Error vs FP64 is therefore unchanged.
  - *Falsified if* any substantive difference appears. If differences appear but rel L2 vs FP64 stays within 1% of the default value, accuracy is called "not degraded" but H2 is still falsified.
- **H3 (diagnostic workloads demonstrate where FTZ matters).** FTZ changes the result, and default agrees with FP64 to FP32 accuracy, in (a) a far-field pair with r ≥ 10¹³ (s subnormal) and (b) particles with subnormal coordinate offsets (dx subnormal) and (c) subnormal masses. FTZ leaves results bitwise identical in (d) displacements of 10⁻²⁰ (dx² subnormal, absorbed by ε²), (e) 10⁻³⁰ (dx² underflows to 0 in both modes) and (f) near-coincident particles one ulp apart.
  - *Falsified if* (a), (b) or (c) is identical between modes, or (d), (e) or (f) differs.
- **H4 (speedup, tiled, large N).** C/D at N = 65,536 and 100,000: 1.05 ≤ speedup ≤ 1.20 for every block size, with D's p95 below C's p05 in every repeat. Rationale: E02 put the tiled kernel at about 81% of the issue-rate ceiling, so most, but not all, of a 19.25/16.25 = 1.185× instruction reduction should appear.
  - *Falsified if* the speedup is < 1.02 at most of these 6 points, or > 1.25 at any.
- **H5 (speedup depends on the memory-access strategy).** At every N ≥ 1,024 and block size, the naive FTZ speedup (A/B) is smaller than the tiled FTZ speedup (C/D).
  - Rationale: if naive warps mostly wait on global loads (E02 interpretation; the E03 post-hoc latency model is *unvalidated* and is not being tested here), removing ALU work helps them less.
  - *Falsified if* A/B ≥ C/D at more than a third of these (N, B) points.
- **H6 (no proportional speedup).** No configuration's runtime falls by more than the 15.6% instruction reduction: speedup ≤ 1.185, allowing for noise up to 1.20.
  - *Falsified if* any configuration shows a speedup > 1.20 with separated p05–p95 ranges in all repeats. That would mean the guard cost more than its issue slots, for example by lengthening a dependency chain (E03: the guarded rsqrt chain costs 41.4 cycles per op vs 18.0 for bare MUFU).
- **H7 (power and clock).** In sustained single-configuration windows at N = 100,000, FTZ does not change median power or SM clock by more than 3%: both are at the 200 W limit, so the speedup is per-instruction efficiency, not a higher clock.
  - *Falsified if* the median SM clock differs by > 3%.

### Stage E05 (multiple independent accumulators): hypotheses recorded 2026-12-11, before any E05 code ran
**Question.** Can K independent accumulation chains per coordinate improve throughput and accuracy at the same time, and where does the extra register pressure cost more than they gain?

**Design.** Baseline: the E04 branchless tiled kernel with `-ftz=true` (E04 D). Every E05 kernel is a template `<K, U>` compiled in one `-ftz=true` translation unit, with no other new flag.
- U interactions are unrolled per loop iteration, and K accumulators per coordinate (K divides U). Interaction j goes into accumulator j mod K.
- The source loading order, interaction body, softening, FP32 precision, inputs and FTZ setting all match E04.
- At the end the K partial sums are combined in a balanced pairwise tree.
- Because every tile base and every loop step is a multiple of K, each accumulator receives the same j values in the same order whatever U, B or memory path. Changing U alone (K = 1) therefore leaves the summation order untouched.

Variants:
- **Tiled, unroll controls (K = 1):** E04 D as compiled (the compiler unrolled it 4×), and U = 1, 2, 4, 8, 16 forced.
- **Tiled, matched unroll:** K = 2, 4, 8, 16, all at U = 16.
- **Tiled, diagonal:** K = U = 2, 4, 8.
- **Naive (global loads), selected:** E04 B, and (K, U) = (1, 16), (4, 16), (16, 16).
- Each variant runs at block sizes 64, 128 and 256.

What the E04 data predicts:
- The FTZ hot loop has 15 instructions per interaction plus 5 per iteration of loop overhead. U = 16 alone therefore cuts the count to about 15.3 per interaction, at most 6% fewer.
- K adds no instructions to the hot loop, only a few to the final reduction.
- The FP32 GPU error grows about as √N: rel L2 is 1.9·10⁻⁶ at N = 16,384 and 4.6·10⁻⁶ at 100,000.
- The CPU eight-lane diagnostic is 7.5× more accurate at N = 16,384. That is the signature of error dominated by the growing magnitude of the running sum, which should fall about as 1/K until the error of the individual terms, independent of K, takes over.

Pre-registered predictions and criteria. Speedups are median kernel time ratios over 3 repeats. A difference is **separated** when the faster configuration's p95 is below the slower one's p05 in every repeat. "Large N" means N ∈ {65,536, 100,000}.

- **H0 (controls; summation-order bookkeeping).**
  - Every K = 1 variant (all U, tiled and naive) is bitwise identical to E04 D on every input.
  - For each K, all variants with that K (any U, B, tiled or naive) are bitwise identical to each other.
  - *Falsified if* any substantive bitwise difference appears in either comparison. That would mean the compiler changed the arithmetic, not only the order.
- **H1 (arithmetic ILP is created, not removed).** In the SASS main loop of each (K, U) kernel:
  - (a) There are exactly 3K accumulation FFMA chains, each U/K long. Chains are found by def-use on the addend register.
  - (b) Instructions per interaction equal 15 plus loop overhead ÷ U, ± 0.25.
  - (c) There are no LDL/STL instructions and ptxas reports 0 spill bytes for every K ≤ 16.
  - (d) Registers per thread rise with K. Prediction: about 3 per extra accumulator.
  - Measured part: in the low-occupancy regime (grid ≤ 82 blocks, i.e. at most one block per SM), K = 8 at U = 16 is faster than K = 1 at U = 16 by ≥ 3%, separated, at more than half of those points. Prior: probably not, because 16 independent rsqrt chains per iteration already supply more ILP than the three accumulator chains limit.
  - *Codegen falsified if* (a)–(c) fail for any kernel. *Measured part falsified if* the speedup is < 1.01 at most of those points.
- **H2 (accuracy improves with K, standard input).** Against the FP64 reference:
  - rel L2 at K = 8 is ≤ 0.25 × rel L2 at K = 1 for every N ≥ 16,384.
  - rel L2 does not increase with K by more than 5% between consecutive K at N ≥ 4,096.
  - GPU K = 8 rel L2 lies within 0.7–1.4× of the CPU eight-lane diagnostic at N ≤ 16,384.
  - *Falsified if* K = 8 / K = 1 ≥ 0.5 at any N ≥ 16,384.
  - **Challenge inputs** (lattice, symmetric shell, Plummer sphere, two separated clusters):
    - The condition-normalized error |Δa|/Σ|terms| (p99) at K = 8 is not worse than at K = 1 by more than 10% on any challenge input.
    - *Falsified for that input if* it is. "Multiple accumulators always improve accuracy" is then rejected.
- **H3 (throughput, moderate K at matched unroll).** For K ∈ {2, 4, 8} at U = 16 vs K = 1 at U = 16 (tiled; naive K = 4):
  - *Supported if* the best moderate K is ≥ 1.03× faster, separated, at more than half of the (N ≥ 16,384, B) points.
  - *Falsified if* |speedup − 1| ≤ 0.01 or speedup < 1 at more than half of them.
  - Prior: null. The accumulator FFMA chain (1 dependent FFMA per interaction per coordinate) is far shorter than the ~15 issue slots per interaction, so it is not the critical path at the occupancies used here.
  - Reported separately: the unroll effect (K = 1, U = 16 vs E04 D and vs U = 1), expected ≤ 1.06×.
- **H4 (regression at high K).**
  - K = 16 at U = 16 is slower than the best K ∈ {1, 2, 4, 8} at U = 16 by ≥ 3%, separated, at at least half of the large-N (N, B) points.
  - It also has higher registers per thread and lower theoretical occupancy than K = 1, U = 16.
  - *Falsified if* K = 16 is within 1% of the best at every large-N point. A regression without an occupancy drop would be reported as not explained by occupancy.
- **H5 (optimal K depends on N and B).** For each (N, B), the winner is the fastest K in the U = 16 series. A winner counts only if it is separated from the runner-up and > 1% faster; otherwise the point is a tie.
  - *Supported if* at least two different separated winners appear across (N ∈ sweep, B ∈ {64, 128, 256}).
  - *Falsified if* every separated winner is the same K, or no point is separated, i.e. the optimum is flat.

Not hypotheses, but recorded:
- Power, SM clock and useful interactions per SM cycle in sustained windows.
- Grid waves from the occupancy API.
- Static SASS stall metadata. It is labelled as the compiler's encoding, not measured stalls.
- Nsight Compute stays blocked (ERR_NVGPUCTRPERM; not bypassed). The E03 latency model stays unvalidated.

### Stage E06 (cooperative force calculation, warp shuffles): hypotheses recorded 2026-12-11, before any E06 code ran
**Question.** Does assigning P threads to each target particle improve performance, especially at small N, where one thread per particle cannot fill the GPU (E00: < 1 wave at every N; at N = 1,024 and B = 256 the E04 kernel occupies 4 of 82 SMs)?

**Design.** Two new kernel families, each with P ∈ {1, 2, 4, 8, 16, 32} threads per target (P divides 32, so a group never spans warps), all compiled in one `-ftz=true` translation unit with the E04/E05 flags:
- **cooperative naive (`cn_pP`):** each lane loads sources from global memory;
- **cooperative tiled (`ct_pP`):** the block stages B sources per tile in shared memory, as E04 does. This is the separately controlled tiling variable.

In both families:
- Lane g of a group handles sources j ≡ g (mod P) in increasing order, with one accumulator per coordinate and the E04/E05 interaction body. The inner loop is unrolled U = 4, matching the compiler's choice for E04.
- The P partial sums are combined by a butterfly `__shfl_xor_sync(0xffffffff, v, o, P)` for o = 1, 2, 4, …. Width P keeps the exchange inside the group.
- No thread returns early. Threads whose target is ≥ N contribute zeros, so every lane of every warp reaches the full-mask shuffle. Lane 0 of the group writes.
- Grid = ⌈N·P / B⌉ blocks.

**Matched controls:** P = 1 in each family uses the same code path. External controls: the E04 kernels (`t_e04`, `n_e04`) and the E05 kernels, linked from the unchanged `src/e05_kernels.cu`. These are K = 8 (`t_k8u16`), plus the E05 Pareto points K = 2 and K = 16 at B = 256.

**Why the accuracy is predictable.** Lane g's sum is exactly E05's accumulator g at K = P, and the butterfly with increasing offsets builds E05's balanced tree. So a cooperative kernel with P ≤ 16 should reproduce E05's K = P results bit for bit, and its accuracy follows from E05.

Pre-registered criteria. Ratios are median kernel times over 3 repeats; "separated" means p05–p95 ranges are disjoint in every repeat.
- **H0 (bookkeeping).**
  - Every configuration with the same effective K (cooperative P, or E05 K) is bitwise identical on every input. In particular, `cn_p1`, `ct_p1` and `t_e04` match each other, and `ct_p8`, `cn_p8` and `t_k8u16` match each other.
  - *Falsified if* any substantive difference appears. That would mean the shuffle tree or the compiler changed the arithmetic.
- **H1 (more parallelism helps at small N).** For each N ≤ 4,096, compare the best cooperative configuration with P > 1 (either family, any B) against the best `t_e04` over B.
  - *Supported if* the speedup is ≥ 2.0 at every N ≤ 1,024 and ≥ 1.3 at N = 2,048 and 4,096, separated. Within each family at each B, the best P > 1 should also be ≥ 2.0× its P = 1 control at every N ≤ 1,024.
  - *Falsified if* the speedup over `t_e04` is < 1.2 at any N ≤ 1,024.
- **H2 (no gain, then regression, at large N).**
  - (a) At N = 65,536 and 100,000, no cooperative P > 1 configuration beats the best `t_e04` by more than 2% with separation.
  - (b) At N = 100,000 and B = 256, P = 32 is ≥ 10% slower than P = 1 in both families.
  - Reasons: in the naive family, P > 1 makes each warp load fetch P distinct float4 instead of a broadcast, P× the bytes per interaction. In the tiled family, each thread does B/P interactions per barrier, and the grid streams all sources P× as often.
  - *Falsified:* (a) if some P > 1 configuration beats the best `t_e04` by > 2%, separated, at both large N; (b) if P = 32 is within 10% of P = 1 in either family.
- **H3 (accuracy).**
  - For P ≤ 16, accuracy equals E05's K = P exactly, by H0: rel L2 vs P = 1 of about 0.50 / 0.25 / 0.13 / 0.07 at N = 100,000.
  - P = 32 (no E05 counterpart) continues the trend: rel L2(P = 32) ≤ 0.7 × rel L2(P = 16) at N = 100,000; non-increasing in P at N ≥ 4,096 (5% tolerance).
  - It should also equal a CPU 32-lane emulation (IEEE sqrt) within 5% at N = 1,024–16,384, as K ≤ 16 did in E05.
  - *Falsified if* P32/P16 > 0.9 at N ≥ 65,536.
- **H4 (reduction overhead).**
  - (a) Static: each kernel has exactly 3·log₂P `SHFL.BFLY` (0 for P = 1), none in the main loop. The main loop's instructions per interaction differ from P = 1 of the same family by ≤ 0.5.
  - (b) Measured bound on all cooperative overhead together (reduction, stride, extra tile traffic): tiled P = 2 vs P = 1 at B = 256 is within ±3% at N ≥ 16,384.
  - *Falsified if* (a) fails, or (b) exceeds ±3% at more than half of those points. That would not by itself identify which overhead dominates.
- **H5 (resources and grid shape).**
  - Registers of each cooperative kernel are within ±6 of P = 1 in the same family, with 0 spills and 0 local memory.
  - Tiled shared memory is 16·B bytes for every P. Theoretical occupancy equals the P = 1 control's at every B.
  - Grid blocks and waves scale exactly ×P.
  - *Falsified if* any spill or local access appears, or occupancy differs from P = 1 at any B.

Recorded, not hypothesised:
- Power, SM clock and interactions per SM-cycle, in sustained windows at N = 100,000, 16,384 and 2,048.
- The speed–accuracy frontier including E05's Pareto configurations.
- SASS loads (LDG/LDS) per interaction and accumulation chains.
- Nsight Compute remains blocked: no cache-traffic or stall-reason claims. The E03 latency model remains unvalidated.

### Stage E07 (full time evolution and numerical conservation): hypotheses recorded 2026-12-11, before any E07 code ran
**Questions.** (1) How do the particle distributions evolve? (2) Does the better force accuracy of E05 (K = 8) and E06 (P = 32) improve long-term conservation? (3) Does force error or time-integration error dominate? (4) What is the end-to-end performance of the simulation?

**Design (fixed before implementation).**
- **Integrator:** GPU-resident kick-drift-kick leapfrog. One force evaluation per step; the state never leaves the GPU except for diagnostics and snapshots.
- **Force kernels, reused unchanged:**
  - `e00`: E00 `gravity_naive` (self-check, default FTZ);
  - `e04`: E04 tiled FTZ, from `src/e05_kernels.cu`;
  - `e04d`: the same E04 tiled kernel without FTZ, from `src/e04_kernels_default.cu` (the FTZ control);
  - `k8`: E05 `t_k8u16`;
  - `p32`: E06 `cn_p32`.
  - All at B = 256, with ε = 0.02 and float ε².
- **Additional GPU FP64 force/potential kernel (`f64`):** used for diagnostics, for the force-error reference and as a pure-integration control. It is validated against the CPU FP64 code.
- **State precision as a controlled variable:** FP32 state (float positions/velocities, the production path) or FP64 state (double positions/velocities; the FP32 kernels read a float copy).
- **CPU FP64 reference:** the same KDK scheme with an FP64 force, for N ≤ 1,024.
- **Energy:** softened potential Φ_i = −Σ_{j≠i} m_j (r_ij² + ε²)^(−1/2), consistent with the force; E = Σ ½ m v² + ½ Σ m Φ, evaluated in FP64 from the state.
- **Units:** G = 1, dimensionless.
- **Workloads:**
  - **A.** Circular softened two-body orbit: m = ½ + ½, separation 1, ω² = 1/(1 + ε²)^(3/2); 100 orbits; dt = T/32 … T/2048.
  - **B.** (i) Figure-eight three-body orbit (Chenciner–Montgomery initial conditions, m = 1 each); 10 periods; dt = T/125 … T/2000. (ii) Plummer sphere, N = 1,024, against CPU FP64 trajectories.
  - **C.** Cold collapse of a uniform sphere: R = 1, M = 1, at rest. Free-fall time t_ff = π/(2√2) ≈ 1.111; horizon t = 4.
  - **D.** Plummer sphere in Hénon units: M = 1, E = −¼, scale a = 3π/16. Aarseth–Hénon–Wielen (1974) sampling, mass truncated at 0.999, isotropic, centre-of-mass frame; horizon t = 10 (≈ 3.5 crossing times). Equilibrium is assumed only for the unsoftened model; ε/a = 0.034.
  - Decomposition runs at N = 16,384 (3 seeds); demonstrations at N = 100,000 (1 seed).

**Hypotheses and criteria.**
- **H0 (integrator and reference correctness).**
  - (a) GPU FP64 (f64 kernel + FP64 state) matches CPU FP64 trajectories to ≤ 10⁻¹² relative rms position difference at t ≤ 1 (N ≤ 1,024).
  - (b) CPU FP64 two-body max |ΔE/E| scales as dt^p with p = 2.0 ± 0.1 (T/32 … T/512). There is no secular drift: max |ΔE| over the last 10 orbits ≤ 1.2× max over the first 10. The phase error grows linearly in t.
  - (c) For N ≤ 3 all FP32 kernels give bitwise-identical trajectories (each sum has at most two non-zero terms).
  - Falsified by any violation.
- **H1 (FP32 floor at small N).** Two-body runs with FP32 state follow the CPU FP64 energy error within 10% for dt ≥ T/128. At dt ≤ T/1024 the FP32-state error is ≥ 2× the FP64 one (rounding floor), and FP64 state removes ≥ 90% of that excess. Falsified if the FP32 state never departs from FP64 by 2× down to T/2048, or if FP64 state does not remove the excess.
- **H2 (FTZ domain).** In every workload, `e04` and `e04d` trajectories are bitwise identical at every diagnostic for the full horizon. No subnormal coordinate, velocity or mass occurs, and the maximum radius stays < 10⁹ (subnormal s needs r ≳ 10¹¹ for m = 10⁻⁵). Falsified by any differing bit.
- **H3 (time-step convergence).** With FP64 force and state (N = 16,384), max |ΔE/E| ∝ dt^p, with p ∈ [1.6, 2.4] for Plummer (dt = 0.02 … 0.0025) and p ∈ [1.4, 2.6] for the collapse (dt = 0.004 … 0.0005).
- **H4 (force accuracy does not buy conservation).**
  - At N = 16,384 (3 seeds) and N = 100,000, the max |ΔE/E| of `k8` and `p32` (FP32 state) is within ±10% of `e04` at every dt tested.
  - Falsified (force accuracy does matter) if `k8` or `p32` is ≥ 20% lower than `e04` in all 3 seeds at some dt.
- **H5 (integration error dominates).** At N = 16,384, the production configuration (FP32 kernel + FP32 state) has max |ΔE/E| within 1.25× of the pure-integration control (f64 + FP64 state) at every dt ≥ 0.005 (Plummer) and every collapse dt. Falsified if the ratio is > 1.5 in all seeds at any such dt.
- **H6 (short-horizon trajectories, Plummer N = 1,024 vs CPU FP64, same dt = 0.005).**
  - (a) At t = 0.5, the rms position difference / rms radius is ≤ 10⁻⁵ for every FP32 configuration.
  - (b) With FP64 state, `k8` and `p32` reduce that difference by ≥ 3× vs `e04`.
  - (c) With FP32 state, the reduction is < 2× (state rounding dominates).
  - Later exponential divergence is expected in a chaotic system and is not used as evidence against the integrator.
- **H7 (momentum, angular momentum, centre of mass).**
  - For all FP32 kernels and workloads, |ΔP| and |ΔL| normalised by Σ m|v| and Σ m|r × v| (maximum over the run) are ≤ 10⁻⁵, and the centre-of-mass drift is ≤ 10⁻⁵ length units.
  - Exploratory and directional: `k8`/`p32` reduce |ΔP| by ≥ 2× vs `e04` at N = 100,000 (E05/E06 measured lower net-force ratios).
- **H8 (physics checks).**
  - **Collapse:** the 50% and 90% Lagrangian radii follow the homogeneous cycloid solution within 2% for t ≤ 0.8 t_ff. Minimum 10% radius at t ∈ [1.0, 1.25] t_ff. Max |ΔE| occurs within ±0.25 t_ff of that time. Virial ratio 2T/|W| ∈ [0.8, 1.2] at t = 4.
  - **Plummer:** 10/50/90% Lagrangian radii within ±5% of t = 0 values, and 2T/|W| ∈ [0.97, 1.07] throughout.
- **H9 (performance; diagnostics excluded).**
  - At N = 100,000 the force kernel is ≥ 98% of GPU step time, for every kernel.
  - Steps/s: `e04` ≈ `k8` (within 3%) > `p32` > `e00`, with `e04` ≥ 1.35× `e00`.
  - At N = 1,024, `p32` gives ≥ 1.7× the steps/s of `e04`, including integration and launch overhead.
  - One FP64 energy diagnostic costs ≥ 20 force evaluations at N = 100,000.
  - Device memory for state equals 48·N bytes (FP32 state) as allocated.

### Stage E08 (external baseline and final reproducibility review): hypotheses recorded 2026-12-11, before any E08 measurement code ran
**Question.** How does the optimized direct-summation implementation compare with NVIDIA's CUDA Samples `nbody` under equivalent conditions? Second part: do the documented commands reproduce the final results, and do the public claims match the raw evidence?

**Disclosure.** Before writing these hypotheses I built the unmodified sample and ran its own `-benchmark` mode three times as a smoke test (N = 1,024: 17.7 µs per step; 16,384: 0.268 ms; 100,000 rounded by the sample to 100,096: 8.71 ms). I had also already computed, from the existing E07 table `results/e07/summary_runs.csv`, that at N = 16,384 the Plummer momentum drift of `k8`/`p32` is 3–225× larger with FP32 state than with FP64 state. H4 and H6 below were written knowing those numbers; they are labelled.

**External baseline.**
- `NVIDIA/cuda-samples`, commit `0ec046d5e99d7214cc8e9fbac2cc1e66f3019878` (2026-11-04, "Post v13.5"), sample `cpp/5_Domain_Specific/nbody`; BSD 3-Clause licence.
- Its kernel is the GPU Gems 3, Chapter 31 design: one thread per body; shared-memory tiles of `blockDim.x` positions; `#pragma unroll 128`; `rsqrtf`; softening ε² in `__constant__` memory; self-term included (it contributes zero). The step is fused into the force kernel: semi-implicit (symplectic) Euler, `v += a·dt; v *= damping; x += v·dt`. FP32 by default, FP64 with `-fp64`.
- Built flags (its CMake): `-O3 -lineinfo -std=c++17 --extended-lambda`, no `-use_fast_math`, no `-ftz`.
- It requires N to be a multiple of the block size and rounds N up (100,000 → 100,096).

**Design (fixed before implementation).**
- **(1) Unmodified run.** The sample is built with its own CMake. GL/GLUT headers and libraries are unpacked into a private directory (no system installation). It is run in `-benchmark` mode over the established N sweep, and its reported numbers are recorded as reported.
- **(2) Matched harness.** The sample's device code is extracted verbatim at build time from `bodysystemcuda.cu`, from `__constant__ float softeningSquared` through the end of `integrateBodies`, together with the `vec3`/`vec4` traits from `bodysystem.h`. The extraction is hash-checked against the pinned clone and compiled with the sample's flags. Every modification is listed:
  - M1: a force-only wrapper kernel that calls the unmodified `computeBodyAccel` and stores the acceleration instead of integrating;
  - M2: zero-mass padding particles up to a multiple of the block size, instead of the sample's extra random bodies;
  - M3: our ε² = (0.02f)² and our particle data, instead of the sample's demo parameters (ε = 0.1) and initial conditions;
  - M4: damping = 1 (the sample's demo-0 value);
  - M5: the KDK step built around the NVIDIA force (our kick and drift kernels), as a matched-integrator control.
- **(3) Same inputs.**
  - Force-only: the E04–E06 uniform cube (seed 42, m = 1/N) and the E07 Plummer model (seed 1).
  - Full steps: the E07 Plummer model, dt = 0.005.
  - Evolution: the E07 Plummer (t = 10) and cold collapse (t = 4) models at N = 16,384.
  - Correctness reference: the GPU FP64 kernel of E07 for every configuration.
- **(4) Configurations, all FP32:**
  - `e00` (B = 256);
  - `t_e04` at B = 64, 128, 256;
  - `t_k8u16` (B = 256);
  - the E06 best cooperative kernels per N: `ct_p16_b256`, `cn_p32_b128`, `cn_p16_b128`, `cn_p8_b64`, `cn_p32_b256`;
  - NVIDIA force at B = 64, 128, 256.
- **(5) Protocol.** Force-only: E06 protocol, at N = 256 … 100,000 (10 values); 5 warm-up launches, then 30 timed launches per configuration, interleaved and rotated; 3 repeats, each after a 10 s heat soak; telemetry at 100 ms. Full steps: blocks of steps timed by events, interleaved and rotated, 3 repeats.
- **(6) Static analysis.** Registers, spills, shared memory and theoretical occupancy from the occupancy API; SASS opcode histograms of the inner loops.

**Hypotheses and criteria.**
- **H0 (harness validity).**
  - (a) The SASS of `integrateBodies<float>` in the E08 harness is identical, opcode for opcode, to the same function in the object built by the sample's own CMake.
  - (b) The harness's fused NVIDIA step is within ±3% of the unmodified binary's reported time per iteration at N ≥ 16,384.
  - (c) Zero-mass padding changes no bit of the real particles' forces (N = 16,384 padded by 256).
  - (d) NVIDIA forces agree with FP64 to relative L2 ≤ 10⁻⁵.
  - Falsified by any violation.
- **H1 (large N, force only).** At N = 32,768, 65,536 and 100,000, the median time of `t_e04` (B = 256) is within ±5% of the NVIDIA force at its best block size. Falsified if the ratio is outside [0.95, 1.05] in all 3 repeats at any of these N.
- **H2 (small N, force only).** The best E06 cooperative configuration is ≥ 2.0× faster than the NVIDIA force at its best block size for N = 1,024 … 4,096, and ≥ 1.5× faster for N = 256 and 512. Falsified at any N where this fails in the median of repeats.
- **H3 (force accuracy, same inputs).**
  - (a) NVIDIA relative L2 force error is within a factor 2 of `t_e04` at every N, for both inputs. The two are not bitwise identical (s = m·(r⁻¹)³ is associated differently).
  - (b) `t_k8u16` is ≥ 10× more accurate than NVIDIA at N ≥ 16,384.
  - (c) The net-force ratio |Σ m a| / Σ m|a| of NVIDIA is within a factor 2 of `t_e04`.
- **H4 (full step; written after the smoke run).**
  - (a) At N = 100,000, our KDK step with `t_e04` takes ≥ 3% less time per step than the NVIDIA fused step at its default B = 256 (padded to 100,096).
  - (b) At N = 1,024, KDK + `cn_p32` gives ≥ 1.5× the NVIDIA fused steps/s.
  - (c) At N ≤ 2,048, the NVIDIA fused step (one launch) is ≥ 1.05× faster than KDK + `t_e04` (three launches).
- **H5 (integrator, N = 16,384, same force kernel).**
  - The NVIDIA symplectic-Euler step has max |ΔE/E| ≥ 10× that of KDK with the NVIDIA force, at Plummer dt = 0.005 and 0.0025 and collapse dt = 0.001.
  - Its Plummer energy error scales as dt^p with p ∈ [0.8, 1.2] (first order).
  - KDK with the NVIDIA force has max |ΔE/E| within ±10% of KDK with `t_e04`.
  - Its |ΔP| is within 3× of KDK with the NVIDIA force (both schemes conserve momentum exactly in exact arithmetic).
- **H6 (source of momentum drift at N = 100,000; written after seeing the N = 16,384 data).** With FP64 state, the max |ΔP| of `p32` and `k8` in the Plummer model (dt = 0.005) falls ≥ 3× compared with the E07 FP32-state runs: the state update dominates there. In the collapse (dt = 0.002) it stays within ±30%: the force error dominates there.
- **H7 (testing E07's interpretations of the collapse).** For the 100,000-particle collapse (seed 1, dt = 0.001, `e04`, FP32 state; this is the E07 snapshot run):
  - (a) The state hash at every common diagnostic time equals the E07 record.
  - (b) At t = 4 the unbound mass fraction is ≥ 5%. "Unbound" means E_i = ½v_i² + Φ_i > 0, iterated with the potential of the bound set only.
  - (c) The virial ratio of the bound set (own potential, bound-centre-of-mass frame) is in [0.8, 1.2]. If (b) and (c) hold, E07's explanation of the total ratio 1.68 by unbound ejecta is supported.
  - (d) Recoil:
    - the bound and unbound momenta cancel, |P_b + P_u| ≤ 0.1 |P_b|;
    - |P_b| ≥ 10× the numerical |ΔP| of the run;
    - the velocity of the dense core (the 10% of bound mass nearest the density centre) is aligned with the bound centre-of-mass velocity (cos ≥ 0.9).
  - (e) If the asymmetry is seeded by Poisson noise in the initial conditions:
    - the median bound-set recoil speed over seeds 1–3 is larger at N = 16,384 than at N = 100,000 by a factor in [1.5, 4] (√(100,000/16,384) = 2.47);
    - the recoil directions of the three seeds differ pairwise by > 30°.
  - (f) The bound-set displacement at t = 4 agrees within 30% between dt = 0.002 and 0.001.
  - Parts (d)–(f) are tests of the "recoil against ejecta" reading. Its label in the article follows the outcome.
- **H8 (reproducibility).**
  - (a) A clean rebuild with the documented commands, in a fresh directory, reproduces:
    - the E07 check results;
    - every state hash of the Plummer N = 1,024 sweep;
    - the seed-1 collapse decomposition hashes;
    - the sha256 of all 201 collapse snapshots at N = 100,000.
  - (b) Re-running every stage analyzer (E00–E07) on the stored raw data reproduces `summary.md` and the CSV tables byte for byte.
  - (c) E07 perf-mode steps/s reproduce within ±3%.
  - Falsified by any mismatch; each mismatch is reported with its cause.

## 04 Experimental setup
- **GPU exact model:** NVIDIA RTX PRO 4500 Blackwell, 32,623 MiB, compute capability 12.0 (checked 2026-12-09; [profiling/toolchain_check_2026-12-09.md](profiling/toolchain_check_2026-12-09.md))
- **CUDA toolkit and driver:** nvcc 12.8 (V12.8.93), driver 595.112.07, Nsight Systems 2025.6.3, Nsight Compute 2025.1.1, compute-sanitizer 2025.1.0. Raw output: [profiling/environment_2026-12-09.txt](profiling/environment_2026-12-09.txt). Re-run `bash profiling/collect_environment.sh` at each benchmark session.
- **Build target:** `make ARCH=sm_120` (the Makefile default `sm_89` does not match this GPU). Native `sm_120` compilation was verified with a smoke-test kernel.
- **Kernel under test:** naive FP32 CUDA, one thread per i, with a global-memory j loop (`gravity_naive` in `src/nbody.cu`).
- **CPU reference:** FP64 accumulation, used for force checks and an optional scalar reference timing (not a competitive CPU baseline).
- **GPU integration check:** FP32 CUDA two-body leapfrog energy drift.
- **Seeds:** 42; deterministic `std::mt19937` position generation.
- **N sweep:** 256, 1,024, 4,096, 16,384, 32,768. N = 100,000 only after examining the baseline.
- **Softening:** ε = 0.02, dimensionless units.
- **Benchmark protocol:** 3 warm-ups and 20 timed kernel-only repeats, timed with CUDA events. Report the median with p10 and p90. Timings exclude host↔device copies, allocation, initialization and CSV output.
- **Main metric:** N(N−1) / kernel seconds (ordered interactions per second).
- **Error metrics:** relative L2 error of GPU vs CPU accelerations, and normalized net force (momentum symmetry).
- **Controlled conditions:** no other GPU processes; record clocks and thermals.
- **Known starter caveat:** the simulate mode prints "cold uniform sphere", but positions are sampled in a cube. The code is unchanged; this notebook describes the cube.

### Stage E00 protocol (run 2026-12-09; supersedes the starter protocol above for E00)
- **Harness:** `src/e00_baseline.cu` (new). The GPU kernel is the starter's `gravity_naive`, copied verbatim; `src/nbody.cu` and `Makefile` stay unchanged. Build: `make -f e00.mk` (`-gencode arch=compute_120,code=[sm_120,compute_120]`, `-O3`, host `-O3 -march=native -fopenmp`, no `--use_fast_math`).
- **Implementations:** CPU FP64 (scalar, and an OpenMP variant used only to generate references at large N, which is bitwise-identical to scalar at N = 2,048); CPU FP32 scalar; CPU FP32 OpenMP + `omp simd` (structure-of-arrays, 13 threads, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`); GPU naive FP32, block 256.
- **Work unit:** one force evaluation on a fixed snapshot (seed 42, ε = 0.02). No time integration.
- **N sweep:** 256, 512, 1,024, 2,048, 4,096, 8,192, 16,384, 32,768, 65,536, 100,000. The single-thread CPU references are skipped above N = 16,384 (recorded in `results/e00/skipped.csv`).
- **Timing:** GPU uses 5 warm-ups and 30 repeats with CUDA events. Kernel-only time brackets the launch. End-to-end time is pinned H2D copy + kernel + D2H copy on the default stream (allocation and host initialization excluded). CPU uses 1 warm-up and 3–7 repeats with `steady_clock`. Reported statistics: median, p05, p95, min, max; all samples are stored.
- **Telemetry:** `nvidia-smi` every 100 ms (SM/memory clock, temperature, power, pstate, utilization, clock-event reasons).
- **Execution location:** the `/workspace` volume (geesefs FUSE) does not allow executing binaries or `chmod`. Code is therefore built and run from a copy on container disk (`/root/cosmos-exp03-exec`), and every result is written directly to `/workspace/cosmos-exp03/results/e00` (`E00_RESULTS`).

### Stage E01 protocol (run 2026-12-09/10)
- **Harness:** `src/e01_tiled.cu`, derived from `src/e00_baseline.cu` (unchanged). Build: `make -f e01.mk`, with the same nvcc and host flags as `e00.mk`.
- **Kernels:**
  - `gravity_naive`: its SASS is identical to the E00 build.
  - `gravity_tiled`: tile = block size. Each thread loads one float4 per tile, coalesced, into dynamic shared memory (16·B bytes). There are two `__syncthreads()` per tile. Threads with i ≥ N load and synchronize but do not accumulate or store, and the last tile is bounded by `min(B, N − base)`.
  - Both kernels share the same force expression and j order.
- **Configurations:** naive and tiled × B ∈ {64, 128, 256}.
- **Timing:** the six configurations are interleaved in one process at each N. Each gets 5 warm-ups and 30 kernel-only rounds, then 30 end-to-end rounds. Round r launches all six, starting at configuration r mod 6. A full replicate sweep was run afterwards (`results/e01/replicate/`).
- **Unchanged from E00:** inputs, N sweep, ε, FP32 and the statistics. CPU timings were not re-measured; the CPU code is unchanged and its E00 timings stand.
- **Telemetry:** nvidia-smi at 100 ms. All six configurations share each telemetry window by construction.

### Stage E02 protocol (run 2026-12-10)
- **Harness:** `src/e02_selfcheck.cu`, derived from `src/e01_tiled.cu` (unchanged). Build: `make -f e02.mk`, with flags identical to E00/E01.
- **Kernels:**
  - A = `gravity_naive` and C = `gravity_tiled`, copied unchanged.
  - B and D are the same sources with the single line `if (i == j) continue;` removed.
  - In D, partial tiles keep the `min(B, N − base)` bound, so unwritten (stale) shared-memory slots are never read.
- **Configurations:** 4 kernels × block size {64, 128, 256} = 12, interleaved and rotated at every N.
- **Timing:** 5 warm-ups and 30 kernel-only rounds, then 30 end-to-end rounds.
  - Three complete sweep repeats (`rep1`–`rep3`), each started after a 10 s heat soak at N = 100,000 (`soak_log.txt`).
  - In every repeat the N = 65,536 and 100,000 windows ran at the 200 W limit (clock-event reason 0x4, SM clock 2,460–2,560 MHz median).
- **Throughput metric:** useful interactions N(N−1) for all variants. Executed interactions (N² for B and D) are reported alongside.
- **Correctness:**
  - all E00 checks for each of the 12 configurations;
  - partial tiles (N = 1 … 1,025);
  - coincident particles: 256 points each duplicated; 64 particles at one point; 2 particles at one point;
  - an FP64 error sweep;
  - bitwise comparisons classified as identical / signed-zero-only / substantive / non-finite.
- **Sanitizer:** compute-sanitizer racecheck, synccheck, memcheck and initcheck on all 12 configurations at N = 257 and 1,000.

### Stage E03 protocol (run 2026-12-10)
- **Harness:** `src/e03_microbench.cu` (new; the N-body kernels are not modified). Build: `make -f e03.mk`, with the E00 flags (no fast math, no FTZ). ptxas: 10–38 registers per kernel, no spills.
- **Timing:** each sample is a dependent chain of L = 2,048–4,096 loads, timed with `clock64` (SM cycles) and `%globaltimer` (ns). Samples per launch: 15–31; launches per configuration: 3 (7 for the stream). The whole suite was repeated 3 times (`rep1`–`rep3`).
- **Elimination and reordering:** loads and clock reads are inline-PTX `asm volatile` with `"memory"` clobbers; the final pointer goes to a sink.
  - SASS check (`benchmarks/e03_analyze.py`): in all 20 timed loops, every load's address register is the destination of the load K positions earlier (K = 1 except the ILP kernels).
  - Two build problems were found this way and fixed before the run: ptxas narrowed the unused-component `ld.shared.v4` / `ld.global.nc.v4` to LDS.32 / LDG.64, so the other components are now XOR-ed into a sink off the chain; and the stream loop's MOV+branch overhead per load was removed by unrolling 4×.
- **Controls:** back-to-back `clock64` (median 12 cycles; ≤ 15 cycles per sample of ≥ 2,048 loads), and dependent IADD.64, FADD, FMUL, FFMA and rsqrt chains.
- **Working-set control:**
  - Random chase: one node per 128 B line, a single random cycle (Sattolo), built on the device from host-computed offsets.
  - Before *every* chase, ILP and TLP launch, a 256 MiB stream-read (4× L2) flushes L2, so one launch cannot leave hits for the next. This was added after a smoke test showed the `nc` launch at 256 MiB inheriting L2 lines from the preceding `default` launch (450 vs 800 cycles).
  - Working sets ≤ 128 MiB are warmed by one full traversal (the steady state of a cyclic walk). Larger ones are warmed by 16,384 loads, and every launch starts at a fresh position of the cycle.
- **Patterns:** random lines; sequential lines (128 B stride); page64k / page2m (one line per 64 KiB / 2 MiB region at a random 128 B-aligned offset, random order) to separate page footprint from data footprint.
- **Cache operators:** PTX `ld.global` default, `.ca`, `.cg`, `.cs`, `.lu`, `.cv` and `.nc` at 16 KiB, 256 KiB, 4 MiB, 32 MiB and 256 MiB; the SASS mapping is recorded.
- **ILP:** K ∈ {1, 2, 4, 8} independent chains in one thread (starts spaced N/K along the cycle), for shared 16 KiB and global 16 KiB, 4 MiB and 256 MiB.
- **TLP:** one block of W ∈ {1, …, 32} warps on one SM, one chain per warp, all lanes on one address; `__syncthreads` before each sample; aggregate warp-loads per cycle = W·L / (last end − first start).
- **N-body-like stream:** a float4 array with N ∈ {1,024, 8,192, 16,384, 100,000} whose `.x/.y` hold the address of element i + s, loaded by one warp with `ld.global.nc.v4` (= LDG.E.128.CONSTANT, the naive kernel's load), all lanes on one address. s = 1 (16 B steps, the naive j-loop) or 8 (one load per line). Passes 1 and 2 are timed separately; conditions `after_flush` and `back_to_back`.
- **Clock and power:** clocks were not locked (no `nvidia-smi -lgc` on a shared pod). One block on one SM stays at boost: the clock derived from clock64/globaltimer is 2,842 MHz median (p05 2,838, p95 2,857), at 7–51 W, 29–38 °C and no clock-event reason. The N-body runs at large N were power-capped at about 2.47–2.6 GHz, so E03 cycle counts are converted to ns before any comparison with E02.
- **Sanitizer:** memcheck on the shared, sweep and stream modes, and racecheck on TLP: all exit 0.
- Nsight Compute is still unavailable (`ERR_NVGPUCTRPERM`), so no hit-rate counter backs any cache label.

### Stage E04 protocol (run 2026-12-11)
- **Harness:** `src/e04_ftz.cu`, derived from `src/e02_selfcheck.cu` (unchanged). The kernels live in `src/e04_kernels.cuh`, whose bodies are copied byte-for-byte from E02's check-free naive and tiled kernels. The header is compiled twice:
  - `src/e04_kernels_default.cu`, with exactly the E02 flags (no `-ftz` flag, i.e. FTZ off);
  - `src/e04_kernels_ftz.cu`, with the same flags plus `-ftz=true`.
  - No `--use_fast_math`, and `-prec-div`/`-prec-sqrt` stay at their defaults. Build: `make -f e04.mk`.
- **Control check:** the default build's SASS of both kernels is instruction-for-instruction identical to E02's. Its kernel times match E02's within 1.3% (largest gap: tiled, B = 128, N = 100,000).
- **Configurations:** A naive_nc, B naive_nc_ftz, C tiled_nc, D tiled_nc_ftz, each at block size {64, 128, 256} = 12 configurations. Same N sweep (256–100,000), interleaving, rotation, warm-ups (5), repeats (30) and 3 sweep repeats after 10 s heat soaks as E02.
- **Sustained windows** (new): after each sweep repeat, every configuration runs alone for 3 s at N = 100,000 and at N = 16,384, with the order rotated per repeat. 100 ms telemetry (from 0.3 s into each window) then attributes power and SM clock to one configuration.
- **Correctness:**
  - all E02 checks (analytic cases, partial tiles N = 1–1,025, coincident particles, FP64 sweep) and bitwise classification of the four pairs B–A, D–C, C–A and D–B;
  - separately, 10 *diagnostic* workloads that place subnormal values where FTZ acts: far pairs at r = 10¹²–10¹⁶, subnormal coordinate offsets, subnormal masses, offsets of 10⁻²⁰ and 10⁻³⁰, and near-coincident particles one ulp apart. They are compared with FP64 and bitwise between modes.
- **Sanitizer:** racecheck, synccheck, memcheck and initcheck on all 12 configurations at N = 257 and 1,000, plus memcheck on the diagnostics.
- **Run incident:** the first launch stopped after the repeat-1 sweep. The config-rotation helper set `IFS=,` around a `seq` loop, and `set -e` aborted the script; the log is kept as `results/e04_run_console_part1_stopped_at_rotate.txt`. The script was fixed and resumed with `START_REP=1 SKIP_SETUP=1 SKIP_SWEEP_REP=1 TEL=telemetry_part2.csv`, which ran a new soak, then the repeat-1 sustained windows and repeats 2–3 (`results/e04_run_console_part2.txt`). The repeat-1 sweep data come from the first launch; all three repeats agree within the ranges shown.

### Stage E05 protocol (run 2026-12-11)
- **Kernels:** `src/e05_kernels.cu`, one translation unit compiled with the E04 FTZ flags (E04 flags + `-ftz=true`, nothing else). It holds the template kernels `tiled_acc<K, U>` and `naive_acc<K, U>` and, as baselines, the E04 kernels included unchanged from `src/e04_kernels.cuh` (`t_e04` = E04 D, `n_e04` = E04 B). The interaction body is the E04 body token for token.
  - The outer loop is `#pragma unroll 1` and the U-interaction body is fully unrolled, so U, not the compiler, sets the unroll.
  - Interaction j goes into accumulator j mod K. An unrolled, guarded remainder handles partial tiles. A balanced pairwise tree combines the K partial sums.
- **Configurations:** 17 kernels × B ∈ {64, 128, 256} = 51:
  - tiled `t_e04`, `t_k1u{1,2,4,8,16}`, `t_k{2,4,8,16}u16`, `t_k{2,4,8}u{2,4,8}`;
  - naive `n_e04`, `n_k1u16`, `n_k4u16`, `n_k16u16`.
- **Harness:** `src/e05_acc.cu`, assembled from `src/e04_ftz.cu` (unchanged); the shared helpers are copied verbatim. Build: `make -f e05.mk`.
- **Benchmark protocol (E04's):** all 51 configurations interleaved and rotated per N (256–100,000), 5 warm-ups and 30 timed launches, 3 sweep repeats each after a 10 s heat soak. Sustained 3 s windows at N = 100,000 and 16,384 for a 10-configuration subset at B = 256.
- **Static checks before the run:**
  - SASS accumulation chains, by def-use on the FFMA addend;
  - LDL/STL count and ptxas spill bytes;
  - registers;
  - identity of the rebuilt E04 kernels with E04's FTZ build.
- **Correctness:**
  - E00 analytic checks × 51 configurations;
  - partial tiles and unroll remainders (N = 1, 2, 3, 15, 17, 31, …, 1,025) and coincident particles;
  - within-K bitwise groups on every input (H0);
  - two new reference checks: the condition-tracking FP64 reference equals `cpu_fp64` bitwise, and the CPU K-lane emulation at K = 1 equals the sequential CPU FP32 bitwise;
  - FP64 sweep with rel L2, max abs, per-particle distributions, the condition-normalized error |Δa|/Σ|terms| and the net force ratio. CPU diagnostics: the E01 eight-lane sum, a new K-lane emulation with the GPU's tree (K = 1–16, N ≤ 16,384) and OpenMP SIMD.
- **Challenge inputs:**
  - a 16³ lattice (point-symmetric);
  - a Fibonacci shell with light interior test particles (shell-theorem cancellation);
  - a Plummer sphere;
  - two Plummer clusters at x = ±8;
  - an inversion-symmetric uniform cloud.
- **Sanitizer:** racecheck, synccheck, memcheck and initcheck on all 51 configurations at N = 257 and 1,000, plus memcheck on the challenge inputs.
- **Nsight Compute:** still blocked (ERR_NVGPUCTRPERM; not bypassed). The run completed in one launch, without incident.

### Stage E06 protocol (run 2026-12-11)
- **Kernels:** `src/e06_kernels.cu` (compiled with `-ftz=true` and the E05 flags; nothing else) holds `coop_naive<P>` and `coop_tiled<P>` for P ∈ {1, 2, 4, 8, 16, 32}, unroll U = 4.
  - The controls come from `src/e05_kernels.cu`, unchanged and compiled into the same binary with the same flags: E04 `t_e04`/`n_e04` and E05 `t_k8u16` at every B, plus `t_k2u16`, `t_k4u16` and `t_k16u16` at B = 256 (the E05 Pareto points and H0 partners).
  - Build: `make -f e06.mk`.
- **Reduction:** `__shfl_xor_sync(0xffffffff, v, o, P)` for o = 1, 2, …, P/2; lane 0 of each group writes. Safety argument:
  - P divides 32 and B is a multiple of 32, so groups never span warps and warps are complete;
  - no thread returns early (out-of-range targets contribute zeros), so the full mask is always valid;
  - width P confines each exchange to the group.
- **Harness:** `src/e06_acc.cu`, derived from `src/e05_acc.cu` (unchanged), with grid = ⌈N·P/B⌉, effective K = P for the bitwise groups, and the CPU K-lane emulation extended to 32 lanes.
- **Configurations:** 36 cooperative + 12 controls = 48, interleaved and rotated per N (256–100,000); 5 warm-ups and 30 timed launches; 3 repeats, each after a 10 s heat soak.
- **Sustained 3 s windows:** 9 configurations at B = 256, at N = 100,000, 16,384 and 2,048.
- **Correctness:**
  - E00 analytic checks × 48 configurations;
  - partial groups, warps, tiles and remainders (N = 1, 2, 3, 15, 17, 31, 33, …, 1,025) and coincident particles;
  - within-K bitwise groups;
  - FP64 sweep with rel L2, max abs, worst particle, condition-normalized error and net force;
  - the E05 challenge inputs (symmetric lattice, shell + interior, Plummer, two clusters, inversion cloud).
- **Sanitizer:** racecheck, **synccheck**, memcheck and initcheck on all 48 configurations at N = 257 and 1,000; memcheck on the challenge inputs.
- **Nsight Compute:** blocked (not bypassed). The run completed in one launch, without incident.

### Stage E07 protocol (run 2026-12-11)
- **Code:**
  - `src/e07_sim.cu`: integrator, FP64 diagnostics, CPU FP64 reference, workloads, sweep, perf and check modes.
  - `src/e07_e00k.cu`: wrapper for the E00 kernel. `e07.mk` extracts that kernel verbatim from `src/e00_baseline.cu`, and `results/e07/compiler/e00_kernel_extract_check.txt` confirms it is identical to `src/nbody.cu`'s copy.
  - The other force kernels are linked from their unchanged sources: `src/e05_kernels.cu` (FTZ), `src/e04_kernels_default.cu` (FTZ off) and `src/e06_kernels.cu` (FTZ). Each is compiled with the flags of the stage that validated it. The harness is compiled without FTZ.
  - Block size 256 for every kernel. ε = 0.02: float ε² in the FP32 kernels, (double)0.02f² in FP64, as in E00.
- **Integrator:** KDK leapfrog with one force evaluation per step and three launches (kick + drift, force, kick). The FP32 update arithmetic is that of `kick_drift`/`finish_kick` in `src/nbody.cu`. The state stays on the GPU; it is copied to the host only for diagnostics (exact float→double) and snapshots.
- **Diagnostics:** GPU FP64 tiled kernel computing acceleration and potential (self term excluded), plus host reductions in long double:
  - E, T, W and the virial ratio 2T/|W|;
  - P, L and centre of mass; Lagrangian radii (1–90%) and a 32-bin radial mass profile about the centre of mass;
  - force rel L2 / maximum relative error / net-force ratio of the FP32 kernel at the positions it last read;
  - maximum radius and subnormal count (FTZ domain);
  - FNV-1a hash of the state bits (bitwise trajectory comparison).
- **Initial conditions** (seeded `mt19937_64`, generated in double, then rounded to float; every configuration starts from the same bits):
  - **A. Circular two-body orbit:** m = ½ + ½ at (∓0.5, 0, 0), v = ±½ω ŷ, ω = (1 + ε²)^(−3/4), T = 2π/ω = 6.2851.
  - **B(i). Figure-eight:** Chenciner–Montgomery initial conditions as tabulated by Simó (x₁ = −x₂ = (0.97000436, −0.24308753), v₃ = (−0.93240737, −0.86473146), v₁ = v₂ = −v₃/2, m = 1 each, T = 6.32591398). Softening ε = 0.02 perturbs the unsoftened orbit, so the reference is the softened CPU FP64 run, not the analytic orbit.
  - **B(ii)/D. Plummer sphere:**
    - Aarseth, Hénon & Wielen (1974) sampling: radius from the inverse mass profile, with the mass fraction cut at 0.999 (r ≤ 22.8); speed by rejection from q²(1 − q²)^(7/2); isotropic directions.
    - Hénon units: G = M = 1, scale a = 3π/16, so E = −¼ for the unsoftened model. Centre-of-mass frame, m = 1/N.
    - Assumption: the isotropic Plummer distribution function is an equilibrium of the *unsoftened* potential. With ε/a = 0.034 the softened model is close to, but not exactly, in equilibrium.
  - **C. Cold collapse:** uniform sphere R = 1 (rejection from the cube), M = 1, at rest, centre of mass shifted to the origin; t_ff = π/(2√2) = 1.111. This is not the cube of the earlier force benchmarks.
- **Runs:**
  - A: 11 GPU configurations (5 FP32 kernels × 2 state precisions + f64) plus CPU FP64; 7 dt from T/32 to T/2048; 100 orbits; diagnostics every T/16.
  - B(i): same configurations; dt from T/125 to T/2000; 10 periods; diagnostics every T/20.
  - B(ii): Plummer N = 1,024, seed 1, dt = 0.005, t = 4, diagnostics every 0.05, compared at every diagnostic with the CPU FP64 run.
  - Decomposition at N = 16,384, seeds 1–3:
    - FP32 state: `e04`, `e04d`, `k8`, `p32`. FP64 state: `e04`, `k8`, `p32` and `f64`.
    - Plummer: dt 0.02 → 0.0025, t = 10, diagnostics every 0.2.
    - Collapse: dt 0.004 → 0.0005, t = 4, diagnostics every 0.1.
  - Demonstrations at N = 100,000, seed 1, FP32 state, 5 kernels:
    - collapse: dt 0.002 and 0.001, t = 4, diagnostics every 0.1;
    - Plummer: dt 0.01 and 0.005, t = 10, diagnostics every 0.25;
    - snapshots from `e04`: collapse every 0.02 (201 frames), Plummer every 0.1 (101 frames).
- **Performance (perf mode, no diagnostics in the timed loops):**
  - Plummer initial conditions (seed 1), FP32 state, dt = 0.005.
  - N = 1,024 (5,000 steps), 16,384 (2,000 steps) and 100,000 (300 steps).
  - Kernels interleaved and rotated per repeat; 3 repeats, each after a 10 s soak.
  - Per configuration:
    - the S-step loop (events at the ends only) and end-to-end wall time (upload + initial force + loop + download);
    - phase times from a separate pass with events between launches;
    - FP64 diagnostic cost, snapshot write cost and the device-memory delta.
  - Plus Nsight Systems on one perf pass, and 100 ms telemetry throughout.
- **Correctness:**
  - Check mode: GPU FP64 vs CPU FP64 force, potential and one step; every FP32 kernel vs CPU FP64, for N = 1, 2, 3, 257, 1,000, 1,024 and 4,096.
  - compute-sanitizer racecheck, synccheck, memcheck and initcheck on a short run of every kernel, both state precisions, diagnostics and snapshots; memcheck on check mode.
- **Rendering:** `benchmarks/e07_render.py`, run on the pod (numpy, Pillow, ffmpeg). Each frame is a 2-D histogram of the projected snapshot positions with one log normalisation for the whole sequence. The full 1.2 MB snapshots (346 MB) stay on the pod, with SHA-256 hashes in `results/e07/snapshots_sha256.txt`. A 10,000-particle subsample of every 10th frame is in `results/e07/render/snapshots_sub/`.
- **Raw-file size:** `sweep_twobody.jsonl` (97 MB) is stored gzip-compressed (losslessly; md5 verified). The analyzer reads either form.
- **Nsight Compute:** blocked (`ERR_NVGPUCTRPERM`, not bypassed). One launch; no incident.

### Stage E08 protocol (run 2026-12-11/12)
- **External sample, unmodified:**
  - `benchmarks/e08_external.sh build` clones `NVIDIA/cuda-samples`, checks out `0ec046d` (0 modified files) and records the file hashes (`results/e08/external/provenance.txt`).
  - It fetches the GL/GLUT/GLEW development packages with `apt-get download` and unpacks them into a private directory with `dpkg -x`; nothing is installed system-wide. The package list is in `private_packages.txt`.
  - It builds `cpp/5_Domain_Specific/nbody` with the sample's own CMake (`-DCMAKE_CUDA_ARCHITECTURES=120`, legacy GL library). The full compile line is in `make_verbose.txt`, and the SASS of its object is `original_bodysystemcuda.sass`.
  - `e08_external.sh bench` runs `nbody -benchmark -numbodies=N -i=I` with I = clamp(4·10¹¹/N², 10, 20,000), at B = 256 and 128. It also runs `-fp64` at N = 1,024, 4,096 and 16,384.
- **Matched harness (`src/e08_compare.cu`, `src/e08_nvk.cu`, `src/e08_e00k.cu`, `e08.mk`):**
  - The NVIDIA device code is extracted verbatim from the vendored copy `external/nvidia_cuda_samples_nbody/`. Its sha256 is checked, and the extract is verified to be a contiguous substring of the original (`results/e08/compiler/nvidia_source_check.txt`).
  - The NVIDIA code is compiled with the sample's flags. It is compiled a second time with `-ftz=true` added (M6).
  - Our kernels use the E07 flags. The E07 harness (`src/e07_sim.cu`) is included unchanged by the preprocessor, so the initial conditions, the KDK kernels, the FP64 reference and the state hashes are E07's.
- **Modes:**
  - `force`: accuracy against the GPU FP64 kernel, then 5 warm-up launches and 30 timed launches per configuration, interleaved and rotated.
  - `step`: Plummer seed 1, dt = 0.005. Each round uploads the state, runs 3 warm-up steps, then times clamp(4·10¹¹/N², 20, 5,000) steps between two events; 5 rounds, interleaved and rotated.
  - `evolve`: N = 16,384, seeds 1–3. Plummer to t = 10 at dt 0.01/0.005/0.0025 (diagnostic every 0.2); collapse to t = 4 at dt 0.002/0.001/0.0005 (every 0.1). Three steppers: `kdk:t_e04:256` (the E07 code path), `kdk:nv:256` and `nvfused:256`.
  - `padcheck`.
  - `ejecta`: collapse runs with E07's `e04` path. At t = 1, 1.5, …, 4:
    - classify particles as unbound if ½|v − V_b|² + Φ_b > 0;
    - iterate this to a fixed point, with Φ_b the FP64 potential of the current bound set and V_b its mean velocity;
    - report masses, momenta, the bound-set virial ratio and the density centre (shrinking spheres on the bound set), plus the velocity of the core, defined as the 10% of the bound mass nearest that centre.
    - State hashes are recorded every 0.1 for comparison with E07.
- **Momentum source:** the unchanged E07 binary re-runs the N = 100,000 Plummer (dt = 0.005) and collapse (dt = 0.002) demonstrations of `e04`/`k8`/`p32` with FP64 state.
- **Run:**
  - `benchmarks/e08_run.sh` does a 10 s heat soak before each of 3 repeats, with configuration order rotated by 5 per repeat and telemetry every 100 ms.
  - Compute-sanitizer (memcheck, racecheck, synccheck, initcheck) runs on the force and step modes at N = 1,000; N = 1,000 is not a multiple of any block size, so the padding path is exercised.
  - One `ncu` attempt records that counters are still blocked.
- **Follow-up, not pre-registered:** `benchmarks/e08_window.sh` compares the sample and the harness at N = 100,000 with equal 10- and 100-step timed windows (H0(b) failed narrowly).
- **Reproducibility:**
  - `benchmarks/e08_repro.sh` copies the sources into a fresh directory, rebuilds with `make -f e07.mk` and re-runs the E07 commands for check mode, the Plummer N = 1,024 sweep, the seed-1 collapse decomposition, the N = 100,000 `e04` collapse with snapshots, and one perf repeat. It then compares hashes and numbers with the stored `results/e07/`.
  - All stage analyzers are re-run locally on a copy of `results/`. The renders are regenerated on the pod from the stored snapshots.
  - `benchmarks/e08_archive.sh` copies the full snapshots and every Nsight Systems report to local storage outside the repository and verifies them against the pod's hashes.
- **Literature check:** GPU Gems 3 Ch. 31 (shipped in the sample's `doc/`) and the sources listed under "Prior work" in §05 Stage E08 were read before any novelty wording was written.

## 05 Baseline results
### Stage E00 (2026-12-09): naive baseline, one force evaluation
Raw files: [results/e00/](results/e00/). All tables are generated from them by `benchmarks/e00_analyze.py` into [results/e00/summary.md](results/e00/summary.md), which also holds the full per-N tables (p05, H2D/D2H split, every correctness check, per-particle error percentiles). The numbers below are copied from that summary.

**Harness defect, found and fixed during the run.** The primary run wrote Unix timestamps with 9 significant digits (10 s resolution), so its telemetry cannot be aligned to individual N. The fix (`jtime()`, millisecond resolution) changed no kernel code: the rebuilt SASS is instruction-for-instruction identical. A replicate GPU sweep with the same protocol was then run (`benchmarks/e00_replicate_gpu.sh`, raw files in `results/e00/replicate_gpu/`), plus one sustained 300-repeat window at N = 100,000. The primary-run timings stay the reference numbers; the replicate is used for telemetry and run-to-run variation.

**GPU naive FP32** (block 256; median of 30; spread = (p95 − p05) / median):

| N | kernel ms | spread | end-to-end ms | e2e / kernel | G interactions/s | replicate | Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.0100 | 12.3% | 0.0215 | 2.15× | 6.53 | 6.03 | −7.7% |
| 512 | 0.0243 | 12.9% | 0.0340 | 1.40× | 10.8 | 11.3 | +5.2% |
| 1,024 | 0.0504 | 6.6% | 0.0583 | 1.16× | 20.8 | 21.1 | +1.4% |
| 2,048 | 0.103 | 4.7% | 0.110 | 1.07× | 40.7 | 40.7 | 0.0% |
| 4,096 | 0.212 | 1.4% | 0.221 | 1.04× | 79.3 | 79.3 | +0.1% |
| 8,192 | 0.430 | 0.7% | 0.445 | 1.03× | 156 | 156 | 0.0% |
| 16,384 | 0.863 | 0.9% | 0.887 | 1.03× | 311 | 311 | 0.0% |
| 32,768 | 1.78 | 0.6% | 1.83 | 1.03× | 603 | 603 | 0.0% |
| 65,536 | 5.03 | 3.7% | 5.23 | 1.04× | 853 | 851 | −0.3% |
| 100,000 | 11.87 | 2.3% | 12.03 | 1.01× | 843 | 842 | 0.0% |

Sustained N = 100,000 (300 repeats): kernel median 12.00 ms, **834 G interactions/s**, with board power at the 200 W limit (see §06).

**CPU references** (median ms; G interactions/s in brackets):

| N | FP64 scalar, 1 thread | FP32 scalar, 1 thread | FP32 OpenMP + SIMD, 13 threads |
|---:|---:|---:|---:|
| 256 | 0.263 (0.25) | 0.194 (0.34) | 0.0099 (6.6) |
| 1,024 | 4.17 (0.25) | 3.12 (0.34) | 0.0417 (25.1) |
| 2,048 | 16.6 (0.25) | 12.5 (0.34) | 0.257 (16.3) |
| 4,096 | 66.5 (0.25) | 50.3 (0.33) | 0.841 (20.0) |
| 16,384 | 1,068 (0.25) | 799 (0.34) | 7.28 (36.9) |
| 32,768 | skipped | skipped | 30.8 (34.9) |
| 65,536 | skipped | skipped | 123 (34.9) |
| 100,000 | skipped | skipped | 285 (35.1) |

**Speedup of the GPU kernel** (ratio of medians): vs OpenMP FP32 it is 1.0× at N = 256, 0.8× at 1,024, 8.4× at 16,384, 17.3× at 32,768, 24.5× at 65,536 and 24.0× at 100,000. Measured end-to-end instead, the figures are 0.5×, 0.7×, 8.2×, 16.8×, 23.5× and 23.7×. Against FP64 scalar, the kernel speedup is 1,238× at N = 16,384.

**Correctness.**
- 24/24 analytic and symmetry checks pass: the two-body closed form and third law, the cube8 and octahedron6 symmetric configurations, the inversion-symmetric 1,024-particle cloud, and FP64 parallel = scalar bitwise.
- The starter's own `--mode test` also passes on sm_120 (`results/e00/starter_make_test.txt`).
- compute-sanitizer memcheck, initcheck, racecheck and synccheck all exit 0 on the correctness run at N = 256 and 1,024.

| N | GPU rel L2 vs FP64 | GPU max abs | GPU per-particle rel p99 / max | CPU FP32 OpenMP rel L2 |
|---:|---:|---:|---:|---:|
| 256 | 2.51e-7 | 6.82e-7 | 5.83e-7 / 8.34e-7 | 1.24e-7 |
| 1,024 | 4.59e-7 | 8.87e-7 | 1.09e-6 / 1.45e-6 | 1.12e-7 |
| 4,096 | 9.36e-7 | 2.01e-6 | 2.15e-6 / 4.93e-6 | 1.52e-7 |
| 16,384 | 1.88e-6 | 4.77e-6 | 4.38e-6 / 7.36e-6 | 2.51e-7 |
| 65,536 | 3.71e-6 | 7.97e-6 | 8.57e-6 / 1.56e-5 | 4.75e-7 |
| 100,000 | 4.59e-6 | 1.10e-5 | 1.06e-5 / 1.75e-5 | 5.83e-7 |

GPU and CPU FP32 scalar errors match to about 1% at every N where both run (`summary.md`).

**Kernel resources:**
- 40 registers/thread, 0 B stack/spill/local, 0 B shared memory, constant bank 920 B;
- 6 blocks/SM at block 256, so theoretical occupancy is 1.00 (1,536/1,536 threads);
- every grid is smaller than one resident wave of 492 blocks: from 0.002 of it at N = 256 to 0.795 at N = 100,000;
- device allocation 2 × 16 B × N (3.1 MiB at N = 100,000).

### Hypothesis evaluation (H1–H5, as pre-registered above)
- **H1: not falsified by its stated criteria, but its prose prediction failed.**
  - The criteria did not trigger: 603 at N = 32,768 is not within 5% of 843, and 311 at N = 16,384 is not above 0.8 × 843.
  - However, throughput plateaued between N = 65,536 and 100,000 (853 → 843, a 1.2% drop; replicate 851 → 842), contrary to "will not plateau before N = 100,000".
  - The criteria were too weak: they did not test the 65,536 point. This is recorded as written, not re-scored.
- **H2: not falsified, but only a weak indirect test.**
  - With K = 19.25 SASS instructions per interaction, the issue-bound ceiling is 1,353 G interactions/s at the sustained 2,482 MHz. The sustained run reaches 61.6% of it.
  - In the 30-repeat window (median clock 2,850 MHz) the ceiling is 1,554 and the measured rate is 54.2% of it. Both exceed the 40% bar.
  - No hardware counters were available, so "issue-bound" is not confirmed. §06 shows the kernel is latency-bound at small N.
- **H3: supported.** GPU / OpenMP = 17.3×, 24.5× and 24.0× at N = 32,768, 65,536 and 100,000; end-to-end 16.8×, 23.5× and 23.7×. All are at least 10×.
- **H4: supported.**
  - Maximum GPU relative L2 is 4.59e-6 at N = 100,000, about 22× below the 1e-4 bound.
  - The maximum per-particle relative error rises monotonically with N, from 8.3e-7 to 1.75e-5.
- **H5: falsified, first bound.**
  - End-to-end / kernel is 2.15× at N = 256 but only 1.40× at 512 and 1.16× at 1,024. The ">2× at N ≤ 1,024" prediction holds only at N = 256.
  - The second bound holds: 1.03×, 1.04× and 1.01× at N ≥ 32,768.
  - Measured: the pinned copies at N ≤ 1,024 take 2–8 µs each.

### Initial observations (measured facts)
1. **The kernel time is linear in N, not quadratic, up to N = 32,768.** Time per j-iteration of one thread stays between 48 and 54 ns from N = 1,024 to 32,768 (replicate), and throughput doubles with every doubling of N. In this range each SM holds at most 1–2 blocks, so at most 2–4 warps per sub-partition.
2. **Throughput stops rising between N = 65,536 and 100,000** even though N = 100,000 adds blocks (391 vs 256): the time per j-iteration rises from 77 to 119 ns.
3. **The sustained run is power-limited.** In the 300-repeat window, board power sits at 200 W (the limit), the SM clock falls to a median of 2,482 MHz (from about 2,850 MHz in short windows), and nvidia-smi reports clock-event reason `0x4` (software power cap). Kernel time rises by 1.0%.
4. **At small N the GPU is not faster than 13 CPU threads.** At N ≤ 1,024 the kernel matches OpenMP (1.0×, 1.0×, 0.8×), and end-to-end the GPU is slower (0.5–0.7×). At N = 256 one block runs on one of 82 SMs.
5. **The CPU OpenMP FP32 kernel is about 8× more accurate than the GPU and the scalar FP32 CPU code** (rel L2 5.8e-7 vs 4.6e-6 at N = 100,000). The GPU and scalar CPU, which sum j in the same sequential order, agree with each other within about 1%.
6. **OpenMP throughput dips at N = 2,048** (16.3 vs 25.1 G interactions/s at N = 1,024), with a wide p95 (0.318 vs 0.257 ms median). This is unexplained and not investigated.
7. **Run-to-run variation:** at N ≥ 2,048 the primary and replicate runs agree within 0.3%; at N ≤ 512 they differ by 5–8%, and the spread within a run there is about 12%.

### Stage E01 (2026-12-09/10): shared-memory tiling vs naive controls
> **Superseded in part by E02 (2026-12-10).** E01's negative result holds for the kernel as written. E02 shows the slowdown came from the per-interaction `i == j` check: without it, the tiled kernel is 1.09–3.1× *faster* than the matching naive kernel (see Stage E02 below). The E01 text is kept unchanged as the record of that stage.

Raw files: [results/e01/](results/e01/). Full tables: [results/e01/summary.md](results/e01/summary.md), generated by `benchmarks/e01_analyze.py`.

**Correctness:**
- **Checks:** 246/246 pass. These are every E00 analytic and symmetry check for each of the 6 configurations, plus partial-block and partial-tile inputs at N ∈ {1, 2, 3, 31, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000, 1023, 1025}, against the exact long-double sum. The worst error is 1.05e-6, against a tolerance of 1e-5.
- **Bitwise identity:** the tiled output is identical to the naive output at the same N, for every B and every N in the sweep and the partial-tile set. There are 0 differing floats, so the numerical error tables equal E00's (rel L2 4.59e-6 at N = 100,000).
- **compute-sanitizer** on all six configurations at N = 257 and 1,000, which are partial tiles for every B: racecheck reports 0 hazards, and synccheck, memcheck and initcheck report 0 errors.
  - The first attempt failed with exit 127 because `compute-sanitizer` was not on the detached shell's PATH (`results/e01/sanitizer_summary_attempt1_path_error.txt`). After a PATH fix it was re-run with identical commands.

**Speedup of tiled over naive at the same block size** (median naive / median tiled; > 1 means tiled is faster). The replicate is in brackets.

| N | B = 64 | B = 128 | B = 256 | best tiled vs best naive |
|---:|---:|---:|---:|---:|
| 256 | 0.879 (0.879) | 0.759 (0.760) | 0.638 (0.636) | 0.638 |
| 1,024 | 0.892 (0.893) | 0.926 (0.926) | 0.860 (0.859) | 0.890 |
| 4,096 | 0.899 (0.900) | 0.953 (0.954) | 0.962 (0.954) | 0.925 |
| 16,384 | 0.930 (0.928) | 0.948 (0.950) | 0.986 (0.988) | 0.969 |
| 32,768 | 0.876 (0.875) | 0.889 (0.890) | 0.905 (0.905) | 0.895 |
| 65,536 | 0.900 (0.900) | 0.832 (0.832) | 0.826 (0.826) | 0.832 |
| 100,000 | 0.912 (0.912) | 0.928 (0.928) | 0.977 (0.976) | 0.971 |

- In all 30 (N, B) cells the tiled p05–p95 range lies entirely above the naive one, i.e. tiled is slower.
- The replicate reproduces every speedup within 0.01.

**Throughput at N = 100,000** (G interactions/s, interleaved):

| | B = 64 | B = 128 | B = 256 |
|---|---:|---:|---:|
| naive | 835 | 834 | 830 |
| tiled | 762 | 774 | 811 |

**Launch-configuration control** (naive kernel; t(naive256) / t(naive B); > 1 means the smaller block is faster):
- B = 64: 0.73× at N = 256, 1.05× at 4,096, 1.02× at 16,384, 1.01× at 100,000.
- B = 128: 1.08× at N = 65,536, reproduced to the third decimal in the replicate.

So block size alone moves the naive kernel by up to ±8% at some N, comparable to the tiling effect itself. This is why the comparison is made at matched B.

**Resources (occupancy API, ptxas):**
- naive: 40 registers; tiled: 25 registers, 1 barrier.
- 0 spills and 0 stack in both kernels.
- Tiled dynamic shared memory: 1, 2 and 4 KiB per block.
- Theoretical occupancy is 1.00 for all six configurations (24, 12 and 6 blocks/SM).
- The limiters: at B = 64 threads and the 24-blocks/SM cap; at B = 128 and 256 threads and registers for naive, threads only for tiled. Shared memory never limits.

**SASS:**
- **naive:** 19.25 instructions per interaction (E00).
- **tiled:** the main inner loop is 95 instructions per 4 interactions = **23.75 per interaction**.
  - The extra per-interaction instructions come from the `i == j` test: ISETP, BRA and a BSSY/BSYNC reconvergence pair around each interaction.
  - In the naive kernel the compiler had removed that test by splitting the loop at i.
  - The global loads (LDG.E.128) are replaced by LDS.128. Per tile there is one LDG.128, one STS.128 and two BAR.SYNC.

**Telemetry:** at N = 65,536 and 100,000 every interleaved window reaches the 200 W power limit (clock-event reason `0x4`, median SM clock 2,520–2,602 MHz). Interleaving gives all six configurations the same clock conditions.

**Consistency with E00:** E01 naive256 agrees with E00 within 0.2% for N = 2,048–16,384. It is 1.3–2.5% lower at N ≥ 32,768, because E01's longer interleaved windows run power-capped (2.5–2.6 GHz) while E00's short windows ran at about 2.85 GHz.

### Stage E01 hypothesis evaluation (criteria as pre-registered in §03)
- **H1 (tiling helps at large N): FALSIFIED.**
  - Speedup ≤ 1.00 for every B at both N = 65,536 and 100,000: 0.900/0.912 (B = 64), 0.832/0.928 (B = 128), 0.826/0.977 (B = 256).
  - Tiled is slower at every N tested, including best-vs-best.
  - The prediction of 1.1–1.5× was wrong.
- **H2 (gain grows with N): not falsified by its criterion, but moot.** The speedup at N = 100,000 exceeds the one at N = 1,024 for every B (0.912 > 0.892, 0.928 > 0.926, 0.977 > 0.860). However it is below 1 at both sizes, and it is not monotonic in N (dip at 32,768–65,536).
- **H3 (naive B = 64 ≥ 10% faster than B = 256 at N = 16,384): neither supported nor falsified.** The ratio is 1.017 (replicate 1.021), between the 1.00 and 1.10 bounds.
  - The reasoning behind H3 was flawed. Even if B = 256 uses only 64 SMs, its busiest SM holds 8 warps, the same as B = 64's busiest SM (4 blocks × 2 warps).
  - In this sub-wave regime every thread runs the full N-iteration loop, so kernel time should track the busiest SM's warp count, not the number of SMs used. The data are consistent with that reading (an inference; block placement is not observed).
- **H4 (bitwise-identical forces): supported.** 0 differing floats over all inputs.
- **H5 (resources): FALSIFIED on the register clause.**
  - The tiled kernel uses 25 registers vs 40, |Δ| = 15 > 8. It is a reduction, and it did not change theoretical occupancy, which was already 1.00.
  - Spills (0), shared memory (exactly 16·B) and equal occupancy all hold.

**What the data do and do not say about why tiling is slower** (hypotheses; no counters):
1. **Instruction count:** about 23% more instructions per interaction (23.75 vs 19.25), from the un-hoisted `i == j` branch. This alone could explain a 10–19% slowdown *if* the kernel were issue-limited; E00 suggests it is not purely issue-limited.
2. **Barrier and tile overhead:** this falls with larger tiles. At N = 100,000 the tiled kernel improves monotonically with B (0.912 → 0.928 → 0.977), consistent with the per-tile cost being amortized over more interactions. At N = 65,536 the trend reverses, which is unexplained.
3. **No reuse to win:** the naive kernel's j-loads are warp-uniform 16 B broadcasts of an array that fits in L2. If those already hit in L1, shared memory removes no memory traffic that matters. **This cannot be confirmed without Nsight Compute;** no DRAM, L1 or L2 numbers are claimed.

A tiled kernel without the per-interaction `i == j` branch (for example, handling the diagonal tile separately) would separate explanation 1 from 2 and 3. That is a code change for a later stage, not done here.

### Audit of E00 occupancy and grid-wave calculations (requested 2026-12-10)
- **Verified against the occupancy API and device properties** (`results/e01/deviceinfo.jsonl`):
  - 82 SMs; 1,536 threads/SM; 24 blocks/SM maximum; 65,536 registers/SM; 100 KiB shared/SM with 1 KiB reserved per block.
  - Naive at B = 256: 6 blocks/SM. One wave is 492 blocks = 125,952 threads, so N = 100,000 is 391 blocks = 0.795 of a wave.
  - All E00 values (grid, grid fill, blocks/SM, theoretical occupancy 1.00) are correct.
- **Caveat 1:** "theoretical occupancy 1.00" describes capacity, not what was achieved. Because every grid is below one wave, at most 79.5% of resident warp slots are ever filled. On SMs that receive no block, occupancy is 0.
- **Caveat 2:** E00's "max blocks on one SM" and "warps per sub-partition" columns, and the derived issue rates, assume blocks are spread evenly one SM at a time, and warps evenly over the 4 sub-partitions. Neither is observable without counters. The E00 tables label this as an assumption, and it remains one.
- **Correction to interpretation (E00 H3/§06 reasoning, not a numeric error):** for kernel time, the relevant quantity is the busiest SM's warp count, not the number of SMs used. E00's text already used max warps per sub-partition, so no E00 number changes.
- **Context for E00's peak numbers:** E00's 843–853 G interactions/s at N = 65,536–100,000 are short-window numbers at about 2.85 GHz. Interleaved and sustained windows at the 200 W limit give 830–834 (E00 sustained 834; E01 naive256 830). Both are valid; they are different conditions.

### CPU baseline: precision and accuracy matching (requested 2026-12-10)
- **Precision is matched.** All CPU FP32 baselines accumulate in FP32, like the GPU.
- **The arithmetic differs.**
  - The GPU uses the approximate `rsqrtf` (SASS `MUFU.RSQ`, plus a denormal guard) with FMA contraction.
  - The OpenMP code is AVX2, 8-wide (`ymm`), with IEEE `vsqrtps` + `vdivps` and FMA contraction (`vfmadd`), and no `vrsqrtps`. Its j sum is a SIMD reduction over 8 lanes (`results/e01/compiler/cpu_fp32_omp_x86.s`).
- **Accuracy is not matched.** OpenMP FP32 is about 8× more accurate than the GPU (rel L2 5.8e-7 vs 4.6e-6 at N = 100,000).
- **Summation order is the cause, not `rsqrtf`:**
  - The sequential scalar CPU FP32 code (IEEE sqrt and div) matches the GPU's error within about 1%.
  - A diagnostic scalar variant with 8 interleaved accumulators (`cpu_fp32_scalar_8acc`, still IEEE sqrt and div) matches the OpenMP error within about 4% at every N ≤ 16,384 (e.g. 2.49e-7 vs 2.51e-7 at 16,384).
- **Consequence for the reported speedups:**
  - The E00 "GPU vs OpenMP" speedups (17–24× at N ≥ 32,768) compare equal-precision but *not* equal-accuracy codes; the CPU side is the more accurate one.
  - An accuracy-matched comparison would need either an 8-way-split accumulation on the GPU or a sequential reduction on the CPU. This is recorded, not done.
  - The scalar FP32 reference is accuracy-matched to the GPU, but single-threaded.

### Stage E02 (2026-12-10): removing the self-interaction check, 2×2 design
Raw files: [results/e02/](results/e02/). Full tables, per-repeat medians, PTX/SASS loop listings and opcode diffs: [results/e02/summary.md](results/e02/summary.md), generated by `benchmarks/e02_analyze.py`.

**Correctness:**
- **Checks:** 528/528 pass, including 36/36 coincident-particle checks. The worst coincident-pair error is 7.1e-7 (tolerance 1e-5). With all particles at one point, the acceleration is exactly 0 in every variant.
- **Bitwise comparisons:** B vs A, D vs C, C vs A and D vs A are **identical in all 2,830,272 compared floats each**. There are 0 signed-zero-only differences, 0 substantive differences, no NaN or Inf, and no −0 in any output.
- **Error vs FP64:** unchanged from E00 (rel L2 4.59e-6 at N = 100,000).
- **compute-sanitizer:** racecheck 0 hazards; synccheck, memcheck and initcheck 0 errors.

**Speedups** (median over 3 repeats of t(reference) / t(variant); > 1 means the variant is faster):

| N | B vs A (naive, check removed), B = 64 / 128 / 256 | D vs C (tiled, check removed) | D vs B (tiling, both without the check) |
|---:|---:|---:|---:|
| 1,024 | 1.021 / 1.000 / 1.020 | 2.79 / 3.00 / 2.50 | 2.46 / 2.69 / 2.14 |
| 8,192 | 0.995 / 1.001 / 1.001 | 3.03 / 3.25 / 2.67 | 2.83 / 3.14 / 2.61 |
| 16,384 | 0.998 / 1.000 / 1.000 | 2.55 / 2.69 / 2.67 | 2.37 / 2.55 / 2.63 |
| 32,768 | 0.995 / 1.002 / 1.001 | 1.60 / 1.61 / 1.73 | 1.40 / 1.43 / 1.56 |
| 65,536 | 1.033 / 1.028 / 1.023 | 1.336 / 1.343 / 1.347 | 1.164 / 1.089 / 1.089 |
| 100,000 | 1.016 / 1.021 / 1.021 | 1.380 / 1.385 / 1.370 | 1.234 / 1.256 / 1.311 |

- At N ≥ 1,024, D's p05–p95 range lies entirely below C's and B's in every repeat. The spread across the three repeats is ≤ 0.01 in the ratio at N ≥ 2,048.
- At N ≤ 512, B vs A overlaps; the "D faster" separation holds at every N except D vs B at N = 256, B = 256.

**Throughput at N = 100,000 under the power limit** (useful G interactions/s, median of repeats):

| | B = 64 | B = 128 | B = 256 |
|---|---:|---:|---:|
| A naive | 821 | 820 | 815 |
| B naive, no check | 835 | 837 | 831 |
| C tiled | 747 | 759 | 795 |
| D tiled, no check | 1,030 | 1,051 | **1,090** |

- B and D also execute the N self-terms: executed throughput is useful × N/(N−1), which differs by 0.001% at this N.
- Best D vs best A: 1.33× at N = 100,000 (9.18 vs 12.18 ms), 1.12× at 65,536, and **3.11× at 8,192** (0.134 vs 0.416 ms).

**Code generation:**
- **Registers:** A, B and D use 40 registers and C uses 25; no spills; D's dynamic shared memory is 16·B. Theoretical occupancy is 1.00 for all 12 configurations.
- **SASS, instructions per interaction in the main unrolled inner loop:** A 19.25, **B 19.25, with an opcode sequence identical to A's**, C 23.75, **D 19.25**.
- **The decisive structural difference is in the instruction sequence, not the count.**
  - In C, each of the four unrolled interactions is wrapped in its own ISETP/BRA/BSSY…BSYNC region, and its LDS.128 issues only inside that region. The four interactions therefore execute one after another.
  - In D, the loop issues all four LDS.128 up front and interleaves the arithmetic of the four interactions, the same pattern as the naive loop's four LDG.128.
  - Without the check, D's loop is the naive loop with LDG.E.128.CONSTANT replaced by LDS.128 and 64-bit address arithmetic replaced by uniform-register increments.
- **PTX:** the static `setp.eq` count drops from 10 (C) to 3 (D), and from 7 (A) to 3 (B). B's PTX is about half the size of A's, because A's compiler-split loop pair disappears.

### Stage E02 hypothesis evaluation (criteria as pre-registered in §03)
- **H1 (naive changes < 2% at N ≥ 16,384): FALSIFIED, in a small way.**
  - B is faster than A by 2.3–3.3% at N = 65,536 (all block sizes) and by 1.6–2.1% at N = 100,000, with separated ranges in all three repeats. The ≥ 2%-in-every-repeat criterion is met at N = 65,536 for every block size and at N = 100,000 for B = 128. At N = 16,384–32,768 the difference is ≤ 0.5%.
  - The hot-loop opcode sequence is identical, so the cause lies outside the hot loop. Candidates: A's split into two loops, with per-lane split points inside a warp and extra remainder code; or code layout. Not established.
- **H2 (removing the check speeds up tiling by ≥ 5% at large N): ACCEPTED.** 1.336–1.347× at N = 65,536 and 1.370–1.385× at N = 100,000, at all three block sizes.
- **H3 (tiling after controlling for the check): ACCEPTED as "tiling beneficial".**
  - D vs B ≥ 1.05 at both large N for all three block sizes (1.089–1.311×), with D's p95 below B's p05 in all three repeats.
  - The prediction ("still not beneficial") was wrong, and E01's conclusion is reversed for the check-free kernel.
- **H4 (numerics): supported.** 0 substantive and 0 signed-zero differences, i.e. bitwise identical.
- **H5 (codegen): supported.** D has 19.25 instructions per interaction (≤ 20) and no per-interaction branch or reconvergence. B's loop is opcode-identical to A's.

**Interpretation.** Measured facts are marked as such; everything else is a hypothesis, because counters are unavailable.
1. *Measured (SASS):* the `i == j` check cost the tiled kernel more than 4.5 instructions per interaction. It also changed the loop's shape: it serialized the four unrolled interactions, removing the overlap of four independent load-and-compute chains.
   - *Hypothesis:* this lost overlap, not the extra instruction count, explains most of C's slowdown, because the kernel is latency-bound at small and medium N.
   - Supporting evidence: D vs C is largest (2.5–3.25×) exactly where few warps per SM are resident (N ≤ 16,384), and smallest at large N (1.34–1.39×).
2. *Measured:* D and B run the same number of instructions per interaction with the same interleaving pattern. D is 2.1–3.1× faster at N = 1,024–16,384 and 1.09–1.31× at N ≥ 65,536.
   - The visible difference is where the j operand comes from: shared memory (LDS) instead of the global read-only path (LDG.CONSTANT).
   - *Hypothesis:* the load-to-use latency of LDS is much lower than that of these global loads, and in the latency-bound regime that difference sets the speed.
   - B's per-iteration time (about 125–140 cycles per interaction per warp at N = 8,192, at about 1 warp per sub-partition and the 2.45–2.7 GHz clocks seen in E01 telemetry) suggests global-load latencies of the order of hundreds of cycles. That would be more consistent with L2 than with L1 hits. **This is an inference only**: neither the L1 hit rate nor the latencies were measured.
3. *Derived:* at N = 100,000, D reaches about 81% of the issue-rate ceiling, which is 32 × 82 × 4 × f / 19.25 at f ≈ 2,470 MHz under the power limit. A and B reach about 61%.

### Stage E03 (2026-12-10): memory-latency, ILP and TLP microbenchmarks
Raw files: [results/e03/](results/e03/). Full tables, SASS chain checks and the H6 inputs: [results/e03/summary.md](results/e03/summary.md), generated by `benchmarks/e03_analyze.py`. Plots: [results/e03/plots/](results/e03/plots/).

All numbers are medians in SM cycles per dependent load at 2,842 MHz. Across all samples of a configuration the p05–p95 spread is ≤ 1 cycle on every plateau. The exception is the 64 MiB point, where the per-launch medians range from 398 to 498. **L1, L2 and DRAM are candidate labels for plateaus**, chosen because the transitions sit near the documented capacities. No counter confirms them.

**Controls:**
- clock64 pair: 12 cycles median.
- Dependent ALU chains, including about 0.875 cycles/op of loop overhead: IADD.64 3.88, FADD/FMUL/FFMA 4.88.
- rsqrt as compiled for N-body (MUFU.RSQ plus the non-FTZ denormal fix-up): 41.4. Bare MUFU.RSQ (FTZ, microbenchmark only): 18.0.

**Shared memory:**
- LDS.32: 28.0 for one thread, a warp broadcast, or 32 distinct conflict-free chains.
- LDS.128 on a 256-element tile: 31.9 for one thread, 33.9 for a warp broadcast.

**Global pointer chase vs working set** (random lines, one thread; `ld.global` and `ld.global.nc` are identical within 0.2 cycles):

| Working set | ≤ 64 KiB | 96 KiB | 128 KiB | 192 KiB – 57 MiB | 64 MiB | 80 – 256 MiB | 512 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| cycles | 38.0 | 141.8 | 281.7 | 349.8–350.0 | 427 (398–498) | 840.6–840.9 | 846.4 |
| ns | 13.4 | 49.9 | 99.1 | 123.1 | ~150 | 295.8 | 297.8 |

- Three plateaus: 38 cycles (candidate: L1 hit), 350 cycles (candidate: L2 hit) and 841 cycles (candidate: L2 miss to DRAM).
- The first transition lies between 64 and 192 KiB. The first level holds at least 64 KiB of this pattern, and keeps part of it at 96–128 KiB (with no shared memory allocated; the replacement policy is not known).
- The second lies between 57 and 80 MiB, at the 64 MiB L2. It is sharp because a cyclic walk evicts each line just before it is reused.
- Sequential lines (128 B stride) give the same plateaus, so no prefetch benefit is visible for a dependent chain.
- A warp broadcast (32 lanes on one address) adds about 2 cycles (40 vs 38; 352 vs 350).
- **TLB separation:**
  - page64k at 512 MiB (1 MiB of data spread over a 512 MiB page footprint) costs 355.1, vs 349.8 for 1 MiB of random lines.
  - The random chase costs 847.0 at 512 MiB vs 841.1 at 256 MiB.
  - So page-footprint effects up to 512 MiB are ≤ about 6 cycles, and the 350 → 841 step is a data-capacity effect.
  - page2m stays at 38 cycles. But L1 hits may not need translation, so page2m alone does not test the TLB.
  - *Unexplained:* page64k at 16 MiB (256 lines = 32 KiB of data) costs 57.0, not 38.

**Cache operators** (SASS mapping from `compiler/e03_microbench.sass`):
- `.ca` → LDG.E.64.STRONG.SM, `.cg` → STRONG.GPU, `.cv` → STRONG.SYS, `.cs` → LDG.E.EF.64, `.lu` → LDG.E.LU.64, `.nc` → LDG.E.64.CONSTANT.
- At 16 KiB, default, `.ca`, `.cs` and `.nc` hit at 38 cycles. `.cg`, `.lu` and `.cv` bypass the first level at about 350 (`.cv` 347.5).
- `.cs` (evict-first) keeps part of a 256 KiB cycle (293.9 vs 349.8).
- `.cs` and `.lu` miss at 32 MiB (842 vs 350), as if their lines are not retained in L2 for a cyclic walk.

**ILP** (cycles per iteration of K independent chains; K = 1 → 4 → 8):
- shared 16 KiB: 28.0 → 28.0 → 37.0;
- global 16 KiB: 38.0 → 44.0 → 60.0;
- 4 MiB: 349.9 → 363.5 → 384.5;
- 256 MiB: 841.6 → 890.4 → 916.4.

Four independent loads cost almost the same as one.

**TLP** (warp-loads per SM cycle from 1 to 32 warps):
- 8 MiB scales linearly: 0.0028 → 0.0910, with per-warp latency constant at 350–352.
- 256 MiB also scales linearly: 0.0012 → 0.0372.
- L1-resident global and shared chains saturate at 0.50 warp-loads per cycle per SM. Shared reaches this at 16 warps and global between 16 and 32 warps, after which per-warp latency rises to 64.

**N-body-like stream** (LDG.E.128.CONSTANT, one warp broadcast; identical for N = 8,192, 16,384 and 100,000 within 0.4 cycles):

| Step | Condition | Pass 1 | Pass 2 | Pass 1 at N = 1,024 | Pass 2 at N = 1,024 |
|---|---|---:|---:|---:|---:|
| 16 B (N-body) | back-to-back | 207.6 (73.0 ns) | 207.5 | 207.6 | 51.5 (18.1 ns) |
| 16 B (N-body) | after L2 flush | 453.7 (159.7 ns) | 207.6 | 453.3 | 51.5 |
| 128 B | back-to-back | 364 (128.0 ns) | 364 | 363.4 | 51.6 |
| 128 B | after L2 flush | 854 (300.5 ns) | 364 | 851.8 | 51.6 |

- **32 B sector behaviour (derived).** A 16 B step costs (new-line cost + L1 hit)/2: (363.5 + 51.5)/2 = 207.5, and after the flush (854 + 51.5)/2 = 452.8. Every second load is a fresh fetch, even though 8 loads share a 128 B line. This is consistent with 32 B sector fills in L1, and is not counter-confirmed.
- **No first-level reuse across launches.** At N = 1,024 (16 KiB), pass 1 back-to-back costs the same as at N = 100,000 (207.6). Only pass 2 inside the same launch reaches the L1 level (51.5).
- An L1-hit LDG.128 (51.5) is slower than an L1-hit LDG.64 (38.0) and an LDS.128 (33.9).

### Stage E03 hypothesis evaluation (criteria as pre-registered in §03)
- **H1 (LDS faster than warm LDG): SUPPORTED.**
  - LDS.32 broadcast 28.0 < LDG.E.64 broadcast 40.0 (16 KiB). LDS.128 broadcast 33.9 < LDG.E.128.CONSTANT L1-hit 51.5.
  - *Deviation:* the global 32-bit comparison uses 64-bit loads, because pointer-chase addresses are 64-bit.
- **H2 (two capacity steps): SUPPORTED.**
  - 32–512 KiB window: 38 → 350 cycles, largest adjacent step 3.7× (64 → 96 KiB).
  - 8–128 MiB window: 350 → 841 cycles, largest adjacent step 1.96× (64 → 80 MiB); 57 → 80 MiB is 2.4×.
  - TLB effects are ≤ about 6 cycles up to 512 MiB (see above).
- **H3 (the N-body pattern is slow on the global path): SUPPORTED.** Pass 1 costs 207.4–207.7 cycles per load at every N = 6.1× LDS.128; after a flush, 13.4×.
- **H4 (ILP): SUPPORTED.** K = 4 / K = 1: 1.00× shared, 1.16× global 16 KiB, 1.04× at 4 MiB, 1.06× at 256 MiB (criterion < 1.5×).
- **H5 (TLP): SUPPORTED.** 8 MiB, 8 warps / 1 warp = 7.99× in warp-loads per cycle per SM (criterion ≥ 4×).
- **H6 (link to E02): FALSIFIED AS REGISTERED.**
  - Measured E02 B − D at N = 8,192 and B = 128: 139.6 ns per 4-interaction iteration.
  - Model: (new line 128.2 ns + L1-hit LDG.128 18.1 ns)/2 − LDS.128 11.9 ns = 61.2 ns. The ratio is 2.28, outside [0.5, 2].
  - The model's premise was wrong. It assumed that the second 64 B half of each 128 B line hits in L1. The stream shows that fills are per 32 B sector, so each iteration's 64 B is two fresh sectors.
  - *Post hoc, not a confirmatory test:* if each iteration exposes one L2-plateau latency (128.2 ns), because its 4 independent loads overlap (H4), then B − D ≈ 128.2 − 11.9 = 116.3 ns. Measured: 127.1, 139.6 and 129.0 ns at N = 1,024, 8,192 and 16,384 (1.09–1.20×).

**Interpretation for the N-body kernels.** E03 provides independent supporting evidence; it is not proof, because the microbenchmarks run 1–32 warps on one SM at 2.84 GHz, while the N-body kernels run on all 82 SMs, under the power limit at large N, and no stall reason is measured.
1. *Measured (E03):* on this GPU a dependent LDS.128 costs 34 cycles, and the naive kernel's access pattern costs 207 cycles per load for a single warp walking from the start of a launch. In that pattern every second 16 B load fetches a new sector from the 350-cycle level, and no level-1 data survives from the previous launch.
2. *Measured:* four independent loads per iteration overlap almost perfectly (H4). So a naive warp waits about one 350-cycle round trip per 4-interaction iteration, not four.
3. *Consistent with, but not proof of, the E02 data:* B − D is 127–140 ns per iteration at N = 1,024–16,384, and nearly constant across N. One L2-plateau round trip minus one LDS.128 is 116 ns. B's per-iteration time (202–212 ns) is about D's (65–83 ns) plus one such round trip.
   - This is what one would expect if each naive warp, at about 1 warp per sub-partition, stalls on L2-level loads that the tiled kernel replaces with LDS. That is the explanation E02 hypothesized without data.
4. *Consistent with:* per-warp latency is unchanged with up to 32 co-resident warps, and throughput grows linearly (H5). More warps per SM at large N therefore hide the global latency, which matches the advantage shrinking to 1.09–1.31× at N ≥ 65,536.
5. *Not shown:*
   - whether other warps of the same block hit level-1 lines that a leading warp fetched;
   - L2 contention from 82 SMs;
   - the effect of the power-capped clock on the cycle balance;
   - the actual stall mix.
   These need Nsight Compute.

### Stage E04 (2026-12-11): flush-to-zero, 2×2 design
Raw files: [results/e04/](results/e04/). Full tables, SASS listings and diffs, the diagnostic table, telemetry and the mechanical hypothesis evaluation: [results/e04/summary.md](results/e04/summary.md), generated by `benchmarks/e04_analyze.py`. Plots: [results/e04/plots/](results/e04/plots/).

**Code generation (measured, from `results/e04/compiler/`):**
- **PTX:** after removing `.ftz` and the namespace name, the two PTX files are identical. Per kernel, 98 instructions gain `.ftz`: sub 21, mul 28, fma 35, add 7, rsqrt 7. So the rsqrt guard is *not* in the PTX.
- **ptxas** expands `rsqrt.approx.f32` (non-FTZ) into:
  - `FSETP.GEU.AND P, |r²|, 1.1755e-38` (is the input below the FP32 normal minimum?);
  - `@!P FMUL r², r², 16777216` (scale it up by 2²⁴);
  - `MUFU.RSQ`;
  - `@!P FMUL r, r, 4096` (scale the result by 2¹²).
  With `rsqrt.approx.ftz.f32` it emits the bare `MUFU.RSQ`.
- **SASS main inner loop** (4 interactions per iteration), naive and tiled alike: 77 → 65 instructions, i.e. **19.25 → 16.25 per interaction (−15.6%)**. Exactly 4 FSETP.GEU.AND and 8 predicated FMUL are removed; nothing is added. The 52 FADD/FMUL/FFMA become FADD.FTZ/FMUL.FTZ/FFMA.FTZ, and MUFU.RSQ is unchanged.
- **Scheduling:** ptxas reordered the loop, so the opcode order differs, not only by the deleted lines. The compiler-encoded stall cycles per iteration (cuobjdump `?transN`/`?WAITN`; a static lower bound) fall from 112 to 93 (tiled) and from 169 to 126 (naive).
- **Resources:** 40 registers in all four kernels, 0 spills, theoretical occupancy 1.00 in every configuration.

**Standard workload and all E02 inputs:**
- 528/528 checks pass.
- B vs A and D vs C are **bitwise identical in all 2,830,272 compared floats each**: 0 signed-zero, 0 substantive, 0 non-finite.
- Error vs FP64 is therefore unchanged: rel L2 2.5·10⁻⁷ (N = 256) to 4.59·10⁻⁶ (N = 100,000), with |Δ| = 0 at every N and block size.
- compute-sanitizer: all five runs exit 0.

**Diagnostic workloads** (A vs B; C vs D behaves the same; B = 256 shown):

| Case | What is subnormal | FP64 a₀ₓ | default a₀ₓ (rel L2 vs FP64) | FTZ a₀ₓ (rel L2) | FTZ vs default |
|---|---|---:|---:|---:|---|
| far pair, r = 10¹² / 3·10¹² | nothing (s ≥ 3.7·10⁻³⁸) | 1.0·10⁻²⁴ / 1.1·10⁻²⁵ | same (≤ 1.1·10⁻⁸) | same | identical |
| far pair, r = 10¹³ | s = r⁻³ = 10⁻³⁹ | 1.0·10⁻²⁶ | 1.0·10⁻²⁶ (1.9·10⁻⁷) | **0 (1.0)** | all 4 force components zeroed |
| far pair, r = 10¹⁴ | s = 10⁻⁴² | 1.0·10⁻²⁸ | 1.0005·10⁻²⁸ (**5.3·10⁻⁴**) | **0 (1.0)** | zeroed |
| far pair, r = 10¹⁶ | s underflows past subnormals | 1.0·10⁻³² | 0 (1.0) | 0 (1.0) | identical (both lose it) |
| subnormal coordinate offsets (k·10⁻³⁹) | inputs and dx | 1.94·10⁻³³ | 1.94·10⁻³³ (6.5·10⁻⁸) | 1.68·10⁻³³ (**0.52**) | 288/384 floats differ; 64 components zeroed |
| subnormal masses (10⁻³⁹) | inputs, s and outputs | −7.8·10⁻³⁸ | same (2.9·10⁻⁷); 90 subnormal outputs | **0 (1.0)** | 2,304/3,072 differ; all 768 zeroed |
| offsets 10⁻²⁰ | dx² ≈ 10⁻⁴⁰ | 3.94·10⁻¹⁴ | same (8.8·10⁻⁸) | same | identical: ε² absorbs dx² |
| offsets 10⁻³⁰ | dx² underflows in both modes | 3.94·10⁻²⁴ | same (1.2·10⁻⁷) | same | identical |
| near-coincident, 1 ulp steps | nothing | 0.117 | same (4.9·10⁻⁷) | same | identical |

- Default (gradual underflow) is not exact either: at r = 10¹⁴, s = 10⁻⁴² keeps only about 10 significant bits, and rel L2 is 5.3·10⁻⁴.
- FTZ replaces that partial loss with total loss. Where the result depends on a subnormal intermediate or input, FTZ can zero it. Where the subnormal is added to a much larger value (dx² + ε²), it cannot matter.

**Timing** (speedup = t(default)/t(FTZ), median of 3 repeats [min–max]; "separated" means the FTZ p05–p95 range lies below the default range in every repeat):

| N | Naive A/B, B = 64 / 128 / 256 | Tiled C/D, B = 64 / 128 / 256 |
|---:|---:|---:|
| 256–512 | 1.005–1.184, overlapping ranges | 1.007–1.302, overlapping ranges |
| 1,024 | 1.047 / 1.086 / 1.044 | 1.112 / 1.121 / 1.100 |
| 8,192 | 1.067 / 1.063 / 1.050 | 1.142 / 1.140 / 1.190 |
| 16,384 | 1.050 / 1.049 / 1.049 | 1.162 / 1.146 / 1.184 |
| 32,768 | 1.075 / 1.062 / 1.084 | 1.179 / 1.175 / 1.179 |
| 65,536 | **1.188** / 1.061 / 1.065 | 1.164 / 1.169 / 1.168 |
| 100,000 | 1.108 / 1.105 / 1.127 | 1.162 / 1.166 / 1.157 |

- From N = 1,024 every tiled ratio, and every naive ratio except (1,024, B = 256), is separated. At N ≤ 512, kernels take 7–22 µs and the ranges overlap.
- **Best configuration at N = 100,000:** D (tiled, FTZ, B = 256), 8.040 ms = **1,244 G useful interactions/s**. Best C: 9.298 ms (1,076 G/s). Best B: 10.739 ms (931 G/s). Best A: 12.026 ms (832 G/s). Best D vs best A: 1.50×.
- **Interleaved-window telemetry:** at N = 100,000, 200 W, 2,407–2,437 MHz median, reason 0x4 (power cap). At N ≤ 16,384, 2.80–2.84 GHz at 50–82 W.
- **Sustained single-configuration windows:**
  - At N = 100,000, every configuration sits at 200 W. The FTZ kernels run at a **lower** SM clock: naive 0.976–0.985×, tiled **0.962×**; power ratio 1.000–1.002.
  - The sustained speedups (naive 1.11–1.12, tiled 1.153–1.160) divided by the clock ratio give per-cycle gains of about 1.13–1.15 (naive) and **1.20 (tiled)**. The tiled figure is close to the 1.185 instruction ratio.
  - At N = 16,384, the tiled kernels also hit 200 W when run alone (FTZ clock 0.97×). The naive kernels stay at 128–133 W and 2,797 MHz in both modes (power 0.98–0.99×).

### Stage E04 hypothesis evaluation (criteria as pre-registered in §03)
- **H1 (code generation): SUPPORTED.** Exactly 4 FSETP + 8 predicated FMUL per 4-interaction loop are removed, and the other FP32 instructions only gain `.FTZ`. The count is 16.25 per interaction in both kernels; registers stay at 40, with no spills and equal occupancy. Not predicted: ptxas also re-scheduled the loop (static stall cycles −17% tiled, −25% naive).
- **H2 (standard numerics): SUPPORTED.** Bitwise identical on every standard and E02 input (0 substantive, 0 signed-zero), so error vs FP64 is unchanged.
- **H3 (diagnostics): SUPPORTED.**
  - FTZ changes the r = 10¹³ and 10¹⁴ far pairs, the subnormal offsets and the subnormal masses, zeroing results that default and FP64 agree on to ≤ 2.9·10⁻⁷. The exception is r = 10¹⁴, where default is itself only accurate to 5.3·10⁻⁴.
  - FTZ leaves the 10⁻²⁰ and 10⁻³⁰ offsets and the near-coincident case bitwise identical.
- **H4 (tiled, N ≥ 65,536, 1.05–1.20, separated): SUPPORTED.** 1.157–1.169 at all 6 points, separated in every repeat.
- **H5 (naive gain < tiled gain at N ≥ 1,024): PARTIAL.** 23/24 points satisfy it; the exception is N = 65,536, B = 64 (naive 1.188 vs tiled 1.164). E01 had already found the naive kernel's block-size behaviour anomalous at N = 65,536. The criterion's falsification threshold (> 1/3 of points) is not met.
- **H6 (no speedup above 1.20 with separated ranges): SUPPORTED.**
  - Largest separated speedup: 1.190 (tiled, N = 8,192, B = 256).
  - The 1.302 at N = 256 overlaps, so it does not count.
  - Three points exceed the 1.185 instruction ratio, all by ≤ 0.005 except the overlapping one.
- **H7 (|Δ clock| ≤ 3% in sustained windows at N = 100,000): FALSIFIED.**
  - Power is equal (200 W), but the FTZ tiled kernels run 3.8% slower in clock: about 2,290 vs 2,380 MHz.
  - Interpretation, inferred and not counter-confirmed: the FTZ loop issues more useful work per cycle, so at the power cap the controller lowers the clock. Part of the per-cycle gain (about 1.20) is given back, and the wall-clock gain is about 1.16.

**Post hoc (not pre-registered): where the time goes.**
- At N = 1,024–16,384, FTZ saves about **8–15 ns per 4-interaction iteration in both kernels** (tiled 7.9–13.0, naive 8.1–15.4; table in the summary).
- That is about one guarded-rsqrt chain's extra latency: E03 measured 41.4 vs 18.0 cycles per dependent op, i.e. 8.3 ns at 2.81 GHz.
- The naive kernel's *relative* gain is smaller (1.04–1.09 vs 1.10–1.19) mainly because its iteration is longer (about 200 ns vs 65–90 ns), not because the guard's cost is hidden.
- This suggests the naive kernel's per-iteration time includes the arithmetic dependency chain in addition to any memory wait, rather than hiding it entirely. It neither confirms nor refutes the **E03 post-hoc L2 round-trip model, which remains unvalidated**: E04 changes only arithmetic, not memory latency.

**Answer to the research question.** Yes, for this workload.
- `-ftz=true` removes exactly the rsqrt subnormal guard (3 of 19.25 instructions per interaction). It speeds up the tiled kernel by 1.10–1.19× and the naive kernel by 1.04–1.19× at N ≥ 1,024, with bitwise-identical results on the standard workload and every E02 test input.
- The gain is smaller than the 15.6% instruction reduction in most configurations:
  - at small N the kernels are latency-bound, and the saving is one chain latency per iteration;
  - at large N the power cap lowers the FTZ kernels' clock by 1.5–3.8%.
- FTZ is *not* free in general: the diagnostics show results zeroed by subnormal intermediates (distant pairs with s < 1.18·10⁻³⁸, subnormal inputs). The argument that r² ≥ ε² protects only the rsqrt input.

### Stage E05 (2026-12-11): multiple independent accumulators vs unrolling
Raw files: [results/e05/](results/e05/). Full tables, the SASS chain table, occupancy and grid waves, all effects, accuracy distributions, the challenge table, sustained windows, the Pareto frontier and the mechanical hypothesis evaluation: [results/e05/summary.md](results/e05/summary.md), generated by `benchmarks/e05_analyze.py`. Plots: [results/e05/plots/](results/e05/plots/).

**Code generation (measured, `results/e05/compiler/`):**
- Every kernel's main loop has exactly **3K FFMA accumulation chains of length U/K**: 3 × 16 for K = 1, U = 16; 24 × 2 for K = 8; 48 × 1 for K = 16; 3 × 4 for the E04 kernel.
- 15 instructions per interaction plus 4–7 loop instructions per iteration: 19.0 (U = 1), 17.5 (U = 2), 16.25 (U = 4 and E04), 15.6 (U = 8), 15.31–15.44 (U = 16).
- **K adds no instructions to the loop.** The U = 16 loops with K = 1 and K = 16 have the same FP opcode multiset (FFMA 80, FADD 64, FMUL 64, MUFU 16, LDS.128 16).
- 0 LDL/STL and 0 spill bytes in all 17 kernels.
- Registers at U = 16: 39 / 40 / 40 / 56 / 72 for K = 1 / 2 / 4 / 8 / 16 (naive K = 16: 80). Theoretical occupancy falls to 0.67–0.75 at K = 8 and 0.50–0.58 at K = 16.
- The rebuilt E04 kernels are instruction-for-instruction identical to E04's FTZ build.

**Bitwise bookkeeping:** 1,702 within-K comparisons over 37 inputs show 0 substantive differences, including every K = 1 variant vs E04 D. Changing U, B or tiled vs naive never changes a result; changing K changes about 66% of the output floats. All 2,348 checks pass, and the five sanitizer runs exit 0.

**Accuracy vs FP64** (one representative per K, since within-K results are identical):

| N | K = 1 | K = 2 | K = 4 | K = 8 | K = 16 | CPU 8-lane (E01) |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4.59·10⁻⁷ | 2.65·10⁻⁷ (0.58) | 1.58·10⁻⁷ (0.34) | 1.09·10⁻⁷ (0.24) | 8.6·10⁻⁸ (0.19) | 1.10·10⁻⁷ |
| 16,384 | 1.88·10⁻⁶ | 9.37·10⁻⁷ (0.50) | 4.82·10⁻⁷ (0.26) | 2.50·10⁻⁷ (0.13) | 1.38·10⁻⁷ (0.073) | 2.49·10⁻⁷ |
| 100,000 | 4.59·10⁻⁶ | 2.30·10⁻⁶ (0.50) | 1.15·10⁻⁶ (0.25) | 5.82·10⁻⁷ (0.13) | 2.97·10⁻⁷ (0.065) | – |

- Error falls almost exactly as **1/K** at large N. At small N it flattens toward a floor of about 10⁻⁷: the per-term rounding, which K cannot remove.
- The max abs, per-particle p50/p99, condition-normalized error and net force ratio follow the same pattern (summary).
- From N = 1,024 up, the GPU error equals the CPU K-lane emulation (IEEE sqrt) within 1% at every K. So the accumulation, not `rsqrtf`, sets the error. At N = 256–512 the GPU is 1–27% *more* accurate than the CPU emulation (largest at K ≥ 2); a plausible, untested reason is the GPU's fused FFMA accumulation.

**Challenge inputs** (rel L2 vs FP64, K = 1 → 8 → 16):
- lattice: 1.15·10⁻⁶ → 2.96·10⁻⁷ → 1.40·10⁻⁷;
- shell + interior: 1.31·10⁻⁶ → 2.12·10⁻⁷ → 1.50·10⁻⁷. The interior test particles keep per-particle p99 errors of 1–3·10⁻⁴ at every K, because their cancellation ratio reaches 6,000;
- Plummer: 1.87·10⁻⁶ → 2.38·10⁻⁷ → 1.23·10⁻⁷;
- inversion cloud: 1.86·10⁻⁶ → 2.50·10⁻⁷ → 1.39·10⁻⁷. Antisymmetry residuals shrink in proportion;
- **two clusters at x = ±8:** K = 1 gives **6.9·10⁻⁵**, 37× its Plummer error. For the first cluster, the 8,192 far-cluster terms (about 2.4·10⁻⁷ each) arrive after the near sum has grown, and each falls below half an ulp of the running sum (|a| there is of order 10) and is absorbed (inferred from the magnitudes; consistent with the K dependence). K = 2 gives 3.6·10⁻⁵, K = 4 4.1·10⁻⁶, K = 8 1.6·10⁻⁶. The net-force ratio drops from 1.7·10⁻⁵ to 1.4·10⁻⁸.
- The condition-normalized p99 error at K = 8 is 0.09–0.20× of K = 1 on every challenge input. No input got worse with more accumulators.

**Timing** (speedup of x over y = t(y)/t(x), median of 3 repeats; all quoted differences ≥ 1% are separated in every repeat unless noted):

| Comparison | N = 1,024–16,384 | N ≥ 65,536 |
|---|---:|---:|
| Unroll: K = 1, U = 1 vs E04 kernel (compiler 4×) | 0.39–0.51 | 0.78–0.79 |
| Unroll: K = 1, U = 16 vs E04 kernel | 0.94–1.11 | 0.95–1.01 |
| Naive unroll: K = 1, U = 16 vs naive E04 | 1.15–1.20 | 0.99–1.11 |
| K = 2 vs K = 1 at U = 16 (tiled) | 0.90–1.00 | 0.995–0.999 |
| K = 4 vs K = 1 at U = 16 | **0.79–0.89** | 0.97–0.98 |
| K = 8 vs K = 1 at U = 16 | 0.82–0.92 | 0.98–0.99 |
| K = 16 vs K = 1 at U = 16 | 0.63–0.79 | 0.92–0.94 |
| Diagonal K = U = 2 / 4 / 8 vs K = 1 at the same U | 0.90–1.00 / 0.72–0.85 / 0.62–0.78 | 0.97–0.98 / 0.93–0.96 / 0.88–0.93 |

- **More accumulators never made a kernel faster in any tiled configuration.** At large N the cost is small up to K = 8 (1–3%) and 6–8% at K = 16.
- At small and medium N (few warps per SM) the cost is large, even for K = 4, which has the same instruction count, registers and occupancy as K = 1.
- Unrolling is the lever that matters: from U = 1 to the compiler's 4× is worth 1.27–1.29× at large N (2–2.6× at small N). Beyond U = 4 nothing more is gained for the tiled kernel. The naive kernel gains 7–20% from U = 16 over E04's 4×.
- **Best at N = 100,000 in this run:** still the E04 kernel, t_e04 at B = 256: 8.112 ms = 1,233 G useful interactions/s (E04 measured 8.040 ms in its own run). K = 1, U = 16 is within 0.4% of it.
- **Sustained windows at N = 100,000** (all at 200 W, power cap): 6.45–6.52 useful interactions per SM-cycle for t_e04 and K = 1, 2, 8 at U = 16; 6.35 for K = 4; 6.08 for K = 16. On a crude main-loop issue estimate (an inference, not a counter) that is about 78–82% of the issue ceiling.
- **Sustained windows at N = 16,384:** K = 4 reaches 3.83 vs 4.52 for K = 1.
- Speed–accuracy Pareto frontier at N = 100,000: E04 (8.11 ms, 4.6·10⁻⁶) → K = 2 (8.19 ms, 2.3·10⁻⁶) → **K = 8 (8.23 ms, 5.8·10⁻⁷)** → K = 16 (8.63 ms, 3.0·10⁻⁷). K = 4 is not on it: it is slower than K = 8 at 2× the error.

### Stage E05 hypothesis evaluation (criteria as pre-registered in §03)
- **H0 (bookkeeping): SUPPORTED.** 0 substantive within-K differences in 1,702 comparisons. The compiler changed only the order of operations, never the arithmetic.
- **H1 (ILP is created): code generation SUPPORTED; measured part FALSIFIED.**
  - (a)–(c) hold for all 17 kernels: 3K chains of length U/K, 15 + overhead/U instructions per interaction, no local memory, no spills.
  - (d) Registers rise with K, but by 0–1 per extra accumulator up to K = 4; the predicted ~3 per accumulator appears only at K ≥ 8.
  - Measured: at 18 low-occupancy points (grid ≤ 82 blocks), K = 8 is never faster than K = 1. It is 0.77–1.00×, with < 1.01 at all 18 points. More independent chains were created and did not help.
- **H2 (accuracy): SUPPORTED.**
  - K8/K1 = 0.127–0.133 at every N ≥ 16,384 (criterion ≤ 0.25).
  - Error is non-increasing in K at N ≥ 4,096.
  - GPU K = 8 vs CPU 8-lane: 0.72–1.01 (criterion 0.7–1.4).
  - No challenge input worsens: condition-normalized p99 at K8/K1 is 0.09–0.20.
- **H3 (moderate K speeds things up): FALSIFIED.** Best of K ∈ {2, 4, 8} vs K = 1 at N ≥ 16,384 is 0.965–0.999 at all 12 points. That is ≤ 1 everywhere, so the falsification criterion holds at 12/12. Naive K = 4 is 0.95–0.99× except one point (N = 65,536, B = 64: 1.08×, the known naive anomaly at that N).
- **H4 (regression at K = 16): SUPPORTED.** 0.92–0.94× of the best K (always K = 1) at all 6 large-N points, separated; 72 vs 39 registers; occupancy 0.50–0.58 vs 1.00.
- **H5 (optimal K depends on N and B): FALSIFIED.** Only 4 of 30 points have a separated winner, and it is K = 1 at all four. At all 30 points the two fastest are K = 1 and K = 2, in that order; the other 26 are ties within 1% or overlapping ranges. The optimum is K = 1 for speed everywhere; what depends on N is only how much the other K cost.

**Post hoc (not pre-registered): why extra accumulators cost time when the instruction count is equal.**
- Across the 13 tiled kernels, kernel time rank-correlates with the compiler's *encoded* stall cycles per interaction at ρ = +0.80 to +0.94 at every (N, B). That is stronger than with instructions per interaction (+0.33 to +0.69) or registers (negative).
- For U = 16, ptxas encodes 22.2 stall cycles per interaction at K = 1, 24.9 at K = 2, 29.4 at K = 4 and 26.2 at K = 8. With K > 1 it places more FADD/FMUL with longer encoded waits.
- Interpretation (inferred): with K = 1 the scheduler is already limited by the 16 independent rsqrt chains, not by the accumulator chain. Splitting the accumulator gives ptxas no useful freedom but changes its heuristic schedule, and that costs time when few warps are available to cover it.
- This is a correlation with **static metadata**, not measured stalls. Nsight Compute is blocked, and the E03 post-hoc latency model is not involved and stays unvalidated.

**Answer to the research question.**
- **Accuracy:** multiple independent accumulators improve accuracy, almost exactly as 1/K in this workload. That includes the cancellation-heavy and symmetric inputs, and a large-dynamic-range case where K = 1 silently absorbs a whole distant cluster.
- **Throughput:** they do not improve it. The loop already has enough independent work: unrolling supplies it, and the compiler's default 4× unroll is enough for the tiled kernel. Extra accumulator chains never sped up a tiled configuration; they cost 1–3% at large N up to K = 8, more at small N.
- **Register pressure** begins to dominate at K = 16: 72 registers, half occupancy, −6–8%.
- **Practical choice:** K = 8 at U = 16 buys 7.9× lower error for 1.5% time at N = 100,000. K = 2 buys 2× for 1%.

### Stage E06 (2026-12-11): cooperative force calculation, P threads per target
Raw files: [results/e06/](results/e06/). Full tables (SASS, occupancy, grid shapes, times at all N, every matched comparison, accuracy distributions, challenge inputs, sustained windows, Pareto frontiers, mechanical hypothesis evaluation): [results/e06/summary.md](results/e06/summary.md), generated by `benchmarks/e06_analyze.py`. Plots: [results/e06/plots/](results/e06/plots/).

**Code generation:**
- Each cooperative kernel has exactly 3·log₂P `SHFL.BFLY`, all after the main loop.
- The main loop keeps 3 accumulation chains of length 4 (one per coordinate) and 4 loads per iteration: LDS.128 in the tiled family, LDG.E.128.CONSTANT in the naive family. It runs 16.25 instructions per interaction (naive P > 1: 16.50, one extra stride instruction).
- Registers: naive P > 1 use 36 (P = 1: 40); tiled P > 1 use 40 (P = 1: 38). Occupancy is identical to the P = 1 control at every B. Tiled shared memory is 16·B bytes. 0 spills, 0 local memory.
- The tiled P > 1 loops carry 122 encoded stall cycles per iteration vs 93 at P = 1 (static metadata).

**Correctness:**
- 2,210 checks pass, and all five compute-sanitizer runs (including synccheck) exit 0.
- **1,554 within-K comparisons show 0 substantive differences.** So `ct_p1` = `cn_p1` = `t_e04`, and every cooperative P ≤ 16 kernel is bitwise identical to E05's K = P kernels: the butterfly reproduces E05's balanced tree exactly.
- Controls: `ct_p1` runs at 0.95–1.02× of `t_e04` (mostly within 1%); `cn_p1` at 1.03–1.07× of `n_e04` (its explicit 4× loop is slightly faster than the compiler's).

**Throughput, best configuration per N** (speedup of the best cooperative P > 1 over the best `t_e04` across B):

| N | best `t_e04` | best cooperative P > 1 | speedup |
|---:|---:|---:|---:|
| 256 | 6.8 µs | `ct_p16`, B = 256 | 1.56× (overlapping ranges) |
| 512 | 13.2 µs | `ct_p16`, B = 256 | 1.93× |
| 1,024 | 17.5 µs | `cn_p32`, B = 128: 6.4 µs, 163 G/s | **2.71×** |
| 2,048 | 33.3 µs | `cn_p32`, B = 128: 415 G/s | **3.30×** |
| 4,096 | 62.1 µs | `cn_p16`, B = 128: 797 G/s | **2.95×** |
| 8,192 | 118 µs | `cn_p8`, B = 64: 992 G/s | 1.76× |
| 16,384 | 0.286 ms | `cn_p32`, B = 256: 1,028 G/s | 1.09× |
| 32,768 / 65,536 | 1.030 / 3.890 ms | `ct_p8` / `ct_p4` | 0.99× / 1.00× (overlap) |
| 100,000 | 8.278 ms | `ct_p2`, B = 256 | 0.94× (slower) |

- **Against the matched P = 1 control (same family, same B):**
  - Naive: up to **7.1×** at N = 1,024 (P = 32) and **8.7×** at N = 4,096 (P = 16).
  - Tiled: up to 3.1×.
  - At N = 100,000 the naive family gains 1.05–1.09× at P = 2–8 and loses at P = 32 (0.96–0.97×). The tiled family loses at every P > 1: 0.94× (P = 2) down to 0.44–0.67× (P = 32), worst at B = 64.
- **Tiling as a separate variable** (ct over cn at the same P, B = 256): at N = 1,024, 2.18× at P = 1 falling to 0.96× at P = 32; at N = 100,000, 1.27× falling to 0.87×. Shared-memory tiling helps the one-thread-per-target kernel and stops helping once P threads already split the work.
- **Grid shape:** at N = 1,024 and B = 256, P = 1 launches 4 blocks (0.01 waves); P = 32 launches 128 blocks, 1,024 warps (0.26 waves). At N = 100,000, P = 32 needs 25.4 waves.
- **Sustained windows:**
  - At N = 2,048, `t_e04` draws 77 W at 2.81 GHz and reaches 0.52 interactions per SM-cycle. `cn_p32` reaches 200 W, 2.56 GHz and 2.92 per SM-cycle.
  - At N = 16,384, `cn_p32` sustains 940 G/s vs 892 G/s for `t_e04`.
  - At N = 100,000, the cooperative naive kernels do 5.8–6.0 interactions per SM-cycle (vs 4.9 for P = 1), but at the 200 W cap they run at 1.9–2.1 GHz (vs 2.4). Most of the per-cycle gain is paid back in clock, as in E04.
- **Fastest overall at N = 100,000:** the E04/E05 tiled kernels (`t_k2u16`, B = 256: 1,228 G/s; `t_e04` within 2%).

**Accuracy** (as predicted from E05):
- P ≤ 16 are bitwise E05's K = P.
- P = 32 continues the trend: rel L2 P32/P16 = 0.74 (N = 4,096) down to 0.53 (N = 100,000). At N = 100,000, P = 32 gives rel L2 1.57·10⁻⁷ vs 4.59·10⁻⁶ at P = 1 (29×).
- GPU P = 32 equals the CPU 32-lane emulation within 0.97–1.04.
- Challenge inputs at P = 32: lattice 7.8·10⁻⁸; Plummer 7.1·10⁻⁸; inversion 8.6·10⁻⁸; two clusters 9.8·10⁻⁷ (P = 1: 6.9·10⁻⁵). Worst-particle errors fall by 3.7–65× from P = 1.
- **Pareto frontier:**
  - At N = 1,024 and 16,384, one configuration, `cn_p32`, is both the fastest and the most accurate.
  - At N = 100,000 the frontier is E05 K = 2 (fastest), K = 8 and K = 16, then `cn_p32` (most accurate: 1.57·10⁻⁷ for 1.32× the time).

### Stage E06 hypothesis evaluation (criteria as pre-registered in §03)
- **H0 (bookkeeping): SUPPORTED.** 0 substantive differences in 1,554 within-K comparisons. Cooperative P ≤ 16 reproduce E05 K = P bit for bit, and P = 1 reproduces E04.
- **H1 (small N): PARTIAL.**
  - Speedup over the best `t_e04`: 2.71× (N = 1,024), 3.30× (2,048), 2.95× (4,096), all separated; but 1.93× at N = 512 and 1.56× (overlapping ranges) at N = 256, below the ≥ 2.0 criterion.
  - Matched (best P vs P = 1) is 1.48–7.14× at N ≤ 1,024, not ≥ 2.0 everywhere; the tiled family and the smallest N fall short.
  - The falsification threshold (< 1.2 at any N ≤ 1,024) is not met.
- **H2 (large N): (a) SUPPORTED, (b) FALSIFIED.**
  - (a) No P > 1 configuration beats the best `t_e04` at large N: 1.003× (overlapping ranges) at N = 65,536, 0.94× at N = 100,000.
  - (b) P = 32 at N = 100,000, B = 256 is 0.67× of P = 1 in the tiled family but **0.97×** in the naive family. The predicted P-fold memory penalty did not appear in the naive family: P distinct float4 per warp load cost little more than a broadcast.
- **H3 (accuracy): SUPPORTED.** P32/P16 = 0.53 at N = 100,000 (≤ 0.7); error is non-increasing in P at N ≥ 4,096; the GPU matches the CPU 32-lane emulation within 0.97–1.04.
- **H4 (reduction overhead): (a) SUPPORTED, (b) FALSIFIED.**
  - (a) Exactly 3·log₂P shuffles, none in the loop, and an unchanged per-interaction count.
  - (b) Tiled P = 2 vs P = 1 at B = 256 and N ≥ 16,384 is 1.014, 0.912, 1.054, 0.940, outside ±3% at 3 of 4 points, and in both directions.
  - The total cooperative overhead in the tiled family is therefore not negligible at large N. The reduction itself (3 shuffles + 3 adds per thread) cannot account for 6–9% of a ≥ 1 ms kernel. The doubled grid (every block streams all N sources), half as many interactions per barrier, and the static schedule (122 vs 93 encoded stall cycles) are the candidates. They are not separated here (no counters).
- **H5 (resources): SUPPORTED.** Register differences are −4 (naive) and +2 (tiled); occupancy equals P = 1 at every B; smem is 16·B; no spills or local memory; blocks and waves scale ×P.

**Post hoc (not pre-registered):**
- In the naive family, P = 2–8 is **faster** than P = 1 even at N = 100,000 (1.05–1.09×). One possible reason: the P = 1 warp load is a broadcast whose latency every lane waits for, while with P > 1 each warp load brings P different sources. That is the same bytes per interaction, delivered in fewer, larger requests. This is unverified without cache counters.
- N = 65,536 again shows the naive anomaly seen in E01/E04: naive P = 2 runs 0.71–0.78× of P = 1 there, but is faster at N = 32,768 and 100,000.
- In sustained windows the faster cooperative kernels are pulled down to 1.9–2.1 GHz at 200 W. Per-cycle gains (+19–21% for naive P = 8–32 at N = 100,000) shrink to −4% to +4% on the wall clock.

**Answer to the research question.** Yes, where the one-thread-per-target kernel lacks parallelism; no elsewhere.
- Up to N ≈ 8,192, splitting each target over P = 8–32 threads makes the kernel 1.8–3.3× faster than the best E04 kernel, and 4–9× faster than its own P = 1 version in the naive family. It is also up to 29× more accurate, because it is E05's K = P summation.
- From N ≈ 16,384 the one-thread kernel already fills the GPU. The cooperative kernels then match it (N = 16,384–65,536) or lose (N = 100,000: tiled 0.94× at P = 2, down to 0.44× at P = 32).
- The best kernel therefore depends on N: cooperative naive with P = 16–32 below about 16,384, E04/E05 tiled at 100,000.

### Stage E07 (2026-12-11): full time evolution and numerical conservation
Raw files: [results/e07/](results/e07/). All tables: [results/e07/summary.md](results/e07/summary.md), generated by `benchmarks/e07_analyze.py`. Plots: [results/e07/plots/](results/e07/plots/). Renders and animation: [results/e07/render/](results/e07/render/).

**Correctness:**
- All 56 check-mode tests pass.
- The GPU FP64 kernel equals the CPU FP64 code **bitwise**: force, potential and one step at every N tested. Its whole Plummer N = 1,024 trajectory to t = 4 differs by exactly 0 (both sum in the same order with correctly rounded sqrt and division).
- FP32 kernels vs FP64 at t = 0, rel L2: `e04`/`e00`/`e04d` 2.6–9.4·10⁻⁷; `k8` 0.9–1.4·10⁻⁷; `p32` 6.9–8.1·10⁻⁸ (N ≥ 257).
- All five sanitizer runs exit 0.

**A. Circular two-body orbit (100 orbits):**
- CPU FP64 (and the GPU FP64 path, identical):
  - max |ΔE/E| goes from 3.5·10⁻⁴ (T/32) to 2.3·10⁻¹¹ (T/2048) with slope 3.98, i.e. dt⁴ rather than the expected dt².
  - Interpretation: the leapfrog's dt² energy error is a constant offset on a circular orbit, so the fluctuation starts at the next order. That special case was missed in pre-registration.
  - The phase error is linear in t and scales as dt² (−7.93 rad at T/32, −0.0020 rad at T/2048). There is no secular drift (last-10/first-10-orbit ratio 1.000).
- **FP32 state** stops improving at a floor of 1.3–3.7·10⁻⁵ from dt ≤ T/128. **FP64 state** with the same FP32 force removes 99.84% of that excess (3.4–5.8·10⁻⁸).
- All five FP32 kernels give bitwise-identical two-body trajectories.

**B(i). Figure-eight (10 periods):**
- After 10 periods every configuration is within 7·10⁻⁴ (rms, relative) of the CPU FP64 orbit.
- max |ΔE| follows CPU FP64 within 4% down to T/500 (CPU: 1.6·10⁻³ at T/125 to 9.7·10⁻⁵ at T/500).
- At T/2000 the FP32 state adds a floor (`e04` 1.6·10⁻⁵ vs 6.0·10⁻⁶); FP64 state restores 6.07·10⁻⁶.
- `e00` and `e04d` are bitwise equal to `e04`. `k8` and `p32` are not: with two non-zero terms, the sequential kernel computes fma(dx₁, s₁, round(dx₀s₀)) while the tree computes round(round(dx₀s₀) + round(dx₁s₁)), an FMA-contraction difference.

**B(ii). Plummer N = 1,024 vs CPU FP64 (dt = 0.005):**
- With FP32 state, every kernel is 2.4·10⁻⁷ (rms Δx / rms r) from the FP64 trajectory at t = 0.5, identical to 3 digits across kernels.
- With FP64 state, `e04` is 3.1·10⁻⁹ and `k8`/`p32` 1.6·10⁻⁹ (1.9× closer).
- The difference then grows exponentially with an e-folding time of 1.33 time units for every kernel: 2.8·10⁻⁶ at t = 4. This is the chaotic divergence of the N-body problem, not an integrator error (the FP64 GPU path stays bitwise equal throughout).

**Force error vs integration error (N = 16,384, 3 seeds; max |ΔE/E|, median):**

| workload, dt | pure integration (FP64 force + state) | `e04`, FP32 state | `k8`, FP32 | `p32`, FP32 | `e04`, FP64 state | production / pure |
|---|---:|---:|---:|---:|---:|---:|
| Plummer 0.02 | 5.07·10⁻⁵ | 5.07·10⁻⁵ | 5.07·10⁻⁵ | 5.07·10⁻⁵ | 5.07·10⁻⁵ | 1.00 |
| Plummer 0.01 | 2.61·10⁻⁶ | 2.62·10⁻⁶ | 2.62·10⁻⁶ | 2.61·10⁻⁶ | 2.61·10⁻⁶ | 0.98–1.00 |
| Plummer 0.005 | 4.96·10⁻⁷ | 4.45·10⁻⁷ | 4.61·10⁻⁷ | 4.69·10⁻⁷ | 4.95·10⁻⁷ | 0.90–1.04 |
| Plummer 0.0025 | 1.24·10⁻⁷ | 1.55·10⁻⁷ | 1.51·10⁻⁷ | 1.44·10⁻⁷ | 1.22·10⁻⁷ | 0.86–2.0 (median 1.53) |
| collapse 0.004 → 0.0005 | 1.5·10⁻² → 2.35·10⁻⁴ | identical to 4 digits | identical | identical | identical | 1.000 |

- **Time integration dominates the energy error** everywhere except Plummer at dt = 0.0025.
  - There, FP32 rounding of the **state**, not of the force, starts to contribute: `e04` with FP64 state equals the pure-integration result.
  - `k8`/`p32` lower the FP32-state error there by only 3–14%.
- **Convergence order of the pure-integration control:**
  - collapse 2.00–2.03 (dt²);
  - Plummer 2.8–3.1 overall. The local order is 4.3 from dt 0.02 to 0.01, then 2.4 and 2.0: dt = 0.02 is outside the asymptotic regime.
- **Force error at the diagnostics** (median over the run, rel L2): `e04` 1.9·10⁻⁶, `k8` 2.5·10⁻⁷, `p32` 7–8·10⁻⁸. That is about 8× better for `k8` and 22–26× better for `p32`, without measurable effect on the energy. *(Corrected in E08: this line first said 22–26× for both kernels.)*

**N = 100,000 demonstrations (FP32 state):**

| run | max \|ΔE/E\| (`e04` / `k8` / `p32`) | \|ΔP\| / Σm\|v\| (`e04` / `k8` / `p32`) | COM drift (`e04` / `p32`) | force rel L2 (`e04` / `p32`) |
|---|---|---|---|---|
| collapse, dt 0.001 | 2.16·10⁻³ (all, at t = 1.10 = 0.99 t_ff) | 2.3·10⁻⁴ / 2.5·10⁻⁵ / 2.3·10⁻⁶ | 1.1·10⁻³ / 4.0·10⁻⁶ | 5.1·10⁻⁶ / 1.6·10⁻⁷ |
| collapse, dt 0.002 | 8.64·10⁻³ (all) | 2.3·10⁻⁴ / 2.5·10⁻⁵ / 2.3·10⁻⁶ | 1.1·10⁻³ / 3.9·10⁻⁶ | 5.0·10⁻⁶ / 1.6·10⁻⁷ |
| Plummer, dt 0.005 | 1.30 / 1.23 / 1.25 ·10⁻⁷ | 5.2·10⁻⁷ / 4.6·10⁻⁸ / 8.2·10⁻⁹ | 2.1·10⁻⁶ / 3.5·10⁻⁸ | 4.6·10⁻⁶ / 1.5·10⁻⁷ |
| Plummer, dt 0.01 | 5.33 / 5.31 / 5.31 ·10⁻⁷ | 5.2·10⁻⁷ / 4.6·10⁻⁸ / 5.2·10⁻⁹ | 2.1·10⁻⁶ / 1.2·10⁻⁸ | 4.6·10⁻⁶ / 1.5·10⁻⁷ |

- `e00` and `e04d` are bitwise identical to `e04` (state hash at every diagnostic).
- **Momentum is where force accuracy pays off.** KDK leapfrog with pairwise forces conserves P exactly in exact arithmetic, for any dt. In FP32 two things break it: the non-antisymmetric part of the force summation error, and the rounding of the FP32 state update (v += h·a). At N = 100,000 the drift falls 10× with K = 8 and 60–100× with P = 32 (the force error falls about 8× and 29×; the momentum ratios are not proportional to it). *(Corrected in E08: this paragraph first said the drift measures only the force error. The FP64-state controls show that holds for `e04` and for every kernel in the collapse, but not for `k8`/`p32` in the Plummer runs. There the state rounding is 3–225× larger than the force contribution at N = 16,384, and 6× for `p32` at N = 100,000; see Stage E08.)*
- The collapse amplifies it: the largest forces and the largest summation errors arise in the dense core. `e04`'s centre of mass moves 1.1·10⁻³ length units by t = 4.
- In the 16,384-particle collapse the cause is the force, not the state: with FP64 state `e04` has the same drift, 2.9·10⁻⁵ to 1.1·10⁻⁴ depending on the seed, while `k8` gives 7·10⁻⁷ and `p32` 5·10⁻⁸. *(Corrected in E08: first quoted only seed 3, and stated without the Plummer exception above.)*

**Physics:**
- **Collapse:**
  - Before shell crossing, the 50% and 90% Lagrangian radii follow the homogeneous cycloid within 0.04% and 0.67% (t ≤ 0.8 t_ff).
  - Maximum compression comes at ≈ 1.1 t_ff (diagnostic at t = 1.2 = 1.08 t_ff; the diagnostics are 0.09 t_ff apart), with the 10% radius at 0.022 ≈ ε. The energy error peaks at the diagnostic at 0.99 t_ff (the steepest part of the infall).
  - After the bounce, a large fraction of the mass is ejected: the 90% radius goes from 0.40 to 12 by t = 4. The density centre of the 10,000-particle subsample (ρ ≈ 4–5·10³ inside r < ε) moves away from the subsample centre of mass at ≈ 0.05 per unit time (offset 0.14 at t = 3.6). That is 80× faster than the numerical centre-of-mass drift. E07 read this as recoil against the ejected mass; that reading was an interpretation, measured for `e04` and one seed only, and the subsample's own centre wanders by about 0.05. *(Corrected in E08, which measured it directly: the bound mass moves with momentum equal and opposite to the unbound mass, 31–61× the numerical momentum error, at a constant 0.06 per unit time for this seed; see Stage E08.)*
  - The whole-system virial ratio 2T/|W| at t = 4 is 1.68. E07 attributed this to the unbound ejecta without measuring it. *(E08 measured it: 27.6% of the mass is unbound at t = 4, and the bound set alone has 2T/|W| = 0.76.)*
- **Plummer:** 10/50/90% Lagrangian radii stay within 1.01%, 0.73% and 0.64% of t = 0 for 10 time units; 2T/|W| = 0.993–1.001. The density profile matches the analytic Plummer profile over 8 decades of density.
- **FTZ domain:** no subnormal coordinate, velocity or mass in any diagnostic. The maximum radius is 22.9 (s would need r ≳ 10¹¹ to underflow). `e04` and `e04d` are bitwise identical in **54/54** runs, the whole trajectory.

**End-to-end performance** (perf mode, medians of 3 interleaved repeats; median clock 2,385 MHz, 171 W):

| N | `e00` | `e04` | `e04d` (FTZ off) | `k8` | `p32` |
|---:|---:|---:|---:|---:|---:|
| 1,024 steps/s | 19,976 | 50,804 | 43,479 | 49,199 | **117,398** |
| 16,384 steps/s | 1,143 | 3,379 | 2,905 | 3,281 | **3,553** |
| 100,000 steps/s | 81.4 | **121.1** | 104.9 | **121.1** | 92.5 |
| 100,000 G interactions/s | 814 | 1,211 | 1,049 | 1,211 | 925 |

- At N = 100,000 the force kernel is 99.89–99.94% of the step. Kick + drift takes 3.4–5.3 µs and the second kick 3.6–3.7 µs.
- End-to-end, 300 steps with upload and download take 2.49 s (`e04`).
- At N = 1,024 the integration launches matter: `p32`'s force takes 6.9 µs of an 8.5 µs step. `p32` is 2.31× `e04` in steps/s.
- **Diagnostics are expensive:** one FP64 energy diagnostic costs 0.70 s at N = 100,000, the price of 86 `e04` force evaluations. In the conservation runs, diagnostics were 21–79% of the wall time, which is why performance is measured separately.
- **Snapshots:** writing one 1.2 MB snapshot (D2H + write to the pod's `/workspace` volume) takes 94–118 ms in perf mode and 0.4 s inside the sweeps.
- **Memory:** state = 48·N bytes (4.8 MB at N = 100,000; the allocator rounds to 2 MiB pages: 6.3 MB delta). FP64 diagnostic buffers add 96·N bytes.
- **Sweep timing:** the step loops inside the sweeps ran up to 6% faster than in perf mode, because the GPU cools during diagnostics. Only perf-mode numbers are used for speed.

### Stage E07 hypothesis evaluation (criteria as pre-registered in §03)
- **H0 (integrator and reference correctness): PARTIAL.**
  - (a) Supported: GPU FP64 = CPU FP64 bitwise.
  - (b) Falsified on the convergence order: the circular two-body slope is 3.98, not 2.0 ± 0.1, because the dt² term is a constant offset on a circular orbit. No secular drift; phase error linear and ∝ dt².
  - (c) Falsified for N = 3: `k8`/`p32` differ from `e04` through FMA contraction. It holds for N = 2 and for `e00`/`e04d`.
- **H1 (FP32 floor at small N): FALSIFIED as stated.**
  - The FP32-state floor exists (10⁵–10⁶× the FP64 error at T/1024 and T/2048), and FP64 state removes 99.84% of the excess.
  - But the floor already dominates at T/128 (8.8× the FP64 error) and is visible at T/64 (+20%), where agreement within 10% was predicted.
- **H2 (FTZ domain): SUPPORTED.** 54/54 bitwise-identical trajectories, 0 subnormals, maximum radius 22.9.
- **H3 (time-step convergence): collapse SUPPORTED (2.00–2.03), Plummer FALSIFIED (2.79–3.11).** The Plummer slope is steepened by the non-asymptotic dt = 0.02 point.
- **H4 (force accuracy does not buy energy conservation): NOT SUPPORTED as stated, NOT FALSIFIED.**
  - Ratios to `e04` are 0.99–1.07 everywhere except the finest Plummer dt: 0.0025 at N = 16,384 (`k8` 0.93–0.97, `p32` 0.86–0.94) and 0.005 at N = 100,000 (`k8` 0.94).
  - Never ≤ 0.8 in all seeds. The improvement appears only where FP32 state rounding has started to matter, and is ≤ 14%.
- **H5 (integration error dominates): SUPPORTED.** Production/pure-integration ratio 0.90–1.12 for Plummer dt ≥ 0.005 and 1.000 for every collapse dt. At Plummer dt = 0.0025 (outside the criterion) it is 0.86–2.0.
- **H6 (short-horizon trajectories): PARTIAL.**
  - (a) Supported: 2.4·10⁻⁷ ≤ 10⁻⁵.
  - (b) Falsified: with FP64 state `k8`/`p32` are 1.9× closer, not ≥ 3×.
  - (c) Supported: with FP32 state the ratio is 1.00.
- **H7 (P, L, centre of mass): FALSIFIED as stated; exploratory part SUPPORTED.**
  - The 10⁻⁵ bounds are violated by `e00`/`e04`/`e04d` in the collapse (ΔP 2.3·10⁻⁴, ΔL 3.3·10⁻⁴, centre of mass 1.1·10⁻³ at N = 100,000; 1.1·10⁻⁴ at N = 16,384) and by `k8` at N = 100,000 (2.5·10⁻⁵).
  - They are also violated by FP32 *state* rounding in the few-body runs: figure-eight centre-of-mass drift 1.4–1.6·10⁻⁴, two-body ΔL 1.8·10⁻⁵; FP64 state brings both under 3·10⁻⁶.
  - `p32` stays within all bounds in every N ≥ 1,024 run.
  - Exploratory: `k8`/`p32` reduce |ΔP| by 9–11× and 60–100× vs `e04` at N = 100,000 (predicted ≥ 2×).
- **H8 (physics checks): PARTIAL.**
  - Collapse cycloid (≤ 0.67%), minimum-radius time (1.08 t_ff), max-ΔE timing (0.99 t_ff) and every Plummer check are supported.
  - The collapse virial ratio at t = 4 is 1.68, outside [0.8, 1.2]. The bound core was not separated in E07. *(E08: unbound mass 27.6%; bound-set ratio 0.76, still outside the range.)*
- **H9 (performance): SUPPORTED.**
  - Force share 99.89–99.94% at N = 100,000.
  - `k8`/`e04` steps/s 1.000; `e04` > `p32` > `e00`, with `e04`/`e00` = 1.49.
  - `p32`/`e04` = 2.31 at N = 1,024.
  - One diagnostic costs 86 force evaluations; state = 48·N bytes.

**Answers to the research questions.**
1. **Evolution:**
   - The Plummer sphere stays in equilibrium for 10 time units (≈ 3.5 crossing times): Lagrangian radii within 1%, virial ratio within 0.7%, density matching the analytic profile.
   - The cold sphere collapses as the homogeneous cycloid predicts until shells cross. It reaches maximum compression at ≈ 1.1 t_ff, at the softening scale, then bounces, throws out a large fraction of its mass (E08: 27.6% unbound), and leaves a dense core that drifts away from the centre of mass (E08: with momentum balancing the ejecta's).
2. **Force accuracy and conservation:**
   - **Not for energy.** E05/E06's better forces (about 8× for K = 8, 22–26× for P = 32) change max |ΔE| by ≤ 1% at most time steps and by ≤ 14% at the finest Plummer step.
   - **Yes for momentum and angular momentum,** which the leapfrog conserves exactly in exact arithmetic. At N = 100,000, momentum drift is 10× (K = 8) and 60–100× (P = 32) lower. Angular-momentum drift is 6.7× (K = 8) and 64–67× (P = 32) lower in the collapse, and 14–15× and 22–28× lower in the Plummer runs. Where the FP32 state rounding is larger than the force error (P = 32 in the Plummer runs), these ratios measure the state floor, not the force. *(Corrected in E08.)*
3. **Which error dominates:**
   - Time-integration error dominates the energy error at every practical dt.
   - FP32 rounding of the *state* (not of the force) takes over only at small dt (two-body ≤ T/128, Plummer 0.0025), and FP64 state removes it.
   - Force summation error dominates momentum, angular-momentum and centre-of-mass errors in the collapse.
4. **Performance:**
   - At N = 100,000: 121 steps/s (1.21·10¹² interactions/s) with `e04` or `k8`; the force evaluation is > 99.8% of the step. `k8` costs nothing measurable and gives 10× better momentum conservation, so it is the better production kernel at this N.
   - At N = 1,024, `p32` gives 117,000 steps/s (2.3× `e04`).
   - One FP64 diagnostic costs as much as 86 steps, so diagnostics must be sparse and timed separately.

**Limitations:**
- Single GPU and toolkit.
- One seed at N = 100,000; three seeds at N = 16,384.
- Fixed global time step (no individual or adaptive steps).
- Softening ε = 0.02 for every workload, so close encounters are unresolved by design.
- The Plummer equilibrium assumption ignores softening.
- The bound mass after the collapse was not separated from the ejecta in E07 (the virial ratio includes both); E08 did this.
- The collapse density profile uses a 10,000-particle subsample.
- Energy errors are sampled at the diagnostics only, so peaks between diagnostics are missed.
- The renders are simulation output (rendered from the stored snapshots), not observations; the colour mapping, glow and camera are presentation choices.

### Stage E08 (2026-12-11/12): external baseline (NVIDIA CUDA Samples `nbody`) and final reproducibility review
Full tables: [results/e08/summary.md](results/e08/summary.md) (generated by `benchmarks/e08_analyze.py` from the raw JSONL files). Plots: [results/e08/plots/](results/e08/plots/). Hardware, toolkit and power cap as in E00–E07 (RTX PRO 4500 Blackwell, sm_120, 200 W, nvcc 12.8). Telemetry while the GPU was busy: median SM clock 2,745 MHz, median power 146 W, max 204.8 W.

**External baseline (provenance).**
- `NVIDIA/cuda-samples` at commit `0ec046d5e99d7214cc8e9fbac2cc1e66f3019878` (2026-11-04, "Post v13.5 (#470)"), sample `cpp/5_Domain_Specific/nbody`; BSD 3-Clause licence. The licence and the two device-code files are vendored unmodified in [external/nvidia_cuda_samples_nbody/](external/nvidia_cuda_samples_nbody/) with their sha256; `nbody.cpp` (host demo) is not copied, only hashed.
- What the sample does (read from the source, not assumed):
  - force: one thread per body, shared-memory tiles of `blockDim.x` positions, `#pragma unroll 128`, `rsqrtf`, ε² in `__constant__` memory, self-term included (it contributes zero because the softened distance is nonzero);
  - step: the force and the update are fused in one kernel (`integrateBodies`), semi-implicit (symplectic) Euler, `v += a·dt; v *= damping; x += v·dt`, first order;
  - precision: FP32 by default, FP64 with `-fp64`;
  - flags from its CMake: `-O3 -DNDEBUG -lineinfo -std=c++17 --extended-lambda`, no `-ftz`, no fast math;
  - N must be a multiple of the block size; the sample rounds N up (100,000 → 100,096) and fills the extra bodies with random data;
  - demo 0 parameters: dt 0.016, ε 0.1, damping 1.0; `-benchmark` runs one untimed step and then times 10 iterations by default.
- It was built unmodified with its own CMake. The GL/GLUT/GLEW development packages were unpacked into a private directory (`apt-get download` + `dpkg -x`); nothing was installed system-wide.

**Adaptations in the matched harness** (every one listed; the extracted device code is never edited, and the build checks that it is a verbatim substring of the pinned file):
- M1: a force-only wrapper kernel that calls the unmodified `computeBodyAccel` and stores the acceleration.
- M2: zero-mass padding bodies up to a multiple of the block size, instead of the sample's extra random bodies.
- M3: our ε² = (0.02f)² and our particle data.
- M4: damping = 1 (the sample's demo-0 value).
- M5: the NVIDIA force inside our KDK step (matched-integrator control).
- M6 (added during E08, a flag control): the same extracted source compiled with `-ftz=true`.

**Harness validity (H0).**
- (a) The SASS of `integrateBodies<float>` in the harness and in the object built by the sample's CMake: 2,424 instructions each, identical opcode for opcode and, after normalising whitespace and branch targets, identical instruction text.
- (b) Fused step, harness vs the unmodified binary's own reported time: 0.995–1.005 at N ≤ 8,192, but 0.978, 0.982, 0.980, 0.968 at N = 16,384 … 100,000. A follow-up (not pre-registered, [window_test.txt](results/e08/window_test.txt)) alternated both programs with the same timed window at N = 100,000: 10 steps 8.324 vs 8.345 ms (ratio 0.998), 100 steps 8.878 vs 8.884 ms (0.999). The sample's default 10-step window is 6.7% faster per step than a 100-step window, because a short burst finishes before the power cap lowers the clock. The 3% gap is the window length, not the harness.
- (c) Zero-mass padding (N = 16,384 + 256): 0 differing force or state entries.
- (d) NVIDIA force error vs FP64 ≤ 4.6·10⁻⁶ relative L2 at every N.

**Force-only time** (ms, median of 3 repeats × 30 interleaved launches, cube input; selected columns):

| N | E00 naive | E04 `t_e04` B=256 | E05 `t_k8u16` | best E06 | NVIDIA best block (sample flags) | NVIDIA B=256 with `-ftz=true` (M6) |
|---|---:|---:|---:|---:|---:|---:|
| 256 | 0.01134 | 0.007744 | 0.008512 | 0.004384 (`cn_p32_b128`) | 0.007328 (B=128) | 0.007712 |
| 1,024 | 0.05155 | 0.02098 | 0.02118 | 0.006224 (`cn_p32_b128`) | 0.01894 (B=128) | 0.01901 |
| 4,096 | 0.2167 | 0.07299 | 0.0763 | 0.02242 (`cn_p16_b128`) | 0.0648 (B=128) | 0.06611 |
| 16,384 | 0.8816 | 0.2843 | 0.2945 | 0.2621 (`cn_p32_b256`) | 0.3028 (B=256) | 0.2572 |
| 32,768 | 1.843 | 1.027 | 1.037 | 1.087 | 1.134 (B=256) | 0.9958 |
| 65,536 | 5.355 | 4.109 | 4.12 | 4.225 | 4.221 (B=128) | 4.018 |
| 100,000 | 12.56 | 8.173 | 8.16 | 10.12 (`cn_p8_b64`) | 9.035 (B=256) | 8.046 |

- At N ≥ 16,384, `t_e04` is 2.7–10.5% faster than the NVIDIA kernel at its best block size (1.224 vs 1.107·10¹² useful interactions/s at N = 100,000).
- **The whole gap is the flush-to-zero flag.** The sample is built without `-ftz`, so each interaction keeps the rsqrt subnormal guard: SASS per interaction 5 FFMA, 6 FMUL, 4 FADD, 1 FSETP. Compiled with `-ftz=true` (M6), it has 5 FFMA, 4 FMUL, 4 FADD, 0 FSETP, the same mix as E04, and becomes 1.6–3.2% *faster* than `t_e04` at N ≥ 32,768 (nv_ftz / t_e04: 0.97–0.98 in time). FTZ alone speeds the NVIDIA kernel up by 1.11–1.18×. Our FTZ-off control `t_e04d` is 3–12% slower than the NVIDIA kernel at the same flags. With equal flags, the two one-thread tiled designs are within a few percent of each other, in either direction depending on N and block size; E04's advantage is a compiler flag, which NVIDIA documented for softened N-body in 2013 (Harris, CUDA Pro Tip).
- At small N, the cooperative E06 kernels beat the NVIDIA kernel by 1.67× (N = 256), 2.46× (512), 3.04× (1,024), 3.77× (2,048), 2.89× (4,096), 1.88× (8,192), 1.15× (16,384). At N ≥ 32,768 they are 0.89–1.04×.
- Registers and theoretical occupancy (occupancy API): NVIDIA, `t_e04` and `t_e04d` 40 registers, occupancy 1.0 at every block size; `t_k8u16` 56 registers, 0.667; cooperative naive kernels 36 registers, 1.0. No kernel spills. The NVIDIA kernel unrolls 128 interactions (2,400 SASS instructions for the force-only function) against E04's 7 copies in 200 instructions; at equal flags this makes no measurable difference.

**Force accuracy (same inputs, GPU FP64 reference).**
- NVIDIA vs `t_e04`: error ratio 1.0000 at every N and both inputs. The forces are **bitwise identical at all 18 power-of-two N** (cube and Plummer), and differ only in the last bits at N = 100,000 (ratio 1.0001). Reason: with m = 1/N a power of two, m·r⁻³ is exact whichever way it is associated (E04 computes ((m·r⁻¹)·r⁻¹)·r⁻¹, NVIDIA m·((r⁻¹·r⁻¹)·r⁻¹)), and the remaining operations are the same in the same order. The NVIDIA results are also bitwise equal across block sizes and with `-ftz=true` on these inputs.
- `t_k8u16` (E05 K = 8) is 2.2–7.9× more accurate than NVIDIA, rising with N (7.5–7.9× at N ≥ 16,384); `cn_p32` (P = 32) is 2.3–29×. At N = 100,000: NVIDIA 4.59·10⁻⁶, K = 8 5.82·10⁻⁷, P = 32 1.57·10⁻⁷.

**Full simulation step** (Plummer seed 1, dt = 0.005, no diagnostics; steps/s):

| N | NVIDIA fused step, best block | NVIDIA fused, `-ftz=true` | KDK + `t_e04` | KDK + best E06 | KDK + `t_k8u16` |
|---|---:|---:|---:|---:|---:|
| 256 | 231,950 (B=128) | 209,200 (B=256) | 124,990 | 137,580 (`cn_p16_b128`) | 124,550 |
| 1,024 | 69,710 (B=128) | 62,380 (B=256) | 51,040 | 130,210 (`cn_p16_b128`) | 49,410 |
| 4,096 | 18,210 (B=128) | 16,240 (B=256) | 14,080 | 46,770 (`cn_p16_b128`) | 13,600 |
| 16,384 | 3,340 (B=256) | 3,648 | 3,327 | 3,534 (`cn_p32_b256`) | 3,239 |
| 100,000 | 110.1 (B=256) | 122.3 | 120.4 | 97.0 (`cn_p8_b64`) | 120.4 |

- At N = 100,000 our KDK step with `t_e04` takes 0.914× the time of the NVIDIA fused step at B = 256 (120.4 vs 110.1 steps/s); NVIDIA's step with `-ftz=true` reaches 122.3 steps/s, 1.6% above ours. KDK with the NVIDIA force takes 1.10× the time of KDK with `t_e04`: the large-N step gap is again the force kernel's flags.
- At N ≤ 2,048, the single fused launch beats our three-launch KDK step with a one-thread kernel (KDK + `t_e04` takes 1.55×, 1.19×, 1.11×, 1.07× the time at N = 256 … 2,048). With the cooperative kernels, KDK is 1.87× faster at N = 1,024 and 3.49× at 2,048, but **at N = 256 the NVIDIA fused step at B = 128 (4.31 µs) beats every KDK configuration (best 7.27 µs) by 1.7×**, and at N = 512 they tie. There, launch overhead, not the force, sets the step time.
- The unmodified sample with `-fp64` takes 0.947 / 3.78 / 15.11 ms per step at N = 1,024 / 4,096 / 16,384: 52–56× the sample's FP32 time at B = 256.

**Integrators at N = 16,384** (3 seeds; KDK with `t_e04` = the E07 path; KDK with the NVIDIA force = M5; NVIDIA fused symplectic Euler):
- KDK with the NVIDIA force is **bitwise identical** to KDK with `t_e04` at all 828 diagnostics (m = 2⁻¹⁴), and the E08 harness reproduces the E07 recorded state at all 828 common diagnostics.
- The fused first-order step has a 79–310× larger max |ΔE/E| than KDK at the same dt (Plummer dt 0.005: 1.0·10⁻⁴ vs 4.5·10⁻⁷; collapse dt 0.001: 0.147 vs 9.4·10⁻⁴). Fitted order: fused p = 1.17 (Plummer) and 1.02 (collapse); KDK p = 2.04.
- Momentum drift is the same in both schemes (ratio 0.91–1.23): it comes from the force summation and the FP32 state, not from the integrator.
- So at equal dt, the NVIDIA demo step is not a substitute for KDK when energy accuracy matters. Matching KDK's energy error at dt = 0.005 would need a fused-step dt roughly 100× smaller (225^(1/1.17)), by the fitted scaling (an extrapolation, not measured).

**Momentum drift at N = 100,000, FP32 vs FP64 state (same kernels; corrects E07).**

| workload | kernel | \|ΔP\|/Σm\|v\| FP32 state | FP64 state | ratio |
|---|---|---:|---:|---:|
| Plummer, dt 0.005 | e04 | 5.20·10⁻⁷ | 5.18·10⁻⁷ | 1.00 |
| Plummer, dt 0.005 | k8 | 4.64·10⁻⁸ | 4.40·10⁻⁸ | 1.05 |
| Plummer, dt 0.005 | p32 | 8.25·10⁻⁹ | 1.37·10⁻⁹ | 6.02 |
| collapse, dt 0.002 | e04 / k8 / p32 | 2.30·10⁻⁴ / 2.49·10⁻⁵ / 2.29·10⁻⁶ | same | 1.00 |

- In the collapse and for `e04` everywhere, the force summation sets the momentum drift. For `p32` in the quiet Plummer model, FP32 state rounding dominates (6× in P, 12× in L). At N = 16,384 (E07 data) FP32 state dominates for both `k8` and `p32` in Plummer. The momentum errors reported in E07 therefore include finite-precision state updates; they are not pure force errors.

**Cold collapse: ejecta, virial ratio and recoil (testing E07's interpretations).** Iterative unbinding with the bound set's own FP64 potential; core = 10% of bound mass nearest the shrinking-sphere density centre; diagnostics every 0.5 time units, so the collapse itself (≈ 1.1 t_ff, between t = 1.0 and 1.5) is not resolved.
- The E08 run of the 100,000-particle collapse (seed 1, dt 0.001) reproduces the E07 state hash at 41/41 common times.
- Unbound mass at t = 4: 27.6% (seed 1), 26.6%, 27.3% at N = 100,000; 20.6%, 26.4%, 26.5% at N = 16,384. It is set by t = 1.5 and changes by ≤ 0.3 percentage points afterwards. Joyce, Marcos & Sylos Labini (2009) report about 20–25% ejected mass for this class of cold uniform collapses; our fraction is in that range (consistency, not a new result).
- Virial ratio 2T/|W| after the collapse: all mass 1.64–1.69 at N = 100,000 (E07 reported 1.68) and 1.57–1.64 at 16,384; bound set only 0.69–0.91, and 0.71–0.85 at t = 4. **The unbound ejecta explain why the total exceeds 1. The bound set is not virialized at t = 4 (2T/|W| ≈ 0.8, not 1)**, so E07's implied "bound core in equilibrium" is not supported.
- Momentum balance: |P_bound + P_unbound| ≤ 3.2% of |P_bound| at t = 4 (1.6% for seed 1); |P_bound| is 31–61× the run's total numerical |ΔP| at N = 100,000 (593–860× at 16,384); the dense core moves with the bound centre of mass (cos 0.986 for seed 1 at t = 4; 0.89–0.998 across all runs at t = 4). The bound remnant's speed is constant after t ≈ 1.5: 0.060 / 0.201 / 0.241 (N = 100,000, seeds 1–3), 0.075 / 0.228 / 0.279 (16,384). Halving dt changes the displacement by 0.3%.
- So the bound remnant **does recoil against the asymmetric ejecta**, with momentum balanced to ≤ 3.2% and far above the numerical drift. That is a measured consequence of momentum conservation, not an artefact.
- *What seeds the asymmetry is not established.* If it were Poisson noise, the recoil speed should fall as √N (expected 16k/100k ratio 2.47); measured median ratio 1.13. The directions differ between seeds (56–135°). A design flaw limits this test: the N = 16,384 and 100,000 runs with the same seed share their first 16,384 positions, so the two N are not independent. Prior literature search found no published measurement of this recoil; it is reported as an observation, not a discovery.

**Reproducibility (H8).**
- (a) Clean rebuild with the documented E07 commands in a fresh directory (`benchmarks/e08_repro.sh`), compared with the stored results:
  - Plummer N = 1,024 sweep: 972/972 state hashes;
  - collapse decomposition (16,384, seed 1): 656/656;
  - 100,000 collapse: 41/41;
  - 0 records with a different energy or position error;
  - all 201 snapshots: sha256 identical;
  - E07 checks: 57/57 records identical apart from timing, 56/56 pass.
  - (The first comparison attempt pointed at the wrong reference directory and stopped with a FileNotFoundError; the script gained `REF` and `COMPARE_ONLY=1` and the comparison was rerun on the same rerun outputs.)
- (b) Every stage analyzer (E00–E07) rerun on the stored raw data: 26/26 summary and CSV files and 19/19 plots byte-identical, all 8 exit 0 ([analyzer_regeneration.txt](results/e08/repro/analyzer_regeneration.txt)). The E07 render (MP4, poster, two montages, 32 subsampled snapshots) regenerated from the snapshots is byte-identical ([render_regeneration.txt](results/e08/repro/render_regeneration.txt)).
- (c) E07 perf mode (steps/s, one repeat vs the median of three): 0.996–1.000 for 14 of 15 points. `p32` at N = 1,024 gave 1.116. The E07 reference itself ranged 113,702–133,572 steps/s over its three repeats there, and the rerun (131,012) lies inside that range; this configuration is launch-bound (≈ 8 µs per step) and noisy. Its cause was not isolated.
- **Durable storage:** the 302 full E07 snapshot files (346 MB) and all 19 Nsight Systems reports were copied from the pod to a local directory outside the repository and verified file by file against the pod's sha256 (302/302 and 19/19, [archive_verification.txt](results/e08/repro/archive_verification.txt)). They are not in git because of size.
- Sanitizer (memcheck, racecheck, synccheck, initcheck on the force harness; memcheck on the step harness): 0 errors. Nsight Compute: still `ERR_NVGPUCTRPERM`; not bypassed.

### Stage E08 hypothesis evaluation (criteria as pre-registered in §03)
- **H0 (harness validity): PARTIAL.** (a) SASS identical: supported. (b) ±3% at N ≥ 16,384: falsified as registered (0.968 at N = 100,000); the follow-up window test shows the cause is the sample's 10-step timing window under the power cap, and with equal windows the harness matches to 0.2%. (c) Padding inert: supported. (d) Accuracy ≤ 10⁻⁵: supported.
- **H1 (large-N parity, force only): FALSIFIED.** NVIDIA's best block takes 1.10× (N = 32,768) and 1.11× (100,000) the time of `t_e04` in all repeats (1.03× at 65,536, inside the band). The M6 control explains all of it: with `-ftz=true` the NVIDIA kernel is at parity or 2–3% faster than ours.
- **H2 (small-N cooperative advantage): SUPPORTED.** 1.67× and 2.46× at N = 256 / 512 (≥ 1.5 required); 3.04×, 3.77×, 2.89× at N = 1,024 / 2,048 / 4,096 (≥ 2.0). The method is not new: GPU Gems 3 §31.4.1 already splits each body over several threads for small N (see prior work below).
- **H3 (accuracy): PARTIAL.** (a) Within 2×: supported; the predicted non-identity was falsified (bitwise identical at every power-of-two N). (b) K = 8 ≥ 10× more accurate at N ≥ 16,384: falsified (7.5–7.9×). The prediction relied on E07's "22–26×" claim for K = 8, which this audit corrected to about 8×. (c) Net force within 2×: supported.
- **H4 (full step): SUPPORTED.** (a) 0.914 ≤ 0.97. (b) 2.23× at B = 256, 1.81× against NVIDIA's best block. (c) 1.55, 1.19, 1.11, 1.07 ≥ 1.05. Caveat: (a) holds against the sample's default flags only; with FTZ the NVIDIA fused step is 1.6% faster.
- **H5 (integrator): SUPPORTED.** Energy ratio 225 / 298 / 156 (≥ 10); fused order p = 1.17; KDK + NVIDIA force = KDK + `t_e04` bitwise; ΔP ratio 0.91–1.23.
- **H6 (momentum source at N = 100,000): PARTIAL.** Plummer: `p32` falls 6.0× with FP64 state (state-dominated, supported); `k8` only 1.05× (falsified: force-dominated at N = 100,000). Collapse: 1.00 for both (supported).
- **H7 (E07's collapse interpretations): PARTIAL.** (a) 41/41 hashes: supported. (b) Unbound mass 27.6% ≥ 5%: supported. (c) Q_bound in [0.8, 1.2]: falsified (0.764). (d) Momentum balance, size above drift, core alignment: supported. (e) √N scaling: falsified (1.13 vs [1.5, 4]); direction scatter > 30°: satisfied. (f) dt robustness: supported (0.997).
- **H8 (reproducibility): PARTIAL.** (a) and (b): supported, every hash and every byte. (c): falsified at 1 of 15 points (`p32`, N = 1,024, 1.116, inside the reference's own spread); the other 14 are within 0.4%.

### Stage E08 answers
- **Against NVIDIA's sample with its own flags,** our best kernels are faster at every N. At large N it is 1.10× force-only (E04) and 1.09× per step (KDK + E04). At small N, the E06 cooperative kernels give 1.7–3.8× force-only and up to 3.5× per step.
- **At equal compiler flags,** the large-N difference disappears. NVIDIA's kernel with `-ftz=true` is 1.6–3% faster than E04 at N ≥ 32,768, and its fused step is 1.6% faster at N = 100,000. The large-N "optimization" over NVIDIA is a flag, not an algorithm.
- **At N = 256 NVIDIA's fused single-launch step is the fastest configuration measured** (1.7× our best). At N ≤ 2,048 it beats KDK with one-thread kernels.
- **Accuracy:** the NVIDIA force has the same error as E00/E04 (identical arithmetic); K = 8 and P = 32 are 7.5–7.9× and up to 29× more accurate at large N at ≤ 1% time cost for K = 8 at N ≥ 32,768 and with a large-N penalty (P = 32). NVIDIA's first-order step has 80–310× the energy error of KDK at equal dt.

### Recommended configurations on this GPU (by workload size and accuracy requirement)

| N | Throughput first (accuracy of E00) | Better force accuracy at about the same speed | Most accurate force |
|---|---|---|---|
| ≤ 512 | NVIDIA-style fused single-kernel step at B = 128 (first-order, so only with small dt or for visualization), or KDK + `cn_p32`/`cn_p16` (second-order; about 1.7× slower at 256, equal at 512) | KDK + `cn_p16_b128` / `cn_p32_b256` (P = 16–32 gives K = 16–32 accuracy) | same |
| 1,024–8,192 | KDK + cooperative naive (`cn_p16_b128`/`cn_p32_b128` up to 4,096; `cn_p8_b64` at 8,192): 1.5–3.5× NVIDIA's fused step | same (P ≥ 8 is K ≥ 8 accurate) | `cn_p32` |
| 16,384 | KDK + `cn_p32_b256` (marginal: 1.06× NVIDIA fused) or `t_e04` | KDK + `cn_p32_b256` | `cn_p32_b256` |
| ≥ 32,768 | KDK + `t_e04` (E04) or NVIDIA's kernel compiled with `-ftz=true`; equal within 3% | KDK + `t_k8u16` (E05 K = 8): same speed, 7.5–7.9× lower force error, about 10× lower momentum drift | `cn_p32_b256`: 1.06–1.07× the time at 32,768–65,536, 1.32× at 100,000 |

- **Energy accuracy is set by dt, not by the force kernel:** use KDK and choose dt (error ∝ dt²); E07 showed FP32 production runs within 0.90–1.12 of pure FP64 at practical dt.
- **Momentum-sensitive or long runs:** K = 8 or P = 32 forces plus FP64 state. In quiet systems FP32 state rounding becomes the limit as soon as the force sum is accurate.
- **Very small dt or very long runs:** FP64 (or compensated) state; see E07's FP32 state-rounding floor.
- **Always compile force kernels with `-ftz=true`** after checking that no physically meaningful subnormals occur (E04 diagnostics).

### Prior work (checked before claiming anything new; markers: read = source opened, abstract = abstract or snippet only)
- Nyland, Harris & Prins (2007), *Fast N-Body Simulation with CUDA*, GPU Gems 3, ch. 31 (read). This is the design of the NVIDIA sample. **§31.4.1 "Improving Performance for Small N" uses several threads per body**, with the partial forces summed in shared memory (+44% at N = 1,024 with two threads). Its companion code's `multithreadBodies` shipped in older CUDA SDKs. **E06's cooperative kernels are a warp-shuffle variant of that idea, not a new method.**
- Harris (2013), *CUDA Pro Tip: Flush Denormals with Confidence*, NVIDIA developer blog (read): FTZ on a softened N-body kernel gives identical results and is faster. E04 and the M6 control reproduce this on sm_120.
- Higham (1993), *The accuracy of floating point summation*, SIAM J. Sci. Comput. 14(4), 783 (abstract): error bounds for recursive, pairwise and multi-accumulator summation, the basis of E05/E06's accuracy result.
- Gaburov, Harfst & Portegies Zwart (2009), SAPPORO, arXiv:0902.4463 (read): GPU direct N-body with double-single arithmetic for accuracy.
- Hernquist (1987), ApJS 64, 715, and Dehnen (2000), ApJ 536, L39 (abstract): momentum non-conservation of approximate (tree) forces; direct summation conserves momentum only up to rounding.
- Brasser et al. (2023), arXiv:2309.08217 (read): FP32 forces give about the same energy error but much worse angular-momentum conservation than FP64; consistent with E07/E08.
- Portegies Zwart & Boekholt (2014), ApJL 785, L3 (abstract): statistical reliability of N-body results despite chaos; why we compare conserved quantities and statistics, not trajectories.
- Joyce, Marcos & Sylos Labini (2009), MNRAS, arXiv:0811.2752 (read): cold uniform collapse ejects about 20–25% of the mass, growing slowly with N; no core recoil discussed. van Albada (1982), MNRAS 201, 939 (abstract): the classic cold-collapse study.
- Springel et al. (2021), GADGET-4, arXiv:2010.03567 §2.10 (read): single-precision coordinates are inadequate for precise long integrations; consistent with E07's state-rounding finding.
- **Novelty:** none claimed. Every method used here has a precedent; the contribution of this experiment is a controlled, reproducible measurement on one sm_120 GPU with raw data, including the finding that the measured large-N advantage over NVIDIA's sample is a compiler flag. The literature search was done with web search and is not exhaustive.

### Stage E08 limitations
- One GPU, one toolkit (nvcc 12.8), one driver; clocks are not lockable and the 200 W cap makes short timing windows faster (window test).
- The NVIDIA sample is compared at its own flags and with one flag change (M6). Other variants (its `-fp64` path, its multi-GPU path, newer architectures' tuned block sizes) were timed only unmodified (`-fp64`) or not at all.
- The sample's own physics demo (ε = 0.1, its initial conditions, dt 0.016) was not evaluated for accuracy; all accuracy comparisons use our inputs (M3).
- A fused KDK kernel (which could remove the small-N launch overhead without losing second order) was not built; recommendations at N ≤ 512 are therefore between a fast first-order step and a slower second-order one.
- Collapse diagnostics every 0.5 time units; the collapse itself is not resolved in time. Recoil origin untested because the 16,384 and 100,000 initial conditions share a prefix.
- FP64-state momentum test at N = 100,000 used one seed per workload.
- Hardware counters (Nsight Compute) still blocked by `ERR_NVGPUCTRPERM`. All bottleneck statements stay indirect, and the E03 latency model stays unvalidated.

## 06 Bottleneck analysis
**Stage E00 (indirect evidence only).** Hardware performance counters are **unavailable**: Nsight Compute fails with `ERR_NVGPUCTRPERM`, and this was not bypassed (`results/e00/ncu_unavailable.txt`). Everything below comes from CUDA events, SASS, `ptxas`, Nsight Systems timelines and `nvidia-smi` telemetry.

*Measured or derived from artifacts:*
- **SASS** ([results/e00/compiler/e00_baseline.sass](results/e00/compiler/e00_baseline.sass)):
  - The compiler splits the j-loop at the `i == j` skip into two loops, each unrolled 4×.
  - Each loop is 77 instructions per 4 interactions, so **K = 19.25**. The mix: FMUL 24, FFMA 20, FADD 16, LDG.E.128.CONSTANT 4, FSETP 4, MUFU.RSQ 4, and 5 loop-control instructions.
  - Each interaction carries a denormal guard on `rsqrtf` (FSETP + 2 predicated FMUL), because the build does not flush denormals. That is 3 of the 19.25 instructions.
  - j positions load as one 128-bit `LDG.E.128.CONSTANT` per interaction (read-only path).
- **ptxas:** 40 registers, 0 spills, 0 stack ([ptxas_verbose.txt](results/e00/compiler/ptxas_verbose.txt), [resource_usage.txt](results/e00/compiler/resource_usage.txt)).
- **Nsight Systems** at N = 1,024, 16,384 and 100,000:
  - kernel medians 0.0475, 0.860 and 12.005 ms, consistent with the CUDA-event medians (`results/e00/nsys/*_cuda_gpu_kern_sum.csv`);
  - at N = 100,000, H2D 81 µs and D2H 57 µs per copy (`*_cuda_gpu_mem_time_sum.csv`).
- **Derived issue rate per SM sub-partition** = (warps per sub-partition × K) / (cycles per j-iteration). It assumes the busiest SM sets the kernel time and that blocks are spread evenly:
  - 0.30 instructions/clk at N = 8,192–16,384 (2 warps);
  - 0.56 at 32,768 (4 warps);
  - 0.72 at 65,536 (8 warps);
  - 0.57 at 100,000 (10 warps).

*Hypotheses (not confirmed; would need counters):*
- **At N ≤ 32,768 the kernel is latency-bound.**
  - Each warp spends about 130 cycles per j-iteration: a dependent chain of LDG → FADD/FMA → MUFU → FMUL → FFMA, with too few warps to hide it.
  - Doubling warps per sub-partition (N = 16,384 → 32,768) doubled throughput at nearly constant time per iteration. That is the signature of latency hiding, not of a saturated pipe.
- **The N = 65,536 → 100,000 plateau** could come from:
  - (a) uneven block placement, since at most 6 blocks fit per SM and the placement is not observable here;
  - (b) the clock and power limit (reason `0x4` already appears in the short windows);
  - (c) more L1 misses on the j stream as more warps drift apart, served from L2.
  
  E00 cannot separate these.
- **DRAM bandwidth is unlikely to be the limit.** The whole j array (≤ 1.6 MB) fits in the 64 MB L2, and each warp-level load is a broadcast of one 16 B element. This is an inference; measured DRAM bytes would require ncu.

**Blocker (2026-12-09):** Nsight Compute cannot read GPU performance counters on the current pod (`ERR_NVGPUCTRPERM`: the host driver restricts profiling to admins, and the container lacks `CAP_SYS_ADMIN`); see [profiling/toolchain_check_2026-12-09.md](profiling/toolchain_check_2026-12-09.md). Nsight Systems works. Plan:
- **Nsight Systems:** launch gaps and timeline.
- **Nsight Compute:** Memory Workload Analysis, Speed of Light, occupancy, warp stall reasons.

Beware that the bytes threads *request* are not the bytes actually read from DRAM; report measured counters.

**Stage E01 (indirect evidence only; counters still unavailable).**
- **Measured:**
  - The tiled kernel is slower than naive at every N and block size: throughput 1–36% lower, kernel time 1–57% longer (§05).
  - Tiled inner loop: 23.75 SASS instructions per interaction vs 19.25; 25 vs 40 registers.
  - No spills, equal theoretical occupancy, and the power cap applies equally to both kernels through interleaving.
  - Nsight Systems confirms the kernel medians: at N = 100,000, 13.14 ms tiled vs 12.19 ms naive, median over all six configurations' launches in the trace.
- **Not claimed:** any DRAM bandwidth, L1/L2 hit rate, shared-memory bank behaviour or stall reason. The three candidate explanations in §05 remain hypotheses.

**Stage E02 (indirect evidence only; counters still unavailable).**
- **Measured:**
  - Removing a branch inside the tiled loop restored the 4-way interleaved loop structure and made tiling 1.09–3.1× faster than naive at matched block size, with bitwise-identical results.
  - The naive kernel was barely affected, because its compiler-generated hot loop never contained the check.
  - These effects (ratios 1.09–3.25) are at least 9× larger than the spread across the three repeats (≤ 0.01), and all configurations shared the same power-capped conditions.
- **Not claimed:** whether the naive kernel's loads hit L1 or L2, actual LDS/LDG latencies, or achieved occupancy.
  - A latency microbenchmark (a pointer chase with `clock64()`, no counters needed) could measure LDS and LDG.CONSTANT latencies directly on this GPU and test interpretation 2 in §05.

**Stage E03 (microbenchmark evidence; counters still unavailable).**
- **Measured, on one SM at 2.84 GHz:**
  - dependent latency plateaus of 38 / 350 / 841 cycles (13 / 123 / 296 ns), with transitions at 64–192 KiB and 57–80 MiB;
  - LDS.32 28 and LDS.128 34 cycles; L1-hit LDG.128 52 cycles;
  - the naive kernel's j-access pattern at 207 cycles per load for a single warp from launch start;
  - near-perfect overlap of 4 independent loads, and linear latency hiding with warps.
- **Supporting (indirect) evidence for the E02 interpretation:** the B − D gap (127–140 ns per iteration at N ≤ 16,384) is within 1.09–1.20× of "one L2-plateau round trip minus one LDS.128" (116 ns). That model was formed *after* the pre-registered model failed (H6 falsified, ratio 2.28), so it is a candidate explanation, not a confirmed one.
- **Not claimed:** L1/L2 hit rates of the N-body kernels, their stall reasons, or exact L1/L2/DRAM latencies. The plateaus carry candidate labels only.

**Stage E04 (indirect evidence; counters still unavailable).**
- **Measured:**
  - removing 3 instructions per interaction (the rsqrt subnormal guard) speeds up the tiled kernel by 1.16–1.17× at N ≥ 65,536, with equal power and a 3.8% lower clock. That is about 1.20× per SM cycle vs an instruction ratio of 1.185;
  - at N ≤ 16,384 both kernels save about 8–15 ns per iteration.
- **Supports:**
  - the E02 inference that the tiled kernel at large N is close to issue-bound: its per-cycle speedup tracks the instruction count;
  - that at small N both kernels pay the arithmetic chain latency per iteration.
- **Shows:** at the 200 W cap, wall-clock speedups understate per-instruction efficiency gains, because the clock falls.
- **Not claimed:** issue-slot utilization, stall reasons or pipe utilization (no ncu). The E03 post-hoc L2 round-trip model is untested by E04 and stays unvalidated.

**Stage E05 (indirect evidence; counters still unavailable).**
- **Measured:** splitting the accumulator into K chains adds no loop instructions and never speeds up the tiled kernel (0.79–1.00× at matched unroll). Removing the unroll costs up to 2.6×.
- **Supports:**
  - that the tiled kernel's critical resource is instruction issue plus the per-interaction rsqrt chains, not the accumulator dependency;
  - at large N, about 6.5 interactions per SM-cycle at the power cap, roughly 80% of the issue ceiling by a crude main-loop estimate.
- **Post hoc:** time tracks the compiler's encoded stall schedule (ρ ≈ +0.9), strongest at low occupancy. That is static metadata, not measured stalls.
- **Not claimed:** measured stall reasons (no ncu). The E03 post-hoc L2 round-trip model is untested by E05 and stays unvalidated.

**Stage E06 (indirect evidence; counters still unavailable).**
- **Measured:** at small N the one-thread kernels idle the GPU. At N = 2,048, `t_e04` reaches 0.52 interactions per SM-cycle at 77 W; P = 32 reaches 2.9 at 200 W. Adding threads per target fixes that (2.7–3.3× over E04 at N = 1,024–4,096).
- **Supports:** the E00/E01 reading that small-N runs are limited by too few warps (grid < 1 wave), not by per-interaction cost.
- **Large N:** the cooperative tiled kernels lose 6–56%, with unchanged per-interaction instructions and occupancy. That points to the grid-level costs: P-fold tile streaming, fewer interactions per barrier, and the static schedule. Which one dominates is not measured.
- **Not claimed:** cache traffic or stall reasons (no ncu). The E03 post-hoc L2 round-trip model is untested by E06 and stays unvalidated.

**Stage E07 (end-to-end; counters still unavailable).**
- **Measured:** at N = 100,000 the force evaluation is 99.89–99.94% of a simulation step, measured with events around each launch. The two integration kernels take 3.4–5.3 µs and 3.6–3.7 µs (≈ 12.8 MB of traffic in ≈ 9 µs together). For simulation throughput, the force kernel is therefore the only bottleneck at large N.
- **Small N:** at N = 1,024 the integration launches take 11–52% of the step, so launch overhead (or fusing kick and drift with the previous kick) becomes the next target.
- **Not measured:** the FP64 diagnostic kernel's stall reasons. The E03 latency model remains unvalidated.

**Stage E08 (external comparison; counters still unavailable).**
- **Measured:** NVIDIA's sample kernel and E04 have the same per-interaction instruction mix once both use `-ftz=true` (5 FFMA, 4 FMUL, 4 FADD, 1 MUFU.RSQ, 1 LDS); with the sample's own flags it carries the 3-instruction subnormal guard (6 FMUL, 1 FSETP) and is 1.11–1.18× slower. At equal flags the two designs are within 3% at large N, despite unrolling 128 vs 7 interactions. This independently confirms the E02/E04 reading: at large N the force kernel's time follows its instruction count.
- **Small N:** NVIDIA's one-thread design leaves the GPU underfilled exactly like E00/E04 (2.9–3.8× slower than E06 at N = 1,024–4,096). Below N ≈ 512 the step time is set by kernel launches, not by the force: one fused launch (4.3 µs) beats three launches with any force kernel (≥ 7.3 µs).
- **Not claimed:** stall reasons, issue-slot utilisation, cache hit rates (no ncu). The E03 latency model stays unvalidated.

## 07 Optimization log
| Attempt | Hypothesis | Change | Result | Explanation | Artifact |
|---|---|---|---|---|---|
| 00 | Baseline (E00) | Naive CUDA force kernel, sm_120, block 256 | 843 G inter/s at N = 100,000 (short window), 834 sustained (power-capped); 24.0× OpenMP FP32 (13 threads); rel L2 4.6e-6 vs FP64 | One thread per target particle; < 1 resident wave at every N; latency-bound at small N (hypothesis) | [results/e00/summary.md](results/e00/summary.md) |
| 02 | The self-check is what made tiling slow (E02) | 2×2: naive/tiled × with/without `if (i == j) continue;`, 3 interleaved repeats under the power limit | **Tiled without the check is fastest everywhere from N = 512:** 1.09–1.31× naive at N ≥ 65,536, up to 3.1× at N = 8,192; 1,090 G useful interactions/s at N = 100,000 (B = 256). Removing the check: naive +0–3% (N ≥ 1,024), tiled +34–225%. Bitwise identical | The check serialized the tiled loop's four unrolled interactions (SASS). Hypothesis: shared-memory loads have much lower latency than the global loads in this latency-bound kernel | [results/e02/summary.md](results/e02/summary.md) |
| 01 | Reuse saves loads (E01) | Shared-memory tiling, tile = B ∈ {64, 128, 256}, same j order; interleaved with naive at the same B | **Slower everywhere:** 0.64–0.99× of naive at the same B; at N = 100,000: 0.912 / 0.928 / 0.977×. Forces bitwise identical. H1 falsified | Hypotheses: +23% instructions per interaction (un-hoisted `i == j` branch), per-tile barrier cost, little reuse to gain if L1 already serves the broadcast loads (unverifiable without ncu) | [results/e01/summary.md](results/e01/summary.md) |
| 03 | Microbenchmarks explain why D beats B (E03) | No N-body change. `clock64` dependent-load chains: shared, global vs working set (4 KiB–512 MiB), cache operators, ILP (K ≤ 8), TLP (W ≤ 32), N-body-like stream | Plateaus 38 / 350 / 841 cycles; LDS.128 34; N-body stream 207 cycles per load (6.1× LDS.128); ILP and TLP hide latency almost perfectly. H1–H5 supported, H6 falsified as registered (ratio 2.28) | Fills are per 32 B sector, so each naive iteration touches two fresh sectors. Post hoc: one L2-plateau round trip per iteration minus LDS.128 = 116 ns vs measured B − D of 127–140 ns. Indirect evidence only | [results/e03/summary.md](results/e03/summary.md) |
| 04 | FTZ removes the rsqrt subnormal guard at no accuracy cost (E04) | `-ftz=true` on the branchless naive and tiled kernels only (2×2, same source; no fast math) | **Tiled 1.16–1.17× at N ≥ 65,536, 1.10–1.19× at N = 1,024–32,768; naive 1.04–1.19×. Best: 1,244 G useful interactions/s at N = 100,000** (tiled, FTZ, B = 256). Standard workload bitwise identical; diagnostics show FTZ zeroing subnormal-dependent results. H1–H4 and H6 supported, H5 partial, H7 falsified | SASS: 19.25 → 16.25 instructions per interaction (4 FSETP + 8 predicated FMUL removed per loop). The gain is below 15.6% because small N is latency-bound and, at the 200 W cap, FTZ kernels run 1.5–3.8% lower clock | [results/e04/summary.md](results/e04/summary.md) |
| 05 | K independent accumulators raise ILP, accuracy and (moderately) throughput (E05) | Tiled/naive template kernels with K ∈ {1,2,4,8,16} accumulators × U ∈ {1,…,16} unroll, matched-unroll controls, same j assignment; 51 configurations | **Accuracy ∝ 1/K:** rel L2 at N = 100,000 4.6·10⁻⁶ (K = 1) → 5.8·10⁻⁷ (K = 8) → 3.0·10⁻⁷ (K = 16); two-cluster input 6.9·10⁻⁵ → 1.6·10⁻⁶. **Throughput never improves:** 0.97–1.00× at large N for K ≤ 8, 0.79–0.92× at N ≤ 16,384, 0.92–0.94× at K = 16. Best stays E04 (1,233 G/s this run). H0, H2, H4 supported; H1 measured, H3, H5 falsified | SASS: 3K chains of U/K, no extra instructions, no spills; unrolling (U = 1 → 4: 1.27–1.29×) is what supplies ILP. Post hoc: time follows the compiler's encoded stall schedule (static metadata) | [results/e05/summary.md](results/e05/summary.md) |
| 06 | P threads per target fix the small-N parallelism shortage (E06) | Cooperative naive/tiled kernels, P ∈ {1,…,32}, `__shfl_xor_sync` butterfly; matched P = 1 controls; E04/E05 external controls; 48 configurations | **Small N: 2.7–3.3× over the best E04 kernel at N = 1,024–4,096** (`cn_p32`, B = 128: 163 G/s at N = 1,024), up to 8.7× over the matched P = 1 (naive). Large N: no gain (0.94–1.00×); tiled P = 32 0.44–0.67×. Accuracy = E05 K = P bitwise; P = 32: 1.57·10⁻⁷ at N = 100,000. H0, H3, H5 supported; H1 partial; H2 (a) supported (b) falsified; H4 (a) supported (b) falsified | Grid at small N goes from 0.01 to 0.26 waves. At large N the extra grid traffic and barriers cost more than the reduction. At the power cap, per-cycle gains are paid back in clock | [results/e06/summary.md](results/e06/summary.md) |
| 07 | Force accuracy improves long-term conservation; force evaluation dominates the step (E07) | GPU-resident KDK leapfrog with the E00/E04/E05/E06 kernels unchanged; FP32 vs FP64 state; FP64 GPU and CPU references; two-body, figure-eight, Plummer, cold collapse up to N = 100,000 | **121 steps/s at N = 100,000** (`e04`/`k8`, 1.21·10¹² interactions/s); `p32` 117,398 steps/s at N = 1,024. Energy error set by dt (production = pure FP64 within 0.90–1.12 at practical dt); K = 8 / P = 32 cut momentum drift 10× / 60–100× but energy error ≤ 1–14%. FTZ trajectories bitwise identical (54/54). H2, H5, H9 supported; H0, H6, H8 partial; H1, H7 falsified as stated; H3 split; H4 not supported/not falsified | Leapfrog conserves momentum exactly in exact arithmetic, so momentum drift measures force error; energy error is truncation error. FP32 state rounding, not force rounding, sets the floor at small dt | [results/e07/summary.md](results/e07/summary.md) |
| 08 | Our optimized kernels beat NVIDIA's CUDA Samples `nbody` at large N by flags-independent design; small-N cooperative kernels beat it ≥ 2× (E08) | No optimization. Pinned NVIDIA sample (commit `0ec046d`), built unmodified and extracted verbatim into a matched harness (M1–M6: force-only wrapper, zero-mass padding, our ε and data, damping 1, KDK control, `-ftz=true` control); same inputs, FP64 reference, interleaved repeats | **Large N: E04 1.10× faster force-only and KDK+E04 1.09× faster per step than the sample at its flags, but NVIDIA's kernel with `-ftz=true` is 1.6–3% faster than E04.** Small N: E06 1.7–3.8× force-only. N = 256: NVIDIA's fused single launch 1.7× faster than any KDK step. Forces bitwise identical to E04 at power-of-two N; K = 8 7.5–7.9× more accurate; fused symplectic Euler 79–310× larger energy error. Reproducibility: all hashes, snapshots, analyzer outputs and renders identical; 14/15 perf points within 0.4%. H2, H4, H5 supported; H0, H3, H6, H7, H8 partial; H1 falsified | Large-N gap = the rsqrt subnormal guard that `-ftz` removes (SASS). Small N: one thread per body underfills the GPU; at N ≤ 512 launch count dominates | [results/e08/summary.md](results/e08/summary.md) |

## 08 Final results
All on one RTX PRO 4500 Blackwell (sm_120) at its 200 W cap, FP32 forces, ε = 0.02, numbers from E07/E08 raw data.

| | N = 1,024 | N = 16,384 | N = 100,000 |
|---|---:|---:|---:|
| E00 naive force (ms) | 0.0516 | 0.882 | 12.56 |
| NVIDIA sample force, its flags, best block (ms) | 0.0189 | 0.303 | 9.04 |
| NVIDIA sample force, `-ftz=true` (ms) | 0.0190 | 0.257 | 8.05 |
| E04 tiled + FTZ (ms) | 0.0170 (B=128) | 0.284 | 8.17 |
| E05 K = 8 (ms) | 0.0212 | 0.295 | 8.16 |
| best E06 cooperative (ms) | **0.0062** (`cn_p32_b128`) | **0.262** (`cn_p32_b256`) | 10.12 (`cn_p8_b64`) |
| force rel. L2 error: E00 = E04 = NVIDIA / K = 8 / P = 32 | 4.6·10⁻⁷ / 1.1·10⁻⁷ / 7.5·10⁻⁸ | 1.9·10⁻⁶ / 2.5·10⁻⁷ / 8.6·10⁻⁸ | 4.6·10⁻⁶ / 5.8·10⁻⁷ / 1.6·10⁻⁷ |
| NVIDIA fused step, best block (steps/s; first-order) | 69,710 | 3,340 | 110.1 |
| KDK + best kernel (steps/s; second-order) | **130,210** (E06) | **3,534** (E06) | **120.4** (E04 or K = 8) |

- Speed-up of the best configuration over E00 (force only): 8.3× at N = 1,024, 3.4× at 16,384, 1.54× at 100,000.
- Against NVIDIA's sample at its own flags: 3.0× / 1.16× / 1.11× (force), 1.87× / 1.06× / 1.09× (step). Against the sample compiled with `-ftz=true`, the large-N advantage is gone (0.98×).
- Matched accuracy: at N = 100,000, K = 8 gives 7.9× lower force error than E00/E04/NVIDIA at the same speed as E04.
- Energy conservation of the whole simulation is set by the integrator and dt (KDK: dt², p = 2.04), not by these force-error differences (E07).

## 09 What I learned
Pending.

## 10 Transferable knowledge
Verified lessons are recorded in [KNOWLEDGE.md](../../KNOWLEDGE.md) (sections for E00–E08) and the cross-domain analogies in [CROSS_DOMAIN.md](../../CROSS_DOMAIN.md). Original candidates to verify (from the starter project): read-heavy all-pairs kernels, tiling, cache reuse, arithmetic intensity, register pressure and numerical trade-offs. Analogies to matrix multiplication and attention must be verified rather than assumed (see [CROSS_DOMAIN.md](../../CROSS_DOMAIN.md)).

## 11 Open research questions
- (E00) What causes the N = 65,536 → 100,000 throughput plateau: block placement, the power/clock limit, or L1 behaviour of the j stream?
- (E00) How much of K = 19.25 is removable without changing accuracy, for example the denormal guard (`-ftz=true`) or the mass multiply? This must be measured against the error tables, not assumed.
- (E00) Why does OpenMP FP32 dip at N = 2,048?
- (E00) Does the GPU's sequential j summation explain its 8× larger error than the OpenMP SIMD reduction? It could be tested with pairwise or Kahan accumulation.
- (E01) Does a tiled kernel without the per-interaction `i == j` branch (diagonal tile handled separately) close the gap? This separates instruction overhead from barrier and shared-memory effects.
- (E01) Why does naive B = 128 beat B = 256 by 8% at N = 65,536 but not at 32,768 or 100,000, and why does B = 64 take 38% *longer* than B = 256 at N = 256?
- (E01) Why does the tiled-vs-naive ratio dip at N = 32,768–65,536, and why does the B trend reverse at 65,536?
- At what N does tiling beat the naive kernel on this architecture? *E01: at none of the tested N (256–100,000), for the kernel with the `i == j` check. E02: without the check, at every N ≥ 512 (all block sizes) and at N = 256 for B = 64 and 128.*
- (E02) What are the actual LDS vs LDG.CONSTANT load-to-use latencies on sm_120, and do the naive kernel's j-loads hit L1? (Pointer-chase microbenchmark; Nsight Compute when available.) *E03: LDS.128 34 cycles; LDG.128 52 on an L1 hit, 364 for a new line at the L2 plateau, 207 per load for the naive pattern from launch start. Whether other warps' j-loads hit L1 in the real kernel is still open (needs counters).*
- (E03) Why does a page64k chase with only 256 lines (32 KiB of data) over 16 MiB cost 57 cycles instead of 38?
- (E03) Does the B − D gap follow the clock as an L2 round trip would (in ns) or as LDS would (in cycles)? Re-running E02 points at a fixed, lower clock would separate them.
- (E03) Do `.cs`/`.lu` loads really skip L2 retention, as the 32 MiB result suggests, and does that matter for streaming kernels?
- (E00) How much of K = 19.25 is removable: *E04: the denormal guard (3 per interaction) is removable with `-ftz=true` at no change to the standard workload's results; K = 16.25. The mass multiply is untested.*
- (E04) At the power cap, does a kernel that does more work per cycle always lose clock? Can the per-cycle gain of an optimization be measured cleanly when the clock cannot be locked (for example via clock64 inside a copy of the kernel, or energy per interaction)?
- (E04) Why does the naive kernel gain 1.19× from FTZ at N = 65,536 with B = 64, but only 1.06× with B = 128/256?
- (E04) Would `-prec-div=false`/`-prec-sqrt=false` or a hand-written `rsqrt` change anything further? They do not affect this kernel's PTX (it already uses `rsqrt.approx`), so the next instruction-count lever is algebraic, e.g. the `m·r⁻³` multiply chain.
- (E05) Why does ptxas schedule the K = 4 loop with about 30% more encoded stall cycles than the K = 1 loop when the instructions are the same? Can a different source arrangement (e.g. interleaving the accumulator updates explicitly) give K > 1 at K = 1's speed?
- (E05) Does summation error at small N (floor about 10⁻⁷) come from the per-term rounding, and why is the GPU 3–27% more accurate than the CPU K-lane emulation there (fused FFMA accumulation?)
- (E05) Pairwise or Kahan-compensated summation as alternatives to K accumulators: what accuracy per percent of time do they buy compared with K = 8 (7.9× for 1.5%)?
- (E06) Why is the cooperative naive kernel with P = 2–8 faster than P = 1 at N = 100,000 (1.05–1.09×) although each warp load moves P× more distinct bytes? Broadcast-load latency vs fewer, wider requests? Needs cache counters or an E03-style microbenchmark.
- (E06) What makes cooperative tiling lose at large N: the P-fold tile streaming, the shorter work between barriers, or the static schedule? Decouple the tile size from B (larger tiles per barrier) and measure each.
- (E06) A hybrid: one-thread tiled kernel for N ≳ 16,384 and cooperative naive P = 16–32 below. Where exactly is the crossover per block size, and is a 2-D (targets × source-splits) decomposition better than either?
- (E07) How much of the cold-collapse mass is unbound, and does the bound core virialize (2T/|W| → 1) once the ejecta are excluded? *Partly answered in E08:* 21–28% unbound at t = 4; the bound set has 2T/|W| = 0.71–0.85, not 1, at 3.6 t_ff.
- (E07) Is the momentum drift of the sequential FP32 sum a random walk or a bias? It grows smoothly through the collapse; compare seeds and summation orders, and test a pairwise-symmetric (Newton's third law) force kernel, which would conserve P to rounding by construction.
- (E07) Below which dt does FP32 state rounding dominate the energy error for each workload, and does compensated (Kahan) or mixed-precision position storage push that floor down at no measurable cost?
- (E07) Can the integration kernels be fused (finishing kick of step n with the kick-drift of step n + 1) or captured in a CUDA graph to remove the 11–52% non-force time at N = 1,024?
- (E02) Why is naive without the check 2–3% faster than naive with it at N = 65,536–100,000, when the hot loops are opcode-identical?
- (E02) Why does D's advantage over B shrink from about 3× at N ≤ 16,384 to 1.1–1.3× at N ≥ 65,536? Candidate explanations: more warps hiding global latency, approaching the issue limit (D at about 81% of the derived ceiling), and the power limit.
- (E08) Does the cold-collapse remnant's recoil come from Poisson noise in the initial conditions? Repeat at N = 16,384 and 100,000 with independent (non-prefix-sharing) seeds, many seeds, and diagnostics resolving t = 1.0–1.5.
- (E08) Can a fused KDK kernel (finishing kick of step n + kick-drift of step n + 1, or a cooperative-groups grid sync) match NVIDIA's single-launch speed at N ≤ 512 while keeping second order? Would a CUDA graph do the same?
- (E08) How long must a timed window be under a power cap before the per-step time is stable? Report it per N alongside every benchmark (the sample's 10-step default is 6.7% optimistic at N = 100,000).
- (E08) Why does the bound remnant settle at 2T/|W| ≈ 0.7–0.85 by t = 4: incomplete relaxation, or the softening (ε = 0.02) changing the virial balance? Run longer and with smaller ε.
- How much of the apparent global-memory traffic is served by the L1/L2 caches?
- How does a tight numerical tolerance change the precision/speed Pareto frontier?

## 12 Reproducibility
**Stage E00, exact commands** (on the pod, from a copy of this directory on container disk, because `/workspace` is not executable):
```bash
export PATH=$PATH:/usr/local/cuda/bin
make -f e00.mk OUT=/workspace/cosmos-exp03/results/e00/compiler          # ptxas -v, PTX, SASS, res-usage, nvcc version
E00_RESULTS=/workspace/cosmos-exp03/results/e00 bash benchmarks/e00_run.sh  # correctness, starter test, GPU+CPU sweeps, nsys, sanitizer
make -f e00.mk -B OUT=/workspace/cosmos-exp03/results/e00/compiler_rebuild  # after the timestamp fix
E00_RESULTS=/workspace/cosmos-exp03/results/e00 bash benchmarks/e00_replicate_gpu.sh
python3 benchmarks/e00_analyze.py results/e00                              # locally: summary.md + summary_*.csv
```
- Environment for the run: `results/e00/environment.txt` and `results/e00/run_config.txt` (OpenMP settings, cgroup `cpu.max`). Console log: `results/e00_run_console.txt`.
- Note: the primary run's binary was built before the `jtime()` timestamp fix. Its kernel SASS is identical to the rebuilt one (`results/e00/compiler/` vs `results/e00/compiler_rebuild/`).
- Nsight Systems reports (`*.nsys-rep`, `*.sqlite`) are stored at `/workspace/cosmos-exp03/results/e00/nsys/` on the pod and are not in git; see `profiling/README.md`.

**Stage E01, exact commands** (same pod layout as E00):
```bash
export PATH=$PATH:/usr/local/cuda/bin
make -f e01.mk OUT=/workspace/cosmos-exp03/results/e01/compiler            # ptxas -v, PTX, SASS, res-usage, CPU x86 disassembly
E01_RESULTS=/workspace/cosmos-exp03/results/e01 bash benchmarks/e01_run.sh  # deviceinfo, correctness, interleaved sweep, nsys, sanitizer
# sanitizer step re-run after the PATH fix (same loop as in e01_run.sh), then the replicate:
for n in 256 512 1024 2048 4096 8192 16384 32768 65536 100000; do
  ./build/e01_tiled --mode bench-gpu --configs naive:64,naive:128,naive:256,tiled:64,tiled:128,tiled:256 \
    --n $n --warmup 5 --reps 30 --out /workspace/cosmos-exp03/results/e01/replicate/bench.jsonl; sleep 0.5; done   # with nvidia-smi logging to replicate/telemetry.csv
python3 benchmarks/e01_analyze.py results/e01                              # locally
```
- Nsight Systems reports for E01 are stored at `/workspace/cosmos-exp03/results/e01/nsys/` on the pod, not in git.

**Stage E02, exact commands:**
```bash
export PATH=$PATH:/usr/local/cuda/bin
make -f e02.mk OUT=/workspace/cosmos-exp03/results/e02/compiler
E02_RESULTS=/workspace/cosmos-exp03/results/e02 bash benchmarks/e02_run.sh   # deviceinfo, correctness, 3 x (soak + interleaved sweep), nsys, 4 sanitizer tools
python3 benchmarks/e02_analyze.py results/e02                               # locally
```
- Nsight Systems reports for E02 are stored at `/workspace/cosmos-exp03/results/e02/nsys/` on the pod, not in git.

**Stage E03, exact commands:**
```bash
export PATH=$PATH:/usr/local/cuda/bin
make -f e03.mk OUT=/workspace/cosmos-exp03/results/e03/compiler            # ptxas -v, PTX, SASS, res-usage
E03_RESULTS=/workspace/cosmos-exp03/results/e03 bash benchmarks/e03_run.sh  # 3 x (control, shared, sweeps, cache ops, ILP, TLP, stream), sanitizer
/usr/local/bin/python3 benchmarks/e03_analyze.py results/e03                 # locally (needs matplotlib): summary.md, CSV, SASS check, plots
```
- The whole suite takes about 70 s per repeat. Console log: `results/e03_run_console.txt`.

**Stage E04, exact commands:**
```bash
export PATH=$PATH:/usr/local/cuda/bin
make -f e04.mk OUT=/workspace/cosmos-exp03/results/e04/compiler           # two kernel TUs (default / -ftz=true): ptxas -v, PTX, SASS, res-usage
E04_RESULTS=/workspace/cosmos-exp03/results/e04 bash benchmarks/e04_run.sh  # deviceinfo, correctness, diagnostics, 3 x (soak + sweep + sustained windows), nsys, sanitizer
# as actually run: the first launch stopped after the rep-1 sweep (rotate() bug); resumed with
#   START_REP=1 SKIP_SETUP=1 SKIP_SWEEP_REP=1 TEL=telemetry_part2.csv E04_RESULTS=... bash benchmarks/e04_run.sh
/usr/local/bin/python3 benchmarks/e04_analyze.py results/e04                 # locally: summary.md, CSVs, plots (reads results/e02 for the control)
```
- Nsight Systems reports for E04 are stored at `/workspace/cosmos-exp03/results/e04/nsys/` on the pod, not in git.

**Stage E05, exact commands:**
```bash
export PATH=$PATH:/usr/local/cuda/bin
make -f e05.mk OUT=/workspace/cosmos-exp03/results/e05/compiler           # one -ftz=true kernel TU: ptxas -v, PTX, SASS, res-usage
E05_RESULTS=/workspace/cosmos-exp03/results/e05 bash benchmarks/e05_run.sh  # deviceinfo, correctness, challenge, 3 x (soak + 51-config sweep + sustained windows), nsys, sanitizer
/usr/local/bin/python3 benchmarks/e05_analyze.py results/e05                 # locally: summary.md, CSVs, plots (reads results/e04 for the SASS control)
```
- One launch, no incident. Console log: `results/e05_run_console.txt`. Nsight Systems reports are stored at `/workspace/cosmos-exp03/results/e05/nsys/` on the pod, not in git.

**Stage E06, exact commands:**
```bash
export PATH=$PATH:/usr/local/cuda/bin
make -f e06.mk OUT=/workspace/cosmos-exp03/results/e06/compiler           # cooperative TU + E05 controls TU (both -ftz=true): ptxas -v, PTX, SASS, res-usage
E06_RESULTS=/workspace/cosmos-exp03/results/e06 bash benchmarks/e06_run.sh  # deviceinfo, correctness, challenge, 3 x (soak + 48-config sweep + sustained windows), nsys, sanitizer
/usr/local/bin/python3 benchmarks/e06_analyze.py results/e06                 # locally: summary.md, CSVs, plots
```
- One launch, no incident. Console log: `results/e06_run_console.txt`. Nsight Systems reports are stored at `/workspace/cosmos-exp03/results/e06/nsys/` on the pod, not in git.

**Stage E07, exact commands:**
```bash
export PATH=$PATH:/usr/local/cuda/bin
make -f e07.mk OUT=/workspace/cosmos-exp03/results/e07/compiler            # force kernels from unchanged sources (each with its stage's flags) + harness
E07_RESULTS=/workspace/cosmos-exp03/results/e07 bash benchmarks/e07_run.sh  # checks, A/B/C/D sweeps, N = 16,384 decomposition, N = 100,000 demos + snapshots, perf x 3, nsys, sanitizer
python3 benchmarks/e07_render.py /workspace/cosmos-exp03/results/e07/snapshots /workspace/cosmos-exp03/results/e07/render   # on the pod: animation, montages, subsampled snapshots
/usr/local/bin/python3 benchmarks/e07_analyze.py results/e07                # locally: summary.md, CSVs, plots
```
- One launch, no incident. Console log: `results/e07_run_console.txt`.
- The first build wrote its compiler artifacts to a scratch directory on the pod; that build produced the binary used for the run, and its artifacts were copied unchanged to `results/e07/compiler/`.
- Full snapshots (346 MB) and the Nsight Systems report stay on the pod at `/workspace/cosmos-exp03/results/e07/`; `snapshots_sha256.txt` lists their hashes.

**Stage E08, exact commands:**
```bash
export PATH=$PATH:/usr/local/cuda/bin
# unmodified NVIDIA sample (pinned commit, private GL/GLUT sysroot under $HOME/e08ext, nothing installed system-wide)
bash benchmarks/e08_external.sh build /workspace/cosmos-exp03/results/e08/external
make -f e07.mk OUT=/workspace/cosmos-exp03/results/e07/compiler_e08     # E07 binary (momentum FP64-state runs)
make -f e08.mk OUT=/workspace/cosmos-exp03/results/e08/compiler         # matched harness; checks the vendored source hashes
E08_RESULTS=/workspace/cosmos-exp03/results/e08 bash benchmarks/e08_run.sh   # 3 x (soak, force sweep, step sweep, sample -benchmark), accuracy, evolve, momentum, ejecta, sanitizer, ncu check
bash benchmarks/e08_window.sh /workspace/cosmos-exp03/results/e08        # follow-up: timed-window length (not pre-registered)
bash benchmarks/e08_repro.sh /root/e08repro_work /workspace/cosmos-exp03/results/e08/repro   # clean rebuild of E07 + comparison
#   comparison only, against the stored E07 results (as actually run after the first attempt used the wrong reference):
REF=/workspace/cosmos-exp03/results/e07 COMPARE_ONLY=1 bash benchmarks/e08_repro.sh /root/e08repro_work /workspace/cosmos-exp03/results/e08/repro
python3 benchmarks/e07_render.py /workspace/cosmos-exp03/results/e07/snapshots /root/e08render   # render regeneration check
# locally:
bash benchmarks/e08_archive.sh <archive dir outside the repository> results/e08/repro/archive_verification.txt   # snapshots + nsys reports, sha256-verified
/usr/local/bin/python3 benchmarks/e08_analyze.py results/e08              # summary.md, CSVs, plots
```
- Analyzer regeneration (H8b): copy `results/` and `benchmarks/` to a scratch directory and run each `benchmarks/e0X_analyze.py results/e0X` there; compare byte for byte (procedure recorded in `results/e08/repro/analyzer_regeneration.txt`).
- Console logs: `results/e08_run_console.txt`, `results/e08_post_console.txt`.
- The NVIDIA build directory (`$HOME/e08ext`, 363 MB) stays on the pod; it can be recreated with the first command.
- **Durable storage:** E07's full snapshots (346 MB, 302 files) and the Nsight Systems reports of E00–E07 are archived outside the repository on local disk and verified against the pod's sha256 (`results/e08/repro/archive_verification.txt`).

- **Code:** `src/nbody.cu` and `Makefile`, imported unchanged from the starter project on 2026-12-09 (portfolio commit: TODO, filled in on first measurement).
- **Commands:** see [README.md](README.md).
- **Environment:** `results/environment.txt`.
- **Raw results:** `results/*.csv`.
- **Profiler reports:** `results/*.nsys-rep` and `results/*.ncu-rep` are git-ignored because of size; record a stable reference in `profiling/README.md`.

## 13 Conclusion
- A direct-summation FP32 N-body code on one sm_120 GPU reaches 1.22·10¹² useful interactions per second and 120 KDK steps/s at N = 100,000, 1.54× the naive kernel.
- Most of the large-N gain is a compiler flag (`-ftz=true`, removing a 3-instruction subnormal guard) plus removing a branch (E02). Against NVIDIA's own CUDA Samples kernel compiled with the same flag, there is no large-N advantage (0.97–0.98×).
- At small N, assigning 8–32 threads per body (an idea already in GPU Gems 3 §31.4.1) gives 1.7–3.8× over NVIDIA's sample. At N ≤ 512 the launch count, not the force, decides the step time.
- Accuracy is cheap: K = 8 accumulators cut the force error 7.5–7.9× at no measurable cost at large N, and momentum drift about 10×. But the energy error is set by the integrator and dt, and in quiet systems FP32 state rounding takes over once the force sum is accurate.
- The NVIDIA demo's first-order step has 80–310× the energy error of KDK at equal dt.
- Everything recorded is reproducible from the stored commands: state hashes, snapshots, analyzer outputs and renders are bit-identical on rerun. Performance reproduces within 0.4% except one launch-bound point.
- Hardware counters were never available (`ERR_NVGPUCTRPERM`), so every bottleneck statement is indirect. No scientific novelty is claimed.

---

### Completion gate
- [ ] I understand the underlying theory.
- [ ] I can explain the algorithm and its complexity.
- [x] I have a validated reference implementation. *(E00: FP64 CPU reference passes analytic checks to 1e-13; 24/24 checks)*
- [x] I established a fair performance baseline. *(E00 naive + CPU; E08 external NVIDIA sample, unmodified and matched, `results/e08/summary.md`)*
- [ ] I identified the bottleneck using appropriate evidence. *(Indirect evidence only: SASS, timing, telemetry. Hardware counters blocked, so left unchecked.)*
- [ ] I can explain why each optimization worked or failed.
- [x] I verified numerical correctness or task quality. *(FP64 references for every kernel; E07 conservation; E08 reproducibility hashes)*
- [x] I saved reproducible code and raw measurements. *(E00: `results/e00/`, commands in §12)*
- [ ] I can explain the findings without AI assistance.
- [x] I recorded transferable lessons and open questions. *(KNOWLEDGE.md, CROSS_DOMAIN.md, OPEN_QUESTIONS.md, §11)*
