# Reference implementation

The trusted references live in [`../src/nbody.cu`](../src/nbody.cu) and are kept unchanged from the starter project:

| Function | Role |
|---|---|
| `generate_positions(n, seed = 42)` | Deterministic initial conditions: uniform in [−1, 1]³, m = 1/N, G = 1 |
| `reference_acceleration(p, softening)` | Direct O(N²) softened gravity with **FP64 accumulation**: the ground truth for force tests |
| `test_two_body_orbit()` | Independent FP64 two-body leapfrog; the relative energy drift must be ≤ 1e-5 |
| `cpu_benchmark(...)` (`--mode cpu-bench`, n ≤ 8192) | Scalar FP64 timing; a correctness/reference timing, **not** a competitive CPU baseline |

If the reference is ever changed, record why in `EXPERIMENT.md` §07 and re-run every test: a different reference invalidates earlier comparisons.
