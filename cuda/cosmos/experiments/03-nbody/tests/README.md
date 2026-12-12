# Tests

Run with `make test` (equivalent to `./build/nbody --mode test`). Implemented in `run_tests()` in [`../src/nbody.cu`](../src/nbody.cu):

| Test | Checks | Pass criterion |
|---|---|---|
| `test_forces(n)` for n ∈ {2, 32, 257, 1024} | FP32 GPU accelerations vs the FP64 CPU reference | Relative L2 error ≤ 5e-4 **and** normalized net force ≤ 5e-4 |
| `test_two_body_orbit()` | FP64 CPU two-body leapfrog, 10,000 steps, dt = 0.0005 | Relative energy drift ≤ 1e-5 |
| `test_gpu_two_body_orbit()` | FP32 CUDA two-body leapfrog, 4,096 steps, dt = 0.001 | Relative energy drift ≤ 5e-3 |

**Limits (from the starter project):** these tests do not prove the long-term accuracy of large N-body trajectories. Precision convergence and energy/momentum drift for large simulations are later steps.

No test has been run on the target GPU yet. Save the output of the first run to `../results/test_output.txt`.
