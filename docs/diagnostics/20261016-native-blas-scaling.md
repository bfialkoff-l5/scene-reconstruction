# Native global BA scaling audit — 2026-10-16

Read-only review of the first cold five-flight run. No source, runtime, library binding, or running solver was changed. No dependencies were installed and no signals paused/interrupted the worker.

## Measured bottleneck

A two-second, 49 Hz non-stopping `perf` sample of worker PID 381858 captured 101 samples with zero lost samples. Approximately 97% of sampled CPU time followed:

`Ceres SuiteSparse::Cholesky → cholmod_factorize → cholmod_super_numeric → reference BLAS`

Self hotspots: `dgemm_` 68.32%, `dtrsm_` 15.84%, `dsyrk_` 12.87%. The active library was `/usr/lib/x86_64-linux-gnu/blas/libblas.so.3.12.0`. Worker threads mostly waited during this serial native factorization; RSS was approximately 18.1 GB. This was not Python observation-adapter overhead. Raw sample: `/tmp/eitan-cold-readonly.perf.data` (temporary diagnostic, not a run dependency).

## Existing optimized libraries

SciPy includes **LP64 OpenBLAS 0.3.28**, Haswell/DYNAMIC_ARCH, maximum 64 threads:

`/code/venv/lib/python3.12/site-packages/scipy.libs/libscipy_openblas-68440149.so`

SHA256: `3e739a2435af49d2d938749f316aa338c65f41c9ae6615406e7cf83feb662f46`.

It exports prefixed symbols (`scipy_dgemm_`, `scipy_dpotrf_`, etc.). Integer ABI is compatible, but it is **not** a drop-in library for Ceres' unprefixed calls. NumPy's separate OpenBLAS 0.3.30 is explicitly ILP64 (`USE64BITINT`); it must not replace LP64 native calls. CUDA NVBLAS is also present, but would require separate configuration and validation.

## Isolated numerical/timing test

Existing libraries were invoked directly by `ctypes` in a separate process, one BLAS thread pinned to CPU 15. Inputs: seed 437109, float64 column-major matrices, three repetitions per case; medians exclude matrix copies. Total elapsed 2.86 seconds, peak RSS 104 MiB.

| Operation | Size | Reference median | Optimized median | Speedup | Relative difference |
|---|---:|---:|---:|---:|---:|
| GEMM | 512 | 79.367 ms | 5.699 ms | 13.93× | 7.53e-16 |
| GEMM | 1024 | 629.090 ms | 45.552 ms | 13.81× | 1.13e-15 |
| SPD Cholesky | 512 | 12.508 ms | 1.341 ms | 9.32× | 3.96e-16 |
| SPD Cholesky | 1024 | 107.746 ms | 9.187 ms | 11.73× | 5.54e-16 |

Optimized Cholesky relative reconstruction residuals were 1.24e-16 and 1.30e-16. These are kernel timings, **not** measured whole-solver speedups.

## Future option, deferred until the first product handoff

A clean, separately pinned runtime could use a validated LP64 optimized BLAS, or a carefully audited symbol-forwarding compatibility library for the existing SciPy LP64 implementation. It must be tested in separate processes with native Brown/gauge numerical proofs and representative sparse-Schur problems, initially at one BLAS thread. Capture exact library/dependency hashes and avoid nested-thread oversubscription. Any such runtime change requires its own provenance and acceptance checks. No production shim, preload, library replacement, or mid-run symbol change was made or proposed for the current active process.
