# NVIDIA CUDA Samples `nbody`: pinned copy of the kernel sources (Stage E08 external baseline)

Two unmodified files from NVIDIA's CUDA Samples repository are kept here so that the E08 harness build (`e08.mk`) can extract the device code verbatim. LICENSE is NVIDIA's BSD 3-Clause licence, included as its terms require.

| | |
|---|---|
| Repository | https://github.com/NVIDIA/cuda-samples |
| Commit | `0ec046d5e99d7214cc8e9fbac2cc1e66f3019878` (2026-11-04, "Post v13.5 (#470)"; tag v13.5 is the nearest) |
| Sample path | `cpp/5_Domain_Specific/nbody` (in releases before v13 this was `Samples/5_Domain_Specific/nbody`) |
| Licence | BSD 3-Clause, Copyright (c) 2022 NVIDIA Corporation (`LICENSE`) |

sha256 of the files, identical to the pinned clone:

```
b3e40c5bfed1fca5c62d2c1f2208bf51f8d2c910219f94c443f657ace9001be3  LICENSE
a29a80064208700d567dba70764d3282446f9ee6f27722483a7314f1bf6a4e55  bodysystemcuda.cu
1ad49029794f76a50cb9cd99d042a35d418b3d8ab444ac569a6eb96f1c23d62d  bodysystem.h
cea8ca6f91f8c19b89d62bdef903110635354806ca895cd74bd7ccbbd4116cda  nbody.cpp (not copied; the unmodified build uses the clone)
```

Nothing in this directory is modified. All E08 adaptations (M1–M5) are in `src/e08_nvk.cu` and `src/e08_compare.cu` and are listed in EXPERIMENT.md §04. The unmodified sample is built from a full clone by `benchmarks/e08_external.sh`.
