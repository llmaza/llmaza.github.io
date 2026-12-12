# Stage E08 build: matched comparison with NVIDIA's CUDA Samples nbody. Usage: make -f e08.mk [ARCH=sm_120] [OUT=...]
# Our kernels are compiled exactly as in e07.mk (each with its own stage's flags). The NVIDIA device code is extracted
# verbatim from external/nvidia_cuda_samples_nbody (sha256-checked against the pinned commit) and compiled with the
# sample's own CMake flags: -O3 -lineinfo -std=c++17 --extended-lambda (no -ftz, no -use_fast_math).
NVCC ?= nvcc
ARCH ?= sm_120
CC_ARCH := $(subst sm_,compute_,$(ARCH))
HOSTFLAGS := -O3 -march=native -fopenmp
NVCCFLAGS := -O3 -std=c++17 -lineinfo -gencode arch=$(CC_ARCH),code=[$(ARCH),$(CC_ARCH)] -Xcompiler "$(HOSTFLAGS)"
FTZFLAG := -ftz=true
# the flags NVIDIA's CMake passes for this sample (results/e08/external/make_verbose.txt)
NVFLAGS := -O3 -DNDEBUG -lineinfo -std=c++17 --extended-lambda -Wno-deprecated-gpu-targets "--generate-code=arch=$(CC_ARCH),code=[$(CC_ARCH),$(ARCH)]"
NVSRC := external/nvidia_cuda_samples_nbody
NV_SHA := a29a80064208700d567dba70764d3282446f9ee6f27722483a7314f1bf6a4e55
NVH_SHA := 1ad49029794f76a50cb9cd99d042a35d418b3d8ab444ac569a6eb96f1c23d62d
OUT := results/e08/compiler

.PHONY: all artifacts clean
all: build/e08_compare artifacts

build/e08_nv_kernel.inc: $(NVSRC)/bodysystemcuda.cu $(NVSRC)/bodysystem.h
	mkdir -p build $(OUT)
	echo "$(NV_SHA)  $(NVSRC)/bodysystemcuda.cu" | sha256sum -c - > $(OUT)/nvidia_source_check.txt
	echo "$(NVH_SHA)  $(NVSRC)/bodysystem.h" | sha256sum -c - >> $(OUT)/nvidia_source_check.txt
	sed -n '/^template <typename T> struct vec3$$/,/^class string;$$/p' $(NVSRC)/bodysystem.h | sed '$$d' > build/e08_nv_types.inc
	sed -n '/^__constant__ float  softeningSquared;$$/,/^void integrateNbodySystem/p' $(NVSRC)/bodysystemcuda.cu | sed '$$d' | sed '$$d' > $@
	{ echo "types:  $$(wc -l < build/e08_nv_types.inc) lines, sha256 $$(sha256sum < build/e08_nv_types.inc | cut -c1-64)"; \
	  echo "kernel: $$(wc -l < $@) lines, sha256 $$(sha256sum < $@ | cut -c1-64), last line: '$$(grep -v '^$$' $@ | tail -1)'"; \
	  python3 -c "import sys; a=open(sys.argv[1]).read(); b=open(sys.argv[2]).read(); print('kernel extract is a contiguous verbatim substring of bodysystemcuda.cu:', 'yes' if a in b else 'NO')" $@ $(NVSRC)/bodysystemcuda.cu; } >> $(OUT)/nvidia_source_check.txt
build/e07_e00_gravity_naive.inc: src/e00_baseline.cu
	mkdir -p build
	sed -n '/^__global__ void gravity_naive/,/^}/p' src/e00_baseline.cu > $@
build/e08_nvk.o: src/e08_nvk.cu build/e08_nv_kernel.inc
	$(NVCC) $(NVFLAGS) -Ibuild -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose_nvidia.txt
build/e08_nvk_ftz.o: src/e08_nvk.cu build/e08_nv_kernel.inc
	$(NVCC) $(NVFLAGS) $(FTZFLAG) -DNV_NS=nvftz -DNV_API=nvftz_api -Ibuild -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose_nvidia_ftz.txt
build/e08_e00k.o: src/e08_e00k.cu build/e07_e00_gravity_naive.inc
	mkdir -p $(OUT)
	$(NVCC) $(NVCCFLAGS) -Ibuild -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose_e00.txt
build/e08_e05k.o: src/e05_kernels.cu src/e04_kernels.cuh
	mkdir -p $(OUT)
	$(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose_e05.txt
build/e08_e04d.o: src/e04_kernels_default.cu src/e04_kernels.cuh
	$(NVCC) $(NVCCFLAGS) -c $< -o $@
build/e08_e06k.o: src/e06_kernels.cu
	mkdir -p $(OUT)
	$(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose_e06.txt
build/e08_main.o: src/e08_compare.cu src/e07_sim.cu
	mkdir -p $(OUT)
	$(NVCC) $(NVCCFLAGS) -Isrc -c $< -o $@
build/e08_compare: build/e08_main.o build/e08_nvk.o build/e08_nvk_ftz.o build/e08_e00k.o build/e08_e05k.o build/e08_e04d.o build/e08_e06k.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ -lgomp

artifacts: build/e08_compare
	cuobjdump -sass build/e08_nvk.o > $(OUT)/e08_nvidia.sass
	cuobjdump -sass build/e08_nvk_ftz.o > $(OUT)/e08_nvidia_ftz.sass
	cuobjdump -sass build/e08_e04d.o > $(OUT)/e08_e04_default.sass
	cuobjdump -sass build/e08_e05k.o > $(OUT)/e08_e05_kernels.sass
	cuobjdump -sass build/e08_e06k.o > $(OUT)/e08_e06_kernels.sass
	cuobjdump -sass build/e08_e00k.o > $(OUT)/e08_e00k.sass
	cuobjdump -res-usage build/e08_compare > $(OUT)/resource_usage.txt
	$(NVCC) --version > $(OUT)/nvcc_version.txt
	{ echo "nvidia:  $(NVCC) $(NVFLAGS) -Ibuild -Xptxas -v -c src/e08_nvk.cu"; \
	  echo "nv_ftz:  $(NVCC) $(NVFLAGS) $(FTZFLAG) -DNV_NS=nvftz -DNV_API=nvftz_api -Ibuild -Xptxas -v -c src/e08_nvk.cu   (control M6)"; \
	  echo "e00:     $(NVCC) $(NVCCFLAGS) -Ibuild -Xptxas -v -c src/e08_e00k.cu"; \
	  echo "e05:     $(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c src/e05_kernels.cu"; \
	  echo "e04d:    $(NVCC) $(NVCCFLAGS) -c src/e04_kernels_default.cu"; \
	  echo "e06:     $(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c src/e06_kernels.cu"; \
	  echo "harness: $(NVCC) $(NVCCFLAGS) -Isrc -c src/e08_compare.cu   (includes src/e07_sim.cu unchanged)"; \
	  echo "link:    $(NVCC) $(NVCCFLAGS) *.o -o build/e08_compare -lgomp"; } > $(OUT)/build_command.txt

clean:
	rm -f build/e08_compare build/e08_*.o build/e08_nv_*.inc
