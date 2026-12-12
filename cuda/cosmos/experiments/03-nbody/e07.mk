# Stage E07 build: GPU-resident leapfrog simulation. Usage: make -f e07.mk [ARCH=sm_120] [OUT=...]
# Force kernels are reused from unchanged sources, each compiled with the flags of the stage that validated it:
#   E00 gravity_naive  (extracted verbatim from src/e00_baseline.cu)  E00 flags, no -ftz
#   E04/E05 kernels    src/e05_kernels.cu                              E05 flags, -ftz=true   (t_e04, t_k8u16)
#   E04 default        src/e04_kernels_default.cu                      E04 default flags      (FTZ control)
#   E06 cooperative    src/e06_kernels.cu                              E06 flags, -ftz=true   (cn_p32)
# The harness (integration, FP64 diagnostics) is compiled without -ftz.
NVCC ?= nvcc
ARCH ?= sm_120
CC_ARCH := $(subst sm_,compute_,$(ARCH))
HOSTFLAGS := -O3 -march=native -fopenmp
NVCCFLAGS := -O3 -std=c++17 -lineinfo -gencode arch=$(CC_ARCH),code=[$(ARCH),$(CC_ARCH)] -Xcompiler "$(HOSTFLAGS)"
FTZFLAG := -ftz=true
OUT := results/e07/compiler

.PHONY: all artifacts clean
all: build/e07_sim artifacts

build/e07_e00_gravity_naive.inc: src/e00_baseline.cu src/nbody.cu
	mkdir -p build $(OUT)
	sed -n '/^__global__ void gravity_naive/,/^}/p' src/e00_baseline.cu > $@
	sed -n '/^__global__ void gravity_naive/,/^}/p' src/nbody.cu > build/e07_nbody_gravity_naive.txt
	{ echo "E00 kernel extracted from src/e00_baseline.cu: $$(wc -l < $@) lines"; \
	  if cmp -s $@ build/e07_nbody_gravity_naive.txt; then echo "identical to gravity_naive in src/nbody.cu: yes"; \
	  else echo "identical to gravity_naive in src/nbody.cu: NO"; fi; } > $(OUT)/e00_kernel_extract_check.txt
build/e07_e00k.o: src/e07_e00k.cu build/e07_e00_gravity_naive.inc
	$(NVCC) $(NVCCFLAGS) -Ibuild -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose_e00.txt
build/e07_e05k.o: src/e05_kernels.cu src/e04_kernels.cuh
	mkdir -p build $(OUT)
	$(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose_e05.txt
build/e07_e04d.o: src/e04_kernels_default.cu src/e04_kernels.cuh
	mkdir -p build $(OUT)
	$(NVCC) $(NVCCFLAGS) -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose_e04_default.txt
build/e07_e06k.o: src/e06_kernels.cu
	mkdir -p build $(OUT)
	$(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose_e06.txt
build/e07_main.o: src/e07_sim.cu
	mkdir -p build $(OUT)
	$(NVCC) $(NVCCFLAGS) -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose_harness.txt
build/e07_sim: build/e07_main.o build/e07_e00k.o build/e07_e05k.o build/e07_e04d.o build/e07_e06k.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ -lgomp

artifacts: build/e07_sim
	cuobjdump -sass build/e07_main.o > $(OUT)/e07_harness.sass
	cuobjdump -sass build/e07_e00k.o > $(OUT)/e07_e00k.sass
	cuobjdump -res-usage build/e07_sim > $(OUT)/resource_usage.txt
	$(NVCC) --version > $(OUT)/nvcc_version.txt
	{ echo "e00:     $(NVCC) $(NVCCFLAGS) -Ibuild -Xptxas -v -c src/e07_e00k.cu"; \
	  echo "e05:     $(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c src/e05_kernels.cu"; \
	  echo "e04d:    $(NVCC) $(NVCCFLAGS) -Xptxas -v -c src/e04_kernels_default.cu"; \
	  echo "e06:     $(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c src/e06_kernels.cu"; \
	  echo "harness: $(NVCC) $(NVCCFLAGS) -Xptxas -v -c src/e07_sim.cu"; \
	  echo "link:    $(NVCC) $(NVCCFLAGS) *.o -o build/e07_sim -lgomp"; } > $(OUT)/build_command.txt

clean:
	rm -f build/e07_sim build/e07_*.o build/e07_e00_gravity_naive.inc build/e07_nbody_gravity_naive.txt
