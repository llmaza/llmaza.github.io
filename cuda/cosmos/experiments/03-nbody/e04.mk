# Stage E04 build: FTZ 2x2. Usage: make -f e04.mk [ARCH=sm_120] [OUT=...]
# The two kernel translation units are compiled with identical flags except -ftz=true; the host harness and the
# default-FTZ kernels use exactly the E02 flags (no fast math, no FTZ, prec-div/prec-sqrt default).
NVCC ?= nvcc
ARCH ?= sm_120
CC_ARCH := $(subst sm_,compute_,$(ARCH))
HOSTFLAGS := -O3 -march=native -fopenmp
NVCCFLAGS := -O3 -std=c++17 -lineinfo -gencode arch=$(CC_ARCH),code=[$(ARCH),$(CC_ARCH)] -Xcompiler "$(HOSTFLAGS)"
FTZFLAG := -ftz=true
OUT := results/e04/compiler

.PHONY: all artifacts clean
all: build/e04_ftz artifacts

build/e04_kernels_default.o: src/e04_kernels_default.cu src/e04_kernels.cuh
	mkdir -p build $(OUT)
	$(NVCC) $(NVCCFLAGS) -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose_default.txt
build/e04_kernels_ftz.o: src/e04_kernels_ftz.cu src/e04_kernels.cuh
	mkdir -p build $(OUT)
	$(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose_ftz.txt
build/e04_main.o: src/e04_ftz.cu
	mkdir -p build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@
build/e04_ftz: build/e04_main.o build/e04_kernels_default.o build/e04_kernels_ftz.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ -lgomp

artifacts: build/e04_ftz
	$(NVCC) $(NVCCFLAGS) -ptx src/e04_kernels_default.cu -o $(OUT)/e04_kernels_default.ptx
	$(NVCC) $(NVCCFLAGS) $(FTZFLAG) -ptx src/e04_kernels_ftz.cu -o $(OUT)/e04_kernels_ftz.ptx
	cuobjdump -sass build/e04_kernels_default.o > $(OUT)/e04_kernels_default.sass
	cuobjdump -sass build/e04_kernels_ftz.o > $(OUT)/e04_kernels_ftz.sass
	cuobjdump -res-usage build/e04_ftz > $(OUT)/resource_usage.txt
	$(NVCC) --version > $(OUT)/nvcc_version.txt
	{ echo "kernels (default): $(NVCC) $(NVCCFLAGS) -Xptxas -v -c src/e04_kernels_default.cu"; \
	  echo "kernels (ftz):     $(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c src/e04_kernels_ftz.cu"; \
	  echo "harness:           $(NVCC) $(NVCCFLAGS) -c src/e04_ftz.cu"; echo "link:              $(NVCC) $(NVCCFLAGS) *.o -o build/e04_ftz -lgomp"; } > $(OUT)/build_command.txt

clean:
	rm -f build/e04_ftz build/e04_*.o
