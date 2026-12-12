# Stage E02 build. Compiler flags are identical to e00.mk (no fast math, no FTZ). Usage: make -f e02.mk [ARCH=sm_120]
NVCC ?= nvcc
ARCH ?= sm_120
CC_ARCH := $(subst sm_,compute_,$(ARCH))
HOSTFLAGS := -O3 -march=native -fopenmp
NVCCFLAGS := -O3 -std=c++17 -lineinfo -gencode arch=$(CC_ARCH),code=[$(ARCH),$(CC_ARCH)] -Xcompiler "$(HOSTFLAGS)"
OUT := results/e02/compiler

.PHONY: all artifacts clean
all: build/e02_selfcheck artifacts

build/e02_selfcheck: src/e02_selfcheck.cu
	mkdir -p build $(OUT)
	$(NVCC) $(NVCCFLAGS) -Xptxas -v $< -o $@ -lgomp 2>&1 | tee $(OUT)/ptxas_verbose.txt

artifacts: build/e02_selfcheck
	cuobjdump -ptx build/e02_selfcheck > $(OUT)/e02_selfcheck.ptx
	cuobjdump -sass build/e02_selfcheck > $(OUT)/e02_selfcheck.sass
	cuobjdump -res-usage build/e02_selfcheck > $(OUT)/resource_usage.txt
	$(NVCC) --version > $(OUT)/nvcc_version.txt
	echo "$(NVCC) $(NVCCFLAGS) -Xptxas -v src/e02_selfcheck.cu -o build/e02_selfcheck -lgomp" > $(OUT)/build_command.txt
	objdump -d --no-show-raw-insn -C build/e02_selfcheck | awk '/<.*cpu_fp32_omp.*omp_fn.*>:$$/{p=1} p&&/^$$/{p=0} p' > $(OUT)/cpu_fp32_omp_x86.s || true

clean:
	rm -rf build/e02_selfcheck
