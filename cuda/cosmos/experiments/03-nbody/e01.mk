# Stage E01 build. Compiler flags are identical to e00.mk (no fast math, no FTZ). Usage: make -f e01.mk [ARCH=sm_120]
NVCC ?= nvcc
ARCH ?= sm_120
CC_ARCH := $(subst sm_,compute_,$(ARCH))
HOSTFLAGS := -O3 -march=native -fopenmp
NVCCFLAGS := -O3 -std=c++17 -lineinfo -gencode arch=$(CC_ARCH),code=[$(ARCH),$(CC_ARCH)] -Xcompiler "$(HOSTFLAGS)"
OUT := results/e01/compiler

.PHONY: all artifacts clean
all: build/e01_tiled artifacts

build/e01_tiled: src/e01_tiled.cu
	mkdir -p build $(OUT)
	$(NVCC) $(NVCCFLAGS) -Xptxas -v $< -o $@ -lgomp 2>&1 | tee $(OUT)/ptxas_verbose.txt

artifacts: build/e01_tiled
	cuobjdump -ptx build/e01_tiled > $(OUT)/e01_tiled.ptx
	cuobjdump -sass build/e01_tiled > $(OUT)/e01_tiled.sass
	cuobjdump -res-usage build/e01_tiled > $(OUT)/resource_usage.txt
	$(NVCC) --version > $(OUT)/nvcc_version.txt
	echo "$(NVCC) $(NVCCFLAGS) -Xptxas -v src/e01_tiled.cu -o build/e01_tiled -lgomp" > $(OUT)/build_command.txt
	objdump -d --no-show-raw-insn -C build/e01_tiled | awk '/<.*cpu_fp32_omp.*omp_fn.*>:$$/{p=1} p&&/^$$/{p=0} p' > $(OUT)/cpu_fp32_omp_x86.s || true

clean:
	rm -rf build/e01_tiled
