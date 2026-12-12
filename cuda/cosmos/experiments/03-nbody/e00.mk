# Stage E00 build (the starter Makefile is left unchanged). Usage: make -f e00.mk [ARCH=sm_120]
NVCC ?= nvcc
ARCH ?= sm_120
CC_ARCH := $(subst sm_,compute_,$(ARCH))
HOSTFLAGS := -O3 -march=native -fopenmp
NVCCFLAGS := -O3 -std=c++17 -lineinfo -gencode arch=$(CC_ARCH),code=[$(ARCH),$(CC_ARCH)] -Xcompiler "$(HOSTFLAGS)"
OUT := results/e00/compiler

.PHONY: all artifacts clean
all: build/e00_baseline artifacts

build/e00_baseline: src/e00_baseline.cu
	mkdir -p build $(OUT)
	$(NVCC) $(NVCCFLAGS) -Xptxas -v $< -o $@ -lgomp 2>&1 | tee $(OUT)/ptxas_verbose.txt

artifacts: build/e00_baseline
	cuobjdump -ptx build/e00_baseline > $(OUT)/e00_baseline.ptx
	cuobjdump -sass build/e00_baseline > $(OUT)/e00_baseline.sass
	cuobjdump -res-usage build/e00_baseline > $(OUT)/resource_usage.txt
	$(NVCC) --version > $(OUT)/nvcc_version.txt
	echo "$(NVCC) $(NVCCFLAGS) -Xptxas -v src/e00_baseline.cu -o build/e00_baseline -lgomp" > $(OUT)/build_command.txt

clean:
	rm -rf build/e00_baseline
