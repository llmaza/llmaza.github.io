# Stage E03 build: memory-latency / ILP / TLP microbenchmarks. Same compiler flags as e00.mk (no fast math, no FTZ).
# Usage: make -f e03.mk [ARCH=sm_120] [OUT=...]
NVCC ?= nvcc
ARCH ?= sm_120
CC_ARCH := $(subst sm_,compute_,$(ARCH))
HOSTFLAGS := -O3 -march=native
NVCCFLAGS := -O3 -std=c++17 -lineinfo -gencode arch=$(CC_ARCH),code=[$(ARCH),$(CC_ARCH)] -Xcompiler "$(HOSTFLAGS)"
OUT := results/e03/compiler

.PHONY: all artifacts clean
all: build/e03_microbench artifacts

build/e03_microbench: src/e03_microbench.cu
	mkdir -p build $(OUT)
	$(NVCC) $(NVCCFLAGS) -Xptxas -v $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose.txt

artifacts: build/e03_microbench
	cuobjdump -ptx build/e03_microbench > $(OUT)/e03_microbench.ptx
	cuobjdump -sass build/e03_microbench > $(OUT)/e03_microbench.sass
	cuobjdump -res-usage build/e03_microbench > $(OUT)/resource_usage.txt
	$(NVCC) --version > $(OUT)/nvcc_version.txt
	echo "$(NVCC) $(NVCCFLAGS) -Xptxas -v src/e03_microbench.cu -o build/e03_microbench" > $(OUT)/build_command.txt

clean:
	rm -rf build/e03_microbench
