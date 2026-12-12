# Stage E05 build: multiple independent accumulators. Usage: make -f e05.mk [ARCH=sm_120] [OUT=...]
# All E05 kernels (and the E04 FTZ baselines, rebuilt from src/e04_kernels.cuh) live in one translation unit
# compiled with the E04 flags plus -ftz=true, i.e. exactly the E04 "ftz" kernel flags. No other flag is added.
NVCC ?= nvcc
ARCH ?= sm_120
CC_ARCH := $(subst sm_,compute_,$(ARCH))
HOSTFLAGS := -O3 -march=native -fopenmp
NVCCFLAGS := -O3 -std=c++17 -lineinfo -gencode arch=$(CC_ARCH),code=[$(ARCH),$(CC_ARCH)] -Xcompiler "$(HOSTFLAGS)"
FTZFLAG := -ftz=true
OUT := results/e05/compiler

.PHONY: all artifacts clean
all: build/e05_acc artifacts

build/e05_kernels.o: src/e05_kernels.cu src/e04_kernels.cuh
	mkdir -p build $(OUT)
	$(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose.txt
build/e05_main.o: src/e05_acc.cu
	mkdir -p build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@
build/e05_acc: build/e05_main.o build/e05_kernels.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ -lgomp

artifacts: build/e05_acc
	$(NVCC) $(NVCCFLAGS) $(FTZFLAG) -ptx src/e05_kernels.cu -o $(OUT)/e05_kernels.ptx
	cuobjdump -sass build/e05_kernels.o > $(OUT)/e05_kernels.sass
	cuobjdump -res-usage build/e05_acc > $(OUT)/resource_usage.txt
	$(NVCC) --version > $(OUT)/nvcc_version.txt
	{ echo "kernels: $(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c src/e05_kernels.cu"; \
	  echo "harness: $(NVCC) $(NVCCFLAGS) -c src/e05_acc.cu"; echo "link:    $(NVCC) $(NVCCFLAGS) *.o -o build/e05_acc -lgomp"; } > $(OUT)/build_command.txt

clean:
	rm -f build/e05_acc build/e05_*.o
