# Stage E06 build: cooperative force calculation. Usage: make -f e06.mk [ARCH=sm_120] [OUT=...]
# Kernel TUs (src/e06_kernels.cu: cooperative kernels; src/e05_kernels.cu, unchanged: E04 and E05 controls) are compiled
# with the E04/E05 flags plus -ftz=true, i.e. exactly the E05 kernel flags. No other flag is added.
NVCC ?= nvcc
ARCH ?= sm_120
CC_ARCH := $(subst sm_,compute_,$(ARCH))
HOSTFLAGS := -O3 -march=native -fopenmp
NVCCFLAGS := -O3 -std=c++17 -lineinfo -gencode arch=$(CC_ARCH),code=[$(ARCH),$(CC_ARCH)] -Xcompiler "$(HOSTFLAGS)"
FTZFLAG := -ftz=true
OUT := results/e06/compiler

.PHONY: all artifacts clean
all: build/e06_coop artifacts

build/e06_kernels.o: src/e06_kernels.cu
	mkdir -p build $(OUT)
	$(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose.txt
build/e06_e05kernels.o: src/e05_kernels.cu src/e04_kernels.cuh
	mkdir -p build $(OUT)
	$(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c $< -o $@ 2>&1 | tee $(OUT)/ptxas_verbose_e05_controls.txt
build/e06_main.o: src/e06_acc.cu
	mkdir -p build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@
build/e06_coop: build/e06_main.o build/e06_kernels.o build/e06_e05kernels.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ -lgomp

artifacts: build/e06_coop
	$(NVCC) $(NVCCFLAGS) $(FTZFLAG) -ptx src/e06_kernels.cu -o $(OUT)/e06_kernels.ptx
	cuobjdump -sass build/e06_kernels.o > $(OUT)/e06_kernels.sass
	cuobjdump -sass build/e06_e05kernels.o > $(OUT)/e05_controls.sass
	cuobjdump -res-usage build/e06_coop > $(OUT)/resource_usage.txt
	$(NVCC) --version > $(OUT)/nvcc_version.txt
	{ echo "kernels:  $(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c src/e06_kernels.cu"; \
	  echo "controls: $(NVCC) $(NVCCFLAGS) $(FTZFLAG) -Xptxas -v -c src/e05_kernels.cu"; \
	  echo "harness:  $(NVCC) $(NVCCFLAGS) -c src/e06_acc.cu"; echo "link:     $(NVCC) $(NVCCFLAGS) *.o -o build/e06_coop -lgomp"; } > $(OUT)/build_command.txt

clean:
	rm -f build/e06_coop build/e06_*.o
