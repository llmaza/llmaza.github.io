NVCC ?= nvcc
# Read 'nvidia-smi --query-gpu=compute_cap --format=csv,noheader'
# then set ARCH=sm_80 / sm_89 / sm_120 as appropriate for your GPU/toolkit.
ARCH ?= sm_89
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo

.PHONY: all test bench simulate clean
all: build/nbody

build/nbody: src/nbody.cu
	mkdir -p build
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $< -o $@

test: build/nbody
	./build/nbody --mode test

bench: build/nbody
	./build/nbody --mode bench --n 4096

simulate: build/nbody
	./build/nbody --mode simulate --n 1024 --steps 200 --dt 0.002 --snapshot 20

clean:
	rm -rf build
