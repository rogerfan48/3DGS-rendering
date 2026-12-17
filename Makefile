# make            build/splat and build/unit
# make variants   every optimization step and ablation variant, for tools/ablation.sh
CUDA_HOME ?= /usr/local/cuda-13.3
NVCC = $(CUDA_HOME)/bin/nvcc
NVFLAGS = -O3 -std=c++20 -arch=sm_120 -Xcompiler -fopenmp

SRC = src/renderer.cu src/render_cpu.cu src/scene.cc
HDR = $(wildcard src/*.h src/*.cuh)
STEPS = $(notdir $(wildcard variants/steps/*))

.PHONY: all variants clean

all: build/splat build/unit

build/splat: src/main.cu $(SRC) $(HDR) | build
	$(NVCC) $(NVFLAGS) -o $@ $(filter %.cu %.cc,$^)

build/unit: tests/unit.cu $(SRC) $(HDR) | build
	$(NVCC) $(NVFLAGS) -Isrc -o $@ $(filter %.cu %.cc,$^)

variants: $(STEPS:%=build/splat_%) build/splat_final
	python3 variants/make_ablation.py

build/splat_final: build/splat
	cp $< $@

build/splat_%: $(wildcard variants/steps/*/src/*) | build
	$(NVCC) $(NVFLAGS) -o $@ $(addprefix variants/steps/$*/src/,main.cu renderer.cu render_cpu.cu scene.cc)

build/structure: tools/analysis/structure.cu src/scene.cc $(HDR) | build
	$(NVCC) $(NVFLAGS) -Isrc -o $@ $(filter %.cu %.cc,$^)

build/media: tools/analysis/media.cu $(SRC) $(HDR) | build
	$(NVCC) $(NVFLAGS) -Isrc -o $@ tools/analysis/media.cu src/scene.cc

build:
	mkdir -p $@

clean:
	rm -rf build
