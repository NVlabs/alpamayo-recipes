# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Builds the CUDA kernels, the C++ engine, and a2e_run ahead of time.
#
#   make -j8                         Build build/libalpamayo2edge.so and build/a2e_run.
#   make CUDA=/usr/local/cuda-13.4   Use a specific CUDA toolkit.
#   make clean                       Remove the build directory.
#
# No code is compiled at run time. The kernels are built for one GPU architecture (ARCH). The megakernels are
# generated for the 20 SMs of DRIVE AGX Thor.

CUDA   ?= /usr/local/cuda
NVCC   ?= $(CUDA)/bin/nvcc
CXX    ?= g++
ARCH   ?= 110a
BUILD  ?= build

# The engine links the CUDA runtime, the driver API (for TMA descriptors), and cuBLAS (for the patch embedding).
# On DRIVE OS, these libraries are in the target directory of the toolkit.
CUDA_LIBDIR ?= $(firstword $(wildcard $(CUDA)/thor/targets/aarch64-linux/lib $(CUDA)/targets/aarch64-linux/lib $(CUDA)/lib64))

GENCODE      := -gencode=arch=compute_$(ARCH),code=sm_$(ARCH)
KERNEL_FLAGS := -O3 -std=c++17 --expt-relaxed-constexpr -diag-suppress=177
MEGA_FLAGS   := -O3 -std=c++20 --use_fast_math --extended-lambda --expt-relaxed-constexpr -DNDEBUG -diag-suppress=177,2361 -Ikernels/megakernel
# The kernels in src/glue.cu reproduce PyTorch arithmetic exactly, so they are built without fused multiply-add and
# without fast math.
GLUE_FLAGS   := -O3 -std=c++17 --fmad=false
CXXFLAGS     := -O2 -std=c++20 -fPIC -Wall -Wextra -ffp-contract=off -Iinclude -Ikernels -Isrc -I$(CUDA)/include $(EXTRA_INCLUDE)

MEGA_SRC   := $(wildcard kernels/megakernel/*.cu)
KERNEL_SRC := $(filter-out $(MEGA_SRC),$(shell find kernels -name '*.cu' | sort))
ENGINE_SRC := $(wildcard src/*.cpp)

KERNEL_OBJ := $(KERNEL_SRC:%.cu=$(BUILD)/%.o)
MEGA_OBJ   := $(MEGA_SRC:%.cu=$(BUILD)/%.o)
GLUE_OBJ   := $(BUILD)/src/glue.o
ENGINE_OBJ := $(ENGINE_SRC:%.cpp=$(BUILD)/%.o)

LIB := $(BUILD)/libalpamayo2edge.so
.DEFAULT_GOAL := all

all: $(LIB) $(BUILD)/a2e_run

-include $(KERNEL_OBJ:.o=.d) $(MEGA_OBJ:.o=.d) $(GLUE_OBJ:.o=.d) $(ENGINE_OBJ:.o=.d)

$(KERNEL_OBJ): $(BUILD)/%.o: %.cu Makefile
	@mkdir -p $(dir $@)
	$(NVCC) -MD -MP -MF $(@:.o=.d) -c -Xcompiler=-fPIC $(GENCODE) $(KERNEL_FLAGS) $< -o $@

$(MEGA_OBJ): $(BUILD)/%.o: %.cu $(wildcard kernels/megakernel/*.cuh kernels/megakernel/*/*.cuh) Makefile
	@mkdir -p $(dir $@)
	$(NVCC) -MD -MP -MF $(@:.o=.d) -c -Xcompiler=-fPIC $(GENCODE) $(MEGA_FLAGS) $< -o $@

$(GLUE_OBJ): src/glue.cu src/glue.h Makefile
	@mkdir -p $(dir $@)
	$(NVCC) -MD -MP -MF $(@:.o=.d) -c -Xcompiler=-fPIC $(GENCODE) $(GLUE_FLAGS) $< -o $@

$(ENGINE_OBJ): $(BUILD)/%.o: %.cpp $(wildcard src/*.h) include/alpamayo2edge.h kernels/kernels.h Makefile
	@mkdir -p $(dir $@)
	$(CXX) -MD -MP -MF $(@:.o=.d) -c $(CXXFLAGS) $< -o $@

$(LIB): $(KERNEL_OBJ) $(MEGA_OBJ) $(GLUE_OBJ) $(ENGINE_OBJ)
	$(CXX) -shared -o $@ $^ -L$(CUDA_LIBDIR) -L$(CUDA)/lib64 -lcublas -lcudart -lcuda -Wl,-rpath,$(CUDA_LIBDIR) -Wl,-rpath,$(CUDA)/lib64

$(BUILD)/a2e_run: tools/a2e_run.cpp $(LIB) include/alpamayo2edge.h Makefile
	$(CXX) $(CXXFLAGS) $< -o $@ -L$(BUILD) -lalpamayo2edge -Wl,-rpath,'$$ORIGIN' -Wl,-rpath-link,$(CUDA_LIBDIR):$(CUDA)/lib64

kernels: $(KERNEL_OBJ) $(MEGA_OBJ)

clean:
	rm -rf $(BUILD)

.PHONY: all kernels clean
