# ============================================================================
#  oplib/Makefile  --  CUDA 高性能算子库 (RTX 4060 Laptop / sm_89)
# ============================================================================
NVCC     := nvcc
ARCH     ?= sm_89
BUILD    := build
TARGET   := $(BUILD)/opbench

NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH) --use_fast_math \
             -lineinfo -Xptxas -v \
             -Xcompiler -Wall,-Wno-unused-variable,-Wno-unused-function \
             -I. -Icommon

SRCS := opbench.cu

all: $(TARGET)

$(BUILD):
	@mkdir -p $(BUILD)

$(TARGET): $(SRCS) $(wildcard common/*.cuh) $(wildcard */*.cuh) $(wildcard */*.cu) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $@ -lcuda -lcublas

run: $(TARGET)
	./$(TARGET)

profile: $(TARGET)
	./scripts/profile.sh

clean:
	rm -rf $(BUILD) results/*.csv results/*.json

.PHONY: all run clean profile