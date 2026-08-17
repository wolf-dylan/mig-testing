CUDA_HOME ?= /usr/local/cuda
NVCC := $(CUDA_HOME)/bin/nvcc
TARGET := workloads/mig_smoke
SOURCE := workloads/mig_smoke.cu

.PHONY: all check clean

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(NVCC) -O3 -std=c++17 -lineinfo -Xcompiler=-Wall,-Wextra -o $@ $< -lcublas

check: $(TARGET)
	python3 -m unittest discover -s tests -v
	python3 -m compileall -q mig_test.py tests

clean:
	@echo "No automatic deletion is provided. Remove the built binary manually if needed."
