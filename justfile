# justfile for genstrat project

# List available recipes
default:
    @just --list

# Clean build artifacts
clean:
    rm -rf build/ dist/ *.egg-info/
    rm -rf genstrat/*.so genstrat/__pycache__/
    rm -rf tests/__pycache__ .pytest_cache/
    find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    find . -type f -name "*.pyc" -delete
    find . -type f -name "*.so" -delete

# Build the CUDA extension
build:
    uv pip install -e . --force-reinstall --no-deps

# Run Python unit tests
test-python:
    uv run pytest tests/test_genstrat.py -v

# Run the GPU performance benchmark
test-perf:
    uv run python tests/test_gpu_perf.py

# Compile and run C++ unit tests
test-cpp:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Compiling C++ tests..."
    nvcc tests/test_cuda_ops.cu csrc/cuda_ops.cu \
        -o tests/test_cuda_ops \
        -I. -std=c++14 \
        --compiler-options -fPIC \
        -lcuda -lcudart
    echo "Running C++ tests..."
    ./tests/test_cuda_ops
    rm -f tests/test_cuda_ops

# Run all tests
test: test-python test-cpp test-perf

# Install package in editable mode
install:
    uv pip install -e .

# Install development dependencies
install-dev:
    uv pip install -e ".[dev]"

# Check code formatting (if using formatters)
format:
    @echo "Format not configured yet"

# Lint code (if using linters)
lint:
    @echo "Lint not configured yet"

# Build documentation
docs:
    @echo "Documentation build not configured yet"

# Full rebuild: clean, build, and test
rebuild: clean build test

# Quick development cycle: build and test Python
dev: build test-python
