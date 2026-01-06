# genstrat

CUDA-accelerated fitness function for genetic algorithms optimizing train/test splits based on class distribution similarity.

## Features

- **GPU-accelerated fitness computation** using CUDA for fast evaluation of train/test splits
- **Jensen-Shannon divergence** for measuring distribution similarity across classes
- **CPU fallback** for systems without CUDA support
- **Batch processing** for evaluating multiple solutions in parallel
- **Configurable parameters** including histogram bins and thread block sizes

## Requirements

- Python 3.11-3.14
- NVIDIA CUDA Toolkit (11.0 or later)
- NVIDIA GPU with compute capability 7.0 or higher
- uv package manager

## Installation

### Prerequisites

1. Install CUDA Toolkit from [NVIDIA](https://developer.nvidia.com/cuda-downloads)
2. Ensure `nvcc` is in your PATH or set `CUDA_HOME`:
   ```bash
   export CUDA_HOME=/usr/local/cuda
   ```
3. Ensure Python development headers and libraries are installed (e.g. `apt install python3.12-dev`)
4. Install uv:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

### Build and Install

```bash
uv pip install -e .
```

## Quick Start

```python
import genstrat
import numpy as np

# Create class count data [C × N] where C=classes, N=samples
class_counts = np.array([
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],  # Class A counts
    [2, 3, 1, 5, 4, 3, 2, 6, 5, 4],   # Class B counts
    [0, 1, 0, 2, 1, 0, 1, 2, 1, 0],   # Class C counts
])

# Create fitness function (GPU accelerated)
fitness_fn = genstrat.FitnessFunction(
    class_counts=class_counts,
    num_train_samples=7,
    use_gpu=True,
    max_bins=200
)

# Evaluate a train/test split
solution = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
fitness = fitness_fn(None, solution, 0)
print(f"Fitness: {fitness:.4f}")  # Higher is better (max 1.0)
```

```

See [notebooks/example_usage.ipynb](notebooks/example_usage.ipynb) for a complete example with realistic data.

## Usage with PyGAD

This fitness function integrates seamlessly with genetic algorithm libraries like PyGAD:

```python
import pygad
import genstrat
import numpy as np

# Setup
class_counts = ...  # Your [C × N] class counts matrix
num_train = ...     # Number of training samples

fitness_fn = genstrat.FitnessFunction(
    class_counts=class_counts,
    num_train_samples=num_train,
    use_gpu=True
)

# Run genetic algorithm
ga = pygad.GA(
    num_generations=100,
    num_parents_mating=10,
    fitness_func=fitness_fn,
    sol_per_pop=50,
    num_genes=class_counts.shape[1],
    gene_type=int,
    gene_space=range(class_counts.shape[1]),
    allow_duplicate_genes=False,
    mutation_type="swap"
)

ga.run()
```

## Development

### Using just

The project includes a justfile for common tasks:

```bash
just build        # Build the extension
just test         # Run all tests
just test-python  # Run Python tests only
just test-cpp     # Run C++ tests only
just test-perf    # Run performance benchmark
just clean        # Clean build artifacts
just rebuild      # Clean, build, and test
```

## Project Structure

```
genstrat/
├── csrc/                  # C++/CUDA source
│   ├── cuda_ops.h        # Function declarations
│   ├── cuda_ops.cu       # CUDA kernels
│   └── bindings.cpp      # Python bindings
├── genstrat/             # Python package
│   └── __init__.py       # Main module
├── tests/                # Unit tests
│   ├── test_cuda_ops.cu  # C++ tests
│   └── test_genstrat.py  # Python tests
│   └── test_gpu_perf.py  # Performance tests
├── notebooks/            # Examples
│   └── example_usage.ipynb
├── docs/                 # Documentation
├── justfile              # Build recipes
└── README.md
```

## How It Works

The fitness function evaluates train/test splits by:

1. **Creating histograms** of class counts for train and test sets
2. **Computing Jensen-Shannon divergence** between distributions for each class
3. **Converting to similarity** (1 - sqrt(JS divergence))
4. **Averaging across classes** to get overall fitness

Higher fitness (max 1.0) indicates better distribution similarity between train and test sets.

For detailed technical information on the GPU kernel design and optimization strategies, see [docs/CUDA_IMPLEMENTATION.md](docs/CUDA_IMPLEMENTATION.md).

## Performance

GPU acceleration provides significant speedup for large datasets:

- **Small datasets** (1K samples): ~2-5x speedup
- **Medium datasets** (10K samples): ~10-20x speedup  
- **Large datasets** (100K+ samples): ~50-100x speedup

See [tests/test_gpu_perf.py](tests/test_gpu_perf.py) for detailed benchmarking code.

## Testing

Run the test suite:

```bash
# All tests
just test

# Python unit tests
just test-python

# C++ unit tests
just test-cpp

# Performance benchmark
just test-perf
```

## Documentation

Additional documentation in [docs/](docs/):

- [CUDA Implementation](docs/CUDA_IMPLEMENTATION.md) - Technical details and design decisions
- [Solution Overview](docs/SOLUTION.md) - Algorithm explanation and problem statement

## Troubleshooting

### CUDA Not Found

```bash
export CUDA_HOME=/usr/local/cuda
nvcc --version  # Verify CUDA is available
```

### Build Failures

```bash
just clean
just build
```

### GPU Not Available

The module can be used with CPU if CUDA is unavailable:

```python
fitness_fn = genstrat.FitnessFunction(
    class_counts=class_counts,
    num_train_samples=num_train,
    use_gpu=False  # Use CPU
)
```

## License

MIT
