# genstrat: Stratified Train-Test Split via Genetic Algorithm

## Problem Statement

When creating train-test splits for multi-class datasets, a naive random split can result in imbalanced class distributions between the training and test sets. This is especially problematic for minority classes, which are typically harder for models to learn and require representative samples in both train and test.

A fundamental challenge arises in multi-class scenarios: optimizing the distribution balance for one class may inadvertently degrade the balance of another. Since each sample belongs to multiple classes (or has multiple class-relevant attributes), the constraints are coupled—improving alignment in one dimension can compromise alignment in others. A single greedy decision or closed-form solution cannot simultaneously optimize across all classes. Therefore, we require an algorithm that jointly optimizes all class distributions, exploring the trade-space systematically rather than making local decisions.

An iterative search approach, such as a genetic algorithm, naturally accommodates this multi-objective constraint satisfaction by evaluating complete solutions holistically and evolving toward configurations that balance all classes simultaneously.

**Goal:** Find a train-test split where the distribution of each class's counts is as similar as possible between the training and test sets, optimized globally across all classes to ensure the model trains on data that adequately represents the population.

## Solution Overview

This solution uses a **genetic algorithm (GA)** to search the space of possible train-test splits and find the one that optimally balances class distributions. Instead of random assignment, the GA intelligently explores different configurations to maximize distribution similarity.

### How It Works

1. **Representation:** Each solution is a permutation of sample indices (0 to N-1). The first K indices form the training set; the remaining form the test set.

2. **Search Space:** The GA explores different permutations, implicitly trying different combinations of which samples go into train vs. test.

3. **Fitness Evaluation:** For each candidate solution, the fitness function:
   - Separates indices into train and test groups based on the fixed split point
   - Computes histograms of class counts for each class in both sets
   - Measures distribution similarity using Jensen-Shannon distance (1 - JS_distance)
   - Averages similarity across all classes (unweighted) to produce a single fitness score

4. **Optimization:** The GA iteratively evolves the population, using tournament selection, uniform crossover, and swap mutations to discover permutations with high fitness scores.

5. **Output:** Returns the permutation (and thus the indices) that produced the best fitness.

## Key Design Decisions

### Unweighted Class Averaging

Rather than weighting class similarity scores by class frequency, all classes are treated equally in the fitness calculation. This ensures:
- Minority classes receive equal optimization pressure
- More robust performance across imbalanced datasets
- Better generalization for underrepresented classes (often the hardest to predict)

### Jensen-Shannon Distance

The Jensen-Shannon divergence is a symmetric, well-defined distance metric between probability distributions. Subtracting from 1 converts it to a similarity score (higher = more similar).

### Histogram Binning

Class counts are binned into histograms using bins from 0 to the maximum observed count. This creates normalized, comparable distributions regardless of the absolute scale of counts.

## Motivation

**Traditional stratified splitting** (e.g., `sklearn.model_selection.StratifiedKFold`) preserves class proportions but doesn't account for *distributions* of secondary attributes within each class. This solution goes further:

- It ensures not just that classes appear at similar rates, but that the *distribution of feature values* for each class is similar
- It's particularly valuable for multi-label or multi-attribute scenarios where class "richness" varies
- The GA approach scales naturally to high-dimensional optimization

## Implementation Components

The fitness function is implemented in the `FitnessFunction` class in [genstrat/__init__.py](../../genstrat/__init__.py).

### Key Methods

**`__init__(class_counts, num_train_samples, use_gpu=False, max_bins=200, threads_per_block=256)`**
- Initializes the fitness function with class count data
- Creates GPU context if `use_gpu=True`
- Sets up histogram bin configuration

**`__call__(ga_instance, solution, solution_idx)`**
- Evaluates fitness of one or more solutions (compatible with PyGAD API)
- Returns scalar fitness for single solution, array for batch
- Delegates to CPU or GPU implementation based on configuration

**`_compute_gpu(solution)` / `_compute_cpu(solution)`**
- Perform actual fitness computation
- GPU version leverages CUDA kernel via `cuda_ext.FitnessContext`
- CPU version uses NumPy and SciPy for reference implementation

### GPU-Accelerated Kernel

The CUDA implementation in `csrc/cuda_ops.cu` features:
- **One block per solution** for efficient parallelism
- **Coalesced memory access** via [N × C] transposed layout
- **Shared memory histograms** for fast computation
- **Jensen-Shannon divergence** calculation per class

For detailed technical design rationale and optimization strategies, see [CUDA_IMPLEMENTATION.md](CUDA_IMPLEMENTATION.md).
