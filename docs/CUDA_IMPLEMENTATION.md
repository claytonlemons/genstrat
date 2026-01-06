# CUDA GPU Implementation: Design & Trade-offs

## Overview

This document describes the GPU-accelerated implementation of the fitness
function for genstrat, a genetic algorithm that finds the ideal stratification
of samples across a train-test split. The implementation uses CUDA to
parallelize fitness evaluation across multiple candidate solutions
simultaneously.

## Architecture

### Memory Layout & Coalescing

**Critical Design Decision: Transposed Class Counts [N × C]**

The original CPU implementation uses `class_counts` in [C × N] layout (classes × samples). For GPU efficiency, we transpose this to [N × C] (samples × classes):

```
CPU Layout [C × N]:        GPU Layout [N × C]:
class_0: [s0, s1, s2, ...]   sample_0: [c0, c1, c2]
class_1: [s0, s1, s2, ...]   sample_1: [c0, c1, c2]
class_2: [s0, s1, s2, ...]   sample_2: [c0, c1, c2]
```

**Why this matters:**
- When gathering data, adjacent threads access `class_counts[solution[tid]]` where `solution` is a random permutation of sample indices
- Even though indices are random, each thread loads **all C classes** for its sample in one coalesced read
- With C=3 classes (12 bytes), this fits perfectly in a single coalesced memory transaction. As C increases, the savings from coalescing increases.
- Without transposition, threads would access random, non-contiguous memory, resulting in terrible performance

**Trade-off:** Requires one-time transpose on initialization, but dramatically improves all subsequent gather operations.

## Kernel Design

### Parallelization Strategy: One Block Per Solution

**Decision:** Launch one thread block per solution

**Rationale:**
1. **Self-contained processing:** Each solution's computation is independent and stays within one block's shared memory
2. **Good occupancy:** With S=20 solutions, 20 blocks × 256 threads = 5120 threads, sufficient for modern GPUs
3. **Reduced synchronization:** No global synchronization needed between solutions
4. **Flexible parallelism:** Threads can collaborate on different stages (gather, histogram, JS distance)

**Alternatives considered:**
- **One block per (solution, class):** For S=20, would require 20×3=60 blocks but each
   does less work, potentially leading to underutilization and more kernel
   overhead. May be an option if the number of classes is too high to store all
   intermediate results in shared memory.
- **One thread per solution:** Insufficient parallelism, can't leverage hundreds of CUDA cores per SM

### Processing Pattern: All Classes At Once

**Decision:** Process all C classes simultaneously within each block's iteration.

**Workflow:**
```
for each solution (one per block):
  Gather phase:
    - Threads loop over train/test indices
    - Each thread loads all C classes for its assigned samples
    - Accumulate counts into C separate histograms using atomicAdd
    
  Compute phase:
    - Threads compute JS distance for different classes in parallel
    - Accumulate similarities atomically
    
  Finalize:
    - Thread 0 writes average similarity to output
```

**Shared Memory Usage:**
- `train_hists[C × max_count]`: Training histograms for all classes
- `test_hists[C × max_count]`: Test histograms for all classes
- Example: C=3, max_count=100 → 2×3×100×4 = 2.4KB per block (easily fits in 48KB limit)

**Trade-off:**
- **Pro:** Coalesced gather operations (all classes loaded at once)
- **Pro:** Can process all classes in parallel if shared memory permits
- **Pro:** Better cache locality than processing classes sequentially
- **Con:** If C×max_count exceeds shared memory, would need to batch classes

**Fallback plan:** If shared memory exhausted, refactor to process classes in mini-batches (e.g., 2-3 at a time).

### Atomic Operations

**Histogram accumulation** uses `atomicAdd` on shared memory:
- Modern GPUs have fast shared memory atomics
- Contention is low because counts are distributed across many bins
- Alternative (conflict-free but complex): Per-thread histograms → reduce

## Performance Optimizations

### 1. Memory Residency
**What:** `class_counts` transferred to GPU once during `FitnessContext` creation and kept resident.
**Why:** Eliminates repeated host→device transfers. Only solutions and results transferred per evaluation.
**Impact:** Reduces overhead from O(C×N) per call to O(S×N) transfers.

### 2. Batch Processing
**What:** Evaluate S solutions simultaneously in one kernel launch.
**Why:** Amortizes kernel launch overhead, maximizes GPU utilization.
**Impact:** ~100-1000x speedup vs. sequential single-solution launches.

### 3. Coalesced Access Pattern
**What:** Transposed [N × C] layout ensures adjacent threads read adjacent memory.
**Why:** GPU memory bandwidth is maximized with coalesced 32/64/128-byte transactions.
**Impact:** Can achieve 80-90% of peak memory bandwidth vs. 10-20% with random access.

### 4. Shared Memory for Histograms
**What:** Histograms computed in on-chip shared memory, not global memory.
**Why:** Shared memory is ~100x faster than global memory.
**Impact:** Critical for performance given high atomic operation frequency.

## Future Optimizations

### Potential Improvements

1. **Texture Memory for `class_counts`**
   - Bind `class_counts` to texture memory for cached random access
   - May help if gather patterns exhibit spatial locality
   - Profile to determine if benefit outweighs complexity

2. **Warp-level Reductions**
   - Use warp shuffles for similarity accumulation instead of atomics
   - Reduces contention and may improve throughput
   - More complex but potentially faster for high C

3. **Cooperative Groups**
   - Use CUDA Cooperative Groups for more flexible synchronization
   - Could enable dynamic load balancing across classes

4. **Pinned Memory**
   - Use pinned (page-locked) host memory for solutions/results
   - Enables faster DMA transfers and potential async overlap

5. **Multi-Stream Processing**
   - Pipeline solution transfer, kernel execution, and result retrieval
   - Can hide transfer latency behind computation

## Validation & Testing

### Correctness Verification
1. Compare GPU results against CPU reference implementation
2. Use identical random seeds for reproducible test cases
3. Test edge cases: single solution, max batch size, varying C and max_count

### Performance Benchmarking
1. Measure throughput (solutions/second) vs. batch size
2. Profile memory bandwidth utilization
3. Compare against CPU baseline (expected 10-100x speedup)

## Limitations & Constraints

### Shared Memory Constraint
**Current:** 2 × C × max_count × 4 bytes per block
**Limit:** ~48KB on most GPUs
**Implication:** With C=3, max_count can be up to ~4000
**Mitigation:** If exceeded, batch classes into groups and process sequentially

### Compute Capability
**Minimum:** Compute capability 5.0 (Maxwell architecture, 2014+)
**Optimal:** Compute capability 7.0+ (Volta/Turing/Ampere) for best performance

### Precision
**Current:** Single-precision (float32) for JS distance calculation
**Trade-off:** Sufficient accuracy for fitness ranking, faster than float64
**Validation:** Verify fitness ordering matches CPU implementation

## Summary

The GPU implementation achieves high performance through:
1. **Coalesced memory access** via transposed [N × C] layout
2. **Massive parallelism** via one-block-per-solution with 256 threads
3. **Shared memory optimization** for histogram computation
4. **Batch processing** to amortize overhead

These design decisions balance complexity, performance, and maintainability while staying within GPU hardware constraints.
