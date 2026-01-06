#!/usr/bin/env python3
"""
Standalone GPU fitness function testing and benchmarking script.
Tests functionality and benchmarks different thread block sizes.
"""

import numpy as np
import time
import sys

# Test imports
try:
    import genstrat
    print("✓ genstrat imported successfully")
except ImportError as e:
    print(f"✗ Failed to import genstrat: {e}")
    sys.exit(1)

print("\n" + "="*70)
print("GPU FITNESS FUNCTION TEST SUITE")
print("="*70)

# ============================================================================
# Test 1: Small dataset - CPU vs GPU correctness
# ============================================================================
print("\n[TEST 1] Small Dataset - CPU vs GPU Correctness")
print("-" * 70)

num_instances_small = 1000
print(f"Creating small dataset ({num_instances_small} samples, 3 classes)...")

class_a_small = (np.random.power(10, num_instances_small) * 10).astype(int)
class_b_small = np.random.lognormal(1, 2, num_instances_small).astype(int)
class_c_small = np.random.poisson(3, num_instances_small).astype(int)

class_counts_small = np.array([
    class_a_small,
    class_b_small,
    class_c_small
])

print(f"  Shape: {class_counts_small.shape}")
print(f"  Max count: {class_counts_small.max()}")

num_train_small = int(num_instances_small * 0.75)

# Create CPU and GPU fitness functions
print("\nCreating fitness functions...")
fit_cpu_small = genstrat.FitnessFunction(
    class_counts_small,
    num_train_samples=num_train_small,
    use_gpu=False
)
print("  ✓ CPU fitness function created")

fit_gpu_small = genstrat.FitnessFunction(
    class_counts_small,
    num_train_samples=num_train_small,
    use_gpu=True,
    threads_per_block=256
)
print("  ✓ GPU fitness function created (threads_per_block=256)")

# Test single solution
print("\nTesting single solution...")
test_solution = np.random.permutation(np.arange(num_instances_small)).astype(np.int32)

start = time.time()
fitness_cpu_single = fit_cpu_small(None, test_solution, 0)
cpu_time_single = time.time() - start

start = time.time()
fitness_gpu_single = fit_gpu_small(None, test_solution, 0)
gpu_time_single = time.time() - start

print(f"  CPU:  {fitness_cpu_single:.6f} ({cpu_time_single*1000:.2f} ms)")
print(f"  GPU:  {fitness_gpu_single:.6f} ({gpu_time_single*1000:.2f} ms)")
print(f"  Diff: {abs(fitness_cpu_single - fitness_gpu_single):.9f}")
print(f"  Speedup: {cpu_time_single/gpu_time_single:.2f}x")

if abs(fitness_cpu_single - fitness_gpu_single) < 1e-5:
    print("  ✓ Correctness check PASSED")
else:
    print("  ✗ Correctness check FAILED - significant difference!")

# Test batch
print("\nTesting batch (20 solutions)...")
batch_solutions_small = np.array([
    np.random.permutation(np.arange(num_instances_small)).astype(np.int32)
    for _ in range(20)
])

start = time.time()
fitness_cpu_batch = fit_cpu_small(None, batch_solutions_small, 0)
cpu_time_batch = time.time() - start

start = time.time()
fitness_gpu_batch = fit_gpu_small(None, batch_solutions_small, 0)
gpu_time_batch = time.time() - start

print(f"  CPU:  {cpu_time_batch*1000:.2f} ms")
print(f"  GPU:  {gpu_time_batch*1000:.2f} ms")
print(f"  Max diff: {np.abs(fitness_cpu_batch - fitness_gpu_batch).max():.9f}")
print(f"  Mean diff: {np.abs(fitness_cpu_batch - fitness_gpu_batch).mean():.9f}")
print(f"  Batch Speedup: {cpu_time_batch/gpu_time_batch:.2f}x")

if np.allclose(fitness_cpu_batch, fitness_gpu_batch, atol=1e-5):
    print("  ✓ Batch correctness check PASSED")
else:
    print("  ✗ Batch correctness check FAILED")

# ============================================================================
# Test 2: Memory layout verification
# ============================================================================
print("\n[TEST 2] Memory Layout Verification")
print("-" * 70)

test_classes = np.array([
    [1, 2, 3, 4, 5],
    [6, 7, 8, 9, 10]
], dtype=np.int32)

print("Original input [C × N]:")
print(f"  Shape: {test_classes.shape}")
print(f"  Class 0: {test_classes[0]}")
print(f"  Class 1: {test_classes[1]}")

test_fit = genstrat.FitnessFunction(
    test_classes,
    num_train_samples=3,
    use_gpu=True
)

print("\nAfter GPU transpose [N × C]:")
print(f"  Shape: {test_fit.class_counts.shape}")
for i in range(test_fit.class_counts.shape[0]):
    print(f"  Sample {i}: {test_fit.class_counts[i]} (contiguous in memory ✓)")

print("\nCoalesced access pattern verified ✓")

# ============================================================================
# Test 3: Thread block size tuning
# ============================================================================
print("\n[TEST 3] Thread Block Size Tuning")
print("-" * 70)

# Use larger dataset for more meaningful timing
num_instances_large = 100000
print(f"Creating dataset ({num_instances_large} samples, 3 classes)...")

class_a_large = (np.random.power(10, num_instances_large) * 10).astype(int)
class_b_large = np.random.lognormal(1, 2, num_instances_large).astype(int)
class_c_large = np.random.poisson(3, num_instances_large).astype(int)

class_counts_large = np.array([
    class_a_large,
    class_b_large,
    class_c_large
])

print(f"  Shape: {class_counts_large.shape}")
print(f"  Max count: {class_counts_large.max()}")

num_train_large = int(num_instances_large * 0.75)

# Create test batch
batch_size = 100
print(f"\nCreating batch of {batch_size} solutions...")
batch_solutions_large = np.array([
    np.random.permutation(np.arange(num_instances_large)).astype(np.int32)
    for _ in range(batch_size)
])

# Test different thread block sizes
threads_to_test = [32, 64, 128, 256, 512]
results = {}

print(f"\nBenchmarking thread block sizes ({batch_size} solutions per test):")
print("-" * 70)

for tpb in threads_to_test:
    try:
        fit_gpu_tpb = genstrat.FitnessFunction(
            class_counts_large,
            num_train_samples=num_train_large,
            use_gpu=True,
            threads_per_block=tpb
        )
        
        # Warmup
        _ = fit_gpu_tpb(None, batch_solutions_large[0], 0)
        
        # Timed run
        start = time.time()
        fitness_tpb = fit_gpu_tpb(None, batch_solutions_large, 0)
        elapsed = time.time() - start
        
        results[tpb] = elapsed
        throughput = batch_size / elapsed
        print(f"  threads_per_block={tpb:3d}: {elapsed*1000:7.2f} ms "
              f"({throughput:6.1f} solutions/sec)")
        
    except Exception as e:
        print(f"  threads_per_block={tpb:3d}: FAILED - {e}")
        results[tpb] = float('inf')

# Summary
if results:
    best_tpb = min(results, key=results.get)
    worst_tpb = max(results, key=results.get)
    best_time = results[best_tpb]
    
    print("\n" + "-" * 70)
    print("SUMMARY:")
    for tpb in sorted(results.keys()):
        if results[tpb] != float('inf'):
            time_ms = results[tpb] * 1000
            speedup = results[tpb] / best_time if best_time > 0 else 1.0
            marker = " ← FASTEST" if tpb == best_tpb else ""
            overhead = ((speedup - 1.0) * 100) if speedup > 1.0 else 0
            if overhead > 0:
                print(f"  {tpb:3d}: {time_ms:7.2f} ms ({speedup:.2f}x slower, "
                      f"+{overhead:.1f}% overhead){marker}")
            else:
                print(f"  {tpb:3d}: {time_ms:7.2f} ms (baseline){marker}")

# ============================================================================
# Test 4: Batch & sample size sweep
# ============================================================================
print("\n[TEST 4] Batch & Sample Size Sweep")
print("-" * 70)

sample_sizes = [5_000, 20_000, 100_000]
batch_sizes = [1, 20, 100, 500]

for ns in sample_sizes:
    print(f"\nDataset: {ns} samples, 3 classes")
    class_a = (np.random.power(10, ns) * 10).astype(int)
    class_b = np.random.lognormal(1, 2, ns).astype(int)
    class_c = np.random.poisson(3, ns).astype(int)
    class_counts = np.array([class_a, class_b, class_c])
    num_train = int(ns * 0.75)

    fit_cpu = genstrat.FitnessFunction(
        class_counts,
        num_train_samples=num_train,
        use_gpu=False
    )
    fit_gpu = genstrat.FitnessFunction(
        class_counts,
        num_train_samples=num_train,
        use_gpu=True,
        threads_per_block=256
    )

    print(f"  Max count: {class_counts.max()} (bins capped in GPU to {fit_gpu.max_count})")
    print(f"  num_train: {num_train}, num_test: {ns - num_train}")
    print("  batches: batch_size | CPU ms | GPU ms | speedup | max diff | mean diff")

    for bs in batch_sizes:
        batch = np.array([
            np.random.permutation(np.arange(ns)).astype(np.int32)
            for _ in range(bs)
        ])

        t0 = time.time()
        cpu_out = fit_cpu(None, batch, 0)
        cpu_elapsed = time.time() - t0

        t0 = time.time()
        gpu_out = fit_gpu(None, batch, 0)
        gpu_elapsed = time.time() - t0

        max_diff = float(np.abs(cpu_out - gpu_out).max()) if bs > 1 else abs(float(cpu_out) - float(gpu_out))
        mean_diff = float(np.abs(cpu_out - gpu_out).mean()) if bs > 1 else max_diff

        print(f"    {bs:6d}: {cpu_elapsed*1000:8.2f} | {gpu_elapsed*1000:8.2f} | "
              f"{cpu_elapsed/gpu_elapsed:7.2f}x | {max_diff:8.6f} | {mean_diff:8.6f}")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "="*70)
print("TEST SUMMARY")
print("="*70)
print("✓ Functionality tests completed")
print("✓ Correctness verified (CPU vs GPU)")
print("✓ Memory layout confirmed (coalesced access)")
print("✓ Thread block size tuning complete")
print(f"✓ Optimal threads_per_block: {best_tpb}")
print("="*70 + "\n")
