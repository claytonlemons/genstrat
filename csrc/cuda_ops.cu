#include "cuda_ops.h"
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

// Macro for checking CUDA errors
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(error)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

static inline size_t required_shared_mem(int num_classes, int max_count, int threads_per_block) {
    const int WARP_SIZE = 32;
    int warp_count = (threads_per_block + WARP_SIZE - 1) / WARP_SIZE;
    return 2 * static_cast<size_t>(num_classes) * static_cast<size_t>(max_count) * sizeof(int)
         + static_cast<size_t>(threads_per_block) * static_cast<size_t>(num_classes) * sizeof(float);
}

__global__ void fitness_batch_kernel(
    const int* __restrict__ class_counts,
    const int* __restrict__ solutions,
    float* __restrict__ fitness_out,
    int num_classes,
    int num_samples,
    int num_train,
    int max_count
) {
    // One block per solution
    int sol_idx = blockIdx.x;
    int tid = threadIdx.x;
    int block_size = blockDim.x;
    
    // Shared memory layout:
    // [train_hists | test_hists | js_temp_per_class]
    // Histograms: [num_classes × max_count] - each class has contiguous bins
    // js_temp: [num_classes × threads] for efficient per-class reduction
    extern __shared__ int shared_mem[];
    int* train_hists = shared_mem;                              // [C × max_count]
    int* test_hists = shared_mem + num_classes * max_count;     // [C × max_count]
    float* js_temp_per_class = reinterpret_cast<float*>(shared_mem + 2 * num_classes * max_count); // [C × threads]
    
    // Precomputed normalization factors in shared memory
    __shared__ float inv_train;
    __shared__ float inv_test;
    
    if (tid == 0) {
        inv_train = 1.0f / static_cast<float>(num_train);
        inv_test = 1.0f / static_cast<float>(num_samples - num_train);
    }
    __syncthreads();
    
    const int* solution = solutions + sol_idx * num_samples;
    const int* train_samples = solution;
    const int* test_samples = solution + num_train;
    const int num_test = num_samples - num_train;
    const int max_bin = max_count - 1;

    // Initialize all histograms to zero
    for (int i = tid; i < num_classes * max_count; i += block_size) {
        train_hists[i] = 0;
        test_hists[i] = 0;
    }
    // Initialize per-thread per-class JS accumulators to zero
    for (int i = tid; i < num_classes * block_size; i += block_size) {
        js_temp_per_class[i] = 0.0f;
    }
    __syncthreads();
    
    // Gather train data using flat linear indexing for true coalescing
    // Threads process (sample, class) pairs - iterate through classes per sample for class_counts coalescing
    for (int i = tid; i < num_train * num_classes; i += block_size) {
        int sample_pos = i / num_classes;  // Which sample (0 to num_train-1)
        int class_idx = i % num_classes;   // Which class (0 to num_classes-1)
        int sample_idx = __ldg(&train_samples[sample_pos]);
        // [N × C] layout: sample * num_classes + class (coalesced across classes)
        int count_value = __ldg(&class_counts[sample_idx * num_classes + class_idx]);
        // Clamp to max_count-1 to handle values exceeding the bin limit
        // TODO: try using bin widths instead
        if (count_value >= max_count) {
            count_value = max_bin;
        }
        atomicAdd(&train_hists[count_value + class_idx * max_count], 1);
    }
    
    // Gather test data using flat linear indexing for true coalescing
    for (int i = tid; i < num_test * num_classes; i += block_size) {
        int sample_pos = i / num_classes;  // Which sample (0 to num_test-1)
        int class_idx = i % num_classes;   // Which class (0 to num_classes-1)
        int sample_idx = __ldg(&test_samples[sample_pos]);
        // [N × C] layout: sample * num_classes + class (coalesced across classes)
        int count_value = __ldg(&class_counts[sample_idx * num_classes + class_idx]);
        // Clamp to max_count-1 to handle values exceeding the bin limit
        // TODO: try using bin widths instead
        if (count_value >= max_count) {
            count_value = max_bin;
        }
        atomicAdd(&test_hists[count_value + class_idx * max_count], 1);
    }
    __syncthreads();
    
    // Compute Jensen-Shannon distance: each thread processes bins across all classes
    int total_bins = num_classes * max_count;
    for (int i = tid; i < total_bins; i += block_size) {
        int bin_idx = i % max_count;
        int class_idx = i / max_count;
        float p = static_cast<float>(train_hists[i]) * inv_train;
        float q = static_cast<float>(test_hists[i]) * inv_test;
        
        if (p > 0.0f || q > 0.0f) {
            float m = 0.5f * (p + q);
            float js_contrib = 0.0f;
            if (p > 0.0f && m > 0.0f) {
                js_contrib += 0.5f * p * logf(p / m);
            }
            if (q > 0.0f && m > 0.0f) {
                js_contrib += 0.5f * q * logf(q / m);
            }
            // Store in class-and-thread-specific slot [class_idx × block_size + tid]
            js_temp_per_class[tid + class_idx * block_size] += js_contrib;
        }
    }
    __syncthreads();

    // Reduction in shared memory (tree-based approach)
    for (unsigned int s = block_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            for (unsigned int c = 0; c < num_classes; c++) {
                int index = tid + c * block_size;
                js_temp_per_class[index] += js_temp_per_class[index + s];
            }
        } 
        __syncthreads();
    }
    
    // Final computation: thread 0 sums per-class JS results directly
    if (tid == 0) {
        float total_sim = 0.0f;
        for (int c = 0; c < num_classes; ++c) {
            float class_js = js_temp_per_class[c * block_size];
            float similarity = 1.0f - sqrtf(class_js);
            total_sim += similarity;
        }
        fitness_out[sol_idx] = total_sim / num_classes;
    }
}

/**
 * Host function to compute fitness for a batch of solutions on GPU.
 * Assumes class_counts is already on GPU and in [N × C] layout.
 * 
 * @param d_class_counts Device pointer to class counts [N × C]
 * @param solutions      Host pointer to solutions [S × N]
 * @param fitness_out    Host pointer to output fitness scores [S]
 * @param num_solutions  Number of solutions (S)
 * @param num_classes    Number of classes (C)
 * @param num_samples    Number of samples (N)
 * @param num_train      Number of training samples per solution
 * @param max_count      Maximum count value for histogram binning
 */
extern "C" void compute_fitness_batch_cuda(
    const int* d_class_counts,
    const int* solutions,
    float* fitness_out,
    int num_solutions,
    int num_classes,
    int num_samples,
    int num_train,
    int max_count
) {
    int threads_per_block = 256;
    // Calculate shared memory size: histograms + per-class accumulators + warp partials
    size_t shared_mem_size = required_shared_mem(num_classes, max_count, threads_per_block);
    
    // Check shared memory limits (for debugging)
    int device;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    
    if (shared_mem_size > prop.sharedMemPerBlock) {
        fprintf(stderr, "[CUDA ERROR] Shared memory requirement (%zu bytes) exceeds limit (%zu bytes)\n",
                shared_mem_size, prop.sharedMemPerBlock);
        fprintf(stderr, "[CUDA ERROR] max_count=%d is too large. Reduce max_bins parameter.\n", max_count);
        return;
    }
    
    // Allocate device memory for solutions and output
    int* d_solutions = nullptr;
    float* d_fitness = nullptr;
    
    size_t solutions_size = num_solutions * num_samples * sizeof(int);
    size_t fitness_size = num_solutions * sizeof(float);
    
    CUDA_CHECK(cudaMalloc(&d_solutions, solutions_size));
    CUDA_CHECK(cudaMalloc(&d_fitness, fitness_size));
    
    // Copy solutions to device
    CUDA_CHECK(cudaMemcpy(d_solutions, solutions, solutions_size, cudaMemcpyHostToDevice));
    
    // Launch kernel: one block per solution
    fitness_batch_kernel<<<num_solutions, threads_per_block, shared_mem_size>>>(
        d_class_counts,
        d_solutions,
        d_fitness,
        num_classes,
        num_samples,
        num_train,
        max_count
    );
    
    // Check for kernel errors
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy results back to host
    CUDA_CHECK(cudaMemcpy(fitness_out, d_fitness, fitness_size, cudaMemcpyDeviceToHost));
    
    // Free temporary device memory
    CUDA_CHECK(cudaFree(d_solutions));
    CUDA_CHECK(cudaFree(d_fitness));
}

/**
 * Context structure for managing GPU fitness computation state.
 */
struct FitnessContext {
    int* d_class_counts;     // Device pointer to class counts [N × C]
    int num_classes;
    int num_samples;
    int num_train;
    int max_count;
    int threads_per_block;   // Number of threads per block for kernel launch
    int* d_solutions;        // Cached device buffer for solutions
    float* d_fitness;        // Cached device buffer for fitness output
    size_t solutions_bytes;  // Allocated bytes for solutions buffer
    size_t fitness_bytes;    // Allocated bytes for fitness buffer
    size_t shared_mem_limit; // Shared memory per block limit (bytes)
    cudaStream_t stream;     // Dedicated stream for this context
};

/**
 * Create fitness context and transfer class_counts to GPU.
 */
extern "C" FitnessContext* create_fitness_context(
    const int* class_counts,
    int num_classes,
    int num_samples,
    int num_train,
    int max_count,
    int threads_per_block
) {
    FitnessContext* ctx = new FitnessContext();
    ctx->num_classes = num_classes;
    ctx->num_samples = num_samples;
    ctx->num_train = num_train;
    ctx->max_count = max_count;
    ctx->threads_per_block = threads_per_block;
    ctx->d_solutions = nullptr;
    ctx->d_fitness = nullptr;
    ctx->solutions_bytes = 0;
    ctx->fitness_bytes = 0;
    
    // Cache device shared memory limit
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    ctx->shared_mem_limit = prop.sharedMemPerBlock;
    
    // Create dedicated stream for this context
    CUDA_CHECK(cudaStreamCreate(&ctx->stream));
    
    // Allocate and transfer class_counts to GPU
    size_t size = num_samples * num_classes * sizeof(int);
    CUDA_CHECK(cudaMalloc(&ctx->d_class_counts, size));
    CUDA_CHECK(cudaMemcpy(ctx->d_class_counts, class_counts, size, cudaMemcpyHostToDevice));
    
    return ctx;
}

/**
 * Compute fitness using a pre-created context.
 */
extern "C" void compute_fitness_with_context(
    FitnessContext* context,
    const int* solutions,
    float* fitness_out,
    int num_solutions
) {
    if (!context) {
        return;
    }
    
    size_t shared_mem_size = required_shared_mem(context->num_classes, context->max_count, context->threads_per_block);
    if (shared_mem_size > context->shared_mem_limit) {
        fprintf(stderr, "[CUDA ERROR] Shared memory requirement (%zu bytes) exceeds limit (%zu bytes)\n",
                shared_mem_size, context->shared_mem_limit);
        fprintf(stderr, "[CUDA ERROR] max_count=%d is too large. Reduce max_bins parameter.\n", context->max_count);
        return;
    }
    
    size_t solutions_size = static_cast<size_t>(num_solutions) * static_cast<size_t>(context->num_samples) * sizeof(int);
    size_t fitness_size = static_cast<size_t>(num_solutions) * sizeof(float);
    
    // Ensure cached device buffers are large enough
    if (solutions_size > context->solutions_bytes) {
        if (context->d_solutions) {
            CUDA_CHECK(cudaFree(context->d_solutions));
        }
        CUDA_CHECK(cudaMalloc(&context->d_solutions, solutions_size));
        context->solutions_bytes = solutions_size;
    }
    
    if (fitness_size > context->fitness_bytes) {
        if (context->d_fitness) {
            CUDA_CHECK(cudaFree(context->d_fitness));
        }
        CUDA_CHECK(cudaMalloc(&context->d_fitness, fitness_size));
        context->fitness_bytes = fitness_size;
    }
    
    // Copy solutions to device (synchronous)
    CUDA_CHECK(cudaMemcpy(context->d_solutions, solutions, solutions_size, cudaMemcpyHostToDevice));
    
    // Launch kernel: one block per solution
    fitness_batch_kernel<<<num_solutions, context->threads_per_block, shared_mem_size, context->stream>>>(
        context->d_class_counts,
        context->d_solutions,
        context->d_fitness,
        context->num_classes,
        context->num_samples,
        context->num_train,
        context->max_count
    );
    
    CUDA_CHECK(cudaGetLastError());
    
    // Copy results back to host (synchronous)
    CUDA_CHECK(cudaMemcpy(fitness_out, context->d_fitness, fitness_size, cudaMemcpyDeviceToHost));
}

/**
 * Destroy fitness context and free GPU memory.
 */
extern "C" void destroy_fitness_context(FitnessContext* context) {
    if (context) {
        if (context->d_class_counts) {
            CUDA_CHECK(cudaFree(context->d_class_counts));
        }
        if (context->d_solutions) {
            CUDA_CHECK(cudaFree(context->d_solutions));
        }
        if (context->d_fitness) {
            CUDA_CHECK(cudaFree(context->d_fitness));
        }
        CUDA_CHECK(cudaStreamDestroy(context->stream));
        delete context;
    }
}
