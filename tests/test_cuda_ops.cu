#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include "../csrc/cuda_ops.h"

#define ASSERT_NEAR(a, b, eps) \
    if (std::abs((a) - (b)) > (eps)) { \
        std::cerr << "Assertion failed: " << (a) << " != " << (b) \
                  << " (diff: " << std::abs((a) - (b)) << ")" << std::endl; \
        return false; \
    }

bool test_fitness_context_create_destroy() {
    std::cout << "Test: Create and destroy fitness context... ";
    
    const int num_samples = 100;
    const int num_classes = 3;
    const int num_train = 75;
    const int max_count = 50;
    
    std::vector<int> class_counts(num_samples * num_classes);
    for (int i = 0; i < num_samples * num_classes; i++) {
        class_counts[i] = i % max_count;
    }
    
    FitnessContext* ctx = create_fitness_context(
        class_counts.data(),
        num_classes,
        num_samples,
        num_train,
        max_count,
        256
    );
    
    if (ctx == nullptr) {
        std::cerr << "Failed to create fitness context" << std::endl;
        return false;
    }
    
    destroy_fitness_context(ctx);
    
    std::cout << "PASSED" << std::endl;
    return true;
}

bool test_single_solution_fitness() {
    std::cout << "Test: Compute fitness for single solution... ";
    
    const int num_samples = 10;
    const int num_classes = 2;
    const int num_train = 6;
    const int max_count = 10;
    
    std::vector<int> class_counts = {
        // Sample 0-9, Class 0
        1, 2, 3, 4, 5, 6, 7, 8, 9, 1,
        // Sample 0-9, Class 1
        9, 8, 7, 6, 5, 4, 3, 2, 1, 9
    };
    
    std::vector<int> class_counts_transposed(num_samples * num_classes);
    for (int s = 0; s < num_samples; s++) {
        for (int c = 0; c < num_classes; c++) {
            class_counts_transposed[s * num_classes + c] = class_counts[c * num_samples + s];
        }
    }
    
    FitnessContext* ctx = create_fitness_context(
        class_counts_transposed.data(),
        num_classes,
        num_samples,
        num_train,
        max_count,
        256
    );
    
    if (ctx == nullptr) {
        std::cerr << "Failed to create fitness context" << std::endl;
        return false;
    }
    
    std::vector<int> solution(num_samples);
    for (int i = 0; i < num_samples; i++) {
        solution[i] = i;
    }
    
    float fitness;
    compute_fitness_with_context(ctx, solution.data(), &fitness, 1);
    
    if (fitness < 0.0f || fitness > 1.0f) {
        std::cerr << "Fitness out of range [0, 1]: " << fitness << std::endl;
        destroy_fitness_context(ctx);
        return false;
    }
    
    destroy_fitness_context(ctx);
    
    std::cout << "PASSED (fitness = " << fitness << ")" << std::endl;
    return true;
}

bool test_batch_solutions_fitness() {
    std::cout << "Test: Compute fitness for batch of solutions... ";
    
    const int num_samples = 20;
    const int num_classes = 3;
    const int num_train = 15;
    const int max_count = 20;
    const int num_solutions = 5;
    
    std::vector<int> class_counts(num_samples * num_classes);
    for (int i = 0; i < num_samples * num_classes; i++) {
        class_counts[i] = (i * 7) % max_count;
    }
    
    FitnessContext* ctx = create_fitness_context(
        class_counts.data(),
        num_classes,
        num_samples,
        num_train,
        max_count,
        256
    );
    
    if (ctx == nullptr) {
        std::cerr << "Failed to create fitness context" << std::endl;
        return false;
    }
    
    std::vector<int> solutions(num_solutions * num_samples);
    for (int s = 0; s < num_solutions; s++) {
        for (int i = 0; i < num_samples; i++) {
            solutions[s * num_samples + i] = (i + s) % num_samples;
        }
    }
    
    std::vector<float> fitness(num_solutions);
    compute_fitness_with_context(ctx, solutions.data(), fitness.data(), num_solutions);
    
    for (int s = 0; s < num_solutions; s++) {
        if (fitness[s] < 0.0f || fitness[s] > 1.0f) {
            std::cerr << "Fitness[" << s << "] out of range [0, 1]: " << fitness[s] << std::endl;
            destroy_fitness_context(ctx);
            return false;
        }
    }
    
    destroy_fitness_context(ctx);
    
    std::cout << "PASSED" << std::endl;
    return true;
}

bool test_different_thread_blocks() {
    std::cout << "Test: Different thread block sizes... ";
    
    const int num_samples = 50;
    const int num_classes = 4;
    const int num_train = 35;
    const int max_count = 30;
    const int thread_configs[] = {32, 64, 128, 256, 512};
    
    std::vector<int> class_counts(num_samples * num_classes);
    for (int i = 0; i < num_samples * num_classes; i++) {
        class_counts[i] = (i * 13) % max_count;
    }
    
    std::vector<int> solution(num_samples);
    for (int i = 0; i < num_samples; i++) {
        solution[i] = i;
    }
    
    float reference_fitness = -1.0f;
    
    for (int threads_per_block : thread_configs) {
        FitnessContext* ctx = create_fitness_context(
            class_counts.data(),
            num_classes,
            num_samples,
            num_train,
            max_count,
            threads_per_block
        );
        
        if (ctx == nullptr) {
            std::cerr << "Failed to create fitness context with " 
                      << threads_per_block << " threads" << std::endl;
            return false;
        }
        
        float fitness;
        compute_fitness_with_context(ctx, solution.data(), &fitness, 1);
        
        if (reference_fitness < 0.0f) {
            reference_fitness = fitness;
        } else {
            ASSERT_NEAR(fitness, reference_fitness, 1e-5f);
        }
        
        destroy_fitness_context(ctx);
    }
    
    std::cout << "PASSED" << std::endl;
    return true;
}

int main() {
    std::cout << "================================" << std::endl;
    std::cout << "CUDA Operations Unit Tests" << std::endl;
    std::cout << "================================" << std::endl;
    
    int passed = 0;
    int failed = 0;
    
    if (test_fitness_context_create_destroy()) passed++; else failed++;
    if (test_single_solution_fitness()) passed++; else failed++;
    if (test_batch_solutions_fitness()) passed++; else failed++;
    if (test_different_thread_blocks()) passed++; else failed++;
    
    std::cout << "================================" << std::endl;
    std::cout << "Results: " << passed << " passed, " << failed << " failed" << std::endl;
    
    return failed > 0 ? 1 : 0;
}
