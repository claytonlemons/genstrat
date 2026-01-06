#ifndef CUDA_OPS_H
#define CUDA_OPS_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FitnessContext FitnessContext;

FitnessContext* create_fitness_context(
    const int* class_counts,
    int num_classes,
    int num_samples,
    int num_train,
    int max_count,
    int threads_per_block
);

void compute_fitness_batch_cuda(
    const int* d_class_counts,
    const int* solutions,
    float* fitness_out,
    int num_solutions,
    int num_classes,
    int num_samples,
    int num_train,
    int max_count
);

void compute_fitness_with_context(
    FitnessContext* context,
    const int* solutions,
    float* fitness_out,
    int num_solutions
);

void destroy_fitness_context(FitnessContext* context);

#ifdef __cplusplus
}
#endif

#endif // CUDA_OPS_H
