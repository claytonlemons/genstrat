#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "cuda_ops.h"

namespace py = pybind11;

class PyFitnessContext {
private:
    FitnessContext* ctx_;
    
public:
    PyFitnessContext(
        py::array_t<int> class_counts,
        int num_train,
        int max_count,
        int threads_per_block = 256
    ) {
        py::buffer_info info = class_counts.request();
        
        if (info.ndim != 2) {
            throw std::runtime_error("class_counts must be 2-dimensional [N × C]");
        }
        
        int num_samples = info.shape[0];
        int num_classes = info.shape[1];
        
        ctx_ = create_fitness_context(
            static_cast<int*>(info.ptr),
            num_classes,
            num_samples,
            num_train,
            max_count,
            threads_per_block
        );
        
        if (!ctx_) {
            throw std::runtime_error("Failed to create fitness context on GPU");
        }
    }
    
    ~PyFitnessContext() {
        if (ctx_) {
            destroy_fitness_context(ctx_);
        }
    }
    
    py::array_t<float> compute_fitness(py::array_t<int> solutions) {
        py::buffer_info info = solutions.request();
        
        if (info.ndim == 1) {
            int num_samples = info.shape[0];
            py::array_t<int> reshaped({1, num_samples});
            auto r = reshaped.mutable_unchecked<2>();
            auto s = solutions.unchecked<1>();
            for (int i = 0; i < num_samples; i++) {
                r(0, i) = s(i);
            }
            solutions = reshaped;
            info = solutions.request();
        }
        
        if (info.ndim != 2) {
            throw std::runtime_error("solutions must be 1-D or 2-D array");
        }
        
        int num_solutions = info.shape[0];
        int num_samples = info.shape[1];
        
        // Create output array with explicit shape
        py::array_t<float> fitness_out({num_solutions});
        py::buffer_info out_info = fitness_out.request();
        
        // Compute fitness on GPU
        compute_fitness_with_context(
            ctx_,
            static_cast<int*>(info.ptr),
            static_cast<float*>(out_info.ptr),
            num_solutions
        );
        
        // Return scalar if single solution, otherwise array
        if (num_solutions == 1) {
            float* data = static_cast<float*>(out_info.ptr);
            return py::float_(data[0]);
        }
        
        return fitness_out;
    }
};

PYBIND11_MODULE(cuda_ext, m) {
    m.doc() = "CUDA-accelerated operations for genstrat";
    
    py::class_<PyFitnessContext>(m, "FitnessContext")
        .def(py::init<py::array_t<int>, int, int, int>(),
             py::arg("class_counts"), py::arg("num_train"), py::arg("max_count"),
             py::arg("threads_per_block") = 256,
             R"pbdoc(
            Create a GPU fitness computation context.
            
            Parameters
            ----------
            class_counts : numpy.ndarray
                Class counts matrix [N × C], where N is number of samples
                and C is number of classes (int32)
            num_train : int
                Number of training samples per solution
            max_count : int
                Maximum count value for histogram binning
            threads_per_block : int, optional
                Number of threads per block for kernel execution (default: 256)
                Valid values: 32, 64, 128, 256, 512
                
            Notes
            -----
            The class_counts array is transferred to GPU memory and kept
            resident for the lifetime of this context object.
        )pbdoc")
        .def("compute_fitness", &PyFitnessContext::compute_fitness,
             py::arg("solutions"),
             R"pbdoc(
            Compute fitness scores for a batch of solutions on GPU.
            
            Parameters
            ----------
            solutions : numpy.ndarray
                Solution permutations [S × N] or [N] for single solution (int32)
                
            Returns
            -------
            numpy.ndarray
                Fitness scores [S] or scalar for single solution (float32)
                
            Notes
            -----
            Each solution is a permutation of sample indices. The first
            num_train indices are treated as training samples, the rest as
            test samples. Fitness is the average Jensen-Shannon similarity
            across all classes.
        )pbdoc");
}

