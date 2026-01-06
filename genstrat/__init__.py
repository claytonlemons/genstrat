"""genstrat: CUDA-accelerated genetic algorithm operations"""

import numpy as np
import numpy.typing as npt
from typing import Union, Optional
from math import ceil
from scipy.spatial.distance import jensenshannon

try:
    from . import cuda_ext
    _CUDA_AVAILABLE = True
    print("✓ CUDA extension loaded successfully")
except ImportError as e:
    _CUDA_AVAILABLE = False
    _CUDA_IMPORT_ERROR = e
    import warnings
    warnings.warn(f"CUDA extension not available. GPU acceleration disabled. Error: {e}", RuntimeWarning)


class FitnessFunction:
    """Fitness function to evaluate train/test splits based on class count distributions.
    
    Computes the average similarity between distributions of class counts using
    Jensen-Shannon distance as the similarity measure. Supports both CPU and GPU.
    
    Parameters
    ----------
    class_counts : numpy.ndarray
        Class counts matrix [C × N]
    num_train_samples : int
        Number of training samples per solution
    use_gpu : bool, optional
        Whether to use GPU acceleration (default: False)
    max_bins : int, optional
        Maximum number of histogram bins (default: 200)
    threads_per_block : int, optional
        Number of threads per block for GPU kernel (default: 256).
        Valid values: 32, 64, 128, 256, 512
    """
    
    def __init__(
        self,
        class_counts: npt.ArrayLike,
        num_train_samples: int,
        use_gpu: bool = False,
        max_bins: int = 200,
        threads_per_block: int = 256
    ):
        # Must match the signature of __call__. Ensures pygad accepts an instance of this class as a function
        def __pygad_workaround__(ga_instance, solution, solution_idx):
            pass
        self.__code__ = __pygad_workaround__.__code__ 

        self.num_train_samples = num_train_samples
        self.gpu_context: Optional[object] = None
        
        if use_gpu and not _CUDA_AVAILABLE:
            raise RuntimeError(
                f"GPU requested but CUDA extension not available.\n"
                f"Error during import: {_CUDA_IMPORT_ERROR}\n"
                f"Make sure CUDA toolkit is installed and the extension compiled correctly."
            )
        
        self.use_gpu = use_gpu
        
        if self.use_gpu:
            self.class_counts = np.asarray(class_counts, dtype=np.int32).T.copy()
            
            # Cap max_count to reasonable number of bins
            actual_max = int(self.class_counts.max())
            self.max_count = min(actual_max, max_bins)
            
            if actual_max > max_bins:
                print(f"Note: Capping histogram bins from {actual_max} to {max_bins} for efficiency")
            
            # Create GPU context
            self.gpu_context = cuda_ext.FitnessContext(
                self.class_counts,
                num_train_samples,
                self.max_count,
                threads_per_block
            )
        else:
            self.class_counts = np.asarray(class_counts)
            actual_max = int(self.class_counts.max())
            self.max_count = min(actual_max, max_bins)
            
            if actual_max > max_bins:
                print(f"Note: Capping histogram bins from {actual_max} to {max_bins} for efficiency")
    
    def __call__(
        self,
        ga_instance,
        solution: npt.ArrayLike,
        solution_idx: int
    ) -> Union[float, npt.NDArray[np.float32]]:
        """Evaluate fitness of one or more solutions."""
        if self.use_gpu:
            return self._compute_gpu(solution)
        else:
            return self._compute_cpu(solution)
    
    def _compute_gpu(self, solution: npt.ArrayLike) -> Union[float, npt.NDArray[np.float32]]:
        solution_array = np.asarray(solution, dtype=np.int32)
        result = self.gpu_context.compute_fitness(solution_array)
        
        # Return scalar if single solution
        if solution_array.ndim == 1 or solution_array.shape[0] == 1:
            return float(result.flat[0])
        return result
    
    def _compute_cpu(self, solution: npt.ArrayLike) -> Union[float, npt.NDArray[np.float32]]:
        solution_array = np.asarray(solution)
        if solution_array.ndim == 1:
            solution_array = solution_array.reshape(1, -1)
        
        train_indices = solution_array[:, :self.num_train_samples]
        test_indices = solution_array[:, self.num_train_samples:]
        
        train_class_counts = self.class_counts[:, train_indices].swapaxes(0, 1)
        test_class_counts = self.class_counts[:, test_indices].swapaxes(0, 1)
        
        train_histograms = np.array([
            [
                np.histogram(train_class_counts[s, c], bins=self.max_count, range=(0, self.max_count))[0]
                for c in range(train_class_counts.shape[1])
            ]
            for s in range(train_class_counts.shape[0])
        ])
        
        test_histograms = np.array([
            [
                np.histogram(test_class_counts[s, c], bins=self.max_count, range=(0, self.max_count))[0]
                for c in range(test_class_counts.shape[1])
            ]
            for s in range(test_class_counts.shape[0])
        ])
        
        S, C, bins = train_histograms.shape
        train_flat = train_histograms.reshape(S * C, bins)
        test_flat = test_histograms.reshape(S * C, bins)
        
        similarity_flat = 1 - jensenshannon(train_flat, test_flat, axis=1)
        similarity = similarity_flat.reshape(S, C)
        overall_similarity = similarity.mean(axis=1)
        
        return overall_similarity[0] if len(overall_similarity) == 1 else overall_similarity


__all__ = ['FitnessFunction']
__version__ = '0.1.0'
