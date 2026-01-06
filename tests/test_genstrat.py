"""Unit tests for genstrat module"""

import pytest
import numpy as np
from scipy.spatial.distance import jensenshannon
import genstrat


class TestFitnessFunction:
    """Test suite for FitnessFunction class"""
    
    @pytest.fixture
    def simple_data(self):
        """Create simple test data"""
        np.random.seed(42)
        num_samples = 100
        num_classes = 3
        
        class_counts = np.random.randint(0, 10, size=(num_classes, num_samples))
        num_train = 75
        
        return class_counts, num_train
    
    @pytest.fixture
    def realistic_data(self):
        """Create realistic test data with different distributions"""
        np.random.seed(42)
        num_samples = 1000
        
        class_a = (np.random.power(10, num_samples) * 10).astype(int)
        class_b = np.random.lognormal(1, 2, num_samples).astype(int)
        class_c = np.random.poisson(3, num_samples).astype(int)
        
        class_counts = np.array([class_a, class_b, class_c])
        num_train = 750
        
        return class_counts, num_train
    
    def test_initialization_cpu(self, simple_data):
        """Test CPU initialization"""
        class_counts, num_train = simple_data
        
        fitness_fn = genstrat.FitnessFunction(
            class_counts,
            num_train,
            use_gpu=False
        )
        
        assert fitness_fn.num_train_samples == num_train
        assert not fitness_fn.use_gpu
        assert fitness_fn.gpu_context is None
        assert fitness_fn.class_counts.shape == class_counts.shape
    
    def test_initialization_gpu(self, simple_data):
        """Test GPU initialization"""
        class_counts, num_train = simple_data
        
        try:
            fitness_fn = genstrat.FitnessFunction(
                class_counts,
                num_train,
                use_gpu=True
            )
            
            assert fitness_fn.num_train_samples == num_train
            assert fitness_fn.use_gpu
            assert fitness_fn.gpu_context is not None
            assert fitness_fn.class_counts.shape == (class_counts.shape[1], class_counts.shape[0])
        except RuntimeError:
            pytest.skip("GPU not available")
    
    def test_single_solution_cpu(self, simple_data):
        """Test fitness computation for single solution on CPU"""
        class_counts, num_train = simple_data
        num_samples = class_counts.shape[1]
        
        fitness_fn = genstrat.FitnessFunction(
            class_counts,
            num_train,
            use_gpu=False
        )
        
        solution = np.arange(num_samples)
        fitness = fitness_fn(None, solution, 0)
        
        assert isinstance(fitness, float)
        assert 0.0 <= fitness <= 1.0
    
    def test_single_solution_gpu(self, simple_data):
        """Test fitness computation for single solution on GPU"""
        class_counts, num_train = simple_data
        num_samples = class_counts.shape[1]
        
        try:
            fitness_fn = genstrat.FitnessFunction(
                class_counts,
                num_train,
                use_gpu=True
            )
            
            solution = np.arange(num_samples)
            fitness = fitness_fn(None, solution, 0)
            
            assert isinstance(fitness, float)
            assert 0.0 <= fitness <= 1.0
        except RuntimeError:
            pytest.skip("GPU not available")
    
    def test_batch_solutions_cpu(self, simple_data):
        """Test fitness computation for batch of solutions on CPU"""
        class_counts, num_train = simple_data
        num_samples = class_counts.shape[1]
        num_solutions = 5
        
        fitness_fn = genstrat.FitnessFunction(
            class_counts,
            num_train,
            use_gpu=False
        )
        
        solutions = np.array([np.random.permutation(num_samples) for _ in range(num_solutions)])
        fitness = fitness_fn(None, solutions, 0)
        
        assert isinstance(fitness, np.ndarray)
        assert fitness.shape == (num_solutions,)
        assert np.all((fitness >= 0.0) & (fitness <= 1.0))
    
    def test_batch_solutions_gpu(self, simple_data):
        """Test fitness computation for batch of solutions on GPU"""
        class_counts, num_train = simple_data
        num_samples = class_counts.shape[1]
        num_solutions = 5
        
        try:
            fitness_fn = genstrat.FitnessFunction(
                class_counts,
                num_train,
                use_gpu=True
            )
            
            solutions = np.array([np.random.permutation(num_samples) for _ in range(num_solutions)])
            fitness = fitness_fn(None, solutions, 0)
            
            assert isinstance(fitness, np.ndarray)
            assert fitness.shape == (num_solutions,)
            assert np.all((fitness >= 0.0) & (fitness <= 1.0))
        except RuntimeError:
            pytest.skip("GPU not available")
    
    def test_cpu_gpu_consistency(self, simple_data):
        """Test that CPU and GPU produce similar results"""
        class_counts, num_train = simple_data
        num_samples = class_counts.shape[1]
        
        try:
            fitness_cpu = genstrat.FitnessFunction(
                class_counts,
                num_train,
                use_gpu=False
            )
            
            fitness_gpu = genstrat.FitnessFunction(
                class_counts,
                num_train,
                use_gpu=True
            )
            
            np.random.seed(123)
            solution = np.random.permutation(num_samples)
            
            result_cpu = fitness_cpu(None, solution, 0)
            result_gpu = fitness_gpu(None, solution, 0)
            
            np.testing.assert_allclose(result_cpu, result_gpu, rtol=1e-4, atol=1e-5)
        except RuntimeError:
            pytest.skip("GPU not available")
    
    def test_deterministic_results(self, simple_data):
        """Test that same solution produces same fitness"""
        class_counts, num_train = simple_data
        num_samples = class_counts.shape[1]
        
        fitness_fn = genstrat.FitnessFunction(
            class_counts,
            num_train,
            use_gpu=False
        )
        
        solution = np.arange(num_samples)
        
        result1 = fitness_fn(None, solution, 0)
        result2 = fitness_fn(None, solution, 0)
        
        assert result1 == result2
    
    def test_different_permutations(self, simple_data):
        """Test that different permutations can produce different fitness"""
        class_counts, num_train = simple_data
        num_samples = class_counts.shape[1]
        
        fitness_fn = genstrat.FitnessFunction(
            class_counts,
            num_train,
            use_gpu=False
        )
        
        solution1 = np.arange(num_samples)
        solution2 = np.random.permutation(num_samples)
        
        result1 = fitness_fn(None, solution1, 0)
        result2 = fitness_fn(None, solution2, 0)
        
        # They should be different (with very high probability)
        assert result1 != result2
    
    def test_max_bins_capping(self, realistic_data):
        """Test that max_bins parameter works correctly"""
        class_counts, num_train = realistic_data
        
        fitness_fn = genstrat.FitnessFunction(
            class_counts,
            num_train,
            use_gpu=False,
            max_bins=50
        )
        
        assert fitness_fn.max_count <= 50
    
    def test_realistic_dataset_cpu(self, realistic_data):
        """Test with realistic dataset on CPU"""
        class_counts, num_train = realistic_data
        num_samples = class_counts.shape[1]
        
        fitness_fn = genstrat.FitnessFunction(
            class_counts,
            num_train,
            use_gpu=False,
            max_bins=200
        )
        
        solution = np.random.permutation(num_samples)
        fitness = fitness_fn(None, solution, 0)
        
        assert isinstance(fitness, float)
        assert 0.0 <= fitness <= 1.0
    
    def test_realistic_dataset_gpu(self, realistic_data):
        """Test with realistic dataset on GPU"""
        class_counts, num_train = realistic_data
        num_samples = class_counts.shape[1]
        
        try:
            fitness_fn = genstrat.FitnessFunction(
                class_counts,
                num_train,
                use_gpu=True,
                max_bins=200
            )
            
            solution = np.random.permutation(num_samples)
            fitness = fitness_fn(None, solution, 0)
            
            assert isinstance(fitness, float)
            assert 0.0 <= fitness <= 1.0
        except RuntimeError:
            pytest.skip("GPU not available")
    
    def test_invalid_input_shapes(self, simple_data):
        """Test that invalid input shapes are handled gracefully"""
        class_counts, num_train = simple_data
        
        fitness_fn = genstrat.FitnessFunction(
            class_counts,
            num_train,
            use_gpu=False
        )
        
        # Very small solution that won't match expected dimensions
        try:
            result = fitness_fn(None, np.array([1, 2, 3]), 0)
            # If it doesn't raise, it should at least produce a valid result or warning
            assert isinstance(result, (float, np.ndarray))
        except (ValueError, IndexError, RuntimeError):
            # Expected behavior - invalid shape rejected
            pass
    
    def test_gpu_unavailable_error(self, simple_data):
        """Test that requesting GPU when unavailable raises error"""
        class_counts, num_train = simple_data
        
        # This will either work (if GPU available) or raise RuntimeError
        try:
            fitness_fn = genstrat.FitnessFunction(
                class_counts,
                num_train,
                use_gpu=True
            )
        except RuntimeError as e:
            assert "CUDA extension not available" in str(e)


class TestModuleExports:
    """Test module-level exports"""
    
    def test_module_has_fitness_function(self):
        """Test that FitnessFunction is exported"""
        assert hasattr(genstrat, 'FitnessFunction')
    
    def test_module_version(self):
        """Test that module has version"""
        assert hasattr(genstrat, '__version__')
        assert isinstance(genstrat.__version__, str)
    
    def test_all_exports(self):
        """Test __all__ contains expected exports"""
        assert 'FitnessFunction' in genstrat.__all__


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
