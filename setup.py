import os
import sys
import subprocess
from pathlib import Path
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


class CUDAExtension(Extension):
    def __init__(self, name, sources, *args, **kwargs):
        super().__init__(name, sources, *args, **kwargs)


class BuildExtension(build_ext):
    """Custom build extension to compile CUDA code"""

    def build_extensions(self):
        # Find CUDA toolkit
        cuda_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
        if cuda_home is None:
            # Try common locations
            possible_paths = [
                '/usr/local/cuda',
                '/usr/local/cuda-12',
                '/usr/local/cuda-11',
                '/opt/cuda',
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    cuda_home = path
                    break

        if cuda_home is None:
            raise RuntimeError(
                "CUDA toolkit not found. Please set CUDA_HOME environment variable "
                "or install CUDA in a standard location."
            )

        cuda_include = os.path.join(cuda_home, 'include')
        cuda_lib = os.path.join(cuda_home, 'lib64')

        # Auto-detect compute capability
        compute_capability = self._detect_compute_capability()

        # Configure compiler for CUDA files
        for ext in self.extensions:
            ext.include_dirs.append(cuda_include)
            ext.library_dirs.append(cuda_lib)
            ext.libraries.append('cudart')

            # Separate CUDA and C++ source files
            cuda_sources = [s for s in ext.sources if s.endswith('.cu')]
            cpp_sources = [s for s in ext.sources if s.endswith('.cpp')]

            # Compile CUDA files with nvcc
            for cuda_source in cuda_sources:
                self._compile_cuda(cuda_source, ext, cuda_home, compute_capability)

            # Remove .cu files from sources (we'll link the compiled .o files)
            ext.sources = cpp_sources

        # Continue with regular C++ compilation
        build_ext.build_extensions(self)

    def _detect_compute_capability(self):
        """Auto-detect GPU compute capability"""
        try:
            # Try to query GPU using nvidia-smi
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'],
                capture_output=True,
                text=True,
                check=True
            )
            # Get the first GPU's compute capability
            cap = result.stdout.strip().split('\n')[0]
            cap_str = cap.replace('.', '')
            print(f"Detected compute capability: sm_{cap_str}")
            return f"sm_{cap_str}"
        except (subprocess.CalledProcessError, FileNotFoundError, IndexError):
            # Fallback to a reasonable default
            print("Could not detect GPU, using default compute capability: sm_75")
            return "sm_75"

    def _compile_cuda(self, source, ext, cuda_home, compute_capability):
        """Compile a CUDA source file to object file"""
        nvcc = os.path.join(cuda_home, 'bin', 'nvcc')

        # Output object file
        obj_file = source.replace('.cu', '.o')

        # NVCC compiler flags
        nvcc_flags = [
            '-c',
            f'-arch={compute_capability}',
            '--compiler-options', '-fPIC',
            '-O3',
            '--use_fast_math',
            '-std=c++14',
            "-Wno-deprecated-gpu-targets"
        ]

        # Add include directories
        for include_dir in ext.include_dirs:
            nvcc_flags.extend(['-I', include_dir])

        # Compile command
        cmd = [nvcc] + nvcc_flags + [source, '-o', obj_file]

        print(f"Compiling CUDA: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

        # Add object file to extra objects for linking
        if not hasattr(ext, 'extra_objects'):
            ext.extra_objects = []
        ext.extra_objects.append(obj_file)


def get_pybind_include():
    """Get pybind11 include directory"""
    import pybind11
    return pybind11.get_include()


# Define the CUDA extension
ext_modules = [
    CUDAExtension(
        name='genstrat.cuda_ext',
        sources=[
            'csrc/bindings.cpp',
            'csrc/cuda_ops.cu',
        ],
        include_dirs=[
            get_pybind_include(),
            'csrc',
        ],
        language='c++',
        extra_compile_args= ['-O3', '-std=c++14'],
    ),
]

setup(
    ext_modules=ext_modules,
    cmdclass={'build_ext': BuildExtension},
    packages=['genstrat'],
)
