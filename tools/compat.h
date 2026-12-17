// Lets unmodified 2023-24 rasterizer sources build with GCC 15 and CUDA 13 (cub::Max was removed).
#pragma once
#include <cstdint>
#ifdef __CUDACC__
namespace cub { struct Max { template <class T> __host__ __device__ T operator()(const T& a, const T& b) const { return a < b ? b : a; } }; }
#endif
