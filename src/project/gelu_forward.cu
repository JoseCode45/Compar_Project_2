
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include "project.h"

__device__ __forceinline__ static float gelu_elem(float x) {
    constexpr float sqrt_2_over_pi = 0.7978845608028654f;
    const float cube = 0.044715f * x * x * x;
    return 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + cube)));
}

__global__ static void gelu_forward_kernel(float* __restrict__ out,
                                           const float* __restrict__ inp,
                                           int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = gelu_elem(inp[i]);
    }
}

__global__ static void gelu_forward_kernel_v2(float* __restrict__ out,
                                              const float* __restrict__ inp,
                                              int N) {
    const int n4 = N / 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n4) {
        const float4 v = reinterpret_cast<const float4*>(inp)[idx];
        reinterpret_cast<float4*>(out)[idx] = make_float4(
            gelu_elem(v.x), gelu_elem(v.y), gelu_elem(v.z), gelu_elem(v.w));
    }

    const int tail_idx = n4 * 4 + idx;
    if (tail_idx < N) {
        out[tail_idx] = gelu_elem(inp[tail_idx]);
    }
}

void gelu_forward(const int version, float* d_out, const float* d_inp, const int N) {
    switch (version) {
        case 1: {
            static int block = 0;
            if (block == 0) {
                int min_grid = 0;
                CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
                    &min_grid, &block, gelu_forward_kernel, 0, 256));
            }
            const int grid = (N + block - 1) / block;
            gelu_forward_kernel<<<grid, block>>>(d_out, d_inp, N);
            break;
        }

        case 2: {
            const bool aligned16 = (((reinterpret_cast<uintptr_t>(d_out) |
                                      reinterpret_cast<uintptr_t>(d_inp)) & 15) == 0);
            if (!aligned16 || N < 4) {
                gelu_forward(1, d_out, d_inp, N);
                return;
            }
            static int block = 0;
            if (block == 0) {
                int min_grid = 0;
                CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
                    &min_grid, &block, gelu_forward_kernel_v2, 0, 256));
            }
            const int n4 = N / 4;
            const int grid = (n4 + block - 1) / block;
            gelu_forward_kernel_v2<<<grid, block>>>(d_out, d_inp, N);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
