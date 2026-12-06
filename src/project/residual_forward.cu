
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include "project.h"

__global__ static void residual_forward_kernel(float* __restrict__ out,
                                               const float* __restrict__ a,
                                               const float* __restrict__ b,
                                               int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = a[i] + b[i];
    }
}

__global__ static void residual_forward_kernel_v2(float* __restrict__ out,
                                                  const float* __restrict__ a,
                                                  const float* __restrict__ b,
                                                  int N) {
    const int n4 = N / 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n4) {
        const float4 va = reinterpret_cast<const float4*>(a)[idx];
        const float4 vb = reinterpret_cast<const float4*>(b)[idx];
        reinterpret_cast<float4*>(out)[idx] = make_float4(
            va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }

    const int tail_idx = n4 * 4 + idx;
    if (tail_idx < N) {
        out[tail_idx] = a[tail_idx] + b[tail_idx];
    }
}


void residual_forward(int version, float* d_out, const float* d_a, const float* d_b, int N) {
    switch (version) {
        case 1: {
            static int block = 0;
            if (block == 0) {
                int min_grid = 0;
                CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
                    &min_grid, &block, residual_forward_kernel, 0, 256));
            }
            const int grid = (N + block - 1) / block;
            residual_forward_kernel<<<grid, block>>>(d_out, d_a, d_b, N);
            break;
        }

        case 2: {
            const bool aligned16 = (((reinterpret_cast<uintptr_t>(d_out) |
                                      reinterpret_cast<uintptr_t>(d_a) |
                                      reinterpret_cast<uintptr_t>(d_b)) & 15) == 0);
            if (!aligned16 || N < 4) {
                residual_forward(1, d_out, d_a, d_b, N);
                return;
            }
            static int block = 0;
            if (block == 0) {
                int min_grid = 0;
                CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
                    &min_grid, &block, residual_forward_kernel_v2, 0, 256));
            }
            const int n4 = N / 4;
            const int grid = (n4 + block - 1) / block;
            residual_forward_kernel_v2<<<grid, block>>>(d_out, d_a, d_b, N);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());

}
