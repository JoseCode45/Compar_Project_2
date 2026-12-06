// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include "project.h"

__device__ __forceinline__ static float sm_warp_reduce_max(float v) {
    for (int d = 16; d >= 1; d >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, d));
    }
    return v;
}

__device__ __forceinline__ static float sm_warp_reduce_sum(float v) {
    for (int d = 16; d >= 1; d >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, d);
    }
    return v;
}

__device__ __forceinline__ static float sm_block_reduce_max(float val, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    val = sm_warp_reduce_max(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float total = (tid < num_warps) ? smem[tid] : -INFINITY;
    if (warp == 0) total = sm_warp_reduce_max(total);
    if (tid == 0) smem[0] = total;
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ static float sm_block_reduce_sum(float val, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    val = sm_warp_reduce_sum(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float total = (tid < num_warps) ? smem[tid] : 0.0f;
    if (warp == 0) total = sm_warp_reduce_sum(total);
    if (tid == 0) smem[0] = total;
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__global__ static void softmax_forward_kernel(float* __restrict__ out,
                                       const float* __restrict__ inp,
                                       int rows, int C) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || C <= 0) return;

    const float* x = inp + (size_t)r * C;
    float* y = out + (size_t)r * C;
    float maxv = x[0];
    for (int c = 1; c < C; c++) if (x[c] > maxv) maxv = x[c];
    float sum = 0.0f;
    for (int c = 0; c < C; c++) {
        float e = expf(x[c] - maxv);
        y[c] = e;
        sum += e;
    }
    for (int c = 0; c < C; c++) y[c] /= sum;
}

// Version 2: One thread block per row, coalesced global accesses,
// warp-shuffle + shared-memory max and sum reductions.
__global__ static void softmax_forward_kernel_v2(float* __restrict__ out,
                                                 const float* __restrict__ inp,
                                                 int rows, int C) {
    const int r = blockIdx.x;
    if (r >= rows || C <= 0) return;

    __shared__ float smem[32];
    const int tid = threadIdx.x;
    const float* x = inp + (size_t)r * C;
    float* y = out + (size_t)r * C;

    if (C <= blockDim.x) {
        const float x_reg = (tid < C) ? x[tid] : -INFINITY;
        const float maxv = sm_block_reduce_max(x_reg, smem);
        const float e = (tid < C) ? expf(x_reg - maxv) : 0.0f;
        const float sum = sm_block_reduce_sum(e, smem);
        if (tid < C) {
            y[tid] = e / sum;
        }
        return;
    }

    float local_max = -INFINITY;
    for (int c = tid; c < C; c += blockDim.x) {
        local_max = fmaxf(local_max, x[c]);
    }
    const float maxv = sm_block_reduce_max(local_max, smem);

    float local_sum = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        const float e = expf(x[c] - maxv);
        y[c] = e;
        local_sum += e;
    }
    const float inv_sum = 1.0f / sm_block_reduce_sum(local_sum, smem);

    for (int c = tid; c < C; c += blockDim.x) {
        y[c] *= inv_sum;
    }
}

// Version 3: Online single-pass Softmax (one warp per row, zero SMEM),
// combining max and normalizer in a single pass with __shfl_xor_sync.
__global__ static void softmax_forward_kernel_v3(float* __restrict__ out,
                                                 const float* __restrict__ inp,
                                                 int rows, int C) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int r = blockIdx.x * warps_per_block + warp_in_block;
    if (r >= rows || C <= 0) return;

    const float* x = inp + (size_t)r * C;
    float* y = out + (size_t)r * C;

    float m = -INFINITY;
    float d = 0.0f;
    float reg[8];
    int k = 0;

    for (int c = lane; c < C; c += 32, k++) {
        const float v = x[c];
        if (k < 8) reg[k] = v;
        if (v > m) {
            d = (d == 0.0f ? 0.0f : d * expf(m - v)) + 1.0f;
            m = v;
        } else {
            d += expf(v - m);
        }
    }

    for (int offset = 16; offset >= 1; offset >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, offset);
        const float od = __shfl_xor_sync(0xffffffffu, d, offset);
        const float m_new = fmaxf(m, om);
        const float d_a = (d == 0.0f) ? 0.0f : d * expf(m - m_new);
        const float d_b = (od == 0.0f) ? 0.0f : od * expf(om - m_new);
        m = m_new;
        d = d_a + d_b;
    }

    const float inv_d = 1.0f / d;
    k = 0;
    for (int c = lane; c < C; c += 32, k++) {
        const float v = (k < 8) ? reg[k] : x[c];
        y[c] = expf(v - m) * inv_d;
    }
}

static int select_softmax_v1_block(int rows) {
    static int cached_rows = -1;
    static int cached_block = 0;
    if (rows == cached_rows && cached_block > 0) return cached_block;

    int dev = 0, num_sms = 1;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev));

    int limit = (rows / (2 * num_sms)) & ~31;
    if (limit < 64) limit = 64;
    if (limit > 1024) limit = 1024;

    int min_grid = 0, block = 0;
    CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
        &min_grid, &block, softmax_forward_kernel, 0, limit));
    cached_rows = rows;
    cached_block = block;
    return block;
}

void softmax_forward(int version, float* d_out, const float* d_inp, int rows, int C) {
    switch (version) {
        case 1: {
            int block = select_softmax_v1_block(rows);
            int grid = (rows + block - 1) / block;
            softmax_forward_kernel<<<grid, block>>>(d_out, d_inp, rows, C);
            break;
        }

        case 2: {
            static int block = 0;
            if (block == 0) {
                int min_grid = 0;
                CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
                    &min_grid, &block, softmax_forward_kernel_v2, 0, 128));
            }
            softmax_forward_kernel_v2<<<rows, block>>>(d_out, d_inp, rows, C);
            break;
        }

        case 3: {
            static int block = 0;
            if (block == 0) {
                int min_grid = 0;
                CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
                    &min_grid, &block, softmax_forward_kernel_v3, 0, 256));
            }
            const int warps_per_block = block >> 5;
            const int grid = (rows + warps_per_block - 1) / warps_per_block;
            softmax_forward_kernel_v3<<<grid, block>>>(d_out, d_inp, rows, C);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
