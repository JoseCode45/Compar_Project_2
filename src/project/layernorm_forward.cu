// LayerNorm forward: per-row (rows = B*T) over C channels, affine
// weight/bias.


#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include "project.h"

__device__ __forceinline__ static float warp_reduce_sum(float v) {
    for (int d = 16; d >= 1; d >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, d);
    }
    return v;
}

__device__ __forceinline__ static float warp_allreduce_sum(float v) {
    for (int d = 16; d >= 1; d >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, d);
    }
    return v;
}

__device__ __forceinline__ static float block_reduce_sum(float val, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float total = (tid < num_warps) ? smem[tid] : 0.0f;
    if (warp == 0) total = warp_reduce_sum(total);
    if (tid == 0) smem[0] = total;
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__global__ static void layernorm_forward_kernel(float* __restrict__ out,
    const float* __restrict__ inp,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int rows,
    int C,
    float eps) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;

    const float* x = inp + (size_t)r * C;
    float* y = out + (size_t)r * C;

    float mean = 0.0f;
    for (int c = 0; c < C; c++) mean += x[c];
    mean /= C;

    float var = 0.0f;
    for (int c = 0; c < C; c++) {
        float d = x[c] - mean;
        var += d * d;
    }
    var /= C;

    float rstd = rsqrtf(var + eps);

    for (int c = 0; c < C; c++) {
        y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
    }
}

// Version 2: One thread block per row, coalesced global accesses,
// warp-shuffle (__shfl_down_sync) + shared-memory cross-warp reductions.
__global__ static void layernorm_forward_kernel_v2(float* __restrict__ out,
    const float* __restrict__ inp,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int rows,
    int C,
    float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;

    __shared__ float smem[32];
    const int tid = threadIdx.x;
    const float* x = inp + (size_t)r * C;
    float* y = out + (size_t)r * C;

    if (C <= blockDim.x) {
        const float x_reg = (tid < C) ? x[tid] : 0.0f;
        const float mean = block_reduce_sum(x_reg, smem) / static_cast<float>(C);
        const float d = (tid < C) ? (x_reg - mean) : 0.0f;
        const float var = block_reduce_sum(d * d, smem) / static_cast<float>(C);
        const float rstd = rsqrtf(var + eps);
        if (tid < C) {
            y[tid] = d * rstd * weight[tid] + bias[tid];
        }
        return;
    }

    float local_sum = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        local_sum += x[c];
    }
    const float mean = block_reduce_sum(local_sum, smem) / static_cast<float>(C);

    float local_var = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        const float d = x[c] - mean;
        local_var += d * d;
    }
    const float rstd = rsqrtf(block_reduce_sum(local_var, smem) / static_cast<float>(C) + eps);

    for (int c = tid; c < C; c += blockDim.x) {
        y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
    }
}

// Version 3: One warp per row, zero shared memory, zero __syncthreads(),
// float4 vectorized loads/stores + register caching for C <= 1024.
__global__ static void layernorm_forward_kernel_v3(float* __restrict__ out,
    const float* __restrict__ inp,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int rows,
    int C,
    float eps) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int r = blockIdx.x * warps_per_block + warp_in_block;
    if (r >= rows) return;

    const float* x = inp + (size_t)r * C;
    float* y = out + (size_t)r * C;

    const bool aligned4 = ((C & 3) == 0) && (C <= 1024) &&
                          (((reinterpret_cast<uintptr_t>(x) |
                             reinterpret_cast<uintptr_t>(y) |
                             reinterpret_cast<uintptr_t>(weight) |
                             reinterpret_cast<uintptr_t>(bias)) & 15) == 0);

    if (aligned4) {
        const int c4 = C >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        const float4* b4 = reinterpret_cast<const float4*>(bias);
        float4* y4 = reinterpret_cast<float4*>(y);

        float4 vals[8];
        float sum = 0.0f;
        int k = 0;
        for (int i = lane; i < c4; i += 32, k++) {
            float4 v = x4[i];
            vals[k] = v;
            sum += v.x + v.y + v.z + v.w;
        }
        const float mean = warp_allreduce_sum(sum) / static_cast<float>(C);

        float var_sum = 0.0f;
        k = 0;
        for (int i = lane; i < c4; i += 32, k++) {
            float4 v = vals[k];
            float dx = v.x - mean;
            float dy = v.y - mean;
            float dz = v.z - mean;
            float dw = v.w - mean;
            var_sum += dx * dx + dy * dy + dz * dz + dw * dw;
        }
        const float rstd = rsqrtf(warp_allreduce_sum(var_sum) / static_cast<float>(C) + eps);

        k = 0;
        for (int i = lane; i < c4; i += 32, k++) {
            float4 v = vals[k];
            float4 w = w4[i];
            float4 b = b4[i];
            y4[i] = make_float4(
                (v.x - mean) * rstd * w.x + b.x,
                (v.y - mean) * rstd * w.y + b.y,
                (v.z - mean) * rstd * w.z + b.z,
                (v.w - mean) * rstd * w.w + b.w);
        }
        return;
    }

    float sum = 0.0f;
    for (int c = lane; c < C; c += 32) sum += x[c];
    const float mean = warp_allreduce_sum(sum) / static_cast<float>(C);

    float var_sum = 0.0f;
    for (int c = lane; c < C; c += 32) {
        const float d = x[c] - mean;
        var_sum += d * d;
    }
    const float rstd = rsqrtf(warp_allreduce_sum(var_sum) / static_cast<float>(C) + eps);

    for (int c = lane; c < C; c += 32) {
        y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
    }
}

static int select_layernorm_v1_block(int rows) {
    static int cached_rows = -1;
    static int cached_block = 0;
    if (rows == cached_rows && cached_block > 0) return cached_block;

    int dev = 0, num_sms = 1;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev));

    int limit = (rows / (2 * num_sms)) & ~31;
    if (limit < 32) limit = 32;
    if (limit > 1024) limit = 1024;

    int min_grid = 0, block = 0;
    CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
        &min_grid, &block, layernorm_forward_kernel, 0, limit));
    cached_rows = rows;
    cached_block = block;
    return block;
}

void layernorm_forward(int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        int rows, int C, float eps) {
    switch (version) {
        case 1: {
            int block = select_layernorm_v1_block(rows);
            int grid = (rows + block - 1) / block;
            layernorm_forward_kernel<<<grid, block>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        case 2: {
            static int block = 0;
            if (block == 0) {
                int min_grid = 0;
                CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
                    &min_grid, &block, layernorm_forward_kernel_v2, 0, 256));
            }
            layernorm_forward_kernel_v2<<<rows, block>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        case 3: {
            static int block = 0;
            if (block == 0) {
                int min_grid = 0;
                CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
                    &min_grid, &block, layernorm_forward_kernel_v3, 0, 256));
            }
            const int warps_per_block = block >> 5;
            const int grid = (rows + warps_per_block - 1) / warps_per_block;
            layernorm_forward_kernel_v3<<<grid, block>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

