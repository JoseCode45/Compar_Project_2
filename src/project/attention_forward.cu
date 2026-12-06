// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] contiguous (== [B, T, C] with C = NH*HS).
//
// This is the centerpiece kernel of the project

#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include "project.h"

#define MAX_T 256  // must be >= the T used at launch; bump if you need a longer sequence

__global__ static void attention_forward_kernel(float* __restrict__ out,
                                         const float* __restrict__ q,
                                         const float* __restrict__ k,
                                         const float* __restrict__ v,
                                         int B, int T, int NH, int HS) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * NH * T;
    if (idx >= total) return;

    int t = idx % T;
    int h = (idx / T) % NH;
    int b = idx / (T * NH);

    int C = NH * HS;
    float scale = rsqrtf(static_cast<float>(HS));
    float scores[MAX_T];
    const float* qt = q + ((size_t)b * T + t) * C + (size_t)h * HS;

    float maxv = -1e30f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float* kt2 = k + ((size_t)b * T + t2) * C + (size_t)h * HS;
        float dot = 0.0f;
        for (int s = 0; s < HS; s++) dot += qt[s] * kt2[s];
        dot *= scale;
        scores[t2] = dot;
        if (dot > maxv) maxv = dot;
    }

    float sum = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        float e = expf(scores[t2] - maxv);
        scores[t2] = e;
        sum += e;
    }
    for (int t2 = 0; t2 <= t; t2++) scores[t2] /= sum;

    float* ot = out + ((size_t)b * T + t) * C + (size_t)h * HS;
    for (int s = 0; s < HS; s++) ot[s] = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float* vt2 = v + ((size_t)b * T + t2) * C + (size_t)h * HS;
        float w = scores[t2];
        for (int s = 0; s < HS; s++) ot[s] += w * vt2[s];
    }
}

// Version 2: Shared-memory tiled causal self-attention with online softmax.
// Each block processes Br query positions for one (b, h) pair (1 warp per query)
// and streams Bc-wide K/V tiles through shared memory with zero local-mem stack.
template <int Br, int Bc>
__global__ static void attention_forward_kernel_v2(float* __restrict__ out,
                                                   const float* __restrict__ q,
                                                   const float* __restrict__ k,
                                                   const float* __restrict__ v,
                                                   int B, int T, int NH, int HS) {
    constexpr int MAX_EPL = 4; // supports HS <= 128 across 32 lanes
    const int b = blockIdx.z;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int q_row = blockIdx.x * Br + warp_id;
    const int C = NH * HS;
    const float scale = rsqrtf(static_cast<float>(HS));

    extern __shared__ float smem[];
    float* sK = smem;
    float* sV = sK + Bc * HS;
    float* sS = sV + Bc * HS;

    float q_reg[MAX_EPL];
    float o_reg[MAX_EPL];
    #pragma unroll
    for (int e = 0; e < MAX_EPL; e++) {
        q_reg[e] = 0.0f;
        o_reg[e] = 0.0f;
    }

    if (q_row < T) {
        const float* qt = q + ((size_t)b * T + q_row) * C + (size_t)h * HS;
        #pragma unroll
        for (int e = 0; e < MAX_EPL; e++) {
            const int s = lane + (e << 5);
            if (s < HS) q_reg[e] = qt[s];
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    const int q_block_end = min(static_cast<int>(blockIdx.x) * Br + Br, T) - 1;
    const int threads_per_block = Br * 32;

    for (int kv_start = 0; kv_start <= q_block_end; kv_start += Bc) {
        const int tile_len = min(Bc, T - kv_start);
        const int total_kv = tile_len * HS;

        for (int idx = tid; idx < total_kv; idx += threads_per_block) {
            const int row = idx / HS;
            const int col = idx - row * HS;
            const size_t g_off = ((size_t)b * T + (kv_start + row)) * C + (size_t)h * HS + col;
            sK[idx] = k[g_off];
            sV[idx] = v[g_off];
        }
        __syncthreads();

        if (q_row < T) {
            const int valid_len = min(tile_len, q_row - kv_start + 1);
            if (valid_len > 0) {
                for (int j = 0; j < valid_len; j++) {
                    float dot = 0.0f;
                    const float* kj = sK + j * HS;
                    #pragma unroll
                    for (int e = 0; e < MAX_EPL; e++) {
                        const int s = lane + (e << 5);
                        if (s < HS) dot += q_reg[e] * kj[s];
                    }
                    for (int offset = 16; offset >= 1; offset >>= 1) {
                        dot += __shfl_xor_sync(0xffffffffu, dot, offset);
                    }
                    if (lane == 0) sS[warp_id * Bc + j] = dot * scale;
                }
                __syncwarp(0xffffffffu);

                const float sc = (lane < valid_len) ? sS[warp_id * Bc + lane] : -INFINITY;
                float m_tile = sc;
                for (int offset = 16; offset >= 1; offset >>= 1) {
                    m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, offset));
                }

                const float m_new = fmaxf(m_i, m_tile);
                const float p = (lane < valid_len) ? expf(sc - m_new) : 0.0f;
                sS[warp_id * Bc + lane] = p;
                float l_tile = p;
                for (int offset = 16; offset >= 1; offset >>= 1) {
                    l_tile += __shfl_xor_sync(0xffffffffu, l_tile, offset);
                }
                __syncwarp(0xffffffffu);

                const float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
                #pragma unroll
                for (int e = 0; e < MAX_EPL; e++) {
                    o_reg[e] *= alpha;
                }
                l_i = l_i * alpha + l_tile;
                m_i = m_new;

                for (int j = 0; j < valid_len; j++) {
                    const float w = sS[warp_id * Bc + j];
                    const float* vj = sV + j * HS;
                    #pragma unroll
                    for (int e = 0; e < MAX_EPL; e++) {
                        const int s = lane + (e << 5);
                        if (s < HS) o_reg[e] += w * vj[s];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (q_row < T) {
        float* ot = out + ((size_t)b * T + q_row) * C + (size_t)h * HS;
        const float inv_l = 1.0f / l_i;
        #pragma unroll
        for (int e = 0; e < MAX_EPL; e++) {
            const int s = lane + (e << 5);
            if (s < HS) ot[s] = o_reg[e] * inv_l;
        }
    }
}

static int select_attention_v1_block(int total) {
    static int cached_total = -1;
    static int cached_block = 0;
    if (total == cached_total && cached_block > 0) return cached_block;

    int dev = 0, num_sms = 1;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev));

    // Cap at 256 threads/block (Compar-Lec10-12 slide 86) while ensuring
    // at least ~1 wave across SMs for smaller problem sizes.
    int limit = 256;
    if (total < num_sms * 128) {
        limit = (total / num_sms) & ~31;
        if (limit < 32) limit = 32;
    }

    int min_grid = 0, block = 0;
    CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
        &min_grid, &block, attention_forward_kernel, 0, limit));
    cached_total = total;
    cached_block = block;
    return block;
}

void attention_forward(int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, int B, int T, int NH, int HS) {
    int total = B * NH * T;

    switch (version) {
        case 1: {
            if (T > MAX_T) {
                std::cerr << "attention_forward: T=" << T << " exceeds MAX_T=" << MAX_T
                          << ", bump MAX_T in attention_forward.cu" << std::endl;
                std::exit(1);
            }
            int block = select_attention_v1_block(total);
            int grid = (total + block - 1) / block;
            attention_forward_kernel<<<grid, block>>>(d_out, d_q, d_k, d_v, B, T, NH, HS);
            break;
        }

        case 2: {
            if (HS > 128) {
                attention_forward(1, d_out, d_q, d_k, d_v, B, T, NH, HS);
                return;
            }
            constexpr int Br = 8;
            constexpr int Bc = 32;
            const dim3 block(Br * 32);
            const dim3 grid((T + Br - 1) / Br, NH, B);
            const size_t smem_bytes = static_cast<size_t>(2 * Bc * HS + Br * Bc) * sizeof(float);
            attention_forward_kernel_v2<Br, Bc><<<grid, block, smem_bytes>>>(
                d_out, d_q, d_k, d_v, B, T, NH, HS);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

