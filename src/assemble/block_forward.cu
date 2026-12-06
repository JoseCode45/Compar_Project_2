// Pipeline for one pre-LN transformer block, GPT-2/llm.c style
// (causal self-attention, not a bidirectional/BERT-style encoder):
//
//   LN1 -> QKV projection (cuBLAS) -> attention -> output projection (cuBLAS)
//       -> residual add -> LN2 -> FFN (linear -> GELU -> linear, cuBLAS + gelu kernel)
//       -> residual add
//
// This links against the kernel launcher functions declared in
// project.h. Once you've implemented and validated your optimized kernels
// individually, swap them in here by changing the version argument.
//
// Usage: block_forward [version] [gpu|cpu]
//   version  kernel version passed to every launcher (default 1)
//   gpu      (default) time the GPU forward pass, then check its output
//            against the CPU reference chain (the check is not timed)
//   cpu      time the CPU reference chain only (the baseline for speedups)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include "project.h"
#include "reference.h"
#include "rng.h"
#include "linear_forward.h"

// Model sizes (the assignment's reference model).
static constexpr int B = 8, T = 128, C = 256, NH = 4, HS = C / NH, FFN = 4 * C;
static constexpr int ROWS = B * T;
static constexpr float EPS = 1e-5f;

// Number of timed GPU forward passes (after one untimed warm-up pass,
// which absorbs one-off costs such as cuBLAS initialization).
static constexpr int GPU_REPS = 10;

// Input and weights, shared by the GPU and CPU pipelines.
namespace {
struct Params {
    float *x;
    float *ln1_w, *ln1_b, *qkv_w, *attn_proj_w;
    float *ln2_w, *ln2_b, *ffn1_w, *ffn2_w;
};
}

static float *to_device(const float *h, std::size_t n) {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

static float *to_device_async(const float *h, std::size_t n, cudaStream_t stream) {
    float *h_pinned = nullptr;
    float *d = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_pinned, n * sizeof(float)));
    std::copy_n(h, n, h_pinned);
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d, h_pinned, n * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFreeHost(h_pinned));
    return d;
}

static float *device_alloc(std::size_t n) {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    return d;
}

static float *host_alloc(std::size_t n) {
    return static_cast<float*>(std::malloc(n * sizeof(float)));
}

// ----------------------------------------------------------------------
// Random, untrained input + weights. This checks the pipeline *computes
// the right thing*, not that it produces meaningful text; the same
// values are used on the GPU path and the CPU reference chain so the two
// are directly comparable.
// ----------------------------------------------------------------------
static Params make_host_params() {
    Params h{
        host_alloc(ROWS * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(3 * C * C),
        host_alloc(C * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(FFN * C),
        host_alloc(C * FFN)
    };

    fill_random(h.x, ROWS * C, -1.0f, 1.0f);
    fill_random(h.ln1_w, C, 0.8f, 1.2f);
    fill_random(h.ln1_b, C, -0.1f, 0.1f);
    fill_random(h.qkv_w, 3 * C * C, -0.1f, 0.1f);
    fill_random(h.attn_proj_w, C * C, -0.1f, 0.1f);
    fill_random(h.ln2_w, C, 0.8f, 1.2f);
    fill_random(h.ln2_b, C, -0.1f, 0.1f);
    fill_random(h.ffn1_w, FFN * C, -0.1f, 0.1f);
    fill_random(h.ffn2_w, C * FFN, -0.1f, 0.1f);
    return h;
}

static void free_host_params(const Params &h) {
    std::free(h.x);
    std::free(h.ln1_w);
    std::free(h.ln1_b);
    std::free(h.qkv_w);
    std::free(h.attn_proj_w);
    std::free(h.ln2_w);
    std::free(h.ln2_b);
    std::free(h.ffn1_w);
    std::free(h.ffn2_w);
}

// ----------------------------------------------------------------------
// Phase 2 stream-aware pipeline kernels (used by versions 3, 4, 5)
// ----------------------------------------------------------------------

__device__ __forceinline__ static float pipe_warp_allreduce_sum(float v) {
    for (int d = 16; d >= 1; d >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, d);
    }
    return v;
}

__device__ __forceinline__ static void warp_layernorm_from_regs_f4(
    float4 * __restrict__ y4,
    const float4 (&vals)[8],
    const float4 * __restrict__ w4,
    const float4 * __restrict__ b4,
    float sum,
    int c4,
    int C_dim,
    int lane,
    float eps) {
    const float mean = pipe_warp_allreduce_sum(sum) / static_cast<float>(C_dim);

    float var_sum = 0.0f;
    int k = 0;
    for (int i = lane; i < c4; i += 32, k++) {
        const float4 v = vals[k];
        const float dx = v.x - mean;
        const float dy = v.y - mean;
        const float dz = v.z - mean;
        const float dw = v.w - mean;
        var_sum += dx * dx + dy * dy + dz * dz + dw * dw;
    }
    const float rstd = rsqrtf(pipe_warp_allreduce_sum(var_sum) / static_cast<float>(C_dim) + eps);

    k = 0;
    for (int i = lane; i < c4; i += 32, k++) {
        const float4 v = vals[k];
        const float4 w = w4[i];
        const float4 b = b4[i];
        y4[i] = make_float4(
            (v.x - mean) * rstd * w.x + b.x,
            (v.y - mean) * rstd * w.y + b.y,
            (v.z - mean) * rstd * w.z + b.z,
            (v.w - mean) * rstd * w.w + b.w);
    }
}

__global__ static void ln_warp_f4_kernel(float * __restrict__ out,
                                         const float * __restrict__ inp,
                                         const float * __restrict__ weight,
                                         const float * __restrict__ bias,
                                         int rows,
                                         int C_dim,
                                         float eps) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;

    const int c4 = C_dim >> 2;
    const float4 *x4 = reinterpret_cast<const float4 *>(inp + static_cast<std::size_t>(r) * C_dim);
    float4 *y4 = reinterpret_cast<float4 *>(out + static_cast<std::size_t>(r) * C_dim);
    const float4 *w4 = reinterpret_cast<const float4 *>(weight);
    const float4 *b4 = reinterpret_cast<const float4 *>(bias);

    float4 vals[8];
    float sum = 0.0f;
    int k = 0;
    for (int i = lane; i < c4; i += 32, k++) {
        const float4 v = x4[i];
        vals[k] = v;
        sum += v.x + v.y + v.z + v.w;
    }
    warp_layernorm_from_regs_f4(y4, vals, w4, b4, sum, c4, C_dim, lane, eps);
}

// Fuses residual add (x + sublayer -> resid_out) with LayerNorm (resid_out -> ln_out),
// saving 1 kernel launch and 1 global memory round-trip of resid_out.
__global__ static void fused_residual_ln_warp_f4_kernel(float * __restrict__ resid_out,
                                                        float * __restrict__ ln_out,
                                                        const float * __restrict__ x,
                                                        const float * __restrict__ sublayer,
                                                        const float * __restrict__ weight,
                                                        const float * __restrict__ bias,
                                                        int rows,
                                                        int C_dim,
                                                        float eps) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;

    const int c4 = C_dim >> 2;
    const std::size_t row_off = static_cast<std::size_t>(r) * C_dim;
    const float4 *x4 = reinterpret_cast<const float4 *>(x + row_off);
    const float4 *s4 = reinterpret_cast<const float4 *>(sublayer + row_off);
    float4 *r4 = reinterpret_cast<float4 *>(resid_out + row_off);
    float4 *y4 = reinterpret_cast<float4 *>(ln_out + row_off);
    const float4 *w4 = reinterpret_cast<const float4 *>(weight);
    const float4 *b4 = reinterpret_cast<const float4 *>(bias);

    float4 vals[8];
    float sum = 0.0f;
    int k = 0;
    for (int i = lane; i < c4; i += 32, k++) {
        const float4 vx = x4[i];
        const float4 vs = s4[i];
        const float4 vr = make_float4(vx.x + vs.x, vx.y + vs.y, vx.z + vs.z, vx.w + vs.w);
        r4[i] = vr;
        vals[k] = vr;
        sum += vr.x + vr.y + vr.z + vr.w;
    }
    warp_layernorm_from_regs_f4(y4, vals, w4, b4, sum, c4, C_dim, lane, eps);
}

__device__ __forceinline__ static float pipe_gelu_elem(float x) {
    constexpr float sqrt_2_over_pi = 0.7978845608028654f;
    const float cube = 0.044715f * x * x * x;
    return 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + cube)));
}

__global__ static void gelu_inplace_f4_kernel(float * __restrict__ x, int n4) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        const float4 v = reinterpret_cast<const float4 *>(x)[idx];
        reinterpret_cast<float4 *>(x)[idx] = make_float4(
            pipe_gelu_elem(v.x), pipe_gelu_elem(v.y),
            pipe_gelu_elem(v.z), pipe_gelu_elem(v.w));
    }
}

__global__ static void residual_f4_kernel(float * __restrict__ out,
                                          const float * __restrict__ a,
                                          const float * __restrict__ b,
                                          int n4) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        const float4 va = reinterpret_cast<const float4 *>(a)[idx];
        const float4 vb = reinterpret_cast<const float4 *>(b)[idx];
        reinterpret_cast<float4 *>(out)[idx] = make_float4(
            va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }
}

// Shared-memory tiled causal attention for HS = 64 (2 floats/lane, float4 KV loads).
// Parameterized by qkv_row_stride so it reads either interleaved [ROWS, 3*C] QKV
// directly (qkv_row_stride = 3*C, zero-copy) or contiguous [ROWS, C] Q/K/V (stride = C).
template <int Br, int Bc>
__global__ static void attention_tiled_hs64_kernel(float * __restrict__ out,
                                                   const float * __restrict__ q_base,
                                                   const float * __restrict__ k_base,
                                                   const float * __restrict__ v_base,
                                                   int T_len,
                                                   int NH_cnt,
                                                   int qkv_row_stride) {
    constexpr int HS_VAL = 64;
    constexpr int F4_PER_ROW = HS_VAL / 4; // 16 float4s per head vector
    const int b = blockIdx.z;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int q_row = blockIdx.x * Br + warp_id;
    const int C_out = NH_cnt * HS_VAL;
    const float scale = rsqrtf(static_cast<float>(HS_VAL));

    extern __shared__ float smem[];
    float *sK = smem;
    float *sV = sK + Bc * HS_VAL;
    float *sS = sV + Bc * HS_VAL;

    float q0 = 0.0f, q1 = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    if (q_row < T_len) {
        const float *qt = q_base + (static_cast<std::size_t>(b) * T_len + q_row) * qkv_row_stride
                                 + static_cast<std::size_t>(h) * HS_VAL;
        q0 = qt[lane];
        q1 = qt[lane + 32];
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    const int q_block_end = min(static_cast<int>(blockIdx.x) * Br + Br, T_len) - 1;
    const int threads_per_block = Br * 32;

    for (int kv_start = 0; kv_start <= q_block_end; kv_start += Bc) {
        const int tile_len = min(Bc, T_len - kv_start);
        const int total_f4 = tile_len * F4_PER_ROW;

        for (int idx = tid; idx < total_f4; idx += threads_per_block) {
            const int row = idx >> 4;
            const int f4col = idx & 15;
            const std::size_t g_off = (static_cast<std::size_t>(b) * T_len + (kv_start + row)) * qkv_row_stride
                                    + static_cast<std::size_t>(h) * HS_VAL + (f4col << 2);
            reinterpret_cast<float4 *>(sK)[idx] = *reinterpret_cast<const float4 *>(k_base + g_off);
            reinterpret_cast<float4 *>(sV)[idx] = *reinterpret_cast<const float4 *>(v_base + g_off);
        }
        __syncthreads();

        if (q_row < T_len) {
            const int valid_len = min(tile_len, q_row - kv_start + 1);
            if (valid_len > 0) {
                for (int j = 0; j < valid_len; j++) {
                    const float *kj = sK + j * HS_VAL;
                    float dot = q0 * kj[lane] + q1 * kj[lane + 32];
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
                o0 *= alpha;
                o1 *= alpha;
                l_i = l_i * alpha + l_tile;
                m_i = m_new;

                for (int j = 0; j < valid_len; j++) {
                    const float w = sS[warp_id * Bc + j];
                    const float *vj = sV + j * HS_VAL;
                    o0 += w * vj[lane];
                    o1 += w * vj[lane + 32];
                }
            }
        }
        __syncthreads();
    }

    if (q_row < T_len) {
        float *ot = out + (static_cast<std::size_t>(b) * T_len + q_row) * C_out
                        + static_cast<std::size_t>(h) * HS_VAL;
        const float inv_l = 1.0f / l_i;
        ot[lane] = o0 * inv_l;
        ot[lane + 32] = o1 * inv_l;
    }
}

// ----------------------------------------------------------------------
// GPU pipeline
// ----------------------------------------------------------------------

// Intermediate device buffers of the baseline GPU forward pass (versions 1 & 2):
// 13 buffers, 19 MiB total.
namespace {
struct GpuBuffers {
    float *ln1_out, *qkv, *q, *k, *v, *attn_out, *attn_proj_out;
    float *resid1, *ln2_out, *ffn1_out, *gelu_out, *ffn2_out, *resid2;
};

// Reused intermediate device buffers for optimized pipelines (versions 3, 4, 5):
// 5 buffers, 10 MiB total (47.4% reduction).
struct OptBuffers {
    float *buf_a;      // ROWS * C   (ln1_out -> attn_out -> ln2_out -> ffn2_out)
    float *buf_b;      // ROWS * C   (attn_proj_out -> resid2)
    float *resid1;     // ROWS * C   (output of fused Res1+LN2, kept until final Res2)
    float *qkv;        // ROWS * 3*C (interleaved QKV in V3/V5, or contiguous Q|K|V in V4)
    float *ffn_hidden; // ROWS * FFN (FFN1 output, updated in-place by GELU)
};
}

static GpuBuffers make_gpu_buffers() {
    GpuBuffers b{
        device_alloc(ROWS * C),
        device_alloc(ROWS * 3 * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * FFN),
        device_alloc(ROWS * FFN),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C)
    };
    return b;
}

static void free_gpu_buffers(const GpuBuffers &b) {
    float *all[] = {
        b.ln1_out, b.qkv, b.q, b.k, b.v, b.attn_out, b.attn_proj_out,
        b.resid1, b.ln2_out, b.ffn1_out, b.gelu_out, b.ffn2_out, b.resid2
    };
    for (float *p: all) CUDA_CHECK(cudaFree(p));
}

static OptBuffers make_opt_buffers() {
    OptBuffers b{
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * 3 * C),
        device_alloc(ROWS * FFN)
    };
    return b;
}

static void free_opt_buffers(const OptBuffers &b) {
    float *all[] = {b.buf_a, b.buf_b, b.resid1, b.qkv, b.ffn_hidden};
    for (float *p: all) CUDA_CHECK(cudaFree(p));
}

// One forward pass on the GPU (baseline versions 1 & 2).
static void gpu_forward(int version, cublasHandle_t cublas, const Params &d, const GpuBuffers &b) {
    layernorm_forward(version, b.ln1_out, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.qkv, b.ln1_out, d.qkv_w, ROWS, C, 3 * C);

    // b.qkv is [ROWS, 3*C] (Q, K, V concatenated per row); attention_forward
    // expects each of Q/K/V as its own contiguous [ROWS, C] buffer, so pull
    // the three C-wide column slices out with a strided 2D device-to-device
    // copy (src pitch 3*C floats/row, dst pitch C floats/row).
    CUDA_CHECK(cudaMemcpy2D(b.q, C * sizeof(float), b.qkv + 0 * C, 3 * C * sizeof(float),
                            C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy2D(b.k, C * sizeof(float), b.qkv + 1 * C, 3 * C * sizeof(float),
                            C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy2D(b.v, C * sizeof(float), b.qkv + 2 * C, 3 * C * sizeof(float),
                            C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));

    attention_forward(version, b.attn_out, b.q, b.k, b.v, B, T, NH, HS);
    linear_forward_cublas(cublas, b.attn_proj_out, b.attn_out, d.attn_proj_w, ROWS, C, C);
    residual_forward(version, b.resid1, d.x, b.attn_proj_out, ROWS * C);
    layernorm_forward(version, b.ln2_out, b.resid1, d.ln2_w, d.ln2_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.ffn1_out, b.ln2_out, d.ffn1_w, ROWS, C, FFN);
    gelu_forward(version, b.gelu_out, b.ffn1_out, ROWS * FFN);
    linear_forward_cublas(cublas, b.ffn2_out, b.gelu_out, d.ffn2_w, ROWS, FFN, C);
    residual_forward(version, b.resid2, b.resid1, b.ffn2_out, ROWS * C);
}

// Tail of optimized pipeline (AttnProj -> Fused Res1+LN2 -> FFN1 -> In-place GELU -> FFN2 -> Res2).
static void gpu_forward_opt_tail(cublasHandle_t cublas, cudaStream_t stream,
                                 const Params &d, const OptBuffers &b) {
    constexpr int LN_BLK = 256;
    constexpr int LN_GRID = (ROWS + (LN_BLK >> 5) - 1) / (LN_BLK >> 5);
    constexpr int GELU_N4 = (ROWS * FFN) / 4;
    constexpr int RES_N4 = (ROWS * C) / 4;
    constexpr int ELEM_BLK = 256;

    linear_forward_cublas(cublas, b.buf_b, b.buf_a, d.attn_proj_w, ROWS, C, C);
    fused_residual_ln_warp_f4_kernel<<<LN_GRID, LN_BLK, 0, stream>>>(
        b.resid1, b.buf_a, d.x, b.buf_b, d.ln2_w, d.ln2_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.ffn_hidden, b.buf_a, d.ffn1_w, ROWS, C, FFN);
    gelu_inplace_f4_kernel<<<(GELU_N4 + ELEM_BLK - 1) / ELEM_BLK, ELEM_BLK, 0, stream>>>(
        b.ffn_hidden, GELU_N4);
    linear_forward_cublas(cublas, b.buf_a, b.ffn_hidden, d.ffn2_w, ROWS, FFN, C);
    residual_f4_kernel<<<(RES_N4 + ELEM_BLK - 1) / ELEM_BLK, ELEM_BLK, 0, stream>>>(
        b.buf_b, b.resid1, b.buf_a, RES_N4);
}

// Version 3: Zero-copy interleaved QKV + fused Res1+LN2 + in-place GELU + buffer reuse (1 non-blocking stream).
static void gpu_forward_v3(cublasHandle_t cublas, cudaStream_t stream,
                           const Params &d, const OptBuffers &b) {
    constexpr int LN_BLK = 256;
    constexpr int LN_GRID = (ROWS + (LN_BLK >> 5) - 1) / (LN_BLK >> 5);
    constexpr int Br = 8, Bc = 32;
    const dim3 attn_blk(Br * 32);
    const dim3 attn_grid((T + Br - 1) / Br, NH, B);
    constexpr std::size_t attn_smem = static_cast<std::size_t>(2 * Bc * HS + Br * Bc) * sizeof(float);

    ln_warp_f4_kernel<<<LN_GRID, LN_BLK, 0, stream>>>(
        b.buf_a, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.qkv, b.buf_a, d.qkv_w, ROWS, C, 3 * C);
    attention_tiled_hs64_kernel<Br, Bc><<<attn_grid, attn_blk, attn_smem, stream>>>(
        b.buf_a, b.qkv + 0 * C, b.qkv + 1 * C, b.qkv + 2 * C, T, NH, 3 * C);
    gpu_forward_opt_tail(cublas, stream, d, b);
}

// Version 4: Multi-stream async pipeline (3 non-blocking streams + events overlapping Q, K, V projections).
static void gpu_forward_v4(cublasHandle_t cublas[3], cudaStream_t s[3],
                           cudaEvent_t ev_ln1, cudaEvent_t ev_k, cudaEvent_t ev_v,
                           const Params &d, const OptBuffers &b) {
    constexpr int LN_BLK = 256;
    constexpr int LN_GRID = (ROWS + (LN_BLK >> 5) - 1) / (LN_BLK >> 5);
    constexpr int Br = 8, Bc = 32;
    const dim3 attn_blk(Br * 32);
    const dim3 attn_grid((T + Br - 1) / Br, NH, B);
    constexpr std::size_t attn_smem = static_cast<std::size_t>(2 * Bc * HS + Br * Bc) * sizeof(float);

    float *d_q = b.qkv;
    float *d_k = b.qkv + ROWS * C;
    float *d_v = b.qkv + 2 * ROWS * C;

    ln_warp_f4_kernel<<<LN_GRID, LN_BLK, 0, s[0]>>>(
        b.buf_a, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS);
    CUDA_CHECK(cudaEventRecord(ev_ln1, s[0]));

    CUDA_CHECK(cudaStreamWaitEvent(s[1], ev_ln1, 0));
    linear_forward_cublas(cublas[1], d_k, b.buf_a, d.qkv_w + C * C, ROWS, C, C);
    CUDA_CHECK(cudaEventRecord(ev_k, s[1]));

    CUDA_CHECK(cudaStreamWaitEvent(s[2], ev_ln1, 0));
    linear_forward_cublas(cublas[2], d_v, b.buf_a, d.qkv_w + 2 * C * C, ROWS, C, C);
    CUDA_CHECK(cudaEventRecord(ev_v, s[2]));

    linear_forward_cublas(cublas[0], d_q, b.buf_a, d.qkv_w, ROWS, C, C);
    CUDA_CHECK(cudaStreamWaitEvent(s[0], ev_k, 0));
    CUDA_CHECK(cudaStreamWaitEvent(s[0], ev_v, 0));

    attention_tiled_hs64_kernel<Br, Bc><<<attn_grid, attn_blk, attn_smem, s[0]>>>(
        b.buf_a, d_q, d_k, d_v, T, NH, C);
    gpu_forward_opt_tail(cublas[0], s[0], d, b);
}

// Copies the inputs to the device, times the GPU forward pass and copies
// the result back into `out` (ROWS*C floats). The timed region is the
// forward pass only (device input -> device output): allocation, the
// host<->device transfers and the warm-up pass are excluded.
static void run_gpu(int version, const Params &h, float *out) {
    if (version == 1 || version == 2) {
        Params d{
            to_device(h.x, ROWS * C),
            to_device(h.ln1_w, C),
            to_device(h.ln1_b, C),
            to_device(h.qkv_w, 3 * C * C),
            to_device(h.attn_proj_w, C * C),
            to_device(h.ln2_w, C),
            to_device(h.ln2_b, C),
            to_device(h.ffn1_w, FFN * C),
            to_device(h.ffn2_w, C * FFN)
        };
        GpuBuffers b = make_gpu_buffers();

        cublasHandle_t cublas;
        cublasCreate(&cublas);

        // Warm-up (untimed).
        gpu_forward(version, cublas, d, b);
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < GPU_REPS; i++) gpu_forward(version, cublas, d, b);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        printf("GPU (version %d): %.4f ms/forward pass (avg over %d)\n", version, ms / GPU_REPS, GPU_REPS);

        CUDA_CHECK(cudaMemcpy(out, b.resid2, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        cublasDestroy(cublas);
        free_gpu_buffers(b);
        float *params[] = {
            d.x, d.ln1_w, d.ln1_b, d.qkv_w, d.attn_proj_w,
            d.ln2_w, d.ln2_b, d.ffn1_w, d.ffn2_w
        };
        for (float *p: params) CUDA_CHECK(cudaFree(p));
        return;
    }

    if (version < 3 || version > 5) {
        std::cerr << "Unknown version number " << version << std::endl;
        std::exit(1);
    }

    cudaStream_t streams[3];
    cublasHandle_t cublas[3];
    for (int i = 0; i < 3; i++) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
        cublasCreate(&cublas[i]);
        cublasSetStream(cublas[i], streams[i]);
    }
    cudaEvent_t ev_ln1, ev_k, ev_v;
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_ln1, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_k, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_v, cudaEventDisableTiming));

    Params d{
        to_device_async(h.x, ROWS * C, streams[0]),
        to_device_async(h.ln1_w, C, streams[0]),
        to_device_async(h.ln1_b, C, streams[0]),
        to_device_async(h.qkv_w, 3 * C * C, streams[0]),
        to_device_async(h.attn_proj_w, C * C, streams[0]),
        to_device_async(h.ln2_w, C, streams[0]),
        to_device_async(h.ln2_b, C, streams[0]),
        to_device_async(h.ffn1_w, FFN * C, streams[0]),
        to_device_async(h.ffn2_w, C * FFN, streams[0])
    };
    OptBuffers b = make_opt_buffers();

    // Warm-up (untimed).
    if (version == 4) {
        gpu_forward_v4(cublas, streams, ev_ln1, ev_k, ev_v, d, b);
    } else {
        gpu_forward_v3(cublas[0], streams[0], d, b);
    }
    CUDA_CHECK(cudaStreamSynchronize(streams[0]));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    if (version == 5) {
        CUDA_CHECK(cudaStreamBeginCapture(streams[0], cudaStreamCaptureModeGlobal));
        gpu_forward_v3(cublas[0], streams[0], d, b);
        CUDA_CHECK(cudaStreamEndCapture(streams[0], &graph));
#if CUDART_VERSION >= 12000
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
#else
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
#endif
    }

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, streams[0]));
    for (int i = 0; i < GPU_REPS; i++) {
        if (version == 3) {
            gpu_forward_v3(cublas[0], streams[0], d, b);
        } else if (version == 4) {
            gpu_forward_v4(cublas, streams, ev_ln1, ev_k, ev_v, d, b);
        } else {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, streams[0]));
        }
    }
    CUDA_CHECK(cudaEventRecord(stop, streams[0]));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU (version %d): %.4f ms/forward pass (avg over %d)\n", version, ms / GPU_REPS, GPU_REPS);

    float *h_pinned_out = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_pinned_out, ROWS * C * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(h_pinned_out, b.buf_b, ROWS * C * sizeof(float),
                               cudaMemcpyDeviceToHost, streams[0]));
    CUDA_CHECK(cudaStreamSynchronize(streams[0]));
    std::copy_n(h_pinned_out, ROWS * C, out);
    CUDA_CHECK(cudaFreeHost(h_pinned_out));

    if (graph_exec) CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    if (graph) CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(ev_ln1));
    CUDA_CHECK(cudaEventDestroy(ev_k));
    CUDA_CHECK(cudaEventDestroy(ev_v));
    for (int i = 0; i < 3; i++) {
        cublasDestroy(cublas[i]);
        CUDA_CHECK(cudaStreamDestroy(streams[i]));
    }
    free_opt_buffers(b);
    float *params[] = {
        d.x, d.ln1_w, d.ln1_b, d.qkv_w, d.attn_proj_w,
        d.ln2_w, d.ln2_b, d.ffn1_w, d.ffn2_w
    };
    for (float *p: params) CUDA_CHECK(cudaFree(p));
}

// ----------------------------------------------------------------------
// CPU reference chain: same ops, same order, same weights (reference.h),
// used both as the correctness oracle for the GPU pipeline and as the
// CPU baseline. Result written to `out` (ROWS*C floats).
// ----------------------------------------------------------------------
static void cpu_forward(const Params &h, float *out) {
    float *ln1_out = host_alloc(ROWS * C);
    float *qkv = host_alloc(ROWS * 3 * C);
    float *q = host_alloc(ROWS * C);
    float *k = host_alloc(ROWS * C);
    float *v = host_alloc(ROWS * C);
    float *attn_out = host_alloc(ROWS * C);
    float *attn_proj_out = host_alloc(ROWS * C);
    float *resid1 = host_alloc(ROWS * C);
    float *ln2_out = host_alloc(ROWS * C);
    float *ffn1_out = host_alloc(ROWS * FFN);
    float *gelu_out = host_alloc(ROWS * FFN);
    float *ffn2_out = host_alloc(ROWS * C);

    layernorm_forward_cpu(ln1_out, h.x, h.ln1_w, h.ln1_b, ROWS, C, EPS);
    linear_forward_cpu(qkv, ln1_out, h.qkv_w, ROWS, C, 3 * C);
    for (int r = 0; r < ROWS; r++) {
        std::copy_n(qkv + r * 3 * C + 0 * C, C, q + r * C);
        std::copy_n(qkv + r * 3 * C + 1 * C, C, k + r * C);
        std::copy_n(qkv + r * 3 * C + 2 * C, C, v + r * C);
    }
    attention_forward_cpu(attn_out, q, k, v, B, T, NH, HS);
    linear_forward_cpu(attn_proj_out, attn_out, h.attn_proj_w, ROWS, C, C);
    residual_forward_cpu(resid1, h.x, attn_proj_out, ROWS * C);
    layernorm_forward_cpu(ln2_out, resid1, h.ln2_w, h.ln2_b, ROWS, C, EPS);
    linear_forward_cpu(ffn1_out, ln2_out, h.ffn1_w, ROWS, C, FFN);
    gelu_forward_cpu(gelu_out, ffn1_out, ROWS * FFN);
    linear_forward_cpu(ffn2_out, gelu_out, h.ffn2_w, ROWS, FFN, C);
    residual_forward_cpu(out, resid1, ffn2_out, ROWS * C);

    float *all[] = {
        ln1_out, qkv, q, k, v, attn_out, attn_proj_out,
        resid1, ln2_out, ffn1_out, gelu_out, ffn2_out
    };
    for (float *p: all) std::free(p);
}

static void usage(const char *prog) {
    std::cerr << "Usage: " << prog << " [version] [gpu|cpu]" << std::endl;
    std::exit(1);
}

int main(int argc, char **argv) {
    if (argc > 3) usage(argv[0]);
    const int version = (argc > 1) ? std::stoi(argv[1]) : 1;
    std::string device = (argc > 2) ? argv[2] : "gpu";
    std::transform(device.begin(), device.end(), device.begin(), ::tolower);
    if (device != "gpu" && device != "cpu") usage(argv[0]);

    // Keep the pipeline inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)
    Params h = make_host_params();
    float *ref_out = host_alloc(ROWS * C);
    int ok = 1;

    if (device == "cpu") {
        auto t0 = std::chrono::steady_clock::now();
        cpu_forward(h, ref_out);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("CPU: %.4f ms/forward pass\n", ms);
    }
    else {
        float *gpu_out = host_alloc(ROWS * C);
        run_gpu(version, h, gpu_out);

        // Correctness check against the CPU reference (untimed).
        // Looser tolerance than the per-kernel tests (1e-3/1e-4): floating-point
        // error compounds across ~10 chained ops here, so some growth in max
        // abs diff is expected and NOT itself a bug. If this fails by orders
        // of magnitude more than that, suspect the QKV split first.
        cpu_forward(h, ref_out);
        ok = check_tensor(gpu_out, ref_out, ROWS * C, 2e-2f, "block_forward (end-to-end)");
        std::free(gpu_out);
    }

    std::free(ref_out);
    free_host_params(h);
    return ok ? 0 : 1;
}
