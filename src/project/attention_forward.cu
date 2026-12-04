// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] contiguous (== [B, T, C] with C = NH*HS).
//
// This is the centerpiece kernel of the project

#include <iostream>
#include "project.h"

#define MAX_T 256  // must be >= the T used at launch; bump if you need a longer sequence

__global__ void attention_forward_kernel(float* out, const float* q, const float* k,
const float* v, int B, int T, int NH, int HS) {
    {
        int b = blockIdx.z * blockDim.z + threadIdx.z;
        int h = blockIdx.y * blockDim.y + threadIdx.y;
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        int C = NH * HS;
        float scale = rsqrtf(static_cast<float>(HS));
        float* scores = (float*)malloc(sizeof(float) * (size_t)T);
        if (b >= B || h >= NH || t >= T) return;
                    const float* qt = q + ((size_t)b * T + t) * C + (size_t)h * HS;
        if (scores == nullptr) return;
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
                        float e = std::exp(scores[t2] - maxv);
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
        free(scores);
    }
}


void attention_forward(int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, int B, int T, int NH, int HS) {
    if (T > MAX_T) {
        std::cerr << "attention_forward: T=" << T << " exceeds MAX_T=" << MAX_T
                  << ", bump MAX_T in attention_forward.cu" << std::endl;
        std::exit(1);
    }
    int total = B * NH * T;
    int block = 128;  // TODO: test with other values
    int grid = (total + block - 1) / block;

    switch (version) {
        case 1:
            attention_forward_kernel<<<grid, block>>>(d_out, d_q, d_k, d_v, B, T, NH, HS);
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

