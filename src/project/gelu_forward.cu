
#include <iostream>
#include <cmath>
#include "project.h"

__global__ static void gelu_forward_kernel(float* out, const float* inp, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    //float 4 for the operation below for an easy optimization
    const float formula_root = sqrt(2/3.14);

    if (i < N) {
        out[i] = 0.5 * inp[i] * (1 + std::tanh(formula_root*(inp[i] + 0.044715 * inp[i] * inp[i] * inp[i])));
    }
}

void gelu_forward(const int version, float* d_out, const float* d_inp, const int N) {
    const int block = 32; // TODO: test with other values
    const int grid = (N + block - 1) / block;

    switch (version) {
        case 1:
            gelu_forward_kernel<<<grid, block>>>(d_out, d_inp, N);
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
