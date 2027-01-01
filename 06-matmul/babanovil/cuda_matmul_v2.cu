#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdint>

// Matmul equvivalent to triton

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int TN = 8;

// array must be shifted like array[0] - left upper corner of a block to load into shmem
template<int ROWS, int COLS>
__device__ void load_tile(
    const float* array,
    float shmem[ROWS][COLS],
    int h, int w, int start_row, int start_col
) {
    const auto tx = threadIdx.x;
    const auto ty = threadIdx.y;

    const auto tid = ty * blockDim.x + tx;

    // pointing at tid - for shmem, local thread index in a block
    // start_row/col - start of a block in global memory

    constexpr int THREADS = (BM / TM) * (BN / TN);

    for (int idx = tid; idx < ROWS * (COLS - 1); idx += THREADS) {
        const auto row = idx / (COLS - 1);
        const auto col = idx % (COLS - 1);

        const auto global_row = start_row + row;
        const auto global_col = start_col + col;

        if (global_row < h && global_col < w) {
            shmem[row][col] = (array + global_row * w + global_col)[0];
        } else {
            shmem[row][col] = 0.;
        }
        
    }
}

__device__ void outer_product(
    float Areg[TM],
    float Breg[TN],
    float acc[TM][TN]
) {
    for (int idx = 0; idx < TM; ++idx) {
        for (int jdx = 0; jdx < TN; ++jdx) {
            acc[idx][jdx] += Areg[idx] * Breg[jdx];
        }
    }
}

__global__ void matrix_multiply_via_local_memory(
                       const float* a, // rows=h x cols=k
                       const float* b, // rows=k x cols=w
                             float* c, // rows=h x cols=w
                       unsigned int w,
                       unsigned int h,
                       unsigned int k)
{
    const auto tx = threadIdx.x;
    const auto ty = threadIdx.y;

    const auto tid = ty * blockDim.x + tx;

    const auto block_row = blockIdx.y * BM;
    const auto block_col = blockIdx.x * BN;

    __shared__ float As[BM][BK + 1];
    __shared__ float Bs[BK][BN + 1];
    float acc[TM][TN]{};

    float Areg[TM]{};
    float Breg[TN]{};

    // (x, y) - coordinates of a thread-tile

    for (int tile = 0; tile < k; tile += BK) {
        load_tile<BM, BK + 1>(a, As, h, k, block_row, tile);
        load_tile<BK, BN + 1>(b, Bs, k, w, tile, block_col);

        __syncthreads();
        
        for (int innerTileIdx = 0; innerTileIdx < BK; ++innerTileIdx) {
            for (int idx = 0; idx < TM; ++idx)
                Areg[idx] = As[ty * TM + idx][innerTileIdx];

            for (int jdx = 0; jdx < TN; ++jdx)
                Breg[jdx] = Bs[innerTileIdx][tx * TN + jdx];

            outer_product(Areg, Breg, acc);
        }

        __syncthreads();
    }

    for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; ++j) {
            const auto row = block_row + ty * TM + i;
            const auto col = block_col + tx * TN + j;

            if (row < h && col < w) {
                c[row * w + col] = acc[i][j];
            }
        }
    }
}

torch::Tensor cuda_shared(torch::Tensor a, torch::Tensor b) {
    const int h = a.size(0);
    const int w = b.size(1);
    const int k = a.size(1);

    auto c = torch::empty({h, w}, a.options());
    auto stream = c10::cuda::getCurrentCUDAStream();

    dim3 block(BN / TN, BM / TM);
    dim3 grid((w + BN - 1) / BN, (h + BM - 1) / BM);

    matrix_multiply_via_local_memory<<<grid, block, 0, stream>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        w, h, k
    );

    return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("shared", &cuda_shared);
}
