// nvcc -O3 -arch=sm_86 --ptx -lineinfo --source-in-ptx restricted.cu -o restricted.ptx
extern "C" __global__ void demo(const float* __restrict__ x, float* __restrict__ y, float* __restrict__ z) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = x[i] + 1.0f;
    z[i] = x[i] * 2.0f;
}
