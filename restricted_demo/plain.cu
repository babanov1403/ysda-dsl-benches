// nvcc -O3 -arch=sm_86 --ptx -lineinfo --source-in-ptx plain.cu -o plain.ptx
extern "C" __global__ void demo(const float* x, float* y, float* z) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = x[i] + 1.0f;
    z[i] = x[i] * 2.0f;
}
