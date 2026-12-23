#pragma once

#include <algorithm>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdexcept>
#include <vector>

namespace Chimera::tensor_assignment {
using U = uint32_t;
constexpr int D = 128;
constexpr int B = 65536;
constexpr int W = 512;

inline void check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}

template <typename T> struct DeviceArray {
    T *ptr = nullptr;
    explicit DeviceArray(size_t count) { check(cudaMalloc(&ptr, count * sizeof(T))); }
    ~DeviceArray() { cudaFree(ptr); }
    DeviceArray(const DeviceArray &) = delete;
    DeviceArray &operator=(const DeviceArray &) = delete;
};

// Transpose tiles for coalesced mma operands. One warp per 8 rows.
__global__ void pack(const half *in, U *out, float *norm, int n, int count) {
    int l = threadIdx.x % 32, i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int r = 8 * i + l / 4;
    if (r >= n)
        return;
    float sum = 0;
    for (int k = 0; k < 16; k++) {
        half2 h = reinterpret_cast<const half2 *>(in)[64 * r + k * 4 + l % 4];
        out[k * n * 4 + i * 32 + l] = reinterpret_cast<const U *>(in)[64 * r + k * 4 + l % 4];
        if (norm)
            sum += __low2float(h) * __low2float(h) + __high2float(h) * __high2float(h);
    }
    if (norm) {
        sum += __shfl_xor_sync(~0u, sum, 1);
        sum += __shfl_xor_sync(~0u, sum, 2);
        if (l % 4 == 0)
            norm[r] = r < count ? sum * 0.5f : CUDART_INF_F;
    }
}
struct Best {
    float v;
    int id;
    __device__ void add(float s, int j) {
        if (s > v || (s == v && j < id)) {
            v = s;
            id = j;
        }
    }
};
__global__ void assign(const U *__restrict__ q, const U *__restrict__ c, const float *__restrict__ norm,
                       Best *parts, int N) {
#if __CUDA_ARCH__ >= 800
    // Each warp keeps 32 queries in registers, scanning 512 centroids in
    // 64-column tiles. Four neighboring lanes share a row of each MMA.
    int l = threadIdx.x % 32, qi = blockIdx.x * 128 + threadIdx.x / 32 * 32;
    int base = blockIdx.y * W;
    Best best[4];
    U a[8][2][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
        best[i] = {-1e30f, -1};
#pragma unroll
    for (int k = 0; k < 8; k++)
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int j = 0; j < 4; j++)
                a[k][m][j] = q[(k * 2 + j / 2) * B * 4 + (qi + m * 16 + (j % 2) * 8) * 4 + l];
    for (int off = base; off < min(N, base + W); off += 64) {
        float acc[2][8][4] = {};
#pragma unroll
        for (int k = 0; k < 8; k++) {
#pragma unroll
            for (int n = 0; n < 8; n++) {
                U u = c[(k * 2) * N * 4 + (off + n * 8) * 4 + l],
                  v = c[(k * 2 + 1) * N * 4 + (off + n * 8) * 4 + l];
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    float *x = acc[m][n];
                    U *p = a[k][m];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                 : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
                                 : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(u), "r"(v));
                }
            }
        }
#pragma unroll
        for (int n = 0; n < 8; n++) {
#pragma unroll
            for (int t = 0; t < 2; t++) {
                int id = off + n * 8 + l % 4 * 2 + t;
                // Maximize q.c - ||c||^2 / 2, equivalent to minimizing squared L2.
                float bias = norm[id];
#pragma unroll
                for (int i = 0; i < 4; i++)
                    best[i].add(acc[i / 2][n][(i % 2) * 2 + t] - bias, id);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        auto b = best[i];
        for (int delta = 1; delta <= 2; delta *= 2)
            b.add(__shfl_xor_sync(~0u, b.v, delta), __shfl_xor_sync(~0u, b.id, delta));
        if (l % 4 == 0)
            parts[size_t(blockIdx.y) * B + qi + i * 8 + l / 4] = b;
    }
#endif
}
__global__ void finish(const Best *parts, U *ids, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Best b = {-1e30f, -1};
    for (int k = 0; k < T; k++) {
        auto p = parts[size_t(k) * B + i];
        b.add(p.v, p.id);
    }
    ids[i] = b.id;
}

// One workspace per device. No dense embedding-by-centroid score matrix.
class Workspace {
    int n, tiles, valid;
    DeviceArray<U> c, q;
    DeviceArray<float> norms;
    DeviceArray<Best> parts;
    DeviceArray<half> batch;
    DeviceArray<U> labels;

  public:
    explicit Workspace(const std::vector<uint16_t> &centers)
        : n(((centers.size() / D + 63) / 64) * 64), tiles((n + W - 1) / W), valid(centers.size() / D),
          c(size_t(n) * D / 2), q(B * D / 2), norms(n), parts(size_t(tiles) * B), batch(B * D),
          labels(B) {
        cudaDeviceProp prop{};
        int device;
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&prop, device));
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr, assign));
        if (prop.major < 8 || attr.binaryVersion < 80 || attr.ptxVersion < 80)
            throw std::runtime_error("FP16 assignment requires an SM80+ GPU and build target");
        DeviceArray<half> raw(size_t(n) * D);
        check(cudaMemset(raw.ptr, 0, size_t(n) * D * sizeof(half)));
        check(
            cudaMemcpy(raw.ptr, centers.data(), centers.size() * sizeof(half), cudaMemcpyHostToDevice));
        pack<<<n / 32, 128>>>(raw.ptr, c.ptr, norms.ptr, n, centers.size() / D);
        check(cudaGetLastError());
    }
    void run(const uint16_t *input, int count, U *output) {
        if (count <= 0 || count > B)
            throw std::invalid_argument("Invalid tensor batch");
        int padded = (count + 127) / 128 * 128;
        if (count < padded)
            check(cudaMemset(batch.ptr + count * D, 0, (padded - count) * D * sizeof(half)));
        check(cudaMemcpy(batch.ptr, input, count * D * sizeof(half), cudaMemcpyHostToDevice));
        // Pack with a fixed B stride so the inner loop can use constant offsets.
        pack<<<padded / 32, 128>>>(batch.ptr, q.ptr, nullptr, B, count);
        assign<<<dim3(padded / 128, tiles), 128>>>(q.ptr, c.ptr, norms.ptr, parts.ptr, n);
        finish<<<padded / 128, 128>>>(parts.ptr, labels.ptr, tiles);
        check(cudaGetLastError());
        check(cudaMemcpy(output, labels.ptr, count * sizeof(U), cudaMemcpyDeviceToHost));
        for (int i = 0; i < count; i++)
            if (output[i] >= static_cast<U>(valid))
                throw std::runtime_error("Invalid tensor assignment");
    }
};
} // namespace Chimera::tensor_assignment
