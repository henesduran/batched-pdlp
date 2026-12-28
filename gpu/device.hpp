#pragma once
// The few GPU operations the solver needs. nvcc: CUDA + cuSPARSE. g++: the same calls as plain CPU loops,
// so the algorithm in pdhg_gpu.hpp can be checked against src/pdhg.hpp on a machine without a GPU.
//   gpu_for(rows, W, f)     f(row, l, q) for every row and LP, q = row * W + l
//   gpu_sum<K>(rows, W, f)       K sums over the rows, per LP
//   SpMat::mul(W, X, Y)      Y = A X, X and Y row-major with W columns (W = 1: SpMV)
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "csr.hpp"

template <int K> struct Vals { double v[K]; };

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cusparse.h>
#define DEV __device__
#define HD __host__ __device__

inline void check(int err, const char* what) {
    if (err) { fprintf(stderr, "GPU error %d in %s\n", err, what); exit(1); }
}

template <class T> struct Buf {
    T* p = nullptr;
    long n = 0;
    Buf() {}
    explicit Buf(long n_) : n(n_) { check(cudaMalloc(&p, (n ? n : 1) * sizeof(T)), "cudaMalloc (out of GPU memory?)"); }
    explicit Buf(const std::vector<T>& h) : Buf((long)h.size()) { put(h.data(), n); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { if (p) cudaFree(p); }
    void put(const T* h, long k) { check(cudaMemcpy(p, h, k * sizeof(T), cudaMemcpyHostToDevice), "copy to GPU"); }
    void get(T* h, long k) const { check(cudaMemcpy(h, p, k * sizeof(T), cudaMemcpyDeviceToHost), "copy from GPU"); }
    void swap(Buf& o) { std::swap(p, o.p); std::swap(n, o.n); }
};

inline void sync() { check(cudaDeviceSynchronize(), "sync"); }

template <class F> __global__ void gpu_for_kernel(unsigned total, unsigned W, F f) {
    unsigned q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q < total) f((int)(q / W), (int)(q % W), (long)q);
}
template <class F> void gpu_for(long rows, int W, F f) {
    const long total = rows * W, B = 256;
    if (total >= (1L << 32) - B) { fprintf(stderr, "batch too large for one kernel\n"); exit(1); }
    if (total) gpu_for_kernel<<<(unsigned)((total + B - 1) / B), (unsigned)B>>>((unsigned)total, (unsigned)W, f);
    check(cudaGetLastError(), "kernel launch");
}

// rows are cut into `parts` pieces; one thread sums one piece of one LP, then the pieces are added up.
// Fixed order, so the same run always gives the same bits.
template <int K, class F> __global__ void part_kernel(long rows, int W, int parts, Vals<K>* out, F f) {
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)parts * W) return;
    int c = (int)(t / W), l = (int)(t % W);
    Vals<K> s;
    for (int k = 0; k < K; k++) s.v[k] = 0;
    for (long r = rows * c / parts; r < rows * (c + 1) / parts; r++) {
        Vals<K> a = f((int)r, l, r * W + l);
        for (int k = 0; k < K; k++) s.v[k] += a.v[k];
    }
    out[t] = s;
}
template <int K, class F> std::vector<Vals<K>> gpu_sum(long rows, int W, F f) {
    const int parts = 2048, B = 256;
    Buf<Vals<K>> d((long)parts * W);
    part_kernel<K><<<(unsigned)(((long)parts * W + B - 1) / B), B>>>(rows, W, parts, d.p, f);
    check(cudaGetLastError(), "kernel launch");
    std::vector<Vals<K>> h((long)parts * W), s(W, Vals<K>{});
    d.get(h.data(), (long)h.size());
    for (int c = 0; c < parts; c++)
        for (int l = 0; l < W; l++)
            for (int k = 0; k < K; k++) s[l].v[k] += h[(long)c * W + l].v[k];
    return s;
}

struct SpMat {
    int m, n, width = 0;
    Buf<int> row_ptr, col_idx;
    Buf<double> val;
    cusparseHandle_t h;
    cusparseSpMatDescr_t A;
    cusparseDnMatDescr_t X = nullptr, Y = nullptr;
    cusparseDnVecDescr_t x = nullptr, y = nullptr;
    void* work = nullptr;
    const double one = 1.0, zero = 0.0;
    // ALG3 balances rows with very different lengths; it needs one preprocess per width
    static constexpr cusparseSpMMAlg_t ALG = CUSPARSE_SPMM_CSR_ALG3;

    explicit SpMat(const CSR& a) : m(a.m), n(a.n), row_ptr(a.row_ptr), col_idx(a.col_idx), val(a.val) {
        check(cusparseCreate(&h), "cusparseCreate");
        check(cusparseCreateCsr(&A, m, n, a.nnz(), row_ptr.p, col_idx.p, val.p, CUSPARSE_INDEX_32I,
                                CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F), "cusparseCreateCsr");
    }
    ~SpMat() { drop(); cusparseDestroySpMat(A); cusparseDestroy(h); }
    void drop() {
        if (X) { cusparseDestroyDnMat(X); cusparseDestroyDnMat(Y); X = Y = nullptr; }
        if (x) { cusparseDestroyDnVec(x); cusparseDestroyDnVec(y); x = y = nullptr; }
        if (work) { cudaFree(work); work = nullptr; }
    }
    void set_width(int W, double* xp, double* yp) {
        drop();
        width = W;
        size_t bytes = 0;
        const auto N_ = CUSPARSE_OPERATION_NON_TRANSPOSE;
        if (W == 1) {
            check(cusparseCreateDnVec(&x, n, xp, CUDA_R_64F), "DnVec");
            check(cusparseCreateDnVec(&y, m, yp, CUDA_R_64F), "DnVec");
            check(cusparseSpMV_bufferSize(h, N_, &one, A, x, &zero, y, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &bytes), "SpMV_bufferSize");
            check(cudaMalloc(&work, bytes ? bytes : 1), "cudaMalloc");
        } else {
            check(cusparseCreateDnMat(&X, n, W, W, xp, CUDA_R_64F, CUSPARSE_ORDER_ROW), "DnMat");
            check(cusparseCreateDnMat(&Y, m, W, W, yp, CUDA_R_64F, CUSPARSE_ORDER_ROW), "DnMat");
            check(cusparseSpMM_bufferSize(h, N_, N_, &one, A, X, &zero, Y, CUDA_R_64F, ALG, &bytes), "SpMM_bufferSize");
            check(cudaMalloc(&work, bytes ? bytes : 1), "cudaMalloc");
            check(cusparseSpMM_preprocess(h, N_, N_, &one, A, X, &zero, Y, CUDA_R_64F, ALG, work), "SpMM_preprocess");
        }
    }
    void mul(int W, double* xp, double* yp) {
        if (W != width) set_width(W, xp, yp);
        const auto N_ = CUSPARSE_OPERATION_NON_TRANSPOSE;
        if (W == 1) {
            check(cusparseDnVecSetValues(x, xp), "set"); check(cusparseDnVecSetValues(y, yp), "set");
            check(cusparseSpMV(h, N_, &one, A, x, &zero, y, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, work), "cusparseSpMV");
        } else {
            check(cusparseDnMatSetValues(X, xp), "set"); check(cusparseDnMatSetValues(Y, yp), "set");
            check(cusparseSpMM(h, N_, N_, &one, A, X, &zero, Y, CUDA_R_64F, ALG, work), "cusparseSpMM");
        }
    }
};

inline void print_device() {
    cudaDeviceProp p;
    check(cudaGetDeviceProperties(&p, 0), "no GPU found");
    printf("# gpu %s, %.1f GB\n", p.name, p.totalGlobalMem / 1e9);
}

#else  // ---------------------------------------------------------------- CPU stand-in, for testing only
#define DEV
#define HD
template <class T> struct Buf {
    std::vector<T> v;
    T* p = nullptr;
    Buf() {}
    explicit Buf(long n) : v(n) { p = v.data(); }
    explicit Buf(const std::vector<T>& h) : v(h) { p = v.data(); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    void put(const T* h, long k) { std::copy(h, h + k, p); }
    void get(T* h, long k) const { std::copy(p, p + k, h); }
    void swap(Buf& o) { v.swap(o.v); std::swap(p, o.p); }
};
inline void sync() {}
template <class F> void gpu_for(long rows, int W, F f) {
    for (long r = 0; r < rows; r++) for (int l = 0; l < W; l++) f((int)r, l, r * W + l);
}
template <int K, class F> std::vector<Vals<K>> gpu_sum(long rows, int W, F f) {
    std::vector<Vals<K>> s(W, Vals<K>{});
    for (long r = 0; r < rows; r++)
        for (int l = 0; l < W; l++) {
            Vals<K> a = f((int)r, l, r * W + l);
            for (int k = 0; k < K; k++) s[l].v[k] += a.v[k];
        }
    return s;
}
struct SpMat {
    const CSR A;
    explicit SpMat(const CSR& a) : A(a) {}
    void mul(int W, double* X, double* Y) {
        for (int i = 0; i < A.m; i++)
            for (int l = 0; l < W; l++) {
                double s = 0;
                for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; k++) s += A.val[k] * X[(long)A.col_idx[k] * W + l];
                Y[(long)i * W + l] = s;
            }
    }
};
inline void print_device() { printf("# gpu none (CPU stand-in build, for testing only)\n"); }
#endif
