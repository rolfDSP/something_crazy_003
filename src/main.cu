// Simple GPU-accelerated neural network classifier in C++/CUDA.
//
// Architecture:  Input(2) -> Linear(H) -> ReLU -> Linear(3) -> Softmax
// Task:          classify points from a 3-class "spiral" dataset (a classic
//                nonlinearly-separable toy problem — a linear classifier
//                cannot solve it, so it demonstrates why the hidden layer
//                is needed).
// Training:      full-batch gradient descent with L2 weight decay.
// GPU usage:      all matrix multiplications (forward + backward) run on the
//                GPU via cuBLAS; activations, softmax, loss and the SGD
//                update are custom CUDA kernels.
//
// Matrices are stored column-major (cuBLAS convention): a (rows x cols)
// matrix with N columns means each *sample* is one contiguous column.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <vector>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err));                                \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

#define CUBLAS_CHECK(call)                                                    \
    do {                                                                     \
        cublasStatus_t st = (call);                                          \
        if (st != CUBLAS_STATUS_SUCCESS) {                                   \
            fprintf(stderr, "cuBLAS error %s:%d: status %d\n", __FILE__,     \
                    __LINE__, (int)st);                                      \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// Add bias b[row] to every element of column-major matrix Z (rows x cols).
__global__ void add_bias(float* Z, const float* b, int rows, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) Z[idx] += b[idx % rows];
}

__global__ void relu_forward(float* A, const float* Z, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) A[idx] = Z[idx] > 0.f ? Z[idx] : 0.f;
}

__global__ void relu_backward(float* dZ, const float* dA, const float* Z, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) dZ[idx] = Z[idx] > 0.f ? dA[idx] : 0.f;
}

// Numerically-stable softmax, one thread per sample (column) of C x N matrix.
__global__ void softmax_forward(float* P, const float* Z, int C, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const float* z = Z + n * C;
    float* p = P + n * C;
    float m = z[0];
    for (int c = 1; c < C; ++c) m = fmaxf(m, z[c]);
    float sum = 0.f;
    for (int c = 0; c < C; ++c) {
        p[c] = expf(z[c] - m);
        sum += p[c];
    }
    for (int c = 0; c < C; ++c) p[c] /= sum;
}

// Cross-entropy loss per sample, and softmax+CE gradient dZ2 = (P - onehot)/N.
__global__ void loss_and_softmax_grad(float* losses, float* dZ2, const float* P,
                                       const int* labels, int C, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const float* p = P + n * C;
    float* dz = dZ2 + n * C;
    int label = labels[n];
    losses[n] = -logf(fmaxf(p[label], 1e-12f));
    for (int c = 0; c < C; ++c) dz[c] = (p[c] - (c == label ? 1.f : 0.f)) / (float)N;
}

__global__ void count_correct(int* correct, const float* P, const int* labels, int C, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const float* p = P + n * C;
    int best = 0;
    for (int c = 1; c < C; ++c) if (p[c] > p[best]) best = c;
    if (best == labels[n]) atomicAdd(correct, 1);
}

__global__ void argmax_class(int* preds, const float* P, int C, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const float* p = P + n * C;
    int best = 0;
    for (int c = 1; c < C; ++c) if (p[c] > p[best]) best = c;
    preds[n] = best;
}

// W -= lr * (dW + reg * W)
__global__ void sgd_update(float* W, const float* dW, float lr, float reg, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) W[idx] -= lr * (dW[idx] + reg * W[idx]);
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

static inline int blocks_for(int n, int threads = 256) { return (n + threads - 1) / threads; }

// Generate the classic 3-class spiral dataset. X is D x N column-major (D=2).
static void make_spiral(std::vector<float>& X, std::vector<int>& y,
                         int classes, int pointsPerClass) {
    const int D = 2;
    const int N = classes * pointsPerClass;
    X.resize((size_t)D * N);
    y.resize(N);
    std::mt19937 rng(42);
    std::normal_distribution<float> noise(0.f, 0.2f);
    for (int j = 0; j < classes; ++j) {
        for (int i = 0; i < pointsPerClass; ++i) {
            int idx = j * pointsPerClass + i;
            float r = (float)i / pointsPerClass;
            float t = j * 4.f + (float)i / pointsPerClass * 4.f + noise(rng);
            X[idx * D + 0] = r * sinf(t);
            X[idx * D + 1] = r * cosf(t);
            y[idx] = j;
        }
    }
}

int main() {
    // ---- Hyperparameters -------------------------------------------------
    const int classes = 3, pointsPerClass = 300;
    const int N = classes * pointsPerClass;   // samples
    const int D = 2;                          // input features
    const int H = 100;                        // hidden units
    const int C = classes;                    // output classes
    const int ITERS = 10000;
    const float lr = 1.0f;
    const float reg = 1e-3f;

    // ---- Dataset -----------------------------------------------------------
    std::vector<float> X_host;
    std::vector<int> y_host;
    make_spiral(X_host, y_host, classes, pointsPerClass);

    // ---- cuBLAS handle -----------------------------------------------------
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    // ---- Device buffers ------------------------------------------------
    float *X, *Z1, *A1, *Z2, *P;
    float *W1, *b1, *W2, *b2;
    float *dW1, *db1, *dW2, *db2, *dA1, *dZ1, *dZ2;
    float *losses, *ones;
    int *labels, *correct;

    CUDA_CHECK(cudaMalloc(&X, sizeof(float) * D * N));
    CUDA_CHECK(cudaMalloc(&Z1, sizeof(float) * H * N));
    CUDA_CHECK(cudaMalloc(&A1, sizeof(float) * H * N));
    CUDA_CHECK(cudaMalloc(&Z2, sizeof(float) * C * N));
    CUDA_CHECK(cudaMalloc(&P, sizeof(float) * C * N));
    CUDA_CHECK(cudaMalloc(&dA1, sizeof(float) * H * N));
    CUDA_CHECK(cudaMalloc(&dZ1, sizeof(float) * H * N));
    CUDA_CHECK(cudaMalloc(&dZ2, sizeof(float) * C * N));
    CUDA_CHECK(cudaMalloc(&losses, sizeof(float) * N));
    CUDA_CHECK(cudaMalloc(&ones, sizeof(float) * N));
    CUDA_CHECK(cudaMalloc(&labels, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&correct, sizeof(int)));

    CUDA_CHECK(cudaMalloc(&W1, sizeof(float) * H * D));
    CUDA_CHECK(cudaMalloc(&b1, sizeof(float) * H));
    CUDA_CHECK(cudaMalloc(&W2, sizeof(float) * C * H));
    CUDA_CHECK(cudaMalloc(&b2, sizeof(float) * C));
    CUDA_CHECK(cudaMalloc(&dW1, sizeof(float) * H * D));
    CUDA_CHECK(cudaMalloc(&db1, sizeof(float) * H));
    CUDA_CHECK(cudaMalloc(&dW2, sizeof(float) * C * H));
    CUDA_CHECK(cudaMalloc(&db2, sizeof(float) * C));

    CUDA_CHECK(cudaMemcpy(X, X_host.data(), sizeof(float) * D * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(labels, y_host.data(), sizeof(int) * N, cudaMemcpyHostToDevice));
    {
        std::vector<float> ones_h(N, 1.f);
        CUDA_CHECK(cudaMemcpy(ones, ones_h.data(), sizeof(float) * N, cudaMemcpyHostToDevice));
    }

    // ---- Weight init (small random, zero bias) --------------------------
    {
        std::mt19937 rng(7);
        std::normal_distribution<float> dist(0.f, 0.01f);
        std::vector<float> w1h(H * D), w2h(C * H);
        for (auto& v : w1h) v = dist(rng);
        for (auto& v : w2h) v = dist(rng);
        CUDA_CHECK(cudaMemcpy(W1, w1h.data(), sizeof(float) * H * D, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(W2, w2h.data(), sizeof(float) * C * H, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(b1, 0, sizeof(float) * H));
        CUDA_CHECK(cudaMemset(b2, 0, sizeof(float) * C));
    }

    const float one = 1.f, zero = 0.f;

    printf("Training 2-%d-%d MLP on %d spiral points (GPU: cuBLAS SGEMM)...\n", H, C, N);

    for (int it = 0; it < ITERS; ++it) {
        // ---- Forward ------------------------------------------------------
        // Z1 (H x N) = W1 (H x D) * X (D x N)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, H, N, D,
                                  &one, W1, H, X, D, &zero, Z1, H));
        add_bias<<<blocks_for(H * N), 256>>>(Z1, b1, H, H * N);
        relu_forward<<<blocks_for(H * N), 256>>>(A1, Z1, H * N);

        // Z2 (C x N) = W2 (C x H) * A1 (H x N)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, C, N, H,
                                  &one, W2, C, A1, H, &zero, Z2, C));
        add_bias<<<blocks_for(C * N), 256>>>(Z2, b2, C, C * N);
        softmax_forward<<<blocks_for(N), 256>>>(P, Z2, C, N);

        // ---- Loss + output gradient ---------------------------------------
        loss_and_softmax_grad<<<blocks_for(N), 256>>>(losses, dZ2, P, labels, C, N);

        // ---- Backward -------------------------------------------------------
        // dW2 (C x H) = dZ2 (C x N) * A1^T (N x H)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, C, H, N,
                                  &one, dZ2, C, A1, H, &zero, dW2, C));
        // db2 (C) = dZ2 * ones(N)
        CUBLAS_CHECK(cublasSgemv(handle, CUBLAS_OP_N, C, N, &one, dZ2, C, ones, 1, &zero, db2, 1));
        // dA1 (H x N) = W2^T (H x C) * dZ2 (C x N)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, H, N, C,
                                  &one, W2, C, dZ2, C, &zero, dA1, H));
        relu_backward<<<blocks_for(H * N), 256>>>(dZ1, dA1, Z1, H * N);
        // dW1 (H x D) = dZ1 (H x N) * X^T (N x D)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, H, D, N,
                                  &one, dZ1, H, X, D, &zero, dW1, H));
        // db1 (H) = dZ1 * ones(N)
        CUBLAS_CHECK(cublasSgemv(handle, CUBLAS_OP_N, H, N, &one, dZ1, H, ones, 1, &zero, db1, 1));

        // ---- Update ---------------------------------------------------------
        sgd_update<<<blocks_for(H * D), 256>>>(W1, dW1, lr, reg, H * D);
        sgd_update<<<blocks_for(H), 256>>>(b1, db1, lr, 0.f, H);
        sgd_update<<<blocks_for(C * H), 256>>>(W2, dW2, lr, reg, C * H);
        sgd_update<<<blocks_for(C), 256>>>(b2, db2, lr, 0.f, C);

        if (it % 1000 == 0 || it == ITERS - 1) {
            float total_loss = 0.f;
            CUBLAS_CHECK(cublasSasum(handle, N, losses, 1, &total_loss));
            CUDA_CHECK(cudaMemset(correct, 0, sizeof(int)));
            count_correct<<<blocks_for(N), 256>>>(correct, P, labels, C, N);
            int correct_h = 0;
            CUDA_CHECK(cudaMemcpy(&correct_h, correct, sizeof(int), cudaMemcpyDeviceToHost));
            printf("iter %5d | loss %.4f | train acc %.1f%%\n",
                   it, total_loss / N, 100.0 * correct_h / N);
        }
    }

    // ---- ASCII visualization of the learned decision boundary -----------
    const int GRID = 60;
    const float lo = -1.1f, hi = 1.1f;
    std::vector<float> grid_h((size_t)D * GRID * GRID);
    for (int row = 0; row < GRID; ++row) {
        float yv = hi - row * (hi - lo) / (GRID - 1);
        for (int col = 0; col < GRID; ++col) {
            float xv = lo + col * (hi - lo) / (GRID - 1);
            int idx = row * GRID + col;
            grid_h[idx * D + 0] = xv;
            grid_h[idx * D + 1] = yv;
        }
    }
    const int M = GRID * GRID;
    float *Xg, *Z1g, *A1g, *Z2g, *Pg;
    int* predsg;
    CUDA_CHECK(cudaMalloc(&Xg, sizeof(float) * D * M));
    CUDA_CHECK(cudaMalloc(&Z1g, sizeof(float) * H * M));
    CUDA_CHECK(cudaMalloc(&A1g, sizeof(float) * H * M));
    CUDA_CHECK(cudaMalloc(&Z2g, sizeof(float) * C * M));
    CUDA_CHECK(cudaMalloc(&Pg, sizeof(float) * C * M));
    CUDA_CHECK(cudaMalloc(&predsg, sizeof(int) * M));
    CUDA_CHECK(cudaMemcpy(Xg, grid_h.data(), sizeof(float) * D * M, cudaMemcpyHostToDevice));

    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, H, M, D, &one, W1, H, Xg, D, &zero, Z1g, H));
    add_bias<<<blocks_for(H * M), 256>>>(Z1g, b1, H, H * M);
    relu_forward<<<blocks_for(H * M), 256>>>(A1g, Z1g, H * M);
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, C, M, H, &one, W2, C, A1g, H, &zero, Z2g, C));
    add_bias<<<blocks_for(C * M), 256>>>(Z2g, b2, C, C * M);
    softmax_forward<<<blocks_for(M), 256>>>(Pg, Z2g, C, M);
    argmax_class<<<blocks_for(M), 256>>>(predsg, Pg, C, M);

    std::vector<int> preds_h(M);
    CUDA_CHECK(cudaMemcpy(preds_h.data(), predsg, sizeof(int) * M, cudaMemcpyDeviceToHost));

    const char symbols[] = {'.', 'o', '#'};
    printf("\nLearned decision regions (x in [-1.1, 1.1], y in [-1.1, 1.1] top to bottom):\n");
    for (int row = 0; row < GRID; ++row) {
        for (int col = 0; col < GRID; ++col) {
            putchar(symbols[preds_h[row * GRID + col] % 3]);
        }
        putchar('\n');
    }

    // ---- Cleanup ------------------------------------------------------------
    cudaFree(X); cudaFree(Z1); cudaFree(A1); cudaFree(Z2); cudaFree(P);
    cudaFree(dA1); cudaFree(dZ1); cudaFree(dZ2); cudaFree(losses); cudaFree(ones);
    cudaFree(labels); cudaFree(correct);
    cudaFree(W1); cudaFree(b1); cudaFree(W2); cudaFree(b2);
    cudaFree(dW1); cudaFree(db1); cudaFree(dW2); cudaFree(db2);
    cudaFree(Xg); cudaFree(Z1g); cudaFree(A1g); cudaFree(Z2g); cudaFree(Pg); cudaFree(predsg);
    cublasDestroy(handle);
    return 0;
}