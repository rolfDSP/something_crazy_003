# GPU-Accelerated Neural Network Classifier (C++/CUDA)

A minimal but genuinely GPU-accelerated neural network, written in raw
C++/CUDA, that classifies points into 3 categories from the classic
"spiral" toy dataset.

## Why this stack

Your machine is an NVIDIA GB10 (Grace Blackwell, aarch64, compute capability
12.1) with CUDA 13.0 and cuDNN 9 installed, but no PyTorch/LibTorch. Prebuilt
LibTorch binaries don't target aarch64 + Blackwell, so getting a high-level
C++ framework running would mean building PyTorch from source (a very long
build on this exotic platform). Instead this example uses what's already
installed and guaranteed to work well:

- **cuBLAS** — does the heavy lifting (all matrix multiplications for the
  forward and backward passes) as GPU-accelerated GEMM/GEMV calls.
- **Hand-written CUDA kernels** — for everything cuBLAS doesn't do:
  bias broadcast, ReLU (forward/backward), softmax, cross-entropy loss +
  gradient, and the SGD parameter update.

This is "real" GPU-accelerated deep learning, just without a framework
hiding the matrix math — a good base to later swap in cuDNN, CUTLASS, or
a from-source LibTorch build if you want more layer types (convolutions,
attention, etc.) without rewriting the training loop logic.

## Architecture

```
Input (2 features) -> Linear(100) -> ReLU -> Linear(3) -> Softmax
```

A two-layer MLP (one hidden layer) is the simplest architecture that can
solve the spiral task — it's a nonlinearly-separable 3-class dataset, so a
plain linear classifier (no hidden layer) provably cannot separate the
classes. Trained with full-batch gradient descent + L2 weight decay for
10,000 iterations (runs in well under a second on this GPU).

All data (900 2D points), weights, activations, and gradients live in
device memory for the whole run — matrices are stored column-major to
match cuBLAS's native layout, so no transposition tricks are needed.

## Build & run

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j
./build/nn_classifier
```

> **Note:** this machine has two CUDA toolkits installed — an older
> apt-packaged one at `/usr/lib/nvidia-cuda-toolkit` (12.0, earlier in
> `PATH`) and the one you want at `/usr/local/cuda` (13.0). The 12.0 host
> compiler fails on this system's glibc headers, so `CMAKE_CUDA_COMPILER`
> must be pinned explicitly as shown above.

Expected output: training loss/accuracy printed every 1000 iterations
(reaches ~99% train accuracy), followed by an ASCII rendering of the
learned decision boundary.

## Extending this example

- Swap vanilla SGD for Adam (a few more elementwise kernels for the
  moment buffers).
- Add mini-batching for larger datasets.
- Add a convolutional layer via cuDNN (already installed) for image data.
- Once LibTorch/PyTorch is available for this platform, port the same
  architecture to the C++ `torch::nn` API for comparison.# Something crazy 003
