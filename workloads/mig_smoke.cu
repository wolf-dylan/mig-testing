#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <csignal>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/prctl.h>
#include <unistd.h>

#define CUDA_OK(call) do { cudaError_t s_ = (call); if (s_ != cudaSuccess) \
    throw std::runtime_error(cudaGetErrorString(s_)); } while (0)
#define CUBLAS_OK(call) do { cublasStatus_t s_ = (call); if (s_ != CUBLAS_STATUS_SUCCESS) \
    throw std::runtime_error("cuBLAS error " + std::to_string(static_cast<int>(s_))); } while (0)

struct Options { double duration = 0; int matrix = 0; std::string output; };

static std::string value(int &i, int argc, char **argv) {
    if (++i >= argc) throw std::runtime_error("missing argument value");
    return argv[i];
}

static Options parse(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--duration") o.duration = std::stod(value(i, argc, argv));
        else if (key == "--matrix-size") o.matrix = std::stoi(value(i, argc, argv));
        else if (key == "--output") o.output = value(i, argc, argv);
        else throw std::runtime_error("unknown argument: " + key);
    }
    if (o.duration < 1 || o.duration > 120 || o.matrix < 256 || o.matrix > 4096 || o.output.empty())
        throw std::runtime_error("duration must be 1..120 seconds and matrix size 256..4096");
    return o;
}

__global__ void initialize_half(__half *data, size_t count, int seed) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) data[i] = __float2half(static_cast<float>((i * 13 + seed) % 97) / 97.0f - 0.5f);
}

static void quote(std::ostream &out, const std::string &text) {
    out << '"';
    for (char c : text) { if (c == '"' || c == '\\') out << '\\'; out << c; }
    out << '"';
}

int main(int argc, char **argv) {
    __half *a = nullptr, *b = nullptr;
    float *c = nullptr;
    cublasHandle_t handle = nullptr;
    try {
        pid_t parent = getppid();
        if (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0 || getppid() != parent)
            throw std::runtime_error("could not establish controller parent-death guard");
        Options options = parse(argc, argv);
        int count = 0;
        CUDA_OK(cudaGetDeviceCount(&count));
        if (count != 1) throw std::runtime_error("MIG isolation failure: expected exactly one visible CUDA device");
        CUDA_OK(cudaSetDevice(0));
        cudaDeviceProp prop{};
        CUDA_OK(cudaGetDeviceProperties(&prop, 0));
        size_t free_bytes = 0, total_bytes = 0;
        CUDA_OK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (free_bytes < 512ULL * 1024 * 1024)
            throw std::runtime_error("less than 512 MiB free in MIG instance");

        size_t elements = static_cast<size_t>(options.matrix) * options.matrix;
        CUDA_OK(cudaMalloc(&a, elements * sizeof(__half)));
        CUDA_OK(cudaMalloc(&b, elements * sizeof(__half)));
        CUDA_OK(cudaMalloc(&c, elements * sizeof(float)));
        int blocks = static_cast<int>((elements + 255) / 256);
        initialize_half<<<blocks, 256>>>(a, elements, 3);
        initialize_half<<<blocks, 256>>>(b, elements, 7);
        CUDA_OK(cudaGetLastError());
        CUBLAS_OK(cublasCreate(&handle));
        const float alpha = 1.0f, beta = 0.0f;
        auto gemm = [&]() {
            CUBLAS_OK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                options.matrix, options.matrix, options.matrix, &alpha,
                a, CUDA_R_16F, options.matrix, b, CUDA_R_16F, options.matrix,
                &beta, c, CUDA_R_32F, options.matrix, CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        };
        for (int i = 0; i < 3; ++i) gemm();
        CUDA_OK(cudaDeviceSynchronize());
        auto start = std::chrono::steady_clock::now();
        size_t iterations = 0;
        double elapsed = 0;
        float check = 0;
        do {
            gemm(); ++iterations;
            if (iterations % 20 == 0) {
                CUDA_OK(cudaMemcpy(&check, c, sizeof(float), cudaMemcpyDeviceToHost));
                if (!std::isfinite(check)) throw std::runtime_error("non-finite GEMM result");
            }
            elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        } while (elapsed < options.duration);
        CUDA_OK(cudaDeviceSynchronize());
        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        CUDA_OK(cudaMemcpy(&check, c, sizeof(float), cudaMemcpyDeviceToHost));
        if (!std::isfinite(check)) throw std::runtime_error("non-finite final result");
        double ops = static_cast<double>(iterations) * 2.0 * options.matrix * options.matrix * options.matrix;

        std::ofstream out(options.output);
        if (!out) throw std::runtime_error("cannot open result file");
        out << std::setprecision(10) << "{\n  \"device_name\": "; quote(out, prop.name);
        out << ",\n  \"visible_device_count\": " << count
            << ",\n  \"total_memory_bytes\": " << total_bytes
            << ",\n  \"free_memory_before_bytes\": " << free_bytes
            << ",\n  \"matrix_size\": " << options.matrix
            << ",\n  \"iterations\": " << iterations
            << ",\n  \"elapsed_seconds\": " << elapsed
            << ",\n  \"tflops\": " << ops / elapsed / 1e12
            << ",\n  \"checksum\": " << check << ",\n  \"finite\": true\n}\n";
        cudaFree(c); cudaFree(b); cudaFree(a); cublasDestroy(handle);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "MIG workload error: " << error.what() << '\n';
        if (c) cudaFree(c); if (b) cudaFree(b); if (a) cudaFree(a);
        if (handle) cublasDestroy(handle);
        return 2;
    }
}
