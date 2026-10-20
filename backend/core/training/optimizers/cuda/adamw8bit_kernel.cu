/*
 * AdamW 8-bit Blockwise Quantization CUDA Kernels
 *
 * Ported from bitsandbytes (MIT License)
 * https://github.com/TimDettmers/bitsandbytes
 *
 * Modified for Ring Buffer compatibility:
 * - Supports CPU-allocated tensors (optimizer states)
 * - Maintains exact bitsandbytes quantization algorithm
 * - Uses dynamic quantization map and CUB BlockReduce
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cub/cub.cuh>
#include <stdint.h>
#include <stdio.h>
#include <type_traits>

// CUDA 13 (CCCL) removed cub::Max; provide a version-independent max functor.
namespace {
struct CubMaxOp {
    __host__ __device__ __forceinline__
    float operator()(const float &a, const float &b) const { return a > b ? a : b; }
};
}  // namespace

// Quantization block size (must match bitsandbytes)
#define QUANTIZATION_BLOCKSIZE 256
#define THREADS_PER_BLOCK 256

// ============================================================
// Dynamic Quantization Maps (Device Constants)
// ============================================================

// Signed map for exp_avg (momentum): [-1.0, 1.0]
__device__ __constant__ float d_qmap_signed[256];

// Unsigned map for exp_avg_sq (variance): [0.0, 1.0]
__device__ __constant__ float d_qmap_unsigned[256];


// ============================================================
// Quantization/Dequantization (from bitsandbytes)
// ============================================================

/*
 * Quantize a normalized value [-1, 1] or [0, 1] to uint8 index.
 * Uses binary search in quantization map.
 *
 * Ported from bitsandbytes quantize_2D()
 */
__device__ inline uint8_t quantize_value(float value, const float* qmap) {
    // Binary search for closest quantization level
    int left = 0;
    int right = 255;

    while (left < right - 1) {
        int mid = (left + right) / 2;
        if (value < qmap[mid]) {
            right = mid;
        } else {
            left = mid;
        }
    }

    // Check both neighbors for closest match
    float dist_left = fabsf(value - qmap[left]);
    float dist_right = fabsf(value - qmap[right]);

    return (dist_left < dist_right) ? (uint8_t)left : (uint8_t)right;
}

/*
 * Dequantize uint8 code to float value.
 */
__device__ inline float dequantize_value(uint8_t code, const float* qmap, float absmax) {
    return qmap[code] * absmax;
}


// ============================================================
// AdamW 8-bit Update Kernel
// ============================================================

template<typename T>
__global__ void adamw_8bit_update_kernel(
    T* __restrict__ param,                  // [numel] Parameters (FP32/FP16/BF16, GPU)
    const T* __restrict__ grad,             // [numel] Gradients (same dtype as param, GPU)
    uint8_t* __restrict__ state1,           // [numel] exp_avg quantized (UINT8, GPU)
    uint8_t* __restrict__ state2,           // [numel] exp_avg_sq quantized (UINT8, GPU)
    float* __restrict__ absmax1,            // [num_blocks] exp_avg absmax (FP32, GPU)
    float* __restrict__ absmax2,            // [num_blocks] exp_avg_sq absmax (FP32, GPU)
    const float beta1,                      // AdamW beta1 (0.9)
    const float beta2,                      // AdamW beta2 (0.999)
    const float eps,                        // AdamW epsilon (1e-8)
    const float lr,                         // Learning rate
    const float weight_decay,               // Weight decay (0.01)
    const float gnorm_scale,                // Gradient norm scaling (1.0 if no clipping)
    const int step,                         // Current step (for bias correction)
    const bool cautious,                    // Cautious optimizer mode
    const int numel                         // Total number of elements
) {
    // Thread and block indices
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int local_tid = threadIdx.x;

    // Quantization block index (256 elements per quantization block)
    const int qblock_id = tid / QUANTIZATION_BLOCKSIZE;

    // Padded lanes must participate in every block reduction.
    const bool active = tid < numel;

    // ============================================================
    // Step 1: Dequantize optimizer states
    // ============================================================

    float current_absmax1 = absmax1[qblock_id];
    float current_absmax2 = absmax2[qblock_id];

    uint8_t q1 = active ? state1[tid] : 0;
    uint8_t q2 = active ? state2[tid] : 0;

    float exp_avg = active ? dequantize_value(q1, d_qmap_signed, current_absmax1) : 0.0f;
    float exp_avg_sq = active ? dequantize_value(q2, d_qmap_unsigned, current_absmax2) : 0.0f;

    // ============================================================
    // Step 2: Update momentum (FP32 for numerical stability)
    // ============================================================

    // Convert gradient to FP32 (handles FP32/FP16/BF16)
    float g;
    if constexpr (std::is_same<T, float>::value) {
        g = active ? grad[tid] * gnorm_scale : 0.0f;
    } else if constexpr (std::is_same<T, __half>::value) {
        g = active ? __half2float(grad[tid]) * gnorm_scale : 0.0f;
    } else if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        g = active ? __bfloat162float(grad[tid]) * gnorm_scale : 0.0f;
    }

    exp_avg = beta1 * exp_avg + (1.0f - beta1) * g;
    exp_avg_sq = beta2 * exp_avg_sq + (1.0f - beta2) * (g * g);

    // ============================================================
    // Step 2.5: Cautious masking (if enabled)
    // ============================================================
    // Mask out updates where momentum and gradient disagree in sign
    // Based on: https://arxiv.org/abs/2411.16085

    float masked_exp_avg = exp_avg;
    float mask_val = active ? 1.0f : 0.0f;
    if (cautious) {
        // Check sign alignment: exp_avg * g > 0 means same direction
        mask_val = (exp_avg * g > 0.0f) ? 1.0f : 0.0f;
    }

    // ============================================================
    // Step 3: Compute block-level absmax and mask mean using CUB BlockReduce
    // ============================================================

    // Each quantization block (256 elements) is processed by one CUDA block
    // This ensures no race conditions

    typedef cub::BlockReduce<float, THREADS_PER_BLOCK> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    __shared__ float shared_mask_mean;

    float local_absmax1 = fabsf(exp_avg);
    float local_absmax2 = fabsf(exp_avg_sq);

    // Cautious: Compute block-level mask mean for normalization
    if (cautious) {
        float block_mask_sum = BlockReduce(temp_storage).Sum(mask_val);
        __syncthreads();

        if (local_tid == 0) {
            // Mean of mask values in this block, clamped to avoid division by zero (eps in paper)
            const int valid = min(THREADS_PER_BLOCK, numel - blockIdx.x * blockDim.x);
            shared_mask_mean = fmaxf(block_mask_sum / valid, 1e-3f);
        }
        __syncthreads();

        // Normalize the update within this quantization block, including a short tail.
        masked_exp_avg = exp_avg * mask_val / shared_mask_mean;
    }

    // Block-level reduction for exp_avg (NO ATOMIC OPERATIONS!)
    // Stored moments remain unmasked; caution changes only the parameter update.
    float block_absmax1 = BlockReduce(temp_storage).Reduce(fabsf(exp_avg), CubMaxOp{});
    __syncthreads();

    // Block-level reduction for exp_avg_sq (reuse temp_storage after syncthreads)
    float block_absmax2 = BlockReduce(temp_storage).Reduce(local_absmax2, CubMaxOp{});
    __syncthreads();

    // Only first thread in block writes absmax (NO RACE CONDITION!)
    if (local_tid == 0) {
        // Clamp to avoid division by zero
        absmax1[qblock_id] = fmaxf(block_absmax1, 1e-12f);
        absmax2[qblock_id] = fmaxf(block_absmax2, 1e-12f);
    }
    __syncthreads();

    // ============================================================
    // Step 4: Quantize with updated absmax
    // ============================================================

    if (!active) return;

    float new_absmax1 = absmax1[qblock_id];
    float new_absmax2 = absmax2[qblock_id];

    // Normalize to [-1, 1] / [0, 1]
    float normalized1 = exp_avg / new_absmax1;
    float normalized2 = exp_avg_sq / new_absmax2;

    // Clamp to valid range
    normalized1 = fmaxf(-1.0f, fminf(1.0f, normalized1));
    normalized2 = fmaxf(0.0f, fminf(1.0f, normalized2));

    // Quantize using dynamic map
    state1[tid] = quantize_value(normalized1, d_qmap_signed);
    state2[tid] = quantize_value(normalized2, d_qmap_unsigned);

    // ============================================================
    // Step 5: Bias correction (AdamW)
    // ============================================================

    float bias_correction1 = 1.0f - powf(beta1, (float)step);
    float bias_correction2 = sqrtf(1.0f - powf(beta2, (float)step));

    // Apply bias correction to (masked) momentum
    float corrected_exp_avg = masked_exp_avg / bias_correction1;
    float corrected_exp_avg_sq_sqrt = sqrtf(exp_avg_sq) / bias_correction2;

    // ============================================================
    // Step 6: Update parameter (AdamW with decoupled weight decay)
    // ============================================================

    float denom = corrected_exp_avg_sq_sqrt + eps;

    // Compute update from the separate cautious direction.
    float update = corrected_exp_avg / denom;

    // Convert parameter to FP32 (handles FP32/FP16/BF16)
    float param_val;
    if constexpr (std::is_same<T, float>::value) {
        param_val = param[tid];
    } else if constexpr (std::is_same<T, __half>::value) {
        param_val = __half2float(param[tid]);
    } else if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        param_val = __bfloat162float(param[tid]);
    }

    // Decoupled weight decay (applied to parameter directly)
    if (weight_decay > 0.0f) {
        param_val = param_val * (1.0f - lr * weight_decay);
    }

    // Apply AdamW update
    param_val = param_val - lr * update;

    // Convert back to original dtype
    if constexpr (std::is_same<T, float>::value) {
        param[tid] = param_val;
    } else if constexpr (std::is_same<T, __half>::value) {
        param[tid] = __float2half(param_val);
    } else if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        param[tid] = __float2bfloat16(param_val);
    }
}


// ============================================================
// Host Functions (C++ Callable)
// ============================================================

extern "C" {

// FP32 version
void adamw_8bit_update_fp32(
    float* param,
    const float* grad,
    uint8_t* state1,
    uint8_t* state2,
    float* absmax1,
    float* absmax2,
    float beta1,
    float beta2,
    float eps,
    float lr,
    float weight_decay,
    float gnorm_scale,
    int step,
    bool cautious,
    int numel,
    cudaStream_t stream
) {
    // Launch with QUANTIZATION_BLOCKSIZE threads per block
    // This ensures each quantization block is processed by one CUDA block
    int num_cuda_blocks = (numel + QUANTIZATION_BLOCKSIZE - 1) / QUANTIZATION_BLOCKSIZE;

    adamw_8bit_update_kernel<float><<<num_cuda_blocks, THREADS_PER_BLOCK, 0, stream>>>(
        param, grad, state1, state2, absmax1, absmax2,
        beta1, beta2, eps, lr, weight_decay, gnorm_scale, step, cautious, numel
    );
}

// FP16 version
void adamw_8bit_update_fp16(
    __half* param,
    const __half* grad,
    uint8_t* state1,
    uint8_t* state2,
    float* absmax1,
    float* absmax2,
    float beta1,
    float beta2,
    float eps,
    float lr,
    float weight_decay,
    float gnorm_scale,
    int step,
    bool cautious,
    int numel,
    cudaStream_t stream
) {
    int num_cuda_blocks = (numel + QUANTIZATION_BLOCKSIZE - 1) / QUANTIZATION_BLOCKSIZE;

    adamw_8bit_update_kernel<__half><<<num_cuda_blocks, THREADS_PER_BLOCK, 0, stream>>>(
        param, grad, state1, state2, absmax1, absmax2,
        beta1, beta2, eps, lr, weight_decay, gnorm_scale, step, cautious, numel
    );
}

// BF16 version
void adamw_8bit_update_bf16(
    __nv_bfloat16* param,
    const __nv_bfloat16* grad,
    uint8_t* state1,
    uint8_t* state2,
    float* absmax1,
    float* absmax2,
    float beta1,
    float beta2,
    float eps,
    float lr,
    float weight_decay,
    float gnorm_scale,
    int step,
    bool cautious,
    int numel,
    cudaStream_t stream
) {
    int num_cuda_blocks = (numel + QUANTIZATION_BLOCKSIZE - 1) / QUANTIZATION_BLOCKSIZE;

    adamw_8bit_update_kernel<__nv_bfloat16><<<num_cuda_blocks, THREADS_PER_BLOCK, 0, stream>>>(
        param, grad, state1, state2, absmax1, absmax2,
        beta1, beta2, eps, lr, weight_decay, gnorm_scale, step, cautious, numel
    );
}

// Initialize quantization maps on device
void init_quantization_maps(const float* host_qmap_signed, const float* host_qmap_unsigned) {
    cudaMemcpyToSymbol(d_qmap_signed, host_qmap_signed, 256 * sizeof(float));
    cudaMemcpyToSymbol(d_qmap_unsigned, host_qmap_unsigned, 256 * sizeof(float));
}

}  // extern "C"
