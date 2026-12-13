#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ai::quantization_ops {

struct AffineParams {
    float scale = 1.0f;
    std::int32_t zero_point = 0;
};

struct QuantizedTensorI8 {
    std::vector<std::int8_t> data;
    float scale = 1.0f;
    std::int32_t zero_point = 0;
    bool symmetric = true;
};

struct PackedTensorI4 {
    std::vector<std::uint8_t> packed_data;
    std::size_t num_elements = 0;
    float scale = 1.0f;
};

inline void validate_float_tensor(const std::vector<float>& input) {
    if (input.empty()) {
        throw std::invalid_argument("Input tensor must not be empty");
    }
    for (float x : input) {
        if (!std::isfinite(x)) {
            throw std::invalid_argument("Input tensor contains non-finite values");
        }
    }
}

inline std::int32_t clamp_i32(std::int32_t v, std::int32_t lo, std::int32_t hi) noexcept {
    return std::max(lo, std::min(hi, v));
}

inline float compute_symmetric_scale_i8(const std::vector<float>& input) {
    validate_float_tensor(input);
    float max_abs = 0.0f;
    for (float x : input) {
        max_abs = std::max(max_abs, std::fabs(x));
    }
    if (max_abs == 0.0f) {
        return 1.0f;
    }
    return max_abs / 127.0f;
}

inline QuantizedTensorI8 quantize_symmetric_i8(const std::vector<float>& input) {
    const float scale = compute_symmetric_scale_i8(input);
    const float inv_scale = 1.0f / scale;
    QuantizedTensorI8 out;
    out.scale = scale;
    out.zero_point = 0;
    out.symmetric = true;
    out.data.resize(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        const std::int32_t q = static_cast<std::int32_t>(std::llround(input[i] * inv_scale));
        out.data[i] = static_cast<std::int8_t>(clamp_i32(q, -127, 127));
    }
    return out;
}

inline std::vector<float> dequantize_symmetric_i8(const QuantizedTensorI8& q) {
    if (q.data.empty()) {
        throw std::invalid_argument("Quantized tensor is empty");
    }
    if (!std::isfinite(q.scale) || q.scale <= 0.0f) {
        throw std::invalid_argument("Quantized tensor scale must be positive");
    }
    std::vector<float> out(q.data.size());
    for (std::size_t i = 0; i < q.data.size(); ++i) {
        out[i] = static_cast<float>(q.data[i]) * q.scale;
    }
    return out;
}

inline AffineParams compute_affine_params_i8(const std::vector<float>& input) {
    validate_float_tensor(input);
    auto minmax = std::minmax_element(input.begin(), input.end());
    const float min_val = std::min(0.0f, *minmax.first);
    const float max_val = std::max(0.0f, *minmax.second);
    const double range = static_cast<double>(max_val) - static_cast<double>(min_val);
    if (range <= 1e-12) {
        return {1.0f, 0};
    }
    const double scale = range / 255.0;
    const double zp_real = -128.0 - static_cast<double>(min_val) / scale;
    const std::int32_t zp = clamp_i32(static_cast<std::int32_t>(std::llround(zp_real)), -128, 127);
    return {static_cast<float>(scale), zp};
}

inline QuantizedTensorI8 quantize_asymmetric_i8(const std::vector<float>& input) {
    const AffineParams params = compute_affine_params_i8(input);
    const float inv_scale = 1.0f / params.scale;
    QuantizedTensorI8 out;
    out.scale = params.scale;
    out.zero_point = params.zero_point;
    out.symmetric = false;
    out.data.resize(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        const std::int32_t q =
            static_cast<std::int32_t>(std::llround(input[i] * inv_scale)) + params.zero_point;
        out.data[i] = static_cast<std::int8_t>(clamp_i32(q, -128, 127));
    }
    return out;
}

inline std::vector<float> dequantize_asymmetric_i8(const QuantizedTensorI8& q) {
    if (q.data.empty()) {
        throw std::invalid_argument("Quantized tensor is empty");
    }
    if (!std::isfinite(q.scale) || q.scale <= 0.0f) {
        throw std::invalid_argument("Quantized tensor scale must be positive");
    }
    std::vector<float> out(q.data.size());
    for (std::size_t i = 0; i < q.data.size(); ++i) {
        const std::int32_t shifted = static_cast<std::int32_t>(q.data[i]) - q.zero_point;
        out[i] = static_cast<float>(shifted) * q.scale;
    }
    return out;
}

inline std::vector<float> dequantize_i8(const QuantizedTensorI8& q) {
    return q.symmetric ? dequantize_symmetric_i8(q) : dequantize_asymmetric_i8(q);
}

inline PackedTensorI4 quantize_packed_i4(const std::vector<float>& weights) {
    validate_float_tensor(weights);
    float max_abs = 0.0f;
    for (float w : weights) {
        max_abs = std::max(max_abs, std::fabs(w));
    }
    const float scale = (max_abs == 0.0f) ? 1.0f : (max_abs / 7.0f);
    const float inv_scale = 1.0f / scale;

    PackedTensorI4 out;
    out.num_elements = weights.size();
    out.scale = scale;
    out.packed_data.assign((weights.size() + 1) / 2, 0);

    for (std::size_t i = 0; i < weights.size(); ++i) {
        const std::int32_t q = clamp_i32(
            static_cast<std::int32_t>(std::llround(weights[i] * inv_scale)), -7, 7);
        const std::uint8_t nibble = static_cast<std::uint8_t>(q + 8) & 0x0F;
        if ((i & 1U) == 0) {
            out.packed_data[i >> 1] |= nibble;
        } else {
            out.packed_data[i >> 1] |= static_cast<std::uint8_t>(nibble << 4);
        }
    }
    return out;
}

inline std::vector<float> dequantize_packed_i4(const PackedTensorI4& q) {
    if (q.num_elements == 0) {
        throw std::invalid_argument("Packed INT4 tensor is empty");
    }
    if (q.packed_data.size() < (q.num_elements + 1) / 2) {
        throw std::invalid_argument("Packed INT4 buffer is smaller than num_elements requires");
    }
    if (!std::isfinite(q.scale) || q.scale <= 0.0f) {
        throw std::invalid_argument("Packed INT4 scale must be positive");
    }
    std::vector<float> out(q.num_elements);
    for (std::size_t i = 0; i < q.num_elements; ++i) {
        const std::uint8_t byte = q.packed_data[i >> 1];
        const std::uint8_t nibble = ((i & 1U) == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
        const std::int32_t signed_val = static_cast<std::int32_t>(nibble) - 8;
        out[i] = static_cast<float>(signed_val) * q.scale;
    }
    return out;
}

inline std::vector<std::int32_t> matmul_i8_i32(const std::int8_t* a,
                                               const std::int8_t* b,
                                               std::size_t m,
                                               std::size_t k,
                                               std::size_t n,
                                               std::int32_t zp_a = 0,
                                               std::int32_t zp_b = 0) {
    if (a == nullptr || b == nullptr) {
        throw std::invalid_argument("Matrix pointers must not be null");
    }
    if (m == 0 || k == 0 || n == 0) {
        throw std::invalid_argument("Matrix dimensions must be positive");
    }
    std::vector<std::int32_t> c(m * n, 0);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t t = 0; t < k; ++t) {
            const std::int32_t a_val = static_cast<std::int32_t>(a[i * k + t]) - zp_a;
            for (std::size_t j = 0; j < n; ++j) {
                const std::int32_t b_val = static_cast<std::int32_t>(b[t * n + j]) - zp_b;
                c[i * n + j] += a_val * b_val;
            }
        }
    }
    return c;
}

inline std::vector<float> matmul_quantized_i8(const QuantizedTensorI8& a,
                                              const QuantizedTensorI8& b,
                                              std::size_t m,
                                              std::size_t k,
                                              std::size_t n) {
    if (m == 0 || k == 0 || n == 0) {
        throw std::invalid_argument("Matrix dimensions must be positive");
    }
    if (a.data.size() != m * k || b.data.size() != k * n) {
        throw std::invalid_argument("Quantized matrix sizes do not match (m*k, k*n)");
    }
    if (!std::isfinite(a.scale) || a.scale <= 0.0f || !std::isfinite(b.scale) || b.scale <= 0.0f) {
        throw std::invalid_argument("Quantized matrix scales must be positive");
    }
    const std::vector<std::int32_t> acc =
        matmul_i8_i32(a.data.data(), b.data.data(), m, k, n, a.zero_point, b.zero_point);
    const float out_scale = a.scale * b.scale;
    std::vector<float> out(acc.size());
    for (std::size_t i = 0; i < acc.size(); ++i) {
        out[i] = static_cast<float>(acc[i]) * out_scale;
    }
    return out;
}

inline float quantization_mse(const std::vector<float>& original,
                              const std::vector<float>& reconstructed) {
    if (original.empty() || original.size() != reconstructed.size()) {
        throw std::invalid_argument("Tensors must be non-empty and have equal size");
    }
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < original.size(); ++i) {
        const double diff = static_cast<double>(original[i]) - static_cast<double>(reconstructed[i]);
        sum_sq += diff * diff;
    }
    return static_cast<float>(sum_sq / static_cast<double>(original.size()));
}

}
