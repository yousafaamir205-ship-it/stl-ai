# quantization_ops

Header-only C++17 tensor quantization utilities providing symmetric INT8 quantization, asymmetric affine INT8 quantization (`scale` + `zero_point`), 2-per-byte packed INT4 weight quantization, and quantized INT8 matrix multiplication with INT32 accumulation.

## Features

- Symmetric INT8 quantization and dequantization (`[-127, 127]`)
- Asymmetric affine INT8 quantization and dequantization (`[-128, 127]` with `zero_point` preserving `0.0f`)
- Packed INT4 (`[-7, 7]` stored as 4-bit nibbles, 2 weights per `uint8_t`) quantization and dequantization
- Quantized INT8 `matmul_i8_i32` with zero-point subtraction and `matmul_quantized_i8` rescaled output
- Mean squared quantization error helper `quantization_mse`

## Requirements

- C++17 compatible compiler
- Standard Template Library only

## How to Include

```cpp
#include "quantization_ops.hpp"
```

All symbols live in `namespace ai::quantization_ops`.

## API Reference

### Structs
- `struct AffineParams { float scale; std::int32_t zero_point; }`
- `struct QuantizedTensorI8 { std::vector<std::int8_t> data; float scale; std::int32_t zero_point; bool symmetric; }`
- `struct PackedTensorI4 { std::vector<std::uint8_t> packed_data; std::size_t num_elements; float scale; }`

### Functions
- `float compute_symmetric_scale_i8(const std::vector<float>& input)`
- `QuantizedTensorI8 quantize_symmetric_i8(const std::vector<float>& input)`
- `std::vector<float> dequantize_symmetric_i8(const QuantizedTensorI8& q)`
- `AffineParams compute_affine_params_i8(const std::vector<float>& input)`
- `QuantizedTensorI8 quantize_asymmetric_i8(const std::vector<float>& input)`
- `std::vector<float> dequantize_asymmetric_i8(const QuantizedTensorI8& q)`
- `std::vector<float> dequantize_i8(const QuantizedTensorI8& q)`
- `PackedTensorI4 quantize_packed_i4(const std::vector<float>& weights)`
- `std::vector<float> dequantize_packed_i4(const PackedTensorI4& q)`
- `std::vector<std::int32_t> matmul_i8_i32(const std::int8_t* a, const std::int8_t* b, std::size_t m, std::size_t k, std::size_t n, std::int32_t zp_a = 0, std::int32_t zp_b = 0)`
- `std::vector<float> matmul_quantized_i8(const QuantizedTensorI8& a, const QuantizedTensorI8& b, std::size_t m, std::size_t k, std::size_t n)`
- `float quantization_mse(const std::vector<float>& original, const std::vector<float>& reconstructed)`

## Example

```cpp
#include <iostream>
#include <vector>
#include "quantization_ops.hpp"

int main() {
    std::vector<float> a_fp = {1.0f, -2.0f, 0.5f, 3.0f, -1.5f, 2.0f};
    std::vector<float> b_fp = {0.5f, 1.5f, -1.0f, 2.0f, 0.25f, -0.5f};

    auto qa = ai::quantization_ops::quantize_asymmetric_i8(a_fp);
    auto qb = ai::quantization_ops::quantize_symmetric_i8(b_fp);

    auto deq_a = ai::quantization_ops::dequantize_i8(qa);
    std::cout << "Asymmetric INT8 MSE: "
              << ai::quantization_ops::quantization_mse(a_fp, deq_a) << "\n";

    auto c_fp = ai::quantization_ops::matmul_quantized_i8(qa, qb, 2, 3, 2);
    std::cout << "Quantized matmul C[0,0]=" << c_fp[0]
              << ", C[1,1]=" << c_fp[3] << "\n";

    auto q4 = ai::quantization_ops::quantize_packed_i4(a_fp);
    auto deq_4 = ai::quantization_ops::dequantize_packed_i4(q4);
    std::cout << "Packed INT4 bytes: " << q4.packed_data.size()
              << ", MSE: " << ai::quantization_ops::quantization_mse(a_fp, deq_4) << "\n";
    return 0;
}
```
