# Attention Mechanism Library (`attention_mechanism`)

A header-only C++17 library providing Scaled Dot-Product Attention (with causal and key-padding masks), Multi-Head Attention, Sinusoidal Positional Encoding, and Rotary Position Embedding (RoPE).

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "attention_mechanism/attention_mechanism.hpp"
```

## API Reference

Namespace: `ai::attention_mechanism`

- `ScaledDotProductAttention::forward(q, k, v, seq_q, seq_k, d_k, d_v, causal_mask = false, key_padding_mask = {})` -> `AttentionOutput { context, weights }`
- `MultiHeadAttention(d_model, num_heads, seed = 42)` -> `forward(query, key, value, seq_q, seq_k, causal_mask = false, key_padding_mask = {})`
- `PositionalEncoding::sinusoidal(seq_len, d_model)`
- `PositionalEncoding::apply_rope(vec, position, base = 10000.0)`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "attention_mechanism/attention_mechanism.hpp"

int main() {
    using namespace ai::attention_mechanism;
    MultiHeadAttention mha(8, 2);
    std::vector<double> x(3 * 8, 0.5);
    auto pe = PositionalEncoding::sinusoidal(3, 8);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += pe[i];

    auto out = mha.forward(x, x, x, 3, 3, true);
    std::cout << "Output size: " << out.size() << ", first value: " << out[0] << "\n";
    return 0;
}
```
