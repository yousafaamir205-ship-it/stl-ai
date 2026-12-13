# Transformer Block Library (`transformer_block`)

A self-contained C++17 implementation of Pre-LN `TransformerEncoderBlock` and `TransformerDecoderBlock` (including LayerNorm, causal/cross Multi-Head Attention, GELU Feed-Forward Network, and residual connections).

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "transformer_block/transformer_block.hpp"
```

## API Reference

Namespace: `ai::transformer_block`

- `TransformerEncoderBlock(d_model, num_heads, d_ff, seed = 42)`: `forward(x, seq_len, causal = false)`
- `TransformerDecoderBlock(d_model, num_heads, d_ff, seed = 42)`: `forward(x, memory, tgt_len, src_len)`
- Building blocks: `LayerNorm`, `MultiHeadSelfAttention`, `FeedForwardNetwork`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "transformer_block/transformer_block.hpp"

int main() {
    using namespace ai::transformer_block;
    TransformerEncoderBlock encoder(16, 4, 64);
    TransformerDecoderBlock decoder(16, 4, 64);

    std::vector<double> src(4 * 16, 0.2);
    std::vector<double> tgt(3 * 16, 0.1);
    auto memory = encoder.forward(src, 4, false);
    auto decoded = decoder.forward(tgt, memory, 3, 4);

    std::cout << "Decoded size: " << decoded.size() << ", decoded[0]: " << decoded[0] << "\n";
    return 0;
}
```
