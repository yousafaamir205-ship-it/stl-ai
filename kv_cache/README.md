# kv_cache

Header-only C++17 multi-layer Transformer Key-Value (KV) cache library managing contiguous per-layer, per-head `K` and `V` buffers with layout `[num_layers][num_heads][seq_len][head_dim]`.

## Features

- Contiguous per-head sequence storage `[seq_len][head_dim]` for cache-friendly attention reads
- Single-token and multi-token batch appends per layer
- Sequence rollback (global or per-layer) for speculative decoding and beam/branch pruning
- Layer-wise or full cache clearing
- Exact allocated and active byte tracking
- Bounds and shape validation via standard exceptions

## Requirements

- C++17 compatible compiler (`g++`, `clang++`, or `MSVC`)
- Standard Template Library only (no external dependencies)

## How to Include

Copy `kv_cache.hpp` into your include path and include it directly:

```cpp
#include "kv_cache.hpp"
```

All symbols live in `namespace ai::kv_cache`.

## API Reference

### `struct KVCacheConfig`
- `std::size_t num_layers` (default `1`)
- `std::size_t num_heads` (default `1`)
- `std::size_t max_seq_len` (default `512`)
- `std::size_t head_dim` (default `64`)

### `class KVCache`
- `explicit KVCache(const KVCacheConfig& config)`
- `KVCache(std::size_t num_layers, std::size_t num_heads, std::size_t max_seq_len, std::size_t head_dim)`: Constructs the KV cache. Throws `std::invalid_argument` if any dimension is `0`.
- `void append(std::size_t layer, const std::vector<float>& k, const std::vector<float>& v)`: Appends one or more tokens to `layer`. Input layout is `[num_tokens][num_heads][head_dim]` flattened. Throws `std::invalid_argument` on mismatched or invalid sizes and `std::out_of_range` on layer/capacity overflow.
- `void append_raw(std::size_t layer, const float* k, const float* v, std::size_t num_tokens)`: Raw pointer overload for appending `num_tokens`.
- `std::vector<float> get_k(std::size_t layer) const`: Returns cached keys for `layer` in `[num_heads][seq_len][head_dim]` layout.
- `std::vector<float> get_v(std::size_t layer) const`: Returns cached values for `layer` in `[num_heads][seq_len][head_dim]` layout.
- `std::vector<float> get_k(std::size_t layer, std::size_t head) const`: Returns cached keys for `(layer, head)` in `[seq_len][head_dim]` layout.
- `std::vector<float> get_v(std::size_t layer, std::size_t head) const`: Returns cached values for `(layer, head)` in `[seq_len][head_dim]` layout.
- `const float* k_head_ptr(std::size_t layer, std::size_t head) const`: Direct pointer to the start of `(layer, head)` key sequence buffer.
- `const float* v_head_ptr(std::size_t layer, std::size_t head) const`: Direct pointer to the start of `(layer, head)` value sequence buffer.
- `void rollback(std::size_t new_len)`: Rolls back all layers to sequence length `new_len` and zeroes truncated tail entries.
- `void rollback(std::size_t layer, std::size_t new_len)`: Rolls back a specific layer to `new_len`.
- `void clear()`: Clears all layers and resets sequence lengths to `0`.
- `void clear(std::size_t layer)`: Clears a single layer and resets its sequence length to `0`.
- `std::size_t seq_len(std::size_t layer = 0) const`: Returns the current sequence length for `layer`.
- `std::size_t num_layers() const noexcept`
- `std::size_t num_heads() const noexcept`
- `std::size_t max_seq_len() const noexcept`
- `std::size_t head_dim() const noexcept`
- `std::size_t memory_bytes() const noexcept`: Total allocated memory in bytes.
- `std::size_t active_memory_bytes() const noexcept`: Memory in bytes currently occupied by valid tokens.

## Example

```cpp
#include <iostream>
#include <vector>
#include "kv_cache.hpp"

int main() {
    ai::kv_cache::KVCache cache(2, 4, 16, 8);

    std::vector<float> k_tok1(4 * 8, 1.0f);
    std::vector<float> v_tok1(4 * 8, 2.0f);
    std::vector<float> k_tok2(4 * 8, 3.0f);
    std::vector<float> v_tok2(4 * 8, 4.0f);

    cache.append(0, k_tok1, v_tok1);
    cache.append(0, k_tok2, v_tok2);
    cache.append(1, k_tok1, v_tok1);
    cache.append(1, k_tok2, v_tok2);

    std::cout << "Layer 0 seq_len: " << cache.seq_len(0) << "\n";
    std::cout << "Allocated bytes: " << cache.memory_bytes() << "\n";
    std::cout << "Active bytes: " << cache.active_memory_bytes() << "\n";

    auto k0 = cache.get_k(0, 0);
    std::cout << "Head 0 first element: " << k0[0] << ", second token first: " << k0[8] << "\n";

    cache.rollback(1);
    std::cout << "After rollback seq_len: " << cache.seq_len(0) << "\n";

    cache.clear();
    std::cout << "After clear seq_len: " << cache.seq_len(0) << "\n";
    return 0;
}
```
