# vector_index

Header-only C++17 in-memory vector similarity search index supporting **Flat** exact nearest-neighbor search (`Cosine`, `L2`, `InnerProduct`) as well as **LSH** (multi-table random hyperplane hashing with Hamming-1 fallback) and **IVF** (k-means centroid-bucketed ANN) approximate search.

## Features

- Distance/similarity metrics: `Cosine` (sorted descending), `InnerProduct` (sorted descending), and `L2` Euclidean distance (sorted ascending)
- `IndexType::Flat`: Exact brute-force search
- `IndexType::LSH`: Multi-table random hyperplane LSH with 1-bit multi-probe fallback
- `IndexType::IVF`: K-means Voronoi cell inverted file index with configurable `nprobe`
- Dynamic `add`, `remove`, `rebuild_index`, and binary `save` / `load`

## Requirements

- C++17 compatible compiler
- Standard Template Library only

## How to Include

```cpp
#include "vector_index.hpp"
```

All symbols live in `namespace ai::vector_index`.

## API Reference

### Enums & Structs
- `enum class Metric : std::uint32_t { Cosine, L2, InnerProduct }`
- `enum class IndexType : std::uint32_t { Flat, LSH, IVF }`
- `struct SearchResult { std::uint64_t id; double score; }`
- `struct IndexConfig { std::size_t dim; Metric metric; IndexType index_type; std::size_t num_buckets; std::size_t num_tables; std::size_t num_bits; std::size_t nprobe; std::size_t ivf_kmeans_iters; std::uint64_t seed; }`

### `class VectorIndex`
- `explicit VectorIndex(const IndexConfig& config)`
- `VectorIndex(std::size_t dim, Metric metric = Metric::Cosine, IndexType index_type = IndexType::Flat)`
- `void add(std::uint64_t id, const std::vector<float>& vec)`
- `bool remove(std::uint64_t id)`
- `void rebuild_index()`
- `std::vector<SearchResult> search(const std::vector<float>& query, std::size_t top_k) const`
- `void save(const std::string& filepath) const`
- `static VectorIndex load(const std::string& filepath)`
- `bool contains(std::uint64_t id) const`
- `void clear()`
- `std::size_t size() const noexcept`, `std::size_t dim() const noexcept`, `Metric metric() const noexcept`, `IndexType index_type() const noexcept`

## Example

```cpp
#include <iostream>
#include <vector>
#include "vector_index.hpp"

int main() {
    ai::vector_index::VectorIndex flat_idx(3, ai::vector_index::Metric::Cosine, ai::vector_index::IndexType::Flat);
    flat_idx.add(10, {1.0f, 0.0f, 0.0f});
    flat_idx.add(20, {0.8f, 0.6f, 0.0f});
    flat_idx.add(30, {0.0f, 1.0f, 0.0f});

    auto hits = flat_idx.search({0.95f, 0.05f, 0.0f}, 2);
    for (const auto& h : hits) {
        std::cout << "Flat hit id=" << h.id << ", score=" << h.score << "\n";
    }

    ai::vector_index::IndexConfig ivf_cfg;
    ivf_cfg.dim = 3;
    ivf_cfg.metric = ai::vector_index::Metric::L2;
    ivf_cfg.index_type = ai::vector_index::IndexType::IVF;
    ivf_cfg.num_buckets = 2;
    ivf_cfg.nprobe = 2;

    ai::vector_index::VectorIndex ivf_idx(ivf_cfg);
    ivf_idx.add(1, {0.0f, 0.0f, 0.0f});
    ivf_idx.add(2, {5.0f, 5.0f, 5.0f});
    ivf_idx.add(3, {0.1f, 0.2f, 0.0f});
    ivf_idx.rebuild_index();

    auto l2_hits = ivf_idx.search({0.05f, 0.1f, 0.0f}, 2);
    for (const auto& h : l2_hits) {
        std::cout << "IVF L2 hit id=" << h.id << ", dist=" << h.score << "\n";
    }
    return 0;
}
```
