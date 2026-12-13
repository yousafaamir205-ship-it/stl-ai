# Text Generation Sampler Library (`text_generation_sampler`)

A header-only C++17 autoregressive LLM token sampling library supporting Greedy decoding, Temperature scaling, Repetition Penalty, Top-K filtering, Top-P (Nucleus) filtering, and combined categorical sampling.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "text_generation_sampler/text_generation_sampler.hpp"
```

## API Reference

Namespace: `ai::text_generation_sampler`

Class `TextGenerationSampler`:
- `explicit TextGenerationSampler(std::uint64_t seed = 42)`
- `void seed(std::uint64_t new_seed)`
- `static std::size_t greedy_sample(const std::vector<double>& logits)`
- `static std::vector<double> temperature_scale(const std::vector<double>& logits, double temperature)`
- `static std::vector<double> apply_repetition_penalty(const std::vector<double>& logits, const std::vector<std::size_t>& generated_ids, double penalty = 1.2)`
- `static std::vector<double> softmax(const std::vector<double>& logits)`
- `static std::vector<double> top_k_filter(const std::vector<double>& logits, std::size_t k)`
- `static std::vector<double> top_p_nucleus_filter(const std::vector<double>& logits, double top_p)`
- `std::size_t sample_from_logits(const std::vector<double>& logits, double temperature = 1.0, std::size_t top_k = 0, double top_p = 1.0, const std::vector<std::size_t>& history = {}, double repetition_penalty = 1.0)`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "text_generation_sampler/text_generation_sampler.hpp"

int main() {
    ai::text_generation_sampler::TextGenerationSampler sampler(7);
    std::vector<double> logits = {1.2, 3.5, 0.4, 2.8, -1.0};
    auto greedy_id = sampler.greedy_sample(logits);
    auto sampled_id = sampler.sample_from_logits(logits, 0.8, 3, 0.9, {1}, 1.2);
    std::cout << "Greedy: " << greedy_id << ", Sampled: " << sampled_id << "\n";
    return 0;
}
```
