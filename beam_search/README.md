# Beam Search Library (`beam_search`)

A header-only C++17 sequence Beam Search decoder with length penalty normalization, early stopping when beams finish with EOS, and callback-based step log-probability scoring.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "beam_search/beam_search.hpp"
```

## API Reference

Namespace: `ai::beam_search`

- `struct BeamHypothesis { std::vector<int> tokens; double raw_score; double normalized_score; bool finished; };`
- `using StepLogProbFn = std::function<std::vector<std::pair<int, double>>(const std::vector<int>&)>;`
- `BeamSearch(beam_width = 4, max_length = 64, eos_token_id = 2, length_penalty = 1.0)`
- `std::vector<BeamHypothesis> search(const std::vector<int>& initial_tokens, const StepLogProbFn& next_token_logprobs, std::size_t top_k = 0) const`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "beam_search/beam_search.hpp"

int main() {
    ai::beam_search::BeamSearch bs(2, 5, 2, 0.7);
    auto scorer = [](const std::vector<int>& prefix) -> std::vector<std::pair<int, double>> {
        if (prefix.size() >= 3) return {{2, -0.1}, {3, -1.5}};
        return {{4, -0.4}, {5, -0.6}, {2, -2.0}};
    };
    auto results = bs.search({1}, scorer, 2);
    for (int t : results[0].tokens) std::cout << t << " ";
    std::cout << "(score=" << results[0].normalized_score << ")\n";
    return 0;
}
```
