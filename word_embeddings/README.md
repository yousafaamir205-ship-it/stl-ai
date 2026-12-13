# Word Embeddings Library (`word_embeddings`)

A header-only C++17 Word2Vec implementation (Skip-Gram with Negative Sampling and unigram^0.75 noise distribution), including vocabulary construction, vector lookup, cosine similarity, and nearest-neighbor queries.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "word_embeddings/word_embeddings.hpp"
```

## API Reference

Namespace: `ai::word_embeddings`

- `struct SimilarWord { std::string word; double similarity; };`
- `Word2Vec(embedding_dim = 64, window_size = 5, min_count = 1, negative_samples = 5, learning_rate = 0.025, epochs = 5, seed = 42)`
- `void train(const std::vector<std::vector<std::string>>& sentences)`
- `bool has_word(const std::string& word) const`
- `std::vector<double> get_vector(const std::string& word) const`
- `double cosine_similarity(const std::string& w1, const std::string& w2) const`
- `std::vector<SimilarWord> most_similar(const std::string& word, std::size_t top_k = 5) const`
- `const std::vector<std::string>& vocabulary() const`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include <string>
#include "word_embeddings/word_embeddings.hpp"

int main() {
    ai::word_embeddings::Word2Vec w2v(16, 2, 1, 3, 0.05, 20);
    std::vector<std::vector<std::string>> corpus = {
        {"deep", "learning", "models", "learn", "representations"},
        {"neural", "networks", "learn", "deep", "features"},
        {"machine", "learning", "models", "predict", "outcomes"}
    };
    w2v.train(corpus);
    auto sims = w2v.most_similar("learning", 2);
    for (const auto& s : sims) {
        std::cout << s.word << ": " << s.similarity << "\n";
    }
    return 0;
}
```
