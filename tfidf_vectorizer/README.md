# TF-IDF Vectorizer Library (`tfidf_vectorizer`)

A header-only C++17 library for text tokenization, n-gram extraction, smoothed TF-IDF feature matrix construction, L2 normalization, and cosine similarity document search.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "tfidf_vectorizer/tfidf_vectorizer.hpp"
```

## API Reference

Namespace: `ai::tfidf_vectorizer`

- `struct SearchMatch { std::size_t doc_index; double score; };`
- `TfidfVectorizer(min_ngram = 1, max_ngram = 1, min_df = 1, sublinear_tf = false, l2_normalize = true)`
- `static std::vector<std::string> tokenize(const std::string& text)`
- `void fit(const std::vector<std::string>& documents)`
- `std::vector<std::vector<double>> transform(const std::vector<std::string>& documents) const`
- `std::vector<std::vector<double>> fit_transform(const std::vector<std::string>& documents)`
- `std::vector<SearchMatch> cosine_similarity_search(const std::string& query, const std::vector<std::vector<double>>& corpus_matrix, std::size_t top_k = 5) const`
- `vocabulary()`, `idf()`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include <string>
#include "tfidf_vectorizer/tfidf_vectorizer.hpp"

int main() {
    ai::tfidf_vectorizer::TfidfVectorizer vec(1, 2);
    std::vector<std::string> docs = {
        "machine learning in cpp",
        "neural networks and deep learning",
        "database indexing algorithms"
    };
    auto mat = vec.fit_transform(docs);
    auto hits = vec.cosine_similarity_search("deep learning", mat, 2);
    std::cout << "Top doc: " << hits[0].doc_index << " (score=" << hits[0].score << ")\n";
    return 0;
}
```
