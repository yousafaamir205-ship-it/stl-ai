#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ai::tfidf_vectorizer {

struct SearchMatch {
    std::size_t doc_index;
    double score;
};

class TfidfVectorizer {
public:
    TfidfVectorizer(std::size_t min_ngram = 1,
                    std::size_t max_ngram = 1,
                    std::size_t min_df = 1,
                    bool sublinear_tf = false,
                    bool l2_normalize = true)
        : min_ngram_(min_ngram),
          max_ngram_(max_ngram),
          min_df_(min_df),
          sublinear_tf_(sublinear_tf),
          l2_normalize_(l2_normalize) {
        if (min_ngram_ == 0 || max_ngram_ < min_ngram_) {
            throw std::invalid_argument("Invalid n-gram range");
        }
    }

    static std::vector<std::string> tokenize(const std::string& text) {
        std::vector<std::string> tokens;
        std::string current;
        for (unsigned char ch : text) {
            if (std::isalnum(ch)) {
                current.push_back(static_cast<char>(std::tolower(ch)));
            } else if (!current.empty()) {
                tokens.push_back(std::move(current));
                current.clear();
            }
        }
        if (!current.empty()) {
            tokens.push_back(std::move(current));
        }
        return tokens;
    }

    void fit(const std::vector<std::string>& documents) {
        if (documents.empty()) {
            throw std::invalid_argument("Document collection must not be empty");
        }
        std::unordered_map<std::string, std::size_t> doc_freq;
        for (const auto& doc : documents) {
            auto ngrams = extract_ngrams(doc);
            std::sort(ngrams.begin(), ngrams.end());
            ngrams.erase(std::unique(ngrams.begin(), ngrams.end()), ngrams.end());
            for (const auto& ng : ngrams) {
                ++doc_freq[ng];
            }
        }

        vocab_.clear();
        term_to_id_.clear();
        idf_.clear();
        for (const auto& kv : doc_freq) {
            if (kv.second >= min_df_) {
                vocab_.push_back(kv.first);
            }
        }
        std::sort(vocab_.begin(), vocab_.end());
        const double n_docs = static_cast<double>(documents.size());
        idf_.resize(vocab_.size());
        for (std::size_t i = 0; i < vocab_.size(); ++i) {
            term_to_id_[vocab_[i]] = i;
            const double df = static_cast<double>(doc_freq[vocab_[i]]);
            idf_[i] = std::log((1.0 + n_docs) / (1.0 + df)) + 1.0;
        }
    }

    std::vector<std::vector<double>> transform(const std::vector<std::string>& documents) const {
        if (vocab_.empty() && idf_.empty() && term_to_id_.empty()) {
            throw std::runtime_error("Vectorizer must be fitted before transform");
        }
        std::vector<std::vector<double>> matrix(documents.size(), std::vector<double>(vocab_.size(), 0.0));
        for (std::size_t d = 0; d < documents.size(); ++d) {
            auto ngrams = extract_ngrams(documents[d]);
            std::unordered_map<std::size_t, std::size_t> tf;
            for (const auto& ng : ngrams) {
                auto it = term_to_id_.find(ng);
                if (it != term_to_id_.end()) {
                    ++tf[it->second];
                }
            }
            double norm_sq = 0.0;
            for (const auto& kv : tf) {
                const double raw_tf = static_cast<double>(kv.second);
                const double scaled_tf = sublinear_tf_ ? (1.0 + std::log(raw_tf)) : raw_tf;
                const double val = scaled_tf * idf_[kv.first];
                matrix[d][kv.first] = val;
                norm_sq += val * val;
            }
            if (l2_normalize_ && norm_sq > 1e-12) {
                const double inv_norm = 1.0 / std::sqrt(norm_sq);
                for (double& v : matrix[d]) {
                    v *= inv_norm;
                }
            }
        }
        return matrix;
    }

    std::vector<std::vector<double>> fit_transform(const std::vector<std::string>& documents) {
        fit(documents);
        return transform(documents);
    }

    std::vector<SearchMatch> cosine_similarity_search(const std::string& query,
                                                      const std::vector<std::vector<double>>& corpus_matrix,
                                                      std::size_t top_k = 5) const {
        auto q_vecs = transform({query});
        const auto& q = q_vecs[0];
        std::vector<SearchMatch> matches;
        matches.reserve(corpus_matrix.size());
        for (std::size_t i = 0; i < corpus_matrix.size(); ++i) {
            matches.push_back({i, cosine_similarity(q, corpus_matrix[i])});
        }
        std::sort(matches.begin(), matches.end(), [](const SearchMatch& a, const SearchMatch& b) {
            return a.score > b.score;
        });
        if (matches.size() > top_k) matches.resize(top_k);
        return matches;
    }

    const std::vector<std::string>& vocabulary() const { return vocab_; }
    const std::vector<double>& idf() const { return idf_; }

private:
    std::vector<std::string> extract_ngrams(const std::string& text) const {
        auto tokens = tokenize(text);
        std::vector<std::string> ngrams;
        for (std::size_t n = min_ngram_; n <= max_ngram_; ++n) {
            if (tokens.size() < n) continue;
            for (std::size_t i = 0; i + n <= tokens.size(); ++i) {
                std::string gram = tokens[i];
                for (std::size_t k = 1; k < n; ++k) {
                    gram.push_back(' ');
                    gram += tokens[i + k];
                }
                ngrams.push_back(std::move(gram));
            }
        }
        return ngrams;
    }

    static double cosine_similarity(const std::vector<double>& a, const std::vector<double>& b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        const double denom = std::sqrt(na) * std::sqrt(nb);
        return denom > 1e-12 ? (dot / denom) : 0.0;
    }

    std::size_t min_ngram_;
    std::size_t max_ngram_;
    std::size_t min_df_;
    bool sublinear_tf_;
    bool l2_normalize_;
    std::vector<std::string> vocab_;
    std::unordered_map<std::string, std::size_t> term_to_id_;
    std::vector<double> idf_;
};

}
