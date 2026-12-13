#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ai::word_embeddings {

struct SimilarWord {
    std::string word;
    double similarity;
};

class Word2Vec {
public:
    Word2Vec(std::size_t embedding_dim = 64,
             std::size_t window_size = 5,
             std::size_t min_count = 1,
             std::size_t negative_samples = 5,
             double learning_rate = 0.025,
             std::size_t epochs = 5,
             std::uint64_t seed = 42)
        : embedding_dim_(embedding_dim),
          window_size_(window_size),
          min_count_(min_count),
          negative_samples_(negative_samples),
          lr_(learning_rate),
          epochs_(epochs),
          seed_(seed) {
        if (embedding_dim_ == 0 || window_size_ == 0 || epochs_ == 0) {
            throw std::invalid_argument("embedding_dim, window_size, and epochs must be positive");
        }
    }

    void train(const std::vector<std::vector<std::string>>& sentences) {
        if (sentences.empty()) {
            throw std::invalid_argument("Training corpus must not be empty");
        }
        build_vocab(sentences);
        if (vocab_.size() < 2) {
            throw std::invalid_argument("Vocabulary must contain at least 2 words meeting min_count");
        }

        const std::size_t v = vocab_.size();
        std::mt19937_64 rng(seed_);
        const double bound = 0.5 / static_cast<double>(embedding_dim_);
        std::uniform_real_distribution<double> init_dist(-bound, bound);

        w_in_.resize(v * embedding_dim_);
        w_out_.assign(v * embedding_dim_, 0.0);
        for (double& x : w_in_) x = init_dist(rng);

        std::vector<double> noise_weights(v);
        for (std::size_t i = 0; i < v; ++i) {
            noise_weights[i] = std::pow(static_cast<double>(counts_[i]), 0.75);
        }
        std::discrete_distribution<std::size_t> neg_dist(noise_weights.begin(), noise_weights.end());

        std::vector<std::vector<std::size_t>> corpus_ids;
        std::size_t total_tokens = 0;
        for (const auto& sent : sentences) {
            std::vector<std::size_t> ids;
            for (const auto& tok : sent) {
                auto it = word_to_id_.find(tok);
                if (it != word_to_id_.end()) {
                    ids.push_back(it->second);
                }
            }
            if (ids.size() >= 2) {
                total_tokens += ids.size();
                corpus_ids.push_back(std::move(ids));
            }
        }
        if (total_tokens == 0) return;

        const std::size_t total_steps = epochs_ * total_tokens;
        std::size_t step = 0;
        std::vector<double> grad_in(embedding_dim_, 0.0);

        for (std::size_t epoch = 0; epoch < epochs_; ++epoch) {
            for (const auto& sent : corpus_ids) {
                for (std::size_t pos = 0; pos < sent.size(); ++pos) {
                    const std::size_t center = sent[pos];
                    std::uniform_int_distribution<std::size_t> win_dist(1, window_size_);
                    const std::size_t actual_win = win_dist(rng);
                    const std::size_t left = (pos > actual_win) ? (pos - actual_win) : 0;
                    const std::size_t right = std::min(sent.size() - 1, pos + actual_win);

                    const double progress = static_cast<double>(step) / static_cast<double>(std::max<std::size_t>(1, total_steps));
                    const double cur_lr = std::max(lr_ * 0.0001, lr_ * (1.0 - progress));
                    ++step;

                    for (std::size_t ctx_pos = left; ctx_pos <= right; ++ctx_pos) {
                        if (ctx_pos == pos) continue;
                        const std::size_t target = sent[ctx_pos];
                        std::fill(grad_in.begin(), grad_in.end(), 0.0);

                        update_pair(center, target, 1.0, cur_lr, grad_in);
                        for (std::size_t n = 0; n < negative_samples_; ++n) {
                            const std::size_t neg = neg_dist(rng);
                            if (neg == target) continue;
                            update_pair(center, neg, 0.0, cur_lr, grad_in);
                        }

                        const std::size_t in_off = center * embedding_dim_;
                        for (std::size_t d = 0; d < embedding_dim_; ++d) {
                            w_in_[in_off + d] += grad_in[d];
                        }
                    }
                }
            }
        }
    }

    bool has_word(const std::string& word) const {
        return word_to_id_.find(word) != word_to_id_.end();
    }

    std::vector<double> get_vector(const std::string& word) const {
        auto it = word_to_id_.find(word);
        if (it == word_to_id_.end()) {
            throw std::invalid_argument("Word not in vocabulary: " + word);
        }
        const std::size_t off = it->second * embedding_dim_;
        return std::vector<double>(w_in_.begin() + static_cast<std::ptrdiff_t>(off),
                                   w_in_.begin() + static_cast<std::ptrdiff_t>(off + embedding_dim_));
    }

    double cosine_similarity(const std::string& w1, const std::string& w2) const {
        return cosine_vec(get_vector(w1), get_vector(w2));
    }

    std::vector<SimilarWord> most_similar(const std::string& word, std::size_t top_k = 5) const {
        const auto query = get_vector(word);
        std::vector<SimilarWord> results;
        results.reserve(vocab_.size());
        for (std::size_t i = 0; i < vocab_.size(); ++i) {
            if (vocab_[i] == word) continue;
            const std::size_t off = i * embedding_dim_;
            std::vector<double> vec(w_in_.begin() + static_cast<std::ptrdiff_t>(off),
                                    w_in_.begin() + static_cast<std::ptrdiff_t>(off + embedding_dim_));
            results.push_back({vocab_[i], cosine_vec(query, vec)});
        }
        std::sort(results.begin(), results.end(), [](const SimilarWord& a, const SimilarWord& b) {
            return a.similarity > b.similarity;
        });
        if (results.size() > top_k) results.resize(top_k);
        return results;
    }

    const std::vector<std::string>& vocabulary() const { return vocab_; }

private:
    void build_vocab(const std::vector<std::vector<std::string>>& sentences) {
        std::unordered_map<std::string, std::size_t> freq;
        for (const auto& sent : sentences) {
            for (const auto& w : sent) ++freq[w];
        }
        vocab_.clear();
        counts_.clear();
        word_to_id_.clear();
        for (const auto& kv : freq) {
            if (kv.second >= min_count_) {
                word_to_id_[kv.first] = vocab_.size();
                vocab_.push_back(kv.first);
                counts_.push_back(kv.second);
            }
        }
    }

    void update_pair(std::size_t center,
                     std::size_t context,
                     double label,
                     double cur_lr,
                     std::vector<double>& grad_in) {
        const std::size_t in_off = center * embedding_dim_;
        const std::size_t out_off = context * embedding_dim_;
        double dot = 0.0;
        for (std::size_t d = 0; d < embedding_dim_; ++d) {
            dot += w_in_[in_off + d] * w_out_[out_off + d];
        }
        const double clamped = std::max(-15.0, std::min(15.0, dot));
        const double pred = 1.0 / (1.0 + std::exp(-clamped));
        const double g = (label - pred) * cur_lr;
        for (std::size_t d = 0; d < embedding_dim_; ++d) {
            grad_in[d] += g * w_out_[out_off + d];
            w_out_[out_off + d] += g * w_in_[in_off + d];
        }
    }

    static double cosine_vec(const std::vector<double>& a, const std::vector<double>& b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        const double denom = std::sqrt(na) * std::sqrt(nb);
        return denom > 1e-12 ? (dot / denom) : 0.0;
    }

    std::size_t embedding_dim_;
    std::size_t window_size_;
    std::size_t min_count_;
    std::size_t negative_samples_;
    double lr_;
    std::size_t epochs_;
    std::uint64_t seed_;
    std::vector<std::string> vocab_;
    std::vector<std::size_t> counts_;
    std::unordered_map<std::string, std::size_t> word_to_id_;
    std::vector<double> w_in_;
    std::vector<double> w_out_;
};

}
