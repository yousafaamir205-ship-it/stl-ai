#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace ai::attention_mechanism {

inline std::vector<double> softmax_rows(const std::vector<double>& scores,
                                        std::size_t rows,
                                        std::size_t cols) {
    std::vector<double> probs(rows * cols, 0.0);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t off = r * cols;
        double max_val = -std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < cols; ++c) {
            if (scores[off + c] > max_val) {
                max_val = scores[off + c];
            }
        }
        double sum_exp = 0.0;
        for (std::size_t c = 0; c < cols; ++c) {
            const double val = scores[off + c];
            if (val <= -1e15) {
                probs[off + c] = 0.0;
            } else {
                const double e = std::exp(val - max_val);
                probs[off + c] = e;
                sum_exp += e;
            }
        }
        if (sum_exp > 0.0) {
            for (std::size_t c = 0; c < cols; ++c) {
                probs[off + c] /= sum_exp;
            }
        }
    }
    return probs;
}

struct AttentionOutput {
    std::vector<double> context;
    std::vector<double> weights;
};

class ScaledDotProductAttention {
public:
    static AttentionOutput forward(const std::vector<double>& q,
                                   const std::vector<double>& k,
                                   const std::vector<double>& v,
                                   std::size_t seq_q,
                                   std::size_t seq_k,
                                   std::size_t d_k,
                                   std::size_t d_v,
                                   bool causal_mask = false,
                                   const std::vector<bool>& key_padding_mask = {}) {
        if (seq_q == 0 || seq_k == 0 || d_k == 0 || d_v == 0) {
            throw std::invalid_argument("Sequence and embedding dimensions must be positive");
        }
        if (q.size() != seq_q * d_k || k.size() != seq_k * d_k || v.size() != seq_k * d_v) {
            throw std::invalid_argument("Q, K, V tensor size mismatch");
        }
        if (!key_padding_mask.empty() && key_padding_mask.size() != seq_k) {
            throw std::invalid_argument("key_padding_mask length must equal seq_k");
        }

        const double scale = 1.0 / std::sqrt(static_cast<double>(d_k));
        std::vector<double> scores(seq_q * seq_k, 0.0);
        for (std::size_t i = 0; i < seq_q; ++i) {
            for (std::size_t j = 0; j < seq_k; ++j) {
                if ((causal_mask && j > i) || (!key_padding_mask.empty() && key_padding_mask[j])) {
                    scores[i * seq_k + j] = -1e18;
                    continue;
                }
                double dot = 0.0;
                for (std::size_t d = 0; d < d_k; ++d) {
                    dot += q[i * d_k + d] * k[j * d_k + d];
                }
                scores[i * seq_k + j] = dot * scale;
            }
        }

        std::vector<double> weights = softmax_rows(scores, seq_q, seq_k);
        std::vector<double> context(seq_q * d_v, 0.0);
        for (std::size_t i = 0; i < seq_q; ++i) {
            for (std::size_t j = 0; j < seq_k; ++j) {
                const double w = weights[i * seq_k + j];
                if (w == 0.0) {
                    continue;
                }
                for (std::size_t d = 0; d < d_v; ++d) {
                    context[i * d_v + d] += w * v[j * d_v + d];
                }
            }
        }
        return {std::move(context), std::move(weights)};
    }
};

class MultiHeadAttention {
public:
    MultiHeadAttention(std::size_t d_model, std::size_t num_heads, std::uint64_t seed = 42)
        : d_model_(d_model),
          num_heads_(num_heads),
          head_dim_(num_heads > 0 ? d_model / num_heads : 0),
          w_q_(d_model * d_model),
          w_k_(d_model * d_model),
          w_v_(d_model * d_model),
          w_o_(d_model * d_model) {
        if (d_model_ == 0 || num_heads_ == 0 || d_model_ % num_heads_ != 0) {
            throw std::invalid_argument("d_model must be positive and divisible by num_heads");
        }
        std::mt19937_64 rng(seed);
        const double limit = std::sqrt(6.0 / static_cast<double>(2 * d_model_));
        std::uniform_real_distribution<double> dist(-limit, limit);
        for (double& x : w_q_) x = dist(rng);
        for (double& x : w_k_) x = dist(rng);
        for (double& x : w_v_) x = dist(rng);
        for (double& x : w_o_) x = dist(rng);
    }

    std::vector<double> forward(const std::vector<double>& query,
                                const std::vector<double>& key,
                                const std::vector<double>& value,
                                std::size_t seq_q,
                                std::size_t seq_k,
                                bool causal_mask = false,
                                const std::vector<bool>& key_padding_mask = {}) const {
        if (query.size() != seq_q * d_model_ || key.size() != seq_k * d_model_ || value.size() != seq_k * d_model_) {
            throw std::invalid_argument("MHA input size mismatch");
        }
        const auto q_proj = matmul(query, seq_q, d_model_, w_q_, d_model_);
        const auto k_proj = matmul(key, seq_k, d_model_, w_k_, d_model_);
        const auto v_proj = matmul(value, seq_k, d_model_, w_v_, d_model_);

        std::vector<double> concat(seq_q * d_model_, 0.0);
        for (std::size_t h = 0; h < num_heads_; ++h) {
            std::vector<double> q_h(seq_q * head_dim_);
            std::vector<double> k_h(seq_k * head_dim_);
            std::vector<double> v_h(seq_k * head_dim_);
            for (std::size_t i = 0; i < seq_q; ++i) {
                for (std::size_t d = 0; d < head_dim_; ++d) {
                    q_h[i * head_dim_ + d] = q_proj[i * d_model_ + h * head_dim_ + d];
                }
            }
            for (std::size_t j = 0; j < seq_k; ++j) {
                for (std::size_t d = 0; d < head_dim_; ++d) {
                    k_h[j * head_dim_ + d] = k_proj[j * d_model_ + h * head_dim_ + d];
                    v_h[j * head_dim_ + d] = v_proj[j * d_model_ + h * head_dim_ + d];
                }
            }
            auto attn = ScaledDotProductAttention::forward(
                q_h, k_h, v_h, seq_q, seq_k, head_dim_, head_dim_, causal_mask, key_padding_mask);
            for (std::size_t i = 0; i < seq_q; ++i) {
                for (std::size_t d = 0; d < head_dim_; ++d) {
                    concat[i * d_model_ + h * head_dim_ + d] = attn.context[i * head_dim_ + d];
                }
            }
        }
        return matmul(concat, seq_q, d_model_, w_o_, d_model_);
    }

    std::size_t d_model() const { return d_model_; }
    std::size_t num_heads() const { return num_heads_; }

private:
    static std::vector<double> matmul(const std::vector<double>& a,
                                      std::size_t m,
                                      std::size_t k,
                                      const std::vector<double>& b,
                                      std::size_t n) {
        std::vector<double> out(m * n, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t p = 0; p < k; ++p) {
                const double a_ip = a[i * k + p];
                for (std::size_t j = 0; j < n; ++j) {
                    out[i * n + j] += a_ip * b[p * n + j];
                }
            }
        }
        return out;
    }

    std::size_t d_model_;
    std::size_t num_heads_;
    std::size_t head_dim_;
    std::vector<double> w_q_;
    std::vector<double> w_k_;
    std::vector<double> w_v_;
    std::vector<double> w_o_;
};

class PositionalEncoding {
public:
    static std::vector<double> sinusoidal(std::size_t seq_len, std::size_t d_model) {
        if (seq_len == 0 || d_model == 0) {
            throw std::invalid_argument("seq_len and d_model must be positive");
        }
        std::vector<double> pe(seq_len * d_model, 0.0);
        for (std::size_t pos = 0; pos < seq_len; ++pos) {
            for (std::size_t i = 0; i < d_model; i += 2) {
                const double div = std::exp(static_cast<double>(i) * (-std::log(10000.0) / static_cast<double>(d_model)));
                const double angle = static_cast<double>(pos) * div;
                pe[pos * d_model + i] = std::sin(angle);
                if (i + 1 < d_model) {
                    pe[pos * d_model + i + 1] = std::cos(angle);
                }
            }
        }
        return pe;
    }

    static std::vector<double> apply_rope(const std::vector<double>& vec,
                                          std::size_t position,
                                          double base = 10000.0) {
        if (vec.size() % 2 != 0) {
            throw std::invalid_argument("RoPE requires an even embedding dimension");
        }
        std::vector<double> out(vec.size());
        const double d = static_cast<double>(vec.size());
        for (std::size_t i = 0; i < vec.size(); i += 2) {
            const double theta = static_cast<double>(position) / std::pow(base, static_cast<double>(i) / d);
            const double c = std::cos(theta);
            const double s = std::sin(theta);
            out[i] = vec[i] * c - vec[i + 1] * s;
            out[i + 1] = vec[i] * s + vec[i + 1] * c;
        }
        return out;
    }
};

}
