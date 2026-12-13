#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace ai::transformer_block {

class LayerNorm {
public:
    explicit LayerNorm(std::size_t dim, double eps = 1e-5)
        : dim_(dim), eps_(eps), gamma_(dim, 1.0), beta_(dim, 0.0) {
        if (dim_ == 0) {
            throw std::invalid_argument("LayerNorm dim must be positive");
        }
    }

    std::vector<double> forward(const std::vector<double>& x, std::size_t seq_len) const {
        if (x.size() != seq_len * dim_) {
            throw std::invalid_argument("LayerNorm input size mismatch");
        }
        std::vector<double> out(x.size());
        for (std::size_t t = 0; t < seq_len; ++t) {
            const std::size_t off = t * dim_;
            double mean = 0.0;
            for (std::size_t d = 0; d < dim_; ++d) mean += x[off + d];
            mean /= static_cast<double>(dim_);

            double var = 0.0;
            for (std::size_t d = 0; d < dim_; ++d) {
                const double diff = x[off + d] - mean;
                var += diff * diff;
            }
            var /= static_cast<double>(dim_);
            const double inv_std = 1.0 / std::sqrt(var + eps_);
            for (std::size_t d = 0; d < dim_; ++d) {
                out[off + d] = gamma_[d] * ((x[off + d] - mean) * inv_std) + beta_[d];
            }
        }
        return out;
    }

private:
    std::size_t dim_;
    double eps_;
    std::vector<double> gamma_;
    std::vector<double> beta_;
};

class MultiHeadSelfAttention {
public:
    MultiHeadSelfAttention(std::size_t d_model, std::size_t num_heads, std::uint64_t seed = 42)
        : d_model_(d_model),
          num_heads_(num_heads),
          head_dim_(num_heads > 0 ? d_model / num_heads : 0),
          w_q_(d_model * d_model),
          w_k_(d_model * d_model),
          w_v_(d_model * d_model),
          w_o_(d_model * d_model) {
        if (d_model_ == 0 || num_heads_ == 0 || d_model_ % num_heads_ != 0) {
            throw std::invalid_argument("d_model must be divisible by num_heads");
        }
        std::mt19937_64 rng(seed);
        const double limit = std::sqrt(6.0 / static_cast<double>(2 * d_model_));
        std::uniform_real_distribution<double> dist(-limit, limit);
        for (double& w : w_q_) w = dist(rng);
        for (double& w : w_k_) w = dist(rng);
        for (double& w : w_v_) w = dist(rng);
        for (double& w : w_o_) w = dist(rng);
    }

    std::vector<double> forward(const std::vector<double>& q_in,
                                const std::vector<double>& kv_in,
                                std::size_t seq_q,
                                std::size_t seq_k,
                                bool causal) const {
        const auto q = project(q_in, seq_q, w_q_);
        const auto k = project(kv_in, seq_k, w_k_);
        const auto v = project(kv_in, seq_k, w_v_);

        std::vector<double> concat(seq_q * d_model_, 0.0);
        const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim_));

        for (std::size_t h = 0; h < num_heads_; ++h) {
            const std::size_t h_off = h * head_dim_;
            for (std::size_t i = 0; i < seq_q; ++i) {
                std::vector<double> scores(seq_k, -1e18);
                double max_score = -std::numeric_limits<double>::infinity();
                for (std::size_t j = 0; j < seq_k; ++j) {
                    if (causal && j > i) {
                        continue;
                    }
                    double dot = 0.0;
                    for (std::size_t d = 0; d < head_dim_; ++d) {
                        dot += q[i * d_model_ + h_off + d] * k[j * d_model_ + h_off + d];
                    }
                    scores[j] = dot * scale;
                    if (scores[j] > max_score) {
                        max_score = scores[j];
                    }
                }
                double sum_exp = 0.0;
                for (std::size_t j = 0; j < seq_k; ++j) {
                    if (scores[j] <= -1e15) {
                        scores[j] = 0.0;
                    } else {
                        scores[j] = std::exp(scores[j] - max_score);
                        sum_exp += scores[j];
                    }
                }
                if (sum_exp > 0.0) {
                    for (std::size_t j = 0; j < seq_k; ++j) {
                        scores[j] /= sum_exp;
                    }
                }
                for (std::size_t j = 0; j < seq_k; ++j) {
                    const double w = scores[j];
                    if (w == 0.0) continue;
                    for (std::size_t d = 0; d < head_dim_; ++d) {
                        concat[i * d_model_ + h_off + d] += w * v[j * d_model_ + h_off + d];
                    }
                }
            }
        }
        return project(concat, seq_q, w_o_);
    }

private:
    std::vector<double> project(const std::vector<double>& x, std::size_t seq_len, const std::vector<double>& w) const {
        std::vector<double> out(seq_len * d_model_, 0.0);
        for (std::size_t i = 0; i < seq_len; ++i) {
            for (std::size_t p = 0; p < d_model_; ++p) {
                const double x_ip = x[i * d_model_ + p];
                for (std::size_t j = 0; j < d_model_; ++j) {
                    out[i * d_model_ + j] += x_ip * w[p * d_model_ + j];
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

class FeedForwardNetwork {
public:
    FeedForwardNetwork(std::size_t d_model, std::size_t d_ff, std::uint64_t seed = 43)
        : d_model_(d_model),
          d_ff_(d_ff),
          w1_(d_model * d_ff),
          b1_(d_ff, 0.0),
          w2_(d_ff * d_model),
          b2_(d_model, 0.0) {
        if (d_model_ == 0 || d_ff_ == 0) {
            throw std::invalid_argument("d_model and d_ff must be positive");
        }
        std::mt19937_64 rng(seed);
        const double limit = std::sqrt(6.0 / static_cast<double>(d_model_ + d_ff_));
        std::uniform_real_distribution<double> dist(-limit, limit);
        for (double& w : w1_) w = dist(rng);
        for (double& w : w2_) w = dist(rng);
    }

    std::vector<double> forward(const std::vector<double>& x, std::size_t seq_len) const {
        if (x.size() != seq_len * d_model_) {
            throw std::invalid_argument("FFN input size mismatch");
        }
        std::vector<double> hidden(seq_len * d_ff_, 0.0);
        for (std::size_t t = 0; t < seq_len; ++t) {
            for (std::size_t j = 0; j < d_ff_; ++j) {
                double sum = b1_[j];
                for (std::size_t i = 0; i < d_model_; ++i) {
                    sum += x[t * d_model_ + i] * w1_[i * d_ff_ + j];
                }
                hidden[t * d_ff_ + j] = gelu(sum);
            }
        }
        std::vector<double> out(seq_len * d_model_, 0.0);
        for (std::size_t t = 0; t < seq_len; ++t) {
            for (std::size_t j = 0; j < d_model_; ++j) {
                double sum = b2_[j];
                for (std::size_t i = 0; i < d_ff_; ++i) {
                    sum += hidden[t * d_ff_ + i] * w2_[i * d_model_ + j];
                }
                out[t * d_model_ + j] = sum;
            }
        }
        return out;
    }

private:
    static double gelu(double x) {
        const double c = 0.7978845608028654;
        return 0.5 * x * (1.0 + std::tanh(c * (x + 0.044715 * x * x * x)));
    }

    std::size_t d_model_;
    std::size_t d_ff_;
    std::vector<double> w1_;
    std::vector<double> b1_;
    std::vector<double> w2_;
    std::vector<double> b2_;
};

class TransformerEncoderBlock {
public:
    TransformerEncoderBlock(std::size_t d_model,
                            std::size_t num_heads,
                            std::size_t d_ff,
                            std::uint64_t seed = 42)
        : d_model_(d_model),
          ln1_(d_model),
          ln2_(d_model),
          attn_(d_model, num_heads, seed),
          ffn_(d_model, d_ff, seed + 1) {}

    std::vector<double> forward(const std::vector<double>& x, std::size_t seq_len, bool causal = false) const {
        if (x.size() != seq_len * d_model_) {
            throw std::invalid_argument("Encoder input size mismatch");
        }
        auto normed1 = ln1_.forward(x, seq_len);
        auto attn_out = attn_.forward(normed1, normed1, seq_len, seq_len, causal);
        std::vector<double> res1(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) {
            res1[i] = x[i] + attn_out[i];
        }
        auto normed2 = ln2_.forward(res1, seq_len);
        auto ffn_out = ffn_.forward(normed2, seq_len);
        std::vector<double> out(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) {
            out[i] = res1[i] + ffn_out[i];
        }
        return out;
    }

private:
    std::size_t d_model_;
    LayerNorm ln1_;
    LayerNorm ln2_;
    MultiHeadSelfAttention attn_;
    FeedForwardNetwork ffn_;
};

class TransformerDecoderBlock {
public:
    TransformerDecoderBlock(std::size_t d_model,
                            std::size_t num_heads,
                            std::size_t d_ff,
                            std::uint64_t seed = 42)
        : d_model_(d_model),
          ln1_(d_model),
          ln2_(d_model),
          ln3_(d_model),
          self_attn_(d_model, num_heads, seed),
          cross_attn_(d_model, num_heads, seed + 1),
          ffn_(d_model, d_ff, seed + 2) {}

    std::vector<double> forward(const std::vector<double>& x,
                                const std::vector<double>& memory,
                                std::size_t tgt_len,
                                std::size_t src_len) const {
        if (x.size() != tgt_len * d_model_ || memory.size() != src_len * d_model_) {
            throw std::invalid_argument("Decoder input or memory size mismatch");
        }
        auto n1 = ln1_.forward(x, tgt_len);
        auto sa = self_attn_.forward(n1, n1, tgt_len, tgt_len, true);
        std::vector<double> res1(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) res1[i] = x[i] + sa[i];

        auto n2 = ln2_.forward(res1, tgt_len);
        auto ca = cross_attn_.forward(n2, memory, tgt_len, src_len, false);
        std::vector<double> res2(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) res2[i] = res1[i] + ca[i];

        auto n3 = ln3_.forward(res2, tgt_len);
        auto ff = ffn_.forward(n3, tgt_len);
        std::vector<double> out(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) out[i] = res2[i] + ff[i];
        return out;
    }

private:
    std::size_t d_model_;
    LayerNorm ln1_;
    LayerNorm ln2_;
    LayerNorm ln3_;
    MultiHeadSelfAttention self_attn_;
    MultiHeadSelfAttention cross_attn_;
    FeedForwardNetwork ffn_;
};

}
