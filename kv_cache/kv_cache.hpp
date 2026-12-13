#pragma once

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ai::kv_cache {

struct KVCacheConfig {
    std::size_t num_layers = 1;
    std::size_t num_heads = 1;
    std::size_t max_seq_len = 512;
    std::size_t head_dim = 64;
};

class KVCache {
public:
    explicit KVCache(const KVCacheConfig& config)
        : KVCache(config.num_layers, config.num_heads, config.max_seq_len, config.head_dim) {}

    KVCache(std::size_t num_layers, std::size_t num_heads, std::size_t max_seq_len, std::size_t head_dim)
        : num_layers_(num_layers),
          num_heads_(num_heads),
          max_seq_len_(max_seq_len),
          head_dim_(head_dim),
          layer_seq_lens_(num_layers, 0) {
        if (num_layers_ == 0 || num_heads_ == 0 || max_seq_len_ == 0 || head_dim_ == 0) {
            throw std::invalid_argument("KVCache dimensions must all be non-zero");
        }
        const std::size_t total = num_layers_ * num_heads_ * max_seq_len_ * head_dim_;
        k_buffer_.assign(total, 0.0f);
        v_buffer_.assign(total, 0.0f);
    }

    void append(std::size_t layer, const std::vector<float>& k, const std::vector<float>& v) {
        validate_layer(layer);
        const std::size_t token_stride = num_heads_ * head_dim_;
        if (k.size() != v.size()) {
            throw std::invalid_argument("K and V vectors must have equal size");
        }
        if (k.empty() || k.size() % token_stride != 0) {
            throw std::invalid_argument("K/V size must be a positive multiple of num_heads * head_dim");
        }
        const std::size_t num_tokens = k.size() / token_stride;
        append_raw(layer, k.data(), v.data(), num_tokens);
    }

    void append_raw(std::size_t layer, const float* k, const float* v, std::size_t num_tokens) {
        validate_layer(layer);
        if (k == nullptr || v == nullptr) {
            throw std::invalid_argument("K and V pointers must not be null");
        }
        if (num_tokens == 0) {
            return;
        }
        const std::size_t cur_len = layer_seq_lens_[layer];
        if (cur_len + num_tokens > max_seq_len_) {
            throw std::out_of_range("KVCache capacity exceeded for layer");
        }
        for (std::size_t t = 0; t < num_tokens; ++t) {
            const std::size_t seq_pos = cur_len + t;
            for (std::size_t h = 0; h < num_heads_; ++h) {
                const std::size_t src_offset = (t * num_heads_ + h) * head_dim_;
                const std::size_t dst_offset = offset(layer, h, seq_pos);
                std::memcpy(k_buffer_.data() + dst_offset, k + src_offset, head_dim_ * sizeof(float));
                std::memcpy(v_buffer_.data() + dst_offset, v + src_offset, head_dim_ * sizeof(float));
            }
        }
        layer_seq_lens_[layer] = cur_len + num_tokens;
    }

    std::vector<float> get_k(std::size_t layer) const {
        return get_tensor(k_buffer_, layer);
    }

    std::vector<float> get_v(std::size_t layer) const {
        return get_tensor(v_buffer_, layer);
    }

    std::vector<float> get_k(std::size_t layer, std::size_t head) const {
        return get_head_tensor(k_buffer_, layer, head);
    }

    std::vector<float> get_v(std::size_t layer, std::size_t head) const {
        return get_head_tensor(v_buffer_, layer, head);
    }

    const float* k_head_ptr(std::size_t layer, std::size_t head) const {
        validate_layer_head(layer, head);
        return k_buffer_.data() + offset(layer, head, 0);
    }

    const float* v_head_ptr(std::size_t layer, std::size_t head) const {
        validate_layer_head(layer, head);
        return v_buffer_.data() + offset(layer, head, 0);
    }

    void rollback(std::size_t new_len) {
        if (new_len > max_seq_len_) {
            throw std::out_of_range("rollback new_len exceeds max_seq_len");
        }
        for (std::size_t l = 0; l < num_layers_; ++l) {
            if (new_len > layer_seq_lens_[l]) {
                throw std::out_of_range("rollback new_len exceeds current layer sequence length");
            }
        }
        for (std::size_t l = 0; l < num_layers_; ++l) {
            zero_tail(l, new_len);
            layer_seq_lens_[l] = new_len;
        }
    }

    void rollback(std::size_t layer, std::size_t new_len) {
        validate_layer(layer);
        if (new_len > layer_seq_lens_[layer]) {
            throw std::out_of_range("rollback new_len exceeds current layer sequence length");
        }
        zero_tail(layer, new_len);
        layer_seq_lens_[layer] = new_len;
    }

    void clear() {
        std::fill(k_buffer_.begin(), k_buffer_.end(), 0.0f);
        std::fill(v_buffer_.begin(), v_buffer_.end(), 0.0f);
        std::fill(layer_seq_lens_.begin(), layer_seq_lens_.end(), 0);
    }

    void clear(std::size_t layer) {
        validate_layer(layer);
        zero_tail(layer, 0);
        layer_seq_lens_[layer] = 0;
    }

    std::size_t seq_len(std::size_t layer = 0) const {
        validate_layer(layer);
        return layer_seq_lens_[layer];
    }

    std::size_t num_layers() const noexcept { return num_layers_; }
    std::size_t num_heads() const noexcept { return num_heads_; }
    std::size_t max_seq_len() const noexcept { return max_seq_len_; }
    std::size_t head_dim() const noexcept { return head_dim_; }

    std::size_t memory_bytes() const noexcept {
        return (k_buffer_.capacity() + v_buffer_.capacity()) * sizeof(float) +
               layer_seq_lens_.capacity() * sizeof(std::size_t);
    }

    std::size_t active_memory_bytes() const noexcept {
        std::size_t total_tokens = 0;
        for (std::size_t len : layer_seq_lens_) {
            total_tokens += len;
        }
        return total_tokens * num_heads_ * head_dim_ * 2 * sizeof(float);
    }

private:
    std::size_t num_layers_;
    std::size_t num_heads_;
    std::size_t max_seq_len_;
    std::size_t head_dim_;
    std::vector<float> k_buffer_;
    std::vector<float> v_buffer_;
    std::vector<std::size_t> layer_seq_lens_;

    void validate_layer(std::size_t layer) const {
        if (layer >= num_layers_) {
            throw std::out_of_range("Layer index out of range");
        }
    }

    void validate_layer_head(std::size_t layer, std::size_t head) const {
        validate_layer(layer);
        if (head >= num_heads_) {
            throw std::out_of_range("Head index out of range");
        }
    }

    std::size_t offset(std::size_t layer, std::size_t head, std::size_t seq_pos) const noexcept {
        return ((layer * num_heads_ + head) * max_seq_len_ + seq_pos) * head_dim_;
    }

    std::vector<float> get_tensor(const std::vector<float>& buf, std::size_t layer) const {
        validate_layer(layer);
        const std::size_t len = layer_seq_lens_[layer];
        std::vector<float> out(num_heads_ * len * head_dim_);
        const std::size_t copy_elems = len * head_dim_;
        if (copy_elems == 0) {
            return out;
        }
        for (std::size_t h = 0; h < num_heads_; ++h) {
            const float* src = buf.data() + offset(layer, h, 0);
            float* dst = out.data() + h * copy_elems;
            std::memcpy(dst, src, copy_elems * sizeof(float));
        }
        return out;
    }

    std::vector<float> get_head_tensor(const std::vector<float>& buf, std::size_t layer, std::size_t head) const {
        validate_layer_head(layer, head);
        const std::size_t len = layer_seq_lens_[layer];
        std::vector<float> out(len * head_dim_);
        if (len > 0) {
            const float* src = buf.data() + offset(layer, head, 0);
            std::memcpy(out.data(), src, len * head_dim_ * sizeof(float));
        }
        return out;
    }

    void zero_tail(std::size_t layer, std::size_t new_len) {
        const std::size_t cur_len = layer_seq_lens_[layer];
        if (new_len >= cur_len) {
            return;
        }
        const std::size_t clear_elems = (cur_len - new_len) * head_dim_;
        for (std::size_t h = 0; h < num_heads_; ++h) {
            const std::size_t off = offset(layer, h, new_len);
            std::fill(k_buffer_.begin() + static_cast<std::ptrdiff_t>(off),
                      k_buffer_.begin() + static_cast<std::ptrdiff_t>(off + clear_elems),
                      0.0f);
            std::fill(v_buffer_.begin() + static_cast<std::ptrdiff_t>(off),
                      v_buffer_.begin() + static_cast<std::ptrdiff_t>(off + clear_elems),
                      0.0f);
        }
    }
};

}
