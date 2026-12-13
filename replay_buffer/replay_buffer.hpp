#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai {
namespace replay_buffer {

template <typename Transition>
class ReplayBuffer {
public:
    explicit ReplayBuffer(std::size_t capacity, unsigned int seed = 42)
        : capacity_(capacity), write_pos_(0), size_(0), rng_(seed) {
        if (capacity_ == 0) {
            throw std::invalid_argument("ReplayBuffer: capacity must be > 0");
        }
        buffer_.resize(capacity_);
    }

    void push(const Transition& transition) {
        buffer_[write_pos_] = transition;
        write_pos_ = (write_pos_ + 1) % capacity_;
        if (size_ < capacity_) {
            ++size_;
        }
    }

    void push(Transition&& transition) {
        buffer_[write_pos_] = std::move(transition);
        write_pos_ = (write_pos_ + 1) % capacity_;
        if (size_ < capacity_) {
            ++size_;
        }
    }

    std::vector<Transition> sample(std::size_t batch_size) {
        if (batch_size == 0) {
            throw std::invalid_argument("ReplayBuffer::sample: batch_size must be > 0");
        }
        if (batch_size > size_) {
            throw std::invalid_argument("ReplayBuffer::sample: batch_size exceeds current buffer size");
        }
        std::vector<Transition> out;
        out.reserve(batch_size);
        std::uniform_int_distribution<std::size_t> dist(0, size_ - 1);
        for (std::size_t i = 0; i < batch_size; ++i) {
            out.push_back(buffer_[dist(rng_)]);
        }
        return out;
    }

    std::size_t size() const { return size_; }
    std::size_t capacity() const { return capacity_; }
    bool empty() const { return size_ == 0; }

    void clear() {
        write_pos_ = 0;
        size_ = 0;
    }

private:
    std::size_t capacity_;
    std::size_t write_pos_;
    std::size_t size_;
    std::vector<Transition> buffer_;
    std::mt19937 rng_;
};

class SumTree {
public:
    explicit SumTree(std::size_t capacity)
        : capacity_(capacity), pow2_cap_(1) {
        if (capacity_ == 0) {
            throw std::invalid_argument("SumTree: capacity must be > 0");
        }
        while (pow2_cap_ < capacity_) {
            pow2_cap_ <<= 1;
        }
        sum_tree_.assign(2 * pow2_cap_, 0.0);
        min_tree_.assign(2 * pow2_cap_, std::numeric_limits<double>::infinity());
    }

    void update(std::size_t data_idx, double priority) {
        if (data_idx >= capacity_) {
            throw std::out_of_range("SumTree::update: data_idx out of range");
        }
        if (!std::isfinite(priority) || priority < 0.0) {
            throw std::invalid_argument("SumTree::update: priority must be finite and >= 0");
        }
        std::size_t tree_idx = pow2_cap_ + data_idx;
        sum_tree_[tree_idx] = priority;
        min_tree_[tree_idx] = (priority > 0.0) ? priority : std::numeric_limits<double>::infinity();

        tree_idx >>= 1;
        while (tree_idx >= 1) {
            const std::size_t left = tree_idx << 1;
            const std::size_t right = left | 1;
            sum_tree_[tree_idx] = sum_tree_[left] + sum_tree_[right];
            min_tree_[tree_idx] = std::min(min_tree_[left], min_tree_[right]);
            tree_idx >>= 1;
        }
    }

    std::pair<std::size_t, double> get(double s) const {
        if (sum_tree_[1] <= 0.0) {
            throw std::logic_error("SumTree::get: total priority is zero");
        }
        double target = std::max(0.0, std::min(s, sum_tree_[1]));
        std::size_t idx = 1;
        while (idx < pow2_cap_) {
            const std::size_t left = idx << 1;
            const std::size_t right = left | 1;
            if (sum_tree_[left] > 0.0 && (target <= sum_tree_[left] || sum_tree_[right] <= 0.0)) {
                idx = left;
            } else {
                target -= sum_tree_[left];
                idx = right;
            }
        }
        std::size_t data_idx = idx - pow2_cap_;
        if (data_idx >= capacity_) {
            data_idx = capacity_ - 1;
        }
        return {data_idx, sum_tree_[pow2_cap_ + data_idx]};
    }

    double total() const { return sum_tree_[1]; }
    double min_priority() const { return min_tree_[1]; }
    std::size_t capacity() const { return capacity_; }

    void clear() {
        std::fill(sum_tree_.begin(), sum_tree_.end(), 0.0);
        std::fill(min_tree_.begin(), min_tree_.end(), std::numeric_limits<double>::infinity());
    }

private:
    std::size_t capacity_;
    std::size_t pow2_cap_;
    std::vector<double> sum_tree_;
    std::vector<double> min_tree_;
};

template <typename Transition>
struct PrioritizedSample {
    std::vector<Transition> transitions;
    std::vector<std::size_t> indices;
    std::vector<double> weights;
};

template <typename Transition>
class PrioritizedReplayBuffer {
public:
    PrioritizedReplayBuffer(
        std::size_t capacity,
        double alpha = 0.6,
        double beta = 0.4,
        double eps = 1e-6,
        unsigned int seed = 42)
        : capacity_(capacity),
          alpha_(alpha),
          beta_(beta),
          eps_(eps),
          max_priority_(1.0),
          write_pos_(0),
          size_(0),
          tree_(capacity),
          rng_(seed) {
        if (!std::isfinite(alpha_) || alpha_ < 0.0) {
            throw std::invalid_argument("PrioritizedReplayBuffer: alpha must be finite and >= 0");
        }
        if (!std::isfinite(beta_) || beta_ < 0.0) {
            throw std::invalid_argument("PrioritizedReplayBuffer: beta must be finite and >= 0");
        }
        if (!std::isfinite(eps_) || eps_ <= 0.0) {
            throw std::invalid_argument("PrioritizedReplayBuffer: eps must be finite and > 0");
        }
        buffer_.resize(capacity_);
    }

    void push(const Transition& transition) {
        push(transition, max_priority_);
    }

    void push(const Transition& transition, double priority) {
        if (!std::isfinite(priority) || priority < 0.0) {
            throw std::invalid_argument("PrioritizedReplayBuffer::push: priority must be finite and >= 0");
        }
        buffer_[write_pos_] = transition;
        const double adjusted = std::pow(priority + eps_, alpha_);
        tree_.update(write_pos_, adjusted);
        if (priority > max_priority_) {
            max_priority_ = priority;
        }
        write_pos_ = (write_pos_ + 1) % capacity_;
        if (size_ < capacity_) {
            ++size_;
        }
    }

    PrioritizedSample<Transition> sample(std::size_t batch_size, double beta_override = -1.0) {
        if (batch_size == 0) {
            throw std::invalid_argument("PrioritizedReplayBuffer::sample: batch_size must be > 0");
        }
        if (batch_size > size_) {
            throw std::invalid_argument("PrioritizedReplayBuffer::sample: batch_size exceeds current buffer size");
        }
        const double active_beta = (beta_override >= 0.0) ? beta_override : beta_;
        if (!std::isfinite(active_beta)) {
            throw std::invalid_argument("PrioritizedReplayBuffer::sample: beta must be finite");
        }

        const double total_p = tree_.total();
        if (total_p <= 0.0) {
            throw std::logic_error("PrioritizedReplayBuffer::sample: total priority must be positive");
        }

        const double min_p = tree_.min_priority();
        const double p_min = min_p / total_p;
        const double max_weight = std::pow(static_cast<double>(size_) * p_min, -active_beta);

        PrioritizedSample<Transition> out;
        out.transitions.reserve(batch_size);
        out.indices.reserve(batch_size);
        out.weights.reserve(batch_size);

        const double segment = total_p / static_cast<double>(batch_size);
        for (std::size_t i = 0; i < batch_size; ++i) {
            const double low = segment * static_cast<double>(i);
            const double high = segment * static_cast<double>(i + 1);
            std::uniform_real_distribution<double> dist(low, high);
            const auto found = tree_.get(dist(rng_));
            const std::size_t data_idx = found.first;
            const double p_i = found.second / total_p;
            const double raw_weight = std::pow(static_cast<double>(size_) * p_i, -active_beta);
            const double norm_weight = (max_weight > 0.0 && std::isfinite(max_weight)) ? (raw_weight / max_weight) : 1.0;

            out.transitions.push_back(buffer_[data_idx]);
            out.indices.push_back(data_idx);
            out.weights.push_back(norm_weight);
        }
        return out;
    }

    void update_priorities(const std::vector<std::size_t>& indices, const std::vector<double>& priorities) {
        if (indices.size() != priorities.size()) {
            throw std::invalid_argument("PrioritizedReplayBuffer::update_priorities: indices and priorities size mismatch");
        }
        for (std::size_t i = 0; i < indices.size(); ++i) {
            if (indices[i] >= size_) {
                throw std::out_of_range("PrioritizedReplayBuffer::update_priorities: index out of current buffer range");
            }
            if (!std::isfinite(priorities[i]) || priorities[i] < 0.0) {
                throw std::invalid_argument("PrioritizedReplayBuffer::update_priorities: priority must be finite and >= 0");
            }
            const double adjusted = std::pow(priorities[i] + eps_, alpha_);
            tree_.update(indices[i], adjusted);
            if (priorities[i] > max_priority_) {
                max_priority_ = priorities[i];
            }
        }
    }

    void set_beta(double beta) {
        if (!std::isfinite(beta) || beta < 0.0) {
            throw std::invalid_argument("PrioritizedReplayBuffer::set_beta: beta must be finite and >= 0");
        }
        beta_ = beta;
    }

    double alpha() const { return alpha_; }
    double beta() const { return beta_; }
    double max_priority() const { return max_priority_; }
    std::size_t size() const { return size_; }
    std::size_t capacity() const { return capacity_; }
    bool empty() const { return size_ == 0; }

    void clear() {
        write_pos_ = 0;
        size_ = 0;
        max_priority_ = 1.0;
        tree_.clear();
    }

private:
    std::size_t capacity_;
    double alpha_;
    double beta_;
    double eps_;
    double max_priority_;
    std::size_t write_pos_;
    std::size_t size_;
    std::vector<Transition> buffer_;
    SumTree tree_;
    std::mt19937 rng_;
};

}
}
