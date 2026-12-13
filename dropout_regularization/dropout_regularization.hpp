#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace ai::dropout_regularization {

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;
using Tensor3D = std::vector<Mat>;
using Tensor4D = std::vector<Tensor3D>;

class Dropout {
public:
    explicit Dropout(double p = 0.5, std::uint64_t seed = 42)
        : p_(p), training_(true), rng_(seed) {
        if (p_ < 0.0 || p_ >= 1.0) {
            throw std::invalid_argument("Dropout: p must be in [0.0, 1.0)");
        }
    }

    void set_training(bool training) noexcept {
        training_ = training;
    }

    bool is_training() const noexcept {
        return training_;
    }

    void set_seed(std::uint64_t seed) {
        rng_.seed(seed);
    }

    double p() const noexcept {
        return p_;
    }

    Vec forward(const Vec& x) {
        if (x.empty()) {
            throw std::invalid_argument("Dropout::forward: input vector cannot be empty");
        }
        if (!training_ || p_ == 0.0) {
            mask_1d_.assign(x.size(), 1.0);
            return x;
        }

        const double keep_prob = 1.0 - p_;
        const double scale = 1.0 / keep_prob;
        std::bernoulli_distribution dist(keep_prob);

        mask_1d_.resize(x.size());
        Vec out(x.size(), 0.0);
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double m = dist(rng_) ? scale : 0.0;
            mask_1d_[i] = m;
            out[i] = x[i] * m;
        }
        return out;
    }

    Vec backward(const Vec& grad_output) const {
        if (grad_output.size() != mask_1d_.size()) {
            throw std::invalid_argument("Dropout::backward: grad_output size does not match cached mask");
        }
        Vec grad_input(grad_output.size(), 0.0);
        for (std::size_t i = 0; i < grad_output.size(); ++i) {
            grad_input[i] = grad_output[i] * mask_1d_[i];
        }
        return grad_input;
    }

    Mat forward(const Mat& x) {
        if (x.empty() || x[0].empty()) {
            throw std::invalid_argument("Dropout::forward: input matrix cannot be empty");
        }
        const std::size_t cols = x[0].size();
        for (std::size_t i = 1; i < x.size(); ++i) {
            if (x[i].size() != cols) {
                throw std::invalid_argument("Dropout::forward: ragged matrix is not allowed");
            }
        }
        if (!training_ || p_ == 0.0) {
            mask_2d_.assign(x.size(), Vec(cols, 1.0));
            return x;
        }

        const double keep_prob = 1.0 - p_;
        const double scale = 1.0 / keep_prob;
        std::bernoulli_distribution dist(keep_prob);

        mask_2d_.assign(x.size(), Vec(cols, 0.0));
        Mat out(x.size(), Vec(cols, 0.0));
        for (std::size_t i = 0; i < x.size(); ++i) {
            for (std::size_t j = 0; j < cols; ++j) {
                const double m = dist(rng_) ? scale : 0.0;
                mask_2d_[i][j] = m;
                out[i][j] = x[i][j] * m;
            }
        }
        return out;
    }

    Mat backward(const Mat& grad_output) const {
        if (grad_output.size() != mask_2d_.size()) {
            throw std::invalid_argument("Dropout::backward: grad_output rows do not match cached mask");
        }
        Mat grad_input(grad_output.size());
        for (std::size_t i = 0; i < grad_output.size(); ++i) {
            if (grad_output[i].size() != mask_2d_[i].size()) {
                throw std::invalid_argument("Dropout::backward: grad_output cols do not match cached mask");
            }
            grad_input[i].resize(grad_output[i].size());
            for (std::size_t j = 0; j < grad_output[i].size(); ++j) {
                grad_input[i][j] = grad_output[i][j] * mask_2d_[i][j];
            }
        }
        return grad_input;
    }

    const Vec& last_mask_1d() const noexcept { return mask_1d_; }
    const Mat& last_mask_2d() const noexcept { return mask_2d_; }

private:
    double p_;
    bool training_;
    std::mt19937_64 rng_;
    Vec mask_1d_;
    Mat mask_2d_;
};

class SpatialDropout2D {
public:
    explicit SpatialDropout2D(double p = 0.5, std::uint64_t seed = 42)
        : p_(p), training_(true), rng_(seed) {
        if (p_ < 0.0 || p_ >= 1.0) {
            throw std::invalid_argument("SpatialDropout2D: p must be in [0.0, 1.0)");
        }
    }

    void set_training(bool training) noexcept {
        training_ = training;
    }

    bool is_training() const noexcept {
        return training_;
    }

    void set_seed(std::uint64_t seed) {
        rng_.seed(seed);
    }

    double p() const noexcept {
        return p_;
    }

    Tensor3D forward(const Tensor3D& x) {
        validate_3d(x, "SpatialDropout2D::forward");
        const std::size_t channels = x.size();
        const std::size_t height = x[0].size();
        const std::size_t width = x[0][0].size();

        if (!training_ || p_ == 0.0) {
            channel_mask_3d_.assign(channels, 1.0);
            return x;
        }

        const double keep_prob = 1.0 - p_;
        const double scale = 1.0 / keep_prob;
        std::bernoulli_distribution dist(keep_prob);

        channel_mask_3d_.resize(channels);
        Tensor3D out(channels, Mat(height, Vec(width, 0.0)));
        for (std::size_t c = 0; c < channels; ++c) {
            const double m = dist(rng_) ? scale : 0.0;
            channel_mask_3d_[c] = m;
            if (m != 0.0) {
                for (std::size_t h = 0; h < height; ++h) {
                    for (std::size_t w = 0; w < width; ++w) {
                        out[c][h][w] = x[c][h][w] * m;
                    }
                }
            }
        }
        return out;
    }

    Tensor3D backward(const Tensor3D& grad_output) const {
        validate_3d(grad_output, "SpatialDropout2D::backward");
        if (grad_output.size() != channel_mask_3d_.size()) {
            throw std::invalid_argument("SpatialDropout2D::backward: channel count does not match cached mask");
        }
        const std::size_t channels = grad_output.size();
        const std::size_t height = grad_output[0].size();
        const std::size_t width = grad_output[0][0].size();

        Tensor3D grad_input(channels, Mat(height, Vec(width, 0.0)));
        for (std::size_t c = 0; c < channels; ++c) {
            const double m = channel_mask_3d_[c];
            if (m != 0.0) {
                for (std::size_t h = 0; h < height; ++h) {
                    for (std::size_t w = 0; w < width; ++w) {
                        grad_input[c][h][w] = grad_output[c][h][w] * m;
                    }
                }
            }
        }
        return grad_input;
    }

    Tensor4D forward(const Tensor4D& x) {
        if (x.empty()) {
            throw std::invalid_argument("SpatialDropout2D::forward: batch cannot be empty");
        }
        const std::size_t batch = x.size();
        const std::size_t channels = x[0].size();
        for (std::size_t b = 0; b < batch; ++b) {
            validate_3d(x[b], "SpatialDropout2D::forward");
            if (x[b].size() != channels) {
                throw std::invalid_argument("SpatialDropout2D::forward: channel count mismatch across batch");
            }
        }

        const std::size_t height = x[0][0].size();
        const std::size_t width = x[0][0][0].size();

        if (!training_ || p_ == 0.0) {
            channel_mask_4d_.assign(batch, Vec(channels, 1.0));
            return x;
        }

        const double keep_prob = 1.0 - p_;
        const double scale = 1.0 / keep_prob;
        std::bernoulli_distribution dist(keep_prob);

        channel_mask_4d_.assign(batch, Vec(channels, 0.0));
        Tensor4D out(batch, Tensor3D(channels, Mat(height, Vec(width, 0.0))));
        for (std::size_t b = 0; b < batch; ++b) {
            for (std::size_t c = 0; c < channels; ++c) {
                const double m = dist(rng_) ? scale : 0.0;
                channel_mask_4d_[b][c] = m;
                if (m != 0.0) {
                    for (std::size_t h = 0; h < height; ++h) {
                        for (std::size_t w = 0; w < width; ++w) {
                            out[b][c][h][w] = x[b][c][h][w] * m;
                        }
                    }
                }
            }
        }
        return out;
    }

    Tensor4D backward(const Tensor4D& grad_output) const {
        if (grad_output.size() != channel_mask_4d_.size()) {
            throw std::invalid_argument("SpatialDropout2D::backward: batch size does not match cached mask");
        }
        const std::size_t batch = grad_output.size();
        const std::size_t channels = channel_mask_4d_[0].size();
        Tensor4D grad_input(batch);
        for (std::size_t b = 0; b < batch; ++b) {
            validate_3d(grad_output[b], "SpatialDropout2D::backward");
            if (grad_output[b].size() != channels) {
                throw std::invalid_argument("SpatialDropout2D::backward: channel count mismatch");
            }
            const std::size_t height = grad_output[b][0].size();
            const std::size_t width = grad_output[b][0][0].size();
            grad_input[b].assign(channels, Mat(height, Vec(width, 0.0)));
            for (std::size_t c = 0; c < channels; ++c) {
                const double m = channel_mask_4d_[b][c];
                if (m != 0.0) {
                    for (std::size_t h = 0; h < height; ++h) {
                        for (std::size_t w = 0; w < width; ++w) {
                            grad_input[b][c][h][w] = grad_output[b][c][h][w] * m;
                        }
                    }
                }
            }
        }
        return grad_input;
    }

    const Vec& last_channel_mask_3d() const noexcept { return channel_mask_3d_; }
    const Mat& last_channel_mask_4d() const noexcept { return channel_mask_4d_; }

private:
    static void validate_3d(const Tensor3D& t, const char* caller) {
        if (t.empty() || t[0].empty() || t[0][0].empty()) {
            throw std::invalid_argument(std::string(caller) + ": 3D tensor dimensions must be non-empty");
        }
        const std::size_t h = t[0].size();
        const std::size_t w = t[0][0].size();
        for (std::size_t c = 0; c < t.size(); ++c) {
            if (t[c].size() != h) {
                throw std::invalid_argument(std::string(caller) + ": inconsistent height across channels");
            }
            for (std::size_t r = 0; r < h; ++r) {
                if (t[c][r].size() != w) {
                    throw std::invalid_argument(std::string(caller) + ": inconsistent width across rows");
                }
            }
        }
    }

    double p_;
    bool training_;
    std::mt19937_64 rng_;
    Vec channel_mask_3d_;
    Mat channel_mask_4d_;
};

class WeightRegularizer {
public:
    explicit WeightRegularizer(double l1_lambda = 0.0, double l2_lambda = 0.0)
        : l1_lambda_(l1_lambda), l2_lambda_(l2_lambda) {
        if (l1_lambda_ < 0.0 || l2_lambda_ < 0.0) {
            throw std::invalid_argument("WeightRegularizer: regularization strengths must be >= 0");
        }
    }

    double loss(const Vec& weights) const noexcept {
        double l1_sum = 0.0;
        double l2_sum = 0.0;
        for (double w : weights) {
            l1_sum += std::abs(w);
            l2_sum += w * w;
        }
        return l1_lambda_ * l1_sum + 0.5 * l2_lambda_ * l2_sum;
    }

    double loss(const Mat& weights) const noexcept {
        double total = 0.0;
        for (const Vec& row : weights) {
            total += loss(row);
        }
        return total;
    }

    void add_grad(const Vec& weights, Vec& grads) const {
        if (weights.size() != grads.size()) {
            throw std::invalid_argument("WeightRegularizer::add_grad: weights and grads sizes must match");
        }
        for (std::size_t i = 0; i < weights.size(); ++i) {
            const double w = weights[i];
            const double sgn = (w > 0.0) ? 1.0 : ((w < 0.0) ? -1.0 : 0.0);
            grads[i] += l1_lambda_ * sgn + l2_lambda_ * w;
        }
    }

    void add_grad(const Mat& weights, Mat& grads) const {
        if (weights.size() != grads.size()) {
            throw std::invalid_argument("WeightRegularizer::add_grad: weights and grads row counts must match");
        }
        for (std::size_t i = 0; i < weights.size(); ++i) {
            add_grad(weights[i], grads[i]);
        }
    }

    double l1_lambda() const noexcept { return l1_lambda_; }
    double l2_lambda() const noexcept { return l2_lambda_; }

private:
    double l1_lambda_;
    double l2_lambda_;
};

class L1Regularizer : public WeightRegularizer {
public:
    explicit L1Regularizer(double lambda = 1e-4) : WeightRegularizer(lambda, 0.0) {}
};

class L2Regularizer : public WeightRegularizer {
public:
    explicit L2Regularizer(double lambda = 1e-4) : WeightRegularizer(0.0, lambda) {}
};

}
