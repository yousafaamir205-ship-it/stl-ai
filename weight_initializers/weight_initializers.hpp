#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai::weight_initializers {

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;

enum class FanMode {
    FanIn,
    FanOut,
    FanAvg
};

inline std::pair<std::size_t, std::size_t> compute_fans(const Mat& m, bool row_is_fan_out = true) {
    if (m.empty() || m[0].empty()) {
        throw std::invalid_argument("compute_fans: matrix cannot be empty");
    }
    const std::size_t rows = m.size();
    const std::size_t cols = m[0].size();
    for (std::size_t i = 1; i < rows; ++i) {
        if (m[i].size() != cols) {
            throw std::invalid_argument("compute_fans: ragged matrix is not allowed");
        }
    }
    return row_is_fan_out ? std::make_pair(cols, rows) : std::make_pair(rows, cols);
}

inline double select_fan(std::size_t fan_in, std::size_t fan_out, FanMode mode) {
    if (fan_in == 0 || fan_out == 0) {
        throw std::invalid_argument("select_fan: fan_in and fan_out must be > 0");
    }
    switch (mode) {
        case FanMode::FanIn:
            return static_cast<double>(fan_in);
        case FanMode::FanOut:
            return static_cast<double>(fan_out);
        case FanMode::FanAvg:
            return 0.5 * static_cast<double>(fan_in + fan_out);
    }
    throw std::invalid_argument("select_fan: invalid FanMode");
}

class Constant {
public:
    explicit Constant(double value = 0.0) noexcept : value_(value) {}

    void init(Vec& v) const {
        std::fill(v.begin(), v.end(), value_);
    }

    void init(Mat& m) const {
        for (Vec& row : m) {
            init(row);
        }
    }

    Vec vector(std::size_t size) const {
        return Vec(size, value_);
    }

    Mat matrix(std::size_t rows, std::size_t cols) const {
        return Mat(rows, Vec(cols, value_));
    }

    double value() const noexcept { return value_; }

private:
    double value_;
};

class Uniform {
public:
    explicit Uniform(double low = -0.05, double high = 0.05, std::uint64_t seed = 42)
        : low_(low), high_(high), rng_(seed) {
        if (low_ > high_) {
            throw std::invalid_argument("Uniform: low must be <= high");
        }
    }

    void init(Vec& v) {
        std::uniform_real_distribution<double> dist(low_, high_);
        for (double& x : v) {
            x = dist(rng_);
        }
    }

    void init(Mat& m) {
        for (Vec& row : m) {
            init(row);
        }
    }

    Vec vector(std::size_t size) {
        Vec v(size);
        init(v);
        return v;
    }

    Mat matrix(std::size_t rows, std::size_t cols) {
        Mat m(rows, Vec(cols));
        init(m);
        return m;
    }

    void set_seed(std::uint64_t seed) { rng_.seed(seed); }

private:
    double low_;
    double high_;
    std::mt19937_64 rng_;
};

class Normal {
public:
    explicit Normal(double mean = 0.0, double stddev = 0.01, std::uint64_t seed = 42)
        : mean_(mean), stddev_(stddev), rng_(seed) {
        if (stddev_ < 0.0) {
            throw std::invalid_argument("Normal: stddev must be >= 0");
        }
    }

    void init(Vec& v) {
        if (stddev_ == 0.0) {
            std::fill(v.begin(), v.end(), mean_);
            return;
        }
        std::normal_distribution<double> dist(mean_, stddev_);
        for (double& x : v) {
            x = dist(rng_);
        }
    }

    void init(Mat& m) {
        for (Vec& row : m) {
            init(row);
        }
    }

    Vec vector(std::size_t size) {
        Vec v(size);
        init(v);
        return v;
    }

    Mat matrix(std::size_t rows, std::size_t cols) {
        Mat m(rows, Vec(cols));
        init(m);
        return m;
    }

    void set_seed(std::uint64_t seed) { rng_.seed(seed); }

private:
    double mean_;
    double stddev_;
    std::mt19937_64 rng_;
};

class XavierUniform {
public:
    explicit XavierUniform(double gain = 1.0, std::uint64_t seed = 42)
        : gain_(gain), rng_(seed) {
        if (gain_ <= 0.0) {
            throw std::invalid_argument("XavierUniform: gain must be > 0");
        }
    }

    void init(Mat& m, std::size_t fan_in, std::size_t fan_out) {
        if (fan_in == 0 || fan_out == 0) {
            throw std::invalid_argument("XavierUniform::init: fan_in and fan_out must be > 0");
        }
        const double limit = gain_ * std::sqrt(6.0 / static_cast<double>(fan_in + fan_out));
        std::uniform_real_distribution<double> dist(-limit, limit);
        for (Vec& row : m) {
            for (double& x : row) {
                x = dist(rng_);
            }
        }
    }

    void init(Mat& m, bool row_is_fan_out = true) {
        const auto fans = compute_fans(m, row_is_fan_out);
        init(m, fans.first, fans.second);
    }

    Mat matrix(std::size_t rows, std::size_t cols, bool row_is_fan_out = true) {
        Mat m(rows, Vec(cols));
        init(m, row_is_fan_out);
        return m;
    }

    void set_seed(std::uint64_t seed) { rng_.seed(seed); }

private:
    double gain_;
    std::mt19937_64 rng_;
};

class XavierNormal {
public:
    explicit XavierNormal(double gain = 1.0, std::uint64_t seed = 42)
        : gain_(gain), rng_(seed) {
        if (gain_ <= 0.0) {
            throw std::invalid_argument("XavierNormal: gain must be > 0");
        }
    }

    void init(Mat& m, std::size_t fan_in, std::size_t fan_out) {
        if (fan_in == 0 || fan_out == 0) {
            throw std::invalid_argument("XavierNormal::init: fan_in and fan_out must be > 0");
        }
        const double stddev = gain_ * std::sqrt(2.0 / static_cast<double>(fan_in + fan_out));
        std::normal_distribution<double> dist(0.0, stddev);
        for (Vec& row : m) {
            for (double& x : row) {
                x = dist(rng_);
            }
        }
    }

    void init(Mat& m, bool row_is_fan_out = true) {
        const auto fans = compute_fans(m, row_is_fan_out);
        init(m, fans.first, fans.second);
    }

    Mat matrix(std::size_t rows, std::size_t cols, bool row_is_fan_out = true) {
        Mat m(rows, Vec(cols));
        init(m, row_is_fan_out);
        return m;
    }

    void set_seed(std::uint64_t seed) { rng_.seed(seed); }

private:
    double gain_;
    std::mt19937_64 rng_;
};

class HeUniform {
public:
    explicit HeUniform(double negative_slope = 0.0, FanMode mode = FanMode::FanIn, std::uint64_t seed = 42)
        : negative_slope_(negative_slope), mode_(mode), rng_(seed) {}

    void init(Mat& m, std::size_t fan_in, std::size_t fan_out) {
        const double fan = select_fan(fan_in, fan_out, mode_);
        const double gain = std::sqrt(2.0 / (1.0 + negative_slope_ * negative_slope_));
        const double limit = gain * std::sqrt(3.0 / fan);
        std::uniform_real_distribution<double> dist(-limit, limit);
        for (Vec& row : m) {
            for (double& x : row) {
                x = dist(rng_);
            }
        }
    }

    void init(Mat& m, bool row_is_fan_out = true) {
        const auto fans = compute_fans(m, row_is_fan_out);
        init(m, fans.first, fans.second);
    }

    Mat matrix(std::size_t rows, std::size_t cols, bool row_is_fan_out = true) {
        Mat m(rows, Vec(cols));
        init(m, row_is_fan_out);
        return m;
    }

    void set_seed(std::uint64_t seed) { rng_.seed(seed); }

private:
    double negative_slope_;
    FanMode mode_;
    std::mt19937_64 rng_;
};

class HeNormal {
public:
    explicit HeNormal(double negative_slope = 0.0, FanMode mode = FanMode::FanIn, std::uint64_t seed = 42)
        : negative_slope_(negative_slope), mode_(mode), rng_(seed) {}

    void init(Mat& m, std::size_t fan_in, std::size_t fan_out) {
        const double fan = select_fan(fan_in, fan_out, mode_);
        const double gain = std::sqrt(2.0 / (1.0 + negative_slope_ * negative_slope_));
        const double stddev = gain / std::sqrt(fan);
        std::normal_distribution<double> dist(0.0, stddev);
        for (Vec& row : m) {
            for (double& x : row) {
                x = dist(rng_);
            }
        }
    }

    void init(Mat& m, bool row_is_fan_out = true) {
        const auto fans = compute_fans(m, row_is_fan_out);
        init(m, fans.first, fans.second);
    }

    Mat matrix(std::size_t rows, std::size_t cols, bool row_is_fan_out = true) {
        Mat m(rows, Vec(cols));
        init(m, row_is_fan_out);
        return m;
    }

    void set_seed(std::uint64_t seed) { rng_.seed(seed); }

private:
    double negative_slope_;
    FanMode mode_;
    std::mt19937_64 rng_;
};

class LeCunNormal {
public:
    explicit LeCunNormal(FanMode mode = FanMode::FanIn, std::uint64_t seed = 42)
        : mode_(mode), rng_(seed) {}

    void init(Mat& m, std::size_t fan_in, std::size_t fan_out) {
        const double fan = select_fan(fan_in, fan_out, mode_);
        const double stddev = 1.0 / std::sqrt(fan);
        std::normal_distribution<double> dist(0.0, stddev);
        for (Vec& row : m) {
            for (double& x : row) {
                x = dist(rng_);
            }
        }
    }

    void init(Mat& m, bool row_is_fan_out = true) {
        const auto fans = compute_fans(m, row_is_fan_out);
        init(m, fans.first, fans.second);
    }

    Mat matrix(std::size_t rows, std::size_t cols, bool row_is_fan_out = true) {
        Mat m(rows, Vec(cols));
        init(m, row_is_fan_out);
        return m;
    }

    void set_seed(std::uint64_t seed) { rng_.seed(seed); }

private:
    FanMode mode_;
    std::mt19937_64 rng_;
};

class OrthogonalInitializer {
public:
    explicit OrthogonalInitializer(double gain = 1.0, std::uint64_t seed = 42)
        : gain_(gain), rng_(seed) {
        if (gain_ <= 0.0) {
            throw std::invalid_argument("OrthogonalInitializer: gain must be > 0");
        }
    }

    void init(Mat& m) {
        if (m.empty() || m[0].empty()) {
            throw std::invalid_argument("OrthogonalInitializer::init: matrix cannot be empty");
        }
        const std::size_t rows = m.size();
        const std::size_t cols = m[0].size();
        for (std::size_t i = 1; i < rows; ++i) {
            if (m[i].size() != cols) {
                throw std::invalid_argument("OrthogonalInitializer::init: ragged matrix is not allowed");
            }
        }

        const bool transpose = (rows < cols);
        const std::size_t r = transpose ? cols : rows;
        const std::size_t c = transpose ? rows : cols;

        Mat q(r, Vec(c, 0.0));
        std::normal_distribution<double> dist(0.0, 1.0);
        for (std::size_t i = 0; i < r; ++i) {
            for (std::size_t j = 0; j < c; ++j) {
                q[i][j] = dist(rng_);
            }
        }

        for (std::size_t j = 0; j < c; ++j) {
            for (int pass = 0; pass < 2; ++pass) {
                for (std::size_t k = 0; k < j; ++k) {
                    double dot = 0.0;
                    for (std::size_t i = 0; i < r; ++i) {
                        dot += q[i][j] * q[i][k];
                    }
                    for (std::size_t i = 0; i < r; ++i) {
                        q[i][j] -= dot * q[i][k];
                    }
                }
            }

            double norm_sq = 0.0;
            for (std::size_t i = 0; i < r; ++i) {
                norm_sq += q[i][j] * q[i][j];
            }
            if (norm_sq < 1e-24) {
                for (std::size_t i = 0; i < r; ++i) {
                    q[i][j] = (i == j) ? 1.0 : 0.0;
                }
                for (std::size_t k = 0; k < j; ++k) {
                    double dot = 0.0;
                    for (std::size_t i = 0; i < r; ++i) {
                        dot += q[i][j] * q[i][k];
                    }
                    for (std::size_t i = 0; i < r; ++i) {
                        q[i][j] -= dot * q[i][k];
                    }
                }
                norm_sq = 0.0;
                for (std::size_t i = 0; i < r; ++i) {
                    norm_sq += q[i][j] * q[i][j];
                }
            }
            const double inv_norm = 1.0 / std::sqrt(norm_sq);
            for (std::size_t i = 0; i < r; ++i) {
                q[i][j] *= inv_norm;
            }
        }

        if (transpose) {
            for (std::size_t i = 0; i < rows; ++i) {
                for (std::size_t j = 0; j < cols; ++j) {
                    m[i][j] = gain_ * q[j][i];
                }
            }
        } else {
            for (std::size_t i = 0; i < rows; ++i) {
                for (std::size_t j = 0; j < cols; ++j) {
                    m[i][j] = gain_ * q[i][j];
                }
            }
        }
    }

    Mat matrix(std::size_t rows, std::size_t cols) {
        Mat m(rows, Vec(cols));
        init(m);
        return m;
    }

    void set_seed(std::uint64_t seed) { rng_.seed(seed); }

private:
    double gain_;
    std::mt19937_64 rng_;
};

}
