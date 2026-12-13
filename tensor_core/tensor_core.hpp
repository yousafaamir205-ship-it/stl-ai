#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ai::tensor_core {

template <typename T = double>
class Tensor {
public:
    Tensor() : shape_{}, strides_{}, data_(1, T{}) {}

    explicit Tensor(const std::vector<std::size_t>& shape, T fill_value = T{})
        : shape_(shape), strides_(compute_strides(shape)) {
        std::size_t total = compute_size(shape_);
        data_.assign(total, fill_value);
    }

    Tensor(const std::vector<std::size_t>& shape, const std::vector<T>& data)
        : shape_(shape), strides_(compute_strides(shape)), data_(data) {
        std::size_t total = compute_size(shape_);
        if (data_.size() != total) {
            throw std::invalid_argument("Data size does not match tensor shape");
        }
    }

    Tensor(const std::vector<std::size_t>& shape, std::vector<T>&& data)
        : shape_(shape), strides_(compute_strides(shape)), data_(std::move(data)) {
        std::size_t total = compute_size(shape_);
        if (data_.size() != total) {
            throw std::invalid_argument("Data size does not match tensor shape");
        }
    }

    const std::vector<std::size_t>& shape() const noexcept { return shape_; }
    const std::vector<std::size_t>& strides() const noexcept { return strides_; }
    std::size_t ndim() const noexcept { return shape_.size(); }
    std::size_t size() const noexcept { return data_.size(); }

    std::vector<T>& data() noexcept { return data_; }
    const std::vector<T>& data() const noexcept { return data_; }

    T& operator[](std::size_t flat_idx) { return data_[flat_idx]; }
    const T& operator[](std::size_t flat_idx) const { return data_[flat_idx]; }

    T& flat_at(std::size_t flat_idx) {
        if (flat_idx >= data_.size()) {
            throw std::out_of_range("Flat index out of range");
        }
        return data_[flat_idx];
    }

    const T& flat_at(std::size_t flat_idx) const {
        if (flat_idx >= data_.size()) {
            throw std::out_of_range("Flat index out of range");
        }
        return data_[flat_idx];
    }

    std::size_t flat_index(const std::vector<std::size_t>& indices) const {
        if (indices.size() != shape_.size()) {
            throw std::invalid_argument("Index count does not match tensor dimensions");
        }
        std::size_t idx = 0;
        for (std::size_t i = 0; i < shape_.size(); ++i) {
            if (indices[i] >= shape_[i]) {
                throw std::out_of_range("Tensor index out of range");
            }
            idx += indices[i] * strides_[i];
        }
        return idx;
    }

    T& at(const std::vector<std::size_t>& indices) {
        return data_[flat_index(indices)];
    }

    const T& at(const std::vector<std::size_t>& indices) const {
        return data_[flat_index(indices)];
    }

    Tensor<T> reshape(const std::vector<std::size_t>& new_shape) const {
        std::size_t new_total = compute_size(new_shape);
        if (new_total != data_.size()) {
            throw std::invalid_argument("Cannot reshape tensor: total element count mismatch");
        }
        return Tensor<T>(new_shape, data_);
    }

    Tensor<T> transpose() const {
        if (shape_.size() != 2) {
            throw std::invalid_argument("2D transpose requires a 2-dimensional tensor");
        }
        return transpose({1, 0});
    }

    Tensor<T> transpose(const std::vector<std::size_t>& axes) const {
        if (axes.size() != shape_.size()) {
            throw std::invalid_argument("Axes count must match tensor dimensions");
        }
        std::vector<bool> seen(shape_.size(), false);
        std::vector<std::size_t> new_shape(shape_.size());
        for (std::size_t i = 0; i < axes.size(); ++i) {
            if (axes[i] >= shape_.size() || seen[axes[i]]) {
                throw std::invalid_argument("Invalid axis permutation");
            }
            seen[axes[i]] = true;
            new_shape[i] = shape_[axes[i]];
        }

        Tensor<T> result(new_shape);
        if (shape_.empty()) {
            result.data_[0] = data_[0];
            return result;
        }

        std::vector<std::size_t> coords(shape_.size(), 0);
        for (std::size_t src_idx = 0; src_idx < data_.size(); ++src_idx) {
            std::size_t dst_idx = 0;
            for (std::size_t d = 0; d < shape_.size(); ++d) {
                dst_idx += coords[axes[d]] * result.strides_[d];
            }
            result.data_[dst_idx] = data_[src_idx];
            increment_coords(coords, shape_);
        }
        return result;
    }

    Tensor<T> add(const Tensor<T>& other) const {
        return binary_op(other, [](const T& a, const T& b) { return a + b; });
    }

    Tensor<T> sub(const Tensor<T>& other) const {
        return binary_op(other, [](const T& a, const T& b) { return a - b; });
    }

    Tensor<T> mul(const Tensor<T>& other) const {
        return binary_op(other, [](const T& a, const T& b) { return a * b; });
    }

    Tensor<T> div(const Tensor<T>& other) const {
        return binary_op(other, [](const T& a, const T& b) {
            if (b == T{}) {
                throw std::runtime_error("Division by zero in tensor division");
            }
            return a / b;
        });
    }

    Tensor<T> add(T scalar) const {
        return unary_op([scalar](const T& a) { return a + scalar; });
    }

    Tensor<T> sub(T scalar) const {
        return unary_op([scalar](const T& a) { return a - scalar; });
    }

    Tensor<T> mul(T scalar) const {
        return unary_op([scalar](const T& a) { return a * scalar; });
    }

    Tensor<T> div(T scalar) const {
        if (scalar == T{}) {
            throw std::runtime_error("Division by zero in scalar tensor division");
        }
        return unary_op([scalar](const T& a) { return a / scalar; });
    }

    Tensor<T> operator+(const Tensor<T>& other) const { return add(other); }
    Tensor<T> operator-(const Tensor<T>& other) const { return sub(other); }
    Tensor<T> operator*(const Tensor<T>& other) const { return mul(other); }
    Tensor<T> operator/(const Tensor<T>& other) const { return div(other); }

    Tensor<T> operator+(T scalar) const { return add(scalar); }
    Tensor<T> operator-(T scalar) const { return sub(scalar); }
    Tensor<T> operator*(T scalar) const { return mul(scalar); }
    Tensor<T> operator/(T scalar) const { return div(scalar); }

    Tensor<T> matmul(const Tensor<T>& other) const {
        if (shape_.size() < 2 || other.shape_.size() < 2) {
            throw std::invalid_argument("matmul requires tensors with at least 2 dimensions");
        }
        std::size_t m = shape_[shape_.size() - 2];
        std::size_t k1 = shape_[shape_.size() - 1];
        std::size_t k2 = other.shape_[other.shape_.size() - 2];
        std::size_t n = other.shape_[other.shape_.size() - 1];
        if (k1 != k2) {
            throw std::invalid_argument("Incompatible inner dimensions for matmul");
        }

        std::vector<std::size_t> batch_a(shape_.begin(), shape_.end() - 2);
        std::vector<std::size_t> batch_b(other.shape_.begin(), other.shape_.end() - 2);
        std::vector<std::size_t> batch_out = broadcast_shape(batch_a, batch_b);

        std::vector<std::size_t> out_shape = batch_out;
        out_shape.push_back(m);
        out_shape.push_back(n);
        Tensor<T> result(out_shape, T{});

        std::size_t batch_count = compute_size(batch_out);
        std::size_t mat_a_size = m * k1;
        std::size_t mat_b_size = k2 * n;
        std::size_t mat_c_size = m * n;

        std::vector<std::size_t> b_strides_a = aligned_broadcast_strides(batch_a, batch_out.size());
        std::vector<std::size_t> b_strides_b = aligned_broadcast_strides(batch_b, batch_out.size());
        std::vector<std::size_t> coords(batch_out.size(), 0);

        for (std::size_t b = 0; b < batch_count; ++b) {
            std::size_t offset_a = 0;
            std::size_t offset_b = 0;
            for (std::size_t d = 0; d < batch_out.size(); ++d) {
                offset_a += coords[d] * b_strides_a[d];
                offset_b += coords[d] * b_strides_b[d];
            }
            offset_a *= mat_a_size;
            offset_b *= mat_b_size;
            std::size_t offset_c = b * mat_c_size;

            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t p = 0; p < k1; ++p) {
                    T a_val = data_[offset_a + i * k1 + p];
                    for (std::size_t j = 0; j < n; ++j) {
                        result.data_[offset_c + i * n + j] += a_val * other.data_[offset_b + p * n + j];
                    }
                }
            }
            if (!batch_out.empty()) {
                increment_coords(coords, batch_out);
            }
        }
        return result;
    }

    T sum() const {
        T acc = T{};
        for (const T& v : data_) {
            acc += v;
        }
        return acc;
    }

    T mean() const {
        if (data_.empty()) {
            throw std::runtime_error("Cannot compute mean of empty tensor");
        }
        return static_cast<T>(static_cast<double>(sum()) / static_cast<double>(data_.size()));
    }

    T max() const {
        if (data_.empty()) {
            throw std::runtime_error("Cannot compute max of empty tensor");
        }
        return *std::max_element(data_.begin(), data_.end());
    }

    T min() const {
        if (data_.empty()) {
            throw std::runtime_error("Cannot compute min of empty tensor");
        }
        return *std::min_element(data_.begin(), data_.end());
    }

    Tensor<T> sum(std::size_t axis, bool keep_dims = false) const {
        return reduce_axis(axis, keep_dims, T{}, [](const T& acc, const T& val) { return acc + val; }, false);
    }

    Tensor<T> mean(std::size_t axis, bool keep_dims = false) const {
        return reduce_axis(axis, keep_dims, T{}, [](const T& acc, const T& val) { return acc + val; }, true);
    }

    Tensor<T> max(std::size_t axis, bool keep_dims = false) const {
        return reduce_axis(
            axis,
            keep_dims,
            T{},
            [](const T& acc, const T& val) { return acc > val ? acc : val; },
            false,
            true);
    }

    Tensor<T> min(std::size_t axis, bool keep_dims = false) const {
        return reduce_axis(
            axis,
            keep_dims,
            T{},
            [](const T& acc, const T& val) { return acc < val ? acc : val; },
            false,
            true);
    }

    static std::vector<std::size_t> broadcast_shape(
        const std::vector<std::size_t>& a,
        const std::vector<std::size_t>& b) {
        std::size_t nd = std::max(a.size(), b.size());
        std::vector<std::size_t> out(nd, 1);
        for (std::size_t i = 0; i < nd; ++i) {
            std::size_t da = (i + a.size() >= nd) ? a[i + a.size() - nd] : 1;
            std::size_t db = (i + b.size() >= nd) ? b[i + b.size() - nd] : 1;
            if (da != db && da != 1 && db != 1) {
                throw std::invalid_argument("Incompatible shapes for broadcasting");
            }
            out[i] = std::max(da, db);
        }
        return out;
    }

private:
    std::vector<std::size_t> shape_;
    std::vector<std::size_t> strides_;
    std::vector<T> data_;

    static std::size_t compute_size(const std::vector<std::size_t>& shape) {
        std::size_t total = 1;
        for (std::size_t dim : shape) {
            if (dim == 0) {
                throw std::invalid_argument("Tensor dimensions must be non-zero");
            }
            total *= dim;
        }
        return total;
    }

    static std::vector<std::size_t> compute_strides(const std::vector<std::size_t>& shape) {
        std::vector<std::size_t> strides(shape.size(), 1);
        for (std::size_t i = shape.size(); i > 1; --i) {
            strides[i - 2] = strides[i - 1] * shape[i - 1];
        }
        return strides;
    }

    static void increment_coords(std::vector<std::size_t>& coords, const std::vector<std::size_t>& limits) {
        for (std::size_t d = coords.size(); d > 0; --d) {
            std::size_t idx = d - 1;
            ++coords[idx];
            if (coords[idx] < limits[idx]) {
                return;
            }
            coords[idx] = 0;
        }
    }

    static std::vector<std::size_t> aligned_broadcast_strides(
        const std::vector<std::size_t>& shape,
        std::size_t target_ndim) {
        std::vector<std::size_t> raw_strides = compute_strides(shape);
        std::vector<std::size_t> aligned(target_ndim, 0);
        std::size_t offset = target_ndim - shape.size();
        for (std::size_t i = 0; i < shape.size(); ++i) {
            aligned[offset + i] = (shape[i] == 1) ? 0 : raw_strides[i];
        }
        return aligned;
    }

    template <typename Fn>
    Tensor<T> unary_op(Fn fn) const {
        std::vector<T> out_data(data_.size());
        for (std::size_t i = 0; i < data_.size(); ++i) {
            out_data[i] = fn(data_[i]);
        }
        return Tensor<T>(shape_, std::move(out_data));
    }

    template <typename Fn>
    Tensor<T> binary_op(const Tensor<T>& other, Fn fn) const {
        std::vector<std::size_t> out_shape = broadcast_shape(shape_, other.shape_);
        Tensor<T> result(out_shape);
        if (out_shape.empty()) {
            result.data_[0] = fn(data_[0], other.data_[0]);
            return result;
        }
        std::vector<std::size_t> strides_a = aligned_broadcast_strides(shape_, out_shape.size());
        std::vector<std::size_t> strides_b = aligned_broadcast_strides(other.shape_, out_shape.size());
        std::vector<std::size_t> coords(out_shape.size(), 0);

        for (std::size_t i = 0; i < result.data_.size(); ++i) {
            std::size_t idx_a = 0;
            std::size_t idx_b = 0;
            for (std::size_t d = 0; d < out_shape.size(); ++d) {
                idx_a += coords[d] * strides_a[d];
                idx_b += coords[d] * strides_b[d];
            }
            result.data_[i] = fn(data_[idx_a], other.data_[idx_b]);
            increment_coords(coords, out_shape);
        }
        return result;
    }

    template <typename Fn>
    Tensor<T> reduce_axis(
        std::size_t axis,
        bool keep_dims,
        T init_val,
        Fn fn,
        bool divide_by_count,
        bool init_from_first = false) const {
        if (shape_.empty()) {
            throw std::invalid_argument("Cannot reduce scalar tensor along an axis");
        }
        if (axis >= shape_.size()) {
            throw std::out_of_range("Reduction axis out of range");
        }

        std::vector<std::size_t> out_shape;
        for (std::size_t i = 0; i < shape_.size(); ++i) {
            if (i == axis) {
                if (keep_dims) {
                    out_shape.push_back(1);
                }
            } else {
                out_shape.push_back(shape_[i]);
            }
        }

        Tensor<T> result(out_shape, init_val);
        std::size_t axis_len = shape_[axis];
        std::size_t outer = 1;
        for (std::size_t i = 0; i < axis; ++i) {
            outer *= shape_[i];
        }
        std::size_t inner = 1;
        for (std::size_t i = axis + 1; i < shape_.size(); ++i) {
            inner *= shape_[i];
        }

        for (std::size_t o = 0; o < outer; ++o) {
            for (std::size_t in = 0; in < inner; ++in) {
                std::size_t out_idx = o * inner + in;
                T acc = init_from_first ? data_[o * axis_len * inner + in] : init_val;
                std::size_t start_k = init_from_first ? 1 : 0;
                for (std::size_t k = start_k; k < axis_len; ++k) {
                    T val = data_[(o * axis_len + k) * inner + in];
                    acc = fn(acc, val);
                }
                if (divide_by_count) {
                    acc = static_cast<T>(static_cast<double>(acc) / static_cast<double>(axis_len));
                }
                result.data_[out_idx] = acc;
            }
        }
        return result;
    }
};

}
