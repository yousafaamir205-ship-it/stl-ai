#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ai::sparse_matrix {

class CSRMatrix;

class COOMatrix {
public:
    COOMatrix(std::size_t rows, std::size_t cols)
        : rows_(rows), cols_(cols) {
        if (rows == 0 || cols == 0) {
            throw std::invalid_argument("Sparse matrix dimensions must be positive");
        }
    }

    void add_entry(std::size_t row, std::size_t col, double value) {
        if (row >= rows_ || col >= cols_) {
            throw std::out_of_range("COO entry index out of range");
        }
        row_indices_.push_back(row);
        col_indices_.push_back(col);
        values_.push_back(value);
    }

    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    std::size_t nnz() const noexcept { return values_.size(); }

    const std::vector<std::size_t>& row_indices() const noexcept { return row_indices_; }
    const std::vector<std::size_t>& col_indices() const noexcept { return col_indices_; }
    const std::vector<double>& values() const noexcept { return values_; }

    COOMatrix transpose() const {
        COOMatrix out(cols_, rows_);
        out.row_indices_ = col_indices_;
        out.col_indices_ = row_indices_;
        out.values_ = values_;
        return out;
    }

    std::vector<double> spmv(const std::vector<double>& x) const {
        if (x.size() != cols_) {
            throw std::invalid_argument("Vector size does not match COO matrix column count");
        }
        std::vector<double> y(rows_, 0.0);
        for (std::size_t k = 0; k < values_.size(); ++k) {
            y[row_indices_[k]] += values_[k] * x[col_indices_[k]];
        }
        return y;
    }

    CSRMatrix to_csr() const;

private:
    std::size_t rows_;
    std::size_t cols_;
    std::vector<std::size_t> row_indices_;
    std::vector<std::size_t> col_indices_;
    std::vector<double> values_;
};

class CSRMatrix {
public:
    CSRMatrix(std::size_t rows, std::size_t cols)
        : rows_(rows), cols_(cols), row_ptr_(rows + 1, 0) {
        if (rows == 0 || cols == 0) {
            throw std::invalid_argument("Sparse matrix dimensions must be positive");
        }
    }

    CSRMatrix(
        std::size_t rows,
        std::size_t cols,
        std::vector<std::size_t> row_ptr,
        std::vector<std::size_t> col_indices,
        std::vector<double> values)
        : rows_(rows),
          cols_(cols),
          row_ptr_(std::move(row_ptr)),
          col_indices_(std::move(col_indices)),
          values_(std::move(values)) {
        if (rows_ == 0 || cols_ == 0) {
            throw std::invalid_argument("Sparse matrix dimensions must be positive");
        }
        if (row_ptr_.size() != rows_ + 1) {
            throw std::invalid_argument("row_ptr length must equal rows + 1");
        }
        if (col_indices_.size() != values_.size() || row_ptr_.back() != values_.size()) {
            throw std::invalid_argument("CSR array sizes are inconsistent");
        }
        for (std::size_t r = 0; r < rows_; ++r) {
            if (row_ptr_[r] > row_ptr_[r + 1]) {
                throw std::invalid_argument("CSR row_ptr must be non-decreasing");
            }
            for (std::size_t k = row_ptr_[r]; k < row_ptr_[r + 1]; ++k) {
                if (col_indices_[k] >= cols_) {
                    throw std::out_of_range("CSR column index out of range");
                }
                if (k > row_ptr_[r] && col_indices_[k] <= col_indices_[k - 1]) {
                    throw std::invalid_argument("CSR column indices within each row must be strictly increasing");
                }
            }
        }
    }

    static CSRMatrix from_coo(const COOMatrix& coo) {
        std::size_t rows = coo.rows();
        std::size_t cols = coo.cols();
        std::size_t raw_nnz = coo.nnz();

        struct Entry {
            std::size_t r;
            std::size_t c;
            double v;
        };
        std::vector<Entry> entries;
        entries.reserve(raw_nnz);
        for (std::size_t i = 0; i < raw_nnz; ++i) {
            entries.push_back({coo.row_indices()[i], coo.col_indices()[i], coo.values()[i]});
        }
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
            if (a.r != b.r) {
                return a.r < b.r;
            }
            return a.c < b.c;
        });

        std::vector<std::size_t> row_ptr(rows + 1, 0);
        std::vector<std::size_t> col_indices;
        std::vector<double> values;
        col_indices.reserve(raw_nnz);
        values.reserve(raw_nnz);

        std::size_t idx = 0;
        while (idx < entries.size()) {
            std::size_t r = entries[idx].r;
            std::size_t c = entries[idx].c;
            double sum = entries[idx].v;
            ++idx;
            while (idx < entries.size() && entries[idx].r == r && entries[idx].c == c) {
                sum += entries[idx].v;
                ++idx;
            }
            if (sum != 0.0) {
                col_indices.push_back(c);
                values.push_back(sum);
                ++row_ptr[r + 1];
            }
        }

        for (std::size_t r = 0; r < rows; ++r) {
            row_ptr[r + 1] += row_ptr[r];
        }
        return CSRMatrix(rows, cols, std::move(row_ptr), std::move(col_indices), std::move(values));
    }

    static CSRMatrix from_dense(const std::vector<std::vector<double>>& dense, double drop_tol = 0.0) {
        if (dense.empty() || dense[0].empty()) {
            throw std::invalid_argument("Dense matrix must be non-empty");
        }
        std::size_t rows = dense.size();
        std::size_t cols = dense[0].size();
        std::vector<std::size_t> row_ptr(rows + 1, 0);
        std::vector<std::size_t> col_indices;
        std::vector<double> values;

        for (std::size_t r = 0; r < rows; ++r) {
            if (dense[r].size() != cols) {
                throw std::invalid_argument("Dense matrix rows must have uniform length");
            }
            for (std::size_t c = 0; c < cols; ++c) {
                if (std::abs(dense[r][c]) > drop_tol) {
                    col_indices.push_back(c);
                    values.push_back(dense[r][c]);
                }
            }
            row_ptr[r + 1] = values.size();
        }
        return CSRMatrix(rows, cols, std::move(row_ptr), std::move(col_indices), std::move(values));
    }

    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    std::size_t nnz() const noexcept { return values_.size(); }

    const std::vector<std::size_t>& row_ptr() const noexcept { return row_ptr_; }
    const std::vector<std::size_t>& col_indices() const noexcept { return col_indices_; }
    const std::vector<double>& values() const noexcept { return values_; }

    double at(std::size_t row, std::size_t col) const {
        if (row >= rows_ || col >= cols_) {
            throw std::out_of_range("CSR index out of range");
        }
        auto begin = col_indices_.begin() + static_cast<std::ptrdiff_t>(row_ptr_[row]);
        auto end = col_indices_.begin() + static_cast<std::ptrdiff_t>(row_ptr_[row + 1]);
        auto it = std::lower_bound(begin, end, col);
        if (it != end && *it == col) {
            std::size_t pos = static_cast<std::size_t>(it - col_indices_.begin());
            return values_[pos];
        }
        return 0.0;
    }

    std::vector<double> spmv(const std::vector<double>& x) const {
        if (x.size() != cols_) {
            throw std::invalid_argument("Vector size does not match CSR matrix column count");
        }
        std::vector<double> y(rows_, 0.0);
        for (std::size_t r = 0; r < rows_; ++r) {
            double acc = 0.0;
            for (std::size_t k = row_ptr_[r]; k < row_ptr_[r + 1]; ++k) {
                acc += values_[k] * x[col_indices_[k]];
            }
            y[r] = acc;
        }
        return y;
    }

    std::vector<std::vector<double>> spmm(const std::vector<std::vector<double>>& B) const {
        if (B.size() != cols_ || B.empty() || B[0].empty()) {
            throw std::invalid_argument("Dense matrix B dimensions are incompatible for SpMM");
        }
        std::size_t b_cols = B[0].size();
        for (const auto& row : B) {
            if (row.size() != b_cols) {
                throw std::invalid_argument("Dense matrix B must have uniform row lengths");
            }
        }
        std::vector<std::vector<double>> C(rows_, std::vector<double>(b_cols, 0.0));
        for (std::size_t r = 0; r < rows_; ++r) {
            for (std::size_t k = row_ptr_[r]; k < row_ptr_[r + 1]; ++k) {
                std::size_t c = col_indices_[k];
                double a_rc = values_[k];
                for (std::size_t j = 0; j < b_cols; ++j) {
                    C[r][j] += a_rc * B[c][j];
                }
            }
        }
        return C;
    }

    std::vector<double> spmm(const std::vector<double>& B_flat, std::size_t b_cols) const {
        if (b_cols == 0 || B_flat.size() != cols_ * b_cols) {
            throw std::invalid_argument("Flat dense matrix B dimensions are incompatible for SpMM");
        }
        std::vector<double> C(rows_ * b_cols, 0.0);
        for (std::size_t r = 0; r < rows_; ++r) {
            for (std::size_t k = row_ptr_[r]; k < row_ptr_[r + 1]; ++k) {
                std::size_t c = col_indices_[k];
                double a_rc = values_[k];
                for (std::size_t j = 0; j < b_cols; ++j) {
                    C[r * b_cols + j] += a_rc * B_flat[c * b_cols + j];
                }
            }
        }
        return C;
    }

    CSRMatrix transpose() const {
        std::vector<std::size_t> t_row_ptr(cols_ + 1, 0);
        for (std::size_t c : col_indices_) {
            ++t_row_ptr[c + 1];
        }
        for (std::size_t c = 0; c < cols_; ++c) {
            t_row_ptr[c + 1] += t_row_ptr[c];
        }

        std::vector<std::size_t> next_pos = t_row_ptr;
        std::vector<std::size_t> t_col_indices(values_.size(), 0);
        std::vector<double> t_values(values_.size(), 0.0);

        for (std::size_t r = 0; r < rows_; ++r) {
            for (std::size_t k = row_ptr_[r]; k < row_ptr_[r + 1]; ++k) {
                std::size_t c = col_indices_[k];
                std::size_t dst = next_pos[c]++;
                t_col_indices[dst] = r;
                t_values[dst] = values_[k];
            }
        }
        return CSRMatrix(cols_, rows_, std::move(t_row_ptr), std::move(t_col_indices), std::move(t_values));
    }

    double row_dot(std::size_t row_a, std::size_t row_b) const {
        if (row_a >= rows_ || row_b >= rows_) {
            throw std::out_of_range("Row index out of range in row_dot");
        }
        return sparse_dot(
            col_indices_.data() + row_ptr_[row_a],
            values_.data() + row_ptr_[row_a],
            row_ptr_[row_a + 1] - row_ptr_[row_a],
            col_indices_.data() + row_ptr_[row_b],
            values_.data() + row_ptr_[row_b],
            row_ptr_[row_b + 1] - row_ptr_[row_b]);
    }

    double frobenius_dot(const CSRMatrix& other) const {
        if (rows_ != other.rows_ || cols_ != other.cols_) {
            throw std::invalid_argument("Sparse matrix dimensions must match for Frobenius dot product");
        }
        double total = 0.0;
        for (std::size_t r = 0; r < rows_; ++r) {
            total += sparse_dot(
                col_indices_.data() + row_ptr_[r],
                values_.data() + row_ptr_[r],
                row_ptr_[r + 1] - row_ptr_[r],
                other.col_indices_.data() + other.row_ptr_[r],
                other.values_.data() + other.row_ptr_[r],
                other.row_ptr_[r + 1] - other.row_ptr_[r]);
        }
        return total;
    }

    static double sparse_dot(
        const std::size_t* idx_a,
        const double* val_a,
        std::size_t len_a,
        const std::size_t* idx_b,
        const double* val_b,
        std::size_t len_b) {
        std::size_t i = 0;
        std::size_t j = 0;
        double acc = 0.0;
        while (i < len_a && j < len_b) {
            if (idx_a[i] == idx_b[j]) {
                acc += val_a[i] * val_b[j];
                ++i;
                ++j;
            } else if (idx_a[i] < idx_b[j]) {
                ++i;
            } else {
                ++j;
            }
        }
        return acc;
    }

private:
    std::size_t rows_;
    std::size_t cols_;
    std::vector<std::size_t> row_ptr_;
    std::vector<std::size_t> col_indices_;
    std::vector<double> values_;
};

inline CSRMatrix COOMatrix::to_csr() const {
    return CSRMatrix::from_coo(*this);
}

inline double sparse_dot(
    const std::vector<std::size_t>& idx_a,
    const std::vector<double>& val_a,
    const std::vector<std::size_t>& idx_b,
    const std::vector<double>& val_b) {
    if (idx_a.size() != val_a.size() || idx_b.size() != val_b.size()) {
        throw std::invalid_argument("Sparse vector index and value lengths must match");
    }
    return CSRMatrix::sparse_dot(
        idx_a.data(),
        val_a.data(),
        idx_a.size(),
        idx_b.data(),
        val_b.data(),
        idx_b.size());
}

}
