#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai::matrix_ops {

class Matrix;

struct LUResult {
    std::vector<double> l_data;
    std::vector<double> u_data;
    std::size_t dim = 0;
    std::vector<std::size_t> perm;
    int sign = 1;
};

struct QRResult {
    std::vector<double> q_data;
    std::vector<double> r_data;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

class Matrix {
public:
    Matrix() : rows_(0), cols_(0) {}

    Matrix(std::size_t rows, std::size_t cols, double fill = 0.0)
        : rows_(rows), cols_(cols), data_(rows * cols, fill) {
        if (rows == 0 || cols == 0) {
            throw std::invalid_argument("Matrix dimensions must be positive");
        }
    }

    Matrix(std::size_t rows, std::size_t cols, const std::vector<double>& data)
        : rows_(rows), cols_(cols), data_(data) {
        if (rows == 0 || cols == 0) {
            throw std::invalid_argument("Matrix dimensions must be positive");
        }
        if (data_.size() != rows * cols) {
            throw std::invalid_argument("Data size does not match matrix dimensions");
        }
    }

    static Matrix zeros(std::size_t rows, std::size_t cols) {
        return Matrix(rows, cols, 0.0);
    }

    static Matrix ones(std::size_t rows, std::size_t cols) {
        return Matrix(rows, cols, 1.0);
    }

    static Matrix identity(std::size_t n) {
        Matrix m(n, n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            m(i, i) = 1.0;
        }
        return m;
    }

    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    std::vector<double>& data() noexcept { return data_; }
    const std::vector<double>& data() const noexcept { return data_; }

    double& operator()(std::size_t r, std::size_t c) { return data_[r * cols_ + c]; }
    const double& operator()(std::size_t r, std::size_t c) const { return data_[r * cols_ + c]; }

    double& at(std::size_t r, std::size_t c) {
        if (r >= rows_ || c >= cols_) {
            throw std::out_of_range("Matrix index out of range");
        }
        return data_[r * cols_ + c];
    }

    const double& at(std::size_t r, std::size_t c) const {
        if (r >= rows_ || c >= cols_) {
            throw std::out_of_range("Matrix index out of range");
        }
        return data_[r * cols_ + c];
    }

    Matrix operator+(const Matrix& other) const {
        if (rows_ != other.rows_ || cols_ != other.cols_) {
            throw std::invalid_argument("Matrix dimensions must match for addition");
        }
        Matrix out(rows_, cols_);
        for (std::size_t i = 0; i < data_.size(); ++i) {
            out.data_[i] = data_[i] + other.data_[i];
        }
        return out;
    }

    Matrix operator-(const Matrix& other) const {
        if (rows_ != other.rows_ || cols_ != other.cols_) {
            throw std::invalid_argument("Matrix dimensions must match for subtraction");
        }
        Matrix out(rows_, cols_);
        for (std::size_t i = 0; i < data_.size(); ++i) {
            out.data_[i] = data_[i] - other.data_[i];
        }
        return out;
    }

    Matrix operator*(double scalar) const {
        Matrix out(rows_, cols_);
        for (std::size_t i = 0; i < data_.size(); ++i) {
            out.data_[i] = data_[i] * scalar;
        }
        return out;
    }

    Matrix operator*(const Matrix& other) const {
        return matmul(other);
    }

    Matrix transpose() const {
        Matrix out(cols_, rows_);
        for (std::size_t r = 0; r < rows_; ++r) {
            for (std::size_t c = 0; c < cols_; ++c) {
                out(c, r) = (*this)(r, c);
            }
        }
        return out;
    }

    Matrix matmul(const Matrix& other) const {
        if (cols_ != other.rows_) {
            throw std::invalid_argument("Incompatible dimensions for matrix multiplication");
        }
        Matrix out(rows_, other.cols_, 0.0);
        for (std::size_t i = 0; i < rows_; ++i) {
            for (std::size_t k = 0; k < cols_; ++k) {
                double a_ik = (*this)(i, k);
                for (std::size_t j = 0; j < other.cols_; ++j) {
                    out(i, j) += a_ik * other(k, j);
                }
            }
        }
        return out;
    }

    double trace() const {
        if (rows_ != cols_) {
            throw std::invalid_argument("Trace requires a square matrix");
        }
        double tr = 0.0;
        for (std::size_t i = 0; i < rows_; ++i) {
            tr += (*this)(i, i);
        }
        return tr;
    }

    struct LU {
        Matrix L;
        Matrix U;
        std::vector<std::size_t> perm;
        int sign;
    };

    LU lu_decompose() const {
        if (rows_ != cols_) {
            throw std::invalid_argument("LU decomposition requires a square matrix");
        }
        std::size_t n = rows_;
        Matrix L = identity(n);
        Matrix U = *this;
        std::vector<std::size_t> perm(n);
        for (std::size_t i = 0; i < n; ++i) {
            perm[i] = i;
        }
        int sign = 1;

        for (std::size_t k = 0; k < n; ++k) {
            std::size_t pivot = k;
            double max_val = std::abs(U(k, k));
            for (std::size_t i = k + 1; i < n; ++i) {
                double v = std::abs(U(i, k));
                if (v > max_val) {
                    max_val = v;
                    pivot = i;
                }
            }
            if (pivot != k) {
                for (std::size_t j = 0; j < n; ++j) {
                    std::swap(U(k, j), U(pivot, j));
                }
                for (std::size_t j = 0; j < k; ++j) {
                    std::swap(L(k, j), L(pivot, j));
                }
                std::swap(perm[k], perm[pivot]);
                sign = -sign;
            }
            if (std::abs(U(k, k)) < 1e-14) {
                continue;
            }
            for (std::size_t i = k + 1; i < n; ++i) {
                double factor = U(i, k) / U(k, k);
                L(i, k) = factor;
                U(i, k) = 0.0;
                for (std::size_t j = k + 1; j < n; ++j) {
                    U(i, j) -= factor * U(k, j);
                }
            }
        }
        return {L, U, perm, sign};
    }

    double determinant() const {
        LU lu = lu_decompose();
        double det = static_cast<double>(lu.sign);
        for (std::size_t i = 0; i < rows_; ++i) {
            det *= lu.U(i, i);
        }
        return det;
    }

    Matrix inverse() const {
        if (rows_ != cols_) {
            throw std::invalid_argument("Inverse requires a square matrix");
        }
        std::size_t n = rows_;
        Matrix aug(n, 2 * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                aug(i, j) = (*this)(i, j);
            }
            aug(i, n + i) = 1.0;
        }

        for (std::size_t k = 0; k < n; ++k) {
            std::size_t pivot = k;
            double max_val = std::abs(aug(k, k));
            for (std::size_t i = k + 1; i < n; ++i) {
                double v = std::abs(aug(i, k));
                if (v > max_val) {
                    max_val = v;
                    pivot = i;
                }
            }
            if (max_val < 1e-12) {
                throw std::runtime_error("Matrix is singular and cannot be inverted");
            }
            if (pivot != k) {
                for (std::size_t j = 0; j < 2 * n; ++j) {
                    std::swap(aug(k, j), aug(pivot, j));
                }
            }
            double diag = aug(k, k);
            for (std::size_t j = 0; j < 2 * n; ++j) {
                aug(k, j) /= diag;
            }
            for (std::size_t i = 0; i < n; ++i) {
                if (i == k) {
                    continue;
                }
                double factor = aug(i, k);
                if (factor != 0.0) {
                    for (std::size_t j = 0; j < 2 * n; ++j) {
                        aug(i, j) -= factor * aug(k, j);
                    }
                }
            }
        }

        Matrix inv(n, n);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                inv(i, j) = aug(i, n + j);
            }
        }
        return inv;
    }

    struct QR {
        Matrix Q;
        Matrix R;
    };

    QR qr_decompose() const {
        std::size_t m = rows_;
        std::size_t n = cols_;
        Matrix Q = identity(m);
        Matrix R = *this;
        std::size_t steps = std::min(m, n);

        for (std::size_t k = 0; k < steps; ++k) {
            double norm_x = 0.0;
            for (std::size_t i = k; i < m; ++i) {
                norm_x += R(i, k) * R(i, k);
            }
            norm_x = std::sqrt(norm_x);
            if (norm_x < 1e-14) {
                continue;
            }
            double alpha = (R(k, k) >= 0.0) ? -norm_x : norm_x;
            std::vector<double> v(m - k, 0.0);
            v[0] = R(k, k) - alpha;
            for (std::size_t i = k + 1; i < m; ++i) {
                v[i - k] = R(i, k);
            }
            double v_norm_sq = 0.0;
            for (double val : v) {
                v_norm_sq += val * val;
            }
            if (v_norm_sq < 1e-28) {
                continue;
            }

            for (std::size_t j = k; j < n; ++j) {
                double dot = 0.0;
                for (std::size_t i = k; i < m; ++i) {
                    dot += v[i - k] * R(i, j);
                }
                double scale = 2.0 * dot / v_norm_sq;
                for (std::size_t i = k; i < m; ++i) {
                    R(i, j) -= scale * v[i - k];
                }
            }

            for (std::size_t i = 0; i < m; ++i) {
                double dot = 0.0;
                for (std::size_t j = k; j < m; ++j) {
                    dot += Q(i, j) * v[j - k];
                }
                double scale = 2.0 * dot / v_norm_sq;
                for (std::size_t j = k; j < m; ++j) {
                    Q(i, j) -= scale * v[j - k];
                }
            }
        }
        return {Q, R};
    }

    Matrix cholesky() const {
        if (rows_ != cols_) {
            throw std::invalid_argument("Cholesky decomposition requires a square matrix");
        }
        std::size_t n = rows_;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                if (std::abs((*this)(i, j) - (*this)(j, i)) > 1e-9) {
                    throw std::invalid_argument("Cholesky decomposition requires a symmetric matrix");
                }
            }
        }

        Matrix L(n, n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double sum = 0.0;
                for (std::size_t k = 0; k < j; ++k) {
                    sum += L(i, k) * L(j, k);
                }
                if (i == j) {
                    double diag = (*this)(i, i) - sum;
                    if (diag <= 1e-12) {
                        throw std::runtime_error("Matrix is not positive definite");
                    }
                    L(i, j) = std::sqrt(diag);
                } else {
                    L(i, j) = ((*this)(i, j) - sum) / L(j, j);
                }
            }
        }
        return L;
    }

    struct Eigen {
        std::vector<double> eigenvalues;
        Matrix eigenvectors;
    };

    Eigen jacobi_eigen(std::size_t max_iters = 1000, double tol = 1e-12) const {
        if (rows_ != cols_) {
            throw std::invalid_argument("Jacobi eigendecomposition requires a square matrix");
        }
        std::size_t n = rows_;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                if (std::abs((*this)(i, j) - (*this)(j, i)) > 1e-9) {
                    throw std::invalid_argument("Jacobi eigendecomposition requires a symmetric matrix");
                }
            }
        }

        Matrix A = *this;
        Matrix V = identity(n);

        for (std::size_t iter = 0; iter < max_iters; ++iter) {
            std::size_t p = 0;
            std::size_t q = 0;
            double max_off = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = i + 1; j < n; ++j) {
                    double val = std::abs(A(i, j));
                    if (val > max_off) {
                        max_off = val;
                        p = i;
                        q = j;
                    }
                }
            }
            if (max_off <= tol) {
                break;
            }

            double app = A(p, p);
            double aqq = A(q, q);
            double apq = A(p, q);
            double tau = (aqq - app) / (2.0 * apq);
            double t = (tau >= 0.0)
                ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
            double c = 1.0 / std::sqrt(1.0 + t * t);
            double s = t * c;

            A(p, p) = app - t * apq;
            A(q, q) = aqq + t * apq;
            A(p, q) = 0.0;
            A(q, p) = 0.0;

            for (std::size_t r = 0; r < n; ++r) {
                if (r != p && r != q) {
                    double arp = A(r, p);
                    double arq = A(r, q);
                    A(r, p) = c * arp - s * arq;
                    A(p, r) = A(r, p);
                    A(r, q) = s * arp + c * arq;
                    A(q, r) = A(r, q);
                }
                double vrp = V(r, p);
                double vrq = V(r, q);
                V(r, p) = c * vrp - s * vrq;
                V(r, q) = s * vrp + c * vrq;
            }
        }

        std::vector<std::size_t> order(n);
        for (std::size_t i = 0; i < n; ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&A](std::size_t i, std::size_t j) {
            return A(i, i) > A(j, j);
        });

        std::vector<double> evals(n);
        Matrix evecs(n, n);
        for (std::size_t col = 0; col < n; ++col) {
            evals[col] = A(order[col], order[col]);
            for (std::size_t row = 0; row < n; ++row) {
                evecs(row, col) = V(row, order[col]);
            }
        }
        return {evals, evecs};
    }
};

inline std::vector<double> solve(const Matrix& A, const std::vector<double>& b) {
    if (A.rows() != A.cols()) {
        throw std::invalid_argument("Linear system solve requires a square matrix");
    }
    if (b.size() != A.rows()) {
        throw std::invalid_argument("Right-hand side vector size does not match matrix dimensions");
    }
    std::size_t n = A.rows();
    Matrix aug(n, n + 1);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            aug(i, j) = A(i, j);
        }
        aug(i, n) = b[i];
    }

    for (std::size_t k = 0; k < n; ++k) {
        std::size_t pivot = k;
        double max_val = std::abs(aug(k, k));
        for (std::size_t i = k + 1; i < n; ++i) {
            double v = std::abs(aug(i, k));
            if (v > max_val) {
                max_val = v;
                pivot = i;
            }
        }
        if (max_val < 1e-12) {
            throw std::runtime_error("Matrix is singular; linear system has no unique solution");
        }
        if (pivot != k) {
            for (std::size_t j = k; j <= n; ++j) {
                std::swap(aug(k, j), aug(pivot, j));
            }
        }
        for (std::size_t i = k + 1; i < n; ++i) {
            double factor = aug(i, k) / aug(k, k);
            for (std::size_t j = k; j <= n; ++j) {
                aug(i, j) -= factor * aug(k, j);
            }
        }
    }

    std::vector<double> x(n, 0.0);
    for (std::size_t i = n; i > 0; --i) {
        std::size_t r = i - 1;
        double sum = aug(r, n);
        for (std::size_t c = r + 1; c < n; ++c) {
            sum -= aug(r, c) * x[c];
        }
        x[r] = sum / aug(r, r);
    }
    return x;
}

inline Matrix solve(const Matrix& A, const Matrix& B) {
    if (A.rows() != A.cols()) {
        throw std::invalid_argument("Linear system solve requires a square matrix");
    }
    if (B.rows() != A.rows()) {
        throw std::invalid_argument("Right-hand side matrix row count does not match A");
    }
    std::size_t n = A.rows();
    std::size_t m = B.cols();
    Matrix X(n, m);
    for (std::size_t col = 0; col < m; ++col) {
        std::vector<double> rhs(n);
        for (std::size_t row = 0; row < n; ++row) {
            rhs[row] = B(row, col);
        }
        std::vector<double> sol = solve(A, rhs);
        for (std::size_t row = 0; row < n; ++row) {
            X(row, col) = sol[row];
        }
    }
    return X;
}

}
