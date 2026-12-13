# matrix_ops

A self-contained C++17 header-only dense linear algebra library providing `Matrix` operations, decompositions (LU, Householder QR, Cholesky, Jacobi symmetric eigendecomposition), inversion, determinants, and linear system solving.

## Requirements

- C++17 compatible compiler (GCC 7+, Clang 5+, MSVC 19.14+)
- Standard C++17 STL headers only

## How to Include

```cpp
#include "matrix_ops.hpp"
```

All symbols reside in `namespace ai::matrix_ops`.

## API Reference

### `class Matrix`

#### Constructors & Factories
- `Matrix()`
- `Matrix(std::size_t rows, std::size_t cols, double fill = 0.0)`
- `Matrix(std::size_t rows, std::size_t cols, const std::vector<double>& data)`
- `static Matrix zeros(std::size_t rows, std::size_t cols)`
- `static Matrix ones(std::size_t rows, std::size_t cols)`
- `static Matrix identity(std::size_t n)`

#### Accessors & Arithmetic
- `std::size_t rows() const noexcept`, `std::size_t cols() const noexcept`
- `std::vector<double>& data() noexcept`, `const std::vector<double>& data() const noexcept`
- `double& operator()(std::size_t r, std::size_t c)` / `const`
- `double& at(std::size_t r, std::size_t c)` / `const` (bounds-checked)
- `operator+`, `operator-`, `operator*(double)`, `operator*(const Matrix&)`
- `Matrix transpose() const`
- `Matrix matmul(const Matrix& other) const`
- `double trace() const`

#### Decompositions & Linear Algebra
- `Matrix::LU lu_decompose() const`: Partial-pivoting LU factorization returning `{Matrix L, Matrix U, std::vector<std::size_t> perm, int sign}`.
- `double determinant() const`: Determinant via LU decomposition.
- `Matrix inverse() const`: Matrix inverse via Gauss-Jordan elimination with partial pivoting.
- `Matrix::QR qr_decompose() const`: Householder QR decomposition returning `{Matrix Q, Matrix R}`.
- `Matrix cholesky() const`: Lower-triangular Cholesky factor `L` (`A = L * L^T`) for symmetric positive-definite matrices.
- `Matrix::Eigen jacobi_eigen(std::size_t max_iters = 1000, double tol = 1e-12) const`: Jacobi symmetric eigendecomposition returning `{std::vector<double> eigenvalues, Matrix eigenvectors}` sorted in descending eigenvalue order.

### Free Functions
- `std::vector<double> solve(const Matrix& A, const std::vector<double>& b)`: Solves `A * x = b` via Gaussian elimination with partial pivoting.
- `Matrix solve(const Matrix& A, const Matrix& B)`: Solves `A * X = B` for multiple right-hand-side columns.

## Compilable Example

```cpp
#include <iostream>
#include <vector>
#include "matrix_ops.hpp"

int main() {
    using ai::matrix_ops::Matrix;
    using ai::matrix_ops::solve;

    Matrix A(3, 3, {
        4.0, 1.0, 1.0,
        1.0, 3.0, 0.0,
        1.0, 0.0, 2.0
    });
    std::vector<double> b = {6.0, 4.0, 3.0};
    std::vector<double> x = solve(A, b);
    std::cout << "x = [" << x[0] << ", " << x[1] << ", " << x[2] << "]\n";

    std::cout << "det(A) = " << A.determinant() << "\n";
    Matrix invA = A.inverse();
    Matrix check = A.matmul(invA);
    std::cout << "(A * A^-1)(0,0) = " << check(0, 0) << "\n";

    Matrix L = A.cholesky();
    std::cout << "Cholesky L(2,2) = " << L(2, 2) << "\n";

    Matrix::QR qr = A.qr_decompose();
    std::cout << "QR R(0,0) = " << qr.R(0, 0) << "\n";

    Matrix::Eigen eig = A.jacobi_eigen();
    std::cout << "Largest eigenvalue = " << eig.eigenvalues[0] << "\n";

    return 0;
}
```
