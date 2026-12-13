# sparse_matrix

A self-contained C++17 header-only sparse matrix library implementing Coordinate (`COOMatrix`) and Compressed Sparse Row (`CSRMatrix`) representations, COO-to-CSR conversion with duplicate summation, SpMV, SpMM, linear-time CSR transpose, and sparse dot products.

## Requirements

- C++17 compatible compiler (GCC 7+, Clang 5+, MSVC 19.14+)
- Standard C++17 STL headers only

## How to Include

```cpp
#include "sparse_matrix.hpp"
```

All symbols reside in `namespace ai::sparse_matrix`.

## API Reference

### `class COOMatrix`
- `COOMatrix(std::size_t rows, std::size_t cols)`
- `void add_entry(std::size_t row, std::size_t col, double value)`
- `std::size_t rows() const noexcept`, `std::size_t cols() const noexcept`, `std::size_t nnz() const noexcept`
- `const std::vector<std::size_t>& row_indices() const noexcept`, `col_indices() const noexcept`, `const std::vector<double>& values() const noexcept`
- `COOMatrix transpose() const`
- `std::vector<double> spmv(const std::vector<double>& x) const`
- `CSRMatrix to_csr() const`

### `class CSRMatrix`
- `CSRMatrix(std::size_t rows, std::size_t cols)`
- `CSRMatrix(std::size_t rows, std::size_t cols, std::vector<std::size_t> row_ptr, std::vector<std::size_t> col_indices, std::vector<double> values)`
- `static CSRMatrix from_coo(const COOMatrix& coo)`: Converts COO to sorted CSR, summing duplicate coordinates and omitting exact zeros.
- `static CSRMatrix from_dense(const std::vector<std::vector<double>>& dense, double drop_tol = 0.0)`
- `std::size_t rows() const noexcept`, `std::size_t cols() const noexcept`, `std::size_t nnz() const noexcept`
- `const std::vector<std::size_t>& row_ptr() const noexcept`, `col_indices() const noexcept`, `const std::vector<double>& values() const noexcept`
- `double at(std::size_t row, std::size_t col) const`: Binary-search element lookup.
- `std::vector<double> spmv(const std::vector<double>& x) const`: Sparse matrix-vector product.
- `std::vector<std::vector<double>> spmm(const std::vector<std::vector<double>>& B) const`: Sparse matrix-dense matrix product (2D vector).
- `std::vector<double> spmm(const std::vector<double>& B_flat, std::size_t b_cols) const`: Sparse matrix-dense matrix product (flat row-major).
- `CSRMatrix transpose() const`: Exact CSR transpose in $O(\text{nnz} + \text{cols})$ time.
- `double row_dot(std::size_t row_a, std::size_t row_b) const`: Sparse dot product between two rows.
- `double frobenius_dot(const CSRMatrix& other) const`: Frobenius inner product of two CSR matrices.
- `static double sparse_dot(const std::size_t* idx_a, const double* val_a, std::size_t len_a, const std::size_t* idx_b, const double* val_b, std::size_t len_b)`

### Free Function
- `double sparse_dot(const std::vector<std::size_t>& idx_a, const std::vector<double>& val_a, const std::vector<std::size_t>& idx_b, const std::vector<double>& val_b)`: Two-pointer dot product of sorted sparse vectors.

## Compilable Example

```cpp
#include <iostream>
#include <vector>
#include "sparse_matrix.hpp"

int main() {
    using namespace ai::sparse_matrix;

    COOMatrix coo(3, 3);
    coo.add_entry(0, 0, 2.0);
    coo.add_entry(0, 2, 1.5);
    coo.add_entry(0, 2, 0.5);
    coo.add_entry(1, 1, 3.0);
    coo.add_entry(2, 0, 4.0);

    CSRMatrix csr = coo.to_csr();
    std::vector<double> x = {1.0, 2.0, 3.0};
    std::vector<double> y = csr.spmv(x);
    std::cout << "SpMV y = [" << y[0] << ", " << y[1] << ", " << y[2] << "]\n";

    CSRMatrix csr_t = csr.transpose();
    std::cout << "csr_t(2, 0) = " << csr_t.at(2, 0) << "\n";

    double dot = sparse_dot({0, 3, 5}, {1.0, 2.0, 3.0}, {1, 3, 5}, {4.0, 5.0, 6.0});
    std::cout << "sparse_dot = " << dot << "\n";

    return 0;
}
```
