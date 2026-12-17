// Copyright 2025 Qilimanjaro Quantum Tech
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include <algorithm>
#include "numpy.h"

// GCOV_EXCL_BR_START

#pragma GCC visibility push(default)

SparseMatrix from_numpy(const py::buffer& matrix_buffer, double atol) {
    /*
    Convert a numpy array buffer to a SparseMatrix.

    Args:
        matrix_buffer (py::buffer): The numpy array buffer.
        atol (double): Absolute tolerance for considering values as non-zero.

    Returns:
        SparseMatrix: The converted sparse matrix.
    */
    // QSDK-04 (CWE-843 / CWE-125): coerce to a C-contiguous complex128 array
    // instead of reinterpreting the raw buffer. Without this, a non-complex128
    // input (e.g. float64, or every gate matrix under
    // QILISDK_COMPLEX_PRECISION=COMPLEX_64) or a non-contiguous view strides
    // 16 bytes per element over a smaller/mismatched allocation, reading out of
    // bounds. forcecast converts the dtype and c_style guarantees contiguity,
    // so ptr[r * cols + c] is always in-bounds.
    auto array = py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>::ensure(matrix_buffer);
    if (!array) {
        throw py::value_error("Input array must be convertible to a 2D complex128 array.");
    }
    py::buffer_info buf = array.request();
    if (buf.ndim != 2) {
        throw py::value_error("Input array must be 2D.");
    }
    int rows = int(buf.shape[0]);
    int cols = int(buf.shape[1]);
    auto ptr = static_cast<std::complex<double>*>(buf.ptr);
    Triplets entries;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            Complex val(ptr[r * cols + c]);
            if (is_significant(val, atol)) {
                entries.emplace_back(Triplet(r, c, val));
            }
        }
    }
    SparseMatrix mat(rows, cols);
    mat.setFromTriplets(entries.begin(), entries.end());
    return mat;
}

py::array_t<std::complex<double>> to_numpy(const SparseMatrix& matrix) {
    /*
    Convert a SparseMatrix to a NumPy array.

    Args:
        matrix (SparseMatrix): The input sparse matrix.

    Returns:
        py::array_t<std::complex<double>>: The corresponding NumPy array.
    */
    int rows = int(matrix.rows());
    int cols = int(matrix.cols());
    py::array_t<std::complex<double>> np_array({rows, cols});
    py::buffer_info buf = np_array.request();
    auto ptr = static_cast<std::complex<double>*>(buf.ptr);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            ptr[r * cols + c] = matrix.coeff(r, c);
        }
    }
    return np_array;
}

py::array_t<std::complex<double>> to_numpy(const DenseMatrix& matrix) {
    /*
    Convert a DenseMatrix to a NumPy array.

    Args:
        matrix (DenseMatrix): The input dense matrix.

    Returns:
        py::array_t<std::complex<double>>: The corresponding NumPy array.
    */
    const long rows = matrix.rows();
    const long cols = matrix.cols();
    py::array_t<std::complex<double>> np_array({rows, cols});
    py::buffer_info buf = np_array.request();
    auto ptr = static_cast<std::complex<double>*>(buf.ptr);

    // Copied in tiles, so that both the column-major source and the row-major destination stay in cache
    const long tile = 64;
    const long min_parallel_size = 1L << 16;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (rows * cols >= min_parallel_size)
#endif
    for (long r0 = 0; r0 < rows; r0 += tile) {
        for (long c0 = 0; c0 < cols; c0 += tile) {
            for (long r = r0; r < std::min(r0 + tile, rows); ++r) {
                for (long c = c0; c < std::min(c0 + tile, cols); ++c) {
                    ptr[r * cols + c] = matrix(r, c);
                }
            }
        }
    }
    return np_array;
}

py::array_t<double> to_numpy(const std::vector<double>& vec) {
    /*
    Convert a vector of complex numbers to a NumPy array.

    Args:
        vec (std::vector<double>): The input vector.

    Returns:
        py::array_t<double>: The corresponding NumPy array.
    */
    int size = int(vec.size());
    py::array_t<double> np_array(size);
    py::buffer_info buf = np_array.request();
    auto ptr = static_cast<double*>(buf.ptr);
    for (int i = 0; i < size; ++i) {
        ptr[i] = vec[i];
    }
    return np_array;
}

py::array_t<double> to_numpy(const std::vector<std::vector<double>>& vecs) {
    /*
    Convert a vector of vectors of complex numbers to a 2D NumPy array.

    Args:
        vecs (std::vector<std::vector<double>>): The input vector of vectors.

    Returns:
        py::array_t<double>: The corresponding 2D NumPy array.
    */
    int rows = int(vecs.size());
    int cols = int(vecs[0].size());
    py::array_t<double> np_array({rows, cols});
    py::buffer_info buf = np_array.request();
    auto ptr = static_cast<double*>(buf.ptr);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            ptr[r * cols + c] = vecs[r][c];
        }
    }
    return np_array;
}

SparseMatrix from_spmatrix(const py::object& matrix, double atol) {
    /*
    Convert a SciPy sparse matrix to a SparseMatrix.

    Args:
        matrix (py::object): The SciPy sparse matrix.
        atol (double): Absolute tolerance for considering values as non-zero.

    Returns:
        SparseMatrix: The converted sparse matrix.
    */
    py::object matrix_typed = matrix.attr("astype")(py::object(dtype));
    py::object coo_matrix = matrix_typed.attr("tocoo")();
    long rows = coo_matrix.attr("shape").attr("__getitem__")(0).cast<long>();
    long cols = coo_matrix.attr("shape").attr("__getitem__")(1).cast<long>();
    if (rows > std::numeric_limits<int>::max() || cols > std::numeric_limits<int>::max()) {
        throw py::value_error("Sparse matrix of shape (" + std::to_string(rows) + ", " + std::to_string(cols) + ") is too large to convert, each dimension must fit in a 32-bit integer.");
    }

    // scipy stores the indices as int32 or int64 depending on the matrix size, so read them as int64
    auto row = py::array_t<int64_t, py::array::c_style | py::array::forcecast>::ensure(coo_matrix.attr("row"));
    auto col = py::array_t<int64_t, py::array::c_style | py::array::forcecast>::ensure(coo_matrix.attr("col"));
    py::array data = coo_matrix.attr("data").cast<py::array>();
    py::buffer_info data_buf = data.request();
    long nnz = long(data_buf.shape[0]);
    Triplets entries;
    const int64_t* row_ptr = row.data();
    const int64_t* col_ptr = col.data();
    auto data_ptr = static_cast<std::complex<double>*>(data_buf.ptr);
    for (long i = 0; i < nnz; ++i) {
        Complex val(data_ptr[i]);
        if (is_significant(val, atol)) {
            entries.emplace_back(Triplet(int(row_ptr[i]), int(col_ptr[i]), val));
        }
    }
    SparseMatrix mat(rows, cols);
    mat.setFromTriplets(entries.begin(), entries.end());
    return mat;
}

py::object to_spmatrix(const SparseMatrix& matrix) {
    /*
    Convert a SparseMatrix to a SciPy sparse matrix.

    Args:
        matrix (SparseMatrix): The input sparse matrix.

    Returns:
        py::object: The corresponding SciPy sparse matrix.
    */
    int rows = int(matrix.rows());
    int cols = int(matrix.cols());
    std::vector<int> row_indices;
    std::vector<int> col_indices;
    std::vector<std::complex<double>> data_values;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            std::complex<double> val = matrix.coeff(r, c);
            if (std::abs(val) > 0.0 || !std::isfinite(val.real()) || !std::isfinite(val.imag())) {
                row_indices.push_back(r);
                col_indices.push_back(c);
                data_values.push_back(val);
            }
        }
    }
    py::array_t<int> row_array(int(row_indices.size()), row_indices.data());
    py::array_t<int> col_array(int(col_indices.size()), col_indices.data());
    py::array_t<std::complex<double>> data_array(int(data_values.size()), data_values.data());
    py::object spmat = csrmatrix(std::make_pair(data_array, std::make_pair(row_array, col_array)), std::make_pair(rows, cols));
    return spmat;
}

#pragma GCC visibility pop

// GCOV_EXCL_BR_STOP
