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

#include "matrix_utils.h"
#include "../../../libs/pybind.h"

// GCOV_EXCL_BR_START

SparseMatrix exp_mat_action(const SparseMatrix& H, Complex dt, const SparseMatrix& e1) {
    /*
    Compute the action of the matrix exponential exp(H*dt) acting on a vector e1.

    Args:
        H (SparseMatrix): The upper Hessenberg matrix.
        dt (Complex): The time step. Can be complex if needed.
        e1 (SparseMatrix): The vector to apply the exponential to.

    Returns:
        SparseMatrix: The result of exp(H*dt) * e1.
    */
    DenseMatrix H_dense = dt * DenseMatrix(H);
    DenseMatrix exp_H = H_dense.exp() * e1;
    SparseMatrix exp_H_sparse = exp_H.sparseView();
    return exp_H_sparse;
}

DenseMatrix exp_mat_action(const SparseMatrix& H, Complex dt, const DenseMatrix& e1) {
    /*
    Compute the action of the matrix exponential exp(H*dt) acting on a vector e1.

    Args:
        H (SparseMatrix): The upper Hessenberg matrix.
        dt (Complex): The time step. Can be complex if needed.
        e1 (SparseMatrix): The vector to apply the exponential to.

    Returns:
        SparseMatrix: The result of exp(H*dt) * e1.
    */
    return (dt * DenseMatrix(H)).exp() * e1;
}

SparseMatrix exp_mat(const SparseMatrix& H, Complex dt) {
    /*
    Compute the matrix exponential exp(H*dt).

    Args:
        H (SparseMatrix): The matrix to exponentiate.
        dt (Complex): The time step. Can be complex if needed.

    Returns:
        SparseMatrix: The matrix exponential exp(H*dt).
    */
    DenseMatrix H_dense = dt * DenseMatrix(H);
    DenseMatrix exp_H = H_dense.exp();
    SparseMatrix exp_H_sparse = exp_H.sparseView();
    return exp_H_sparse;
}

Complex dot(const SparseMatrix& v1, const SparseMatrix& v2) {
    /*
    Compute the inner product between two sparse matrices.
    Note that the first matrix is conjugated.

    Args:
        v1 (SparseMatrix): The first matrix.
        v2 (SparseMatrix): The second matrix.

    Returns:
        Complex: The inner product result.
    */
    return v1.conjugate().cwiseProduct(v2).sum();
}

Complex dot(const DenseMatrix& v1, const DenseMatrix& v2) {
    /*
    Compute the inner product between two dense matrices.
    Note that the first matrix is conjugated.

    Args:
        v1 (DenseMatrix): The first matrix.
        v2 (DenseMatrix): The second matrix.

    Returns:
        Complex: The inner product result.
    */
    return v1.conjugate().cwiseProduct(v2).sum();
}

Complex trace(const DenseMatrix& matrix) {
    /*
    Compute the trace of a square matrix.

    Args:
        matrix (DenseMatrix): The input square matrix.

    Returns:
        Complex: The trace of the matrix.
    */
    if (matrix.rows() != matrix.cols()) {
        throw py::value_error("Matrix must be square to compute trace.");
    }
    return matrix.trace();
}

Complex trace(const SparseMatrix& matrix) {
    /*
    Compute the trace of a square matrix.

    Args:
        matrix (SparseMatrix): The input square matrix.

    Returns:
        Complex: The trace of the matrix.
    */
    if (matrix.rows() != matrix.cols()) {
        throw py::value_error("Matrix must be square to compute trace.");
    }
    Complex tr = 0.0;
    for (long i = 0; i < matrix.rows(); ++i) {
        tr += matrix.coeff(i, i);
    }
    return tr;
}

SparseMatrix expand_operator(int qubit, int nqubits, const SparseMatrix& op) {
    /*
    Expand a single-qubit operator to act on the full n-qubit system.

    Args:
        qubit (int): The target qubit index.
        nqubits (int): The total number of qubits.
        op (SparseMatrix): The single-qubit operator.

    Returns:
        SparseMatrix: The expanded operator acting on the full system.
    */
    SparseMatrix result(1, 1);
    result.insert(0, 0) = 1.0;
    result.makeCompressed();
    for (int q = 0; q < nqubits; ++q) {
        if (q == qubit) {
            result = Eigen::kroneckerProduct(result, op).eval();
        } else {
            result = Eigen::kroneckerProduct(result, I).eval();
        }
    }
    return result;
}

SparseMatrix expand_operator(int nqubits, const SparseMatrix& op) {
    /*
    Expand an operator to act on the full n-qubit system.

    Args:
        nqubits (int): The total number of qubits.
        op (SparseMatrix): The operator to expand.

    Returns:
        SparseMatrix: The expanded operator acting on the full system.

    Raises:
        py::value_error: If the operator size is not compatible with the number of qubits.
    */
    int current_qubits = static_cast<int>(std::log2(op.rows()));
    if (current_qubits == nqubits) {
        return op;
    }
    SparseMatrix result(1, 1);
    result.insert(0, 0) = 1.0;
    result.makeCompressed();
    if (nqubits % current_qubits != 0) {
        throw py::value_error("The operator size is not compatible with the number of qubits.");
    }
    int repeats_needed = nqubits / current_qubits;
    for (int q = 0; q < repeats_needed; ++q) {
        result = Eigen::kroneckerProduct(result, op).eval();
    }
    return result;
}

SparseMatrix expand_operator(const std::vector<int>& target_qubits, int nqubits, const SparseMatrix& op) {
    /*
    Expand a single-qubit operator to act on multiple qubits in the full n-qubit system.

    Args:
        target_qubits (std::vector<int>): The list of target qubit indices.
        nqubits (int): The total number of qubits.
        op (SparseMatrix): The multi-qubit operator.

    Returns:
        SparseMatrix: The expanded operator acting on the full system.

    Raises:
        py::value_error: If the operator size is not compatible with the number of target qubits.
    */
    int current_qubits = static_cast<int>(std::log2(op.rows()));
    if (current_qubits == nqubits) {
        return op;
    }
    SparseMatrix result(1, 1);
    result.insert(0, 0) = 1.0;
    result.makeCompressed();
    for (int q = 0; q < nqubits; ++q) {
        if (std::find(target_qubits.begin(), target_qubits.end(), q) != target_qubits.end()) {
            result = Eigen::kroneckerProduct(result, op).eval();
        } else {
            result = Eigen::kroneckerProduct(result, I).eval();
        }
    }
    return result;
}

SparseMatrix vectorize(const SparseMatrix& matrix, double atol) {
    /*
    Vectorize a matrix by stacking its columns.

    Args:
        matrix (SparseMatrix): The input matrix.
        atol (double): Absolute tolerance for considering values as non-zero.

    Returns:
        SparseMatrix: The vectorized matrix as a column vector.
    */
    int rows = int(matrix.rows());
    int cols = int(matrix.cols());
    Triplets vec_entries;
    for (int c = 0; c < cols; ++c) {
        for (int r = 0; r < rows; ++r) {
            Complex val = matrix.coeff(r, c);
            if (std::abs(val) > atol) {
                vec_entries.emplace_back(Triplet(r + c * rows, 0, val));
            }
        }
    }
    SparseMatrix vec_matrix(long(rows * cols), 1);
    vec_matrix.setFromTriplets(vec_entries.begin(), vec_entries.end());
    return vec_matrix;
}

DenseMatrix vectorize(const DenseMatrix& matrix) {
    /*
    Vectorize a dense matrix by stacking its columns.

    Args:
        matrix (DenseMatrix): The input matrix.

    Returns:
        DenseMatrix: The vectorized matrix as a column vector.
    */
    int rows = int(matrix.rows());
    int cols = int(matrix.cols());
    DenseMatrix vec_matrix(rows * cols, 1);
    for (int c = 0; c < cols; ++c) {
        for (int r = 0; r < rows; ++r) {
            vec_matrix(r + c * rows, 0) = matrix(r, c);
        }
    }
    return vec_matrix;
}

SparseMatrix devectorize(const SparseMatrix& vec_matrix, double atol) {
    /*
    Devectorize a column vector back into a square matrix.

    Args:
        vec_matrix (SparseMatrix): The input vectorized matrix.
        atol (double): Absolute tolerance for considering values as non-zero.

    Returns:
        SparseMatrix: The devectorized square matrix.
    */
    long dim = static_cast<long>(std::sqrt(vec_matrix.rows()));
    Triplets mat_entries;
    for (int c = 0; c < dim; ++c) {
        for (int r = 0; r < dim; ++r) {
            Complex val = vec_matrix.coeff(r + c * dim, 0);
            if (std::abs(val) > atol) {
                mat_entries.emplace_back(Triplet(r, c, val));
            }
        }
    }
    SparseMatrix mat(dim, dim);
    mat.setFromTriplets(mat_entries.begin(), mat_entries.end());
    return mat;
}

DenseMatrix devectorize(const DenseMatrix& vec_matrix) {
    /*
    Devectorize a column vector back into a square matrix.

    Args:
        vec_matrix (DenseMatrix): The input vectorized matrix.

    Returns:
        DenseMatrix: The devectorized square matrix.
    */
    int dim = int(std::sqrt(vec_matrix.rows()));
    DenseMatrix mat(dim, dim);
    for (int c = 0; c < dim; ++c) {
        for (int r = 0; r < dim; ++r) {
            mat(r, c) = vec_matrix(r + c * dim, 0);
        }
    }
    return mat;
}

DenseMatrix kraus_superoperator(const std::vector<SparseMatrix>& kraus_operators) {
    /*
    Build the 4x4 superoperator of a single-qubit Kraus channel, S = sum_k K_k (x) conj(K_k).

    Acting on the 2x2 block B of a density matrix flattened row by row, S vec(B) = vec(sum_k K_k B K_k^dagger),
    so channels compose by multiplying their superoperators, the later channel on the left.

    Args:
        kraus_operators (std::vector<SparseMatrix>): The 2x2 Kraus operators of the channel.

    Returns:
        DenseMatrix: The 4x4 superoperator.
    */
    DenseMatrix superoperator = DenseMatrix::Zero(4, 4);
    for (const auto& K_sparse : kraus_operators) {
        const DenseMatrix K(K_sparse);
        superoperator += Eigen::kroneckerProduct(K, K.conjugate()).eval();
    }
    return superoperator;
}

void apply_superoperator(DenseMatrix& rho, const DenseMatrix& superoperator, int qubit, int nqubits) {
    /*
    Apply a single-qubit superoperator to a density matrix in place.

    The superoperator only mixes the entries of each 2x2 block of rho whose row and column indices
    differ just in the bit of `qubit`, so it is applied block by block in a single pass over rho,
    without expanding it onto the full register.

    Args:
        rho (DenseMatrix&): The density matrix, updated in place.
        superoperator (DenseMatrix): The 4x4 superoperator, as built by kraus_superoperator, acting on
            the block entries rho(i0,j0), rho(i0,j1), rho(i1,j0), rho(i1,j1).
        qubit (int): The qubit it acts on.
        nqubits (int): The total number of qubits.
    */

    // Split real and imaginary parts, since std::complex products are slow in hot loops
    Real s_re[4][4];
    Real s_im[4][4];
    for (int r = 0; r < 4; ++r) {
        for (int e = 0; e < 4; ++e) {
            s_re[r][e] = superoperator(r, e).real();
            s_im[r][e] = superoperator(r, e).imag();
        }
    }

    // Qubit 0 is the most significant bit of the basis index
    const long dim = rho.rows();
    const long half = dim / 2;
    const long mask = 1L << (nqubits - 1 - qubit);
    const long low_bits = mask - 1;
    Real* data = reinterpret_cast<Real*>(rho.data());

    // For each pair of columns (j0, j1) differing only in the qubit's bit, update every 2x2 block in them
    const long min_parallel_size = 1L << 12;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (rho.size() >= min_parallel_size)
#endif
    for (long jj = 0; jj < half; ++jj) {
        const long j0 = ((jj & ~low_bits) << 1) | (jj & low_bits);
        Real* col0 = data + 2 * j0 * dim;
        Real* col1 = data + 2 * (j0 | mask) * dim;
        for (long ii = 0; ii < half; ++ii) {
            const long i0 = ((ii & ~low_bits) << 1) | (ii & low_bits);
            const long i1 = i0 | mask;

            // The block entries rho(i0,j0), rho(i0,j1), rho(i1,j0), rho(i1,j1)
            Real* entries[4] = {col0 + 2 * i0, col1 + 2 * i0, col0 + 2 * i1, col1 + 2 * i1};
            Real in_re[4];
            Real in_im[4];
            for (int e = 0; e < 4; ++e) {
                in_re[e] = entries[e][0];
                in_im[e] = entries[e][1];
            }
            for (int r = 0; r < 4; ++r) {
                Real out_re = 0;
                Real out_im = 0;
                for (int e = 0; e < 4; ++e) {
                    out_re += s_re[r][e] * in_re[e] - s_im[r][e] * in_im[e];
                    out_im += s_re[r][e] * in_im[e] + s_im[r][e] * in_re[e];
                }
                entries[r][0] = out_re;
                entries[r][1] = out_im;
            }
        }
    }
}

void apply_kraus_channel(DenseMatrix& rho, const std::vector<SparseMatrix>& kraus_operators, int qubit, int nqubits) {
    /*
    Apply a Kraus channel to a density matrix in place, rho -> sum_k K_k rho K_k^dagger.

    Args:
        rho (DenseMatrix&): The density matrix, updated in place.
        kraus_operators (std::vector<SparseMatrix>): The Kraus operators of the channel, either 2x2
            when acting on `qubit` or spanning the whole register when `qubit` is negative.
        qubit (int): The qubit the channel acts on, or -1 if the operators span the whole register.
        nqubits (int): The total number of qubits.
    */
    if (qubit >= 0) {
        apply_superoperator(rho, kraus_superoperator(kraus_operators), qubit, nqubits);
        return;
    }
    DenseMatrix new_rho = DenseMatrix::Zero(rho.rows(), rho.cols());
    for (const auto& K : kraus_operators) {
        new_rho += K * rho * K.adjoint();
    }
    rho = new_rho;
}

void normalize_state(DenseMatrix& state, bool is_statevector, bool monte_carlo) {
    /*
    Normalize the state after applying gates and noise.

    Args:
        state (DenseMatrix&): The state to normalize (statevector or density matrix).
        is_statevector (bool): Whether the state is a statevector.
        monte_carlo (bool): Whether we are doing monte-carlo sampling.
    */
    if (monte_carlo) {
        bool diverged = false;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) reduction(|| : diverged)
#endif
        for (int col = 0; col < state.cols(); ++col) {
            const double norm = state.col(col).norm();
            if (!std::isfinite(norm) || norm == 0.0) {
                diverged = true;
                continue;
            }
            state.col(col) /= norm;
        }
        if (diverged) {
            nan_error();
        }
    } else if (is_statevector) {
        double sum = 0.0;
#if defined(_OPENMP)
#pragma omp parallel for reduction(+ : sum) schedule(static)
#endif
        for (long i = 0; i < state.rows(); ++i) {
            sum += std::norm(state(i, 0));
        }
        const double norm = std::sqrt(sum);
        check_valid_divisor(norm);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (long i = 0; i < state.rows(); ++i) {
            state(i, 0) /= norm;
        }
    } else {
        double sum = 0.0;
#if defined(_OPENMP)
#pragma omp parallel for reduction(+ : sum) schedule(static)
#endif
        for (long i = 0; i < state.rows(); ++i) {
            sum += state.coeff(i, i).real();
        }
        check_valid_divisor(sum);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (long i = 0; i < state.rows(); ++i) {
            state.coeffRef(i, i) /= sum;
        }
    }
}

template <typename SparseType>
static void normalize_state_sparse(SparseType& state) {
    /*
    Normalize a sparse state in place.

    A column vector is treated as a statevector and divided by its L2 norm, anything
    else is treated as a density matrix and divided by its trace.

    Args:
        state (SparseType&): The state to normalize (statevector or density matrix).
    */
    state.makeCompressed();
    long nnz = static_cast<long>(state.nonZeros());
    double divisor;
    if (state.cols() == 1) {
        const Complex* values = state.valuePtr();
        double sum = 0.0;
#if defined(_OPENMP)
#pragma omp parallel for reduction(+ : sum) schedule(static)
#endif
        for (long i = 0; i < nnz; ++i) {
            sum += std::norm(values[i]);
        }
        divisor = std::sqrt(sum);
    } else {
        double sum = 0.0;
#if defined(_OPENMP)
#pragma omp parallel for reduction(+ : sum) schedule(static)
#endif
        for (long i = 0; i < state.rows(); ++i) {
            sum += state.coeff(i, i).real();
        }
        divisor = sum;
    }
    if (!std::isfinite(divisor) || std::abs(divisor) < 1e-15) {
        return;
    }

    // Scaling by a real divisor keeps this off the slow complex-division path
    Complex* values = state.valuePtr();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (long i = 0; i < nnz; ++i) {
        values[i] /= divisor;
    }
}

void normalize_state(SparseMatrix& state) {
    normalize_state_sparse(state);
}

void normalize_state(SparseMatrixCol& state) {
    normalize_state_sparse(state);
}

// GCOV_EXCL_BR_STOP
