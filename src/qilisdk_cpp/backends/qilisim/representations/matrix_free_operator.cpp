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

#include "matrix_free_operator.h"
#include <algorithm>
#include <limits>
#include <sstream>
#include <stdexcept>
#include "../../../libs/pybind.h"
#if defined(__BMI2__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif

// Make sure SIMD pragma is supported
#if defined(_OPENMP) && _OPENMP >= 201307
#define QILISIM_OMP_SIMD _Pragma("omp simd")
#else
#define QILISIM_OMP_SIMD
#endif

// GCOV_EXCL_BR_START

const Complex imag(0.0, 1.0);
const Complex imag_conj(0.0, -1.0);
const Real inv_sqrt_2 = 1.0 / std::sqrt(2.0);
constexpr double pi = 3.14159265358979323846;
const Complex t_phase = std::exp(Complex(0.0, pi / 4.0));
const Complex t_phase_conj = std::conj(t_phase);

static inline long insert_zero_bit(long k, long bit_mask) {
    /*
    Insert a zero at the position of bit_mask, shifting the bits of k at and above it up by one.

    Args:
        k (long): The compressed index.
        bit_mask (long): A single-bit mask marking where the zero goes.

    Returns:
        long: The expanded index, with the masked bit zero.
    */
    return ((k & ~(bit_mask - 1)) << 1) | (k & (bit_mask - 1));
}

void MatrixFreeOperator::apply(DenseMatrix& output_state, MatrixFreeApplicationType application_type) const {
    /*
    Apply the operator to a dense state.

    Args:
        output_state (DenseMatrix&): The dense state to apply the operator to.
        as_density_matrix (bool): Whether to treat the state as a density matrix.
    */

    // Precompute things that are used in all branches
    int num_qubits = static_cast<int>(std::log2(output_state.rows()));
    if (target_qubits.empty()) {
        throw std::out_of_range("MatrixFreeOperator has no target qubit.");
    }
    int shift = num_qubits - 1 - target_qubits[0];
    constexpr int kMaskBitWidth = std::numeric_limits<unsigned long long>::digits;
    constexpr int kStrideBitWidth = std::numeric_limits<long>::digits;
    constexpr int kSafeShiftBitWidth = std::min(kMaskBitWidth, kStrideBitWidth);
    for (int qubit : target_qubits) {
        if (qubit < 0 || num_qubits - 1 - qubit < 0 || num_qubits - 1 - qubit >= kSafeShiftBitWidth) {
            throw std::out_of_range("MatrixFreeOperator target qubit " + std::to_string(qubit) + " is out of range for a " + std::to_string(num_qubits) + "-qubit state.");
        }
    }
    for (int qubit : control_qubits) {
        if (qubit < 0 || num_qubits - 1 - qubit < 0 || num_qubits - 1 - qubit >= kSafeShiftBitWidth) {
            throw std::out_of_range("MatrixFreeOperator control qubit " + std::to_string(qubit) + " is out of range for a " + std::to_string(num_qubits) + "-qubit state.");
        }
    }
    long mask = static_cast<long>(1ULL << shift);
    long N = output_state.rows();
    long stride = mask;
    const long offset_mask = stride - 1;
    const long block_mask = ~offset_mask;
    long half = N >> 1;
    long dim = 1LL << num_qubits;

    // If we have an X on qubit i, we swap the amplitudes of all basis states where qubit i is 0 with those where qubit i is 1
    if (name == "X" && control_qubits.empty()) {
        if (output_state.cols() == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long i = base + offset;
                long j = i + stride;
                std::swap(output_state(i), output_state(j));
            }
        } else if (application_type == MatrixFreeApplicationType::Left) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long r0 = base + offset;
                long r1 = r0 + stride;
                output_state.row(r0).swap(output_state.row(r1));
            }
        } else if (application_type == MatrixFreeApplicationType::Right) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long c0 = base + offset;
                long c1 = c0 + stride;
                output_state.col(c0).swap(output_state.col(c1));
            }
        } else if (application_type == MatrixFreeApplicationType::LeftAndRight) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < half; ++k) {
                    long offset = k & offset_mask;
                    long base = (k & block_mask) << 1;
                    long r0 = base + offset;
                    long r1 = r0 + stride;
                    output_state.row(r0).swap(output_state.row(r1));
                }
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < half; ++k) {
                    long offset = k & offset_mask;
                    long base = (k & block_mask) << 1;
                    long c0 = base + offset;
                    long c1 = c0 + stride;
                    output_state.col(c0).swap(output_state.col(c1));
                }
            }
        }

        // If we have a Y on qubit i, we swap the amplitudes of all basis states where qubit i is 0 with those where qubit i is 1, and multiply the amplitude of all basis states where qubit i is 1 by i or -i depending on whether it was originally 0 or 1
    } else if (name == "Y" && control_qubits.empty()) {
        if (output_state.cols() == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long i = base + offset;
                long j = i + stride;
                Complex temp = output_state(i);
                output_state(i) = output_state(j) * imag_conj;
                output_state(j) = temp * imag;
            }
        } else if (application_type == MatrixFreeApplicationType::Left) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long r0 = base + offset;
                long r1 = r0 + stride;
                output_state.row(r0).swap(output_state.row(r1));
                output_state.row(r0) *= imag_conj;
                output_state.row(r1) *= imag;
            }
        } else if (application_type == MatrixFreeApplicationType::Right) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long c0 = base + offset;
                long c1 = c0 + stride;
                output_state.col(c0).swap(output_state.col(c1));
                output_state.col(c0) *= imag;
                output_state.col(c1) *= imag_conj;
            }
        } else if (application_type == MatrixFreeApplicationType::LeftAndRight) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < half; ++k) {
                    long offset = k & offset_mask;
                    long base = (k & block_mask) << 1;
                    long r0 = base + offset;
                    long r1 = r0 + stride;
                    output_state.row(r0).swap(output_state.row(r1));
                    output_state.row(r0) *= imag_conj;
                    output_state.row(r1) *= imag;
                }
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < half; ++k) {
                    long offset = k & offset_mask;
                    long base = (k & block_mask) << 1;
                    long c0 = base + offset;
                    long c1 = c0 + stride;
                    output_state.col(c0).swap(output_state.col(c1));
                    output_state.col(c0) *= imag;
                    output_state.col(c1) *= imag_conj;
                }
            }
        }

        // If we have a Z on qubit i, we multiply the amplitude of all basis states where qubit i is 1 by -1
    } else if (name == "Z" && control_qubits.empty()) {
        if (output_state.cols() == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long i = base + offset;
                output_state(i + stride) *= -1.0;
            }
        } else if (application_type == MatrixFreeApplicationType::Left) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long r = 0; r < half; ++r) {
                long offset = r & offset_mask;
                long base = (r & block_mask) << 1;
                long i = base + offset;
                output_state.row(i + stride) *= -1.0;
            }
        } else if (application_type == MatrixFreeApplicationType::Right) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long c = 0; c < half; ++c) {
                long offset = c & offset_mask;
                long base = (c & block_mask) << 1;
                long i = base + offset;
                output_state.col(i + stride) *= -1.0;
            }
        } else if (application_type == MatrixFreeApplicationType::LeftAndRight) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long r = 0; r < half; ++r) {
                    long offset = r & offset_mask;
                    long base = (r & block_mask) << 1;
                    long i = base + offset;
                    output_state.row(i + stride) *= -1.0;
                }
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long c = 0; c < half; ++c) {
                    long offset = c & offset_mask;
                    long base = (c & block_mask) << 1;
                    long i = base + offset;
                    output_state.col(i + stride) *= -1.0;
                }
            }
        }

        // If we have a H on qubit i, we apply the transformation |0> -> (|0> + |1>)/sqrt(2), |1> -> (|0> - |1>)/sqrt(2) to all basis states
    } else if (name == "H" && control_qubits.empty()) {
        if (output_state.cols() == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long i = base + offset;
                long j = i + stride;
                Complex temp_i = output_state(i);
                Complex temp_j = output_state(j);
                output_state(i) = (temp_i + temp_j) * inv_sqrt_2;
                output_state(j) = (temp_i - temp_j) * inv_sqrt_2;
            }
        } else if (application_type == MatrixFreeApplicationType::Left) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long r0 = base + offset;
                long r1 = r0 + stride;
                DenseRowVector temp0 = output_state.row(r0);
                DenseRowVector temp1 = output_state.row(r1);
                output_state.row(r0) = (temp0 + temp1) * inv_sqrt_2;
                output_state.row(r1) = (temp0 - temp1) * inv_sqrt_2;
            }
        } else if (application_type == MatrixFreeApplicationType::Right) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long c0 = base + offset;
                long c1 = c0 + stride;
                DenseVector temp0 = output_state.col(c0);
                DenseVector temp1 = output_state.col(c1);
                output_state.col(c0) = (temp0 + temp1) * inv_sqrt_2;
                output_state.col(c1) = (temp0 - temp1) * inv_sqrt_2;
            }
        } else if (application_type == MatrixFreeApplicationType::LeftAndRight) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < half; ++k) {
                    long offset = k & offset_mask;
                    long base = (k & block_mask) << 1;
                    long r0 = base + offset;
                    long r1 = r0 + stride;
                    DenseRowVector temp0 = output_state.row(r0);
                    DenseRowVector temp1 = output_state.row(r1);
                    output_state.row(r0) = (temp0 + temp1) * inv_sqrt_2;
                    output_state.row(r1) = (temp0 - temp1) * inv_sqrt_2;
                }
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < half; ++k) {
                    long offset = k & offset_mask;
                    long base = (k & block_mask) << 1;
                    long c0 = base + offset;
                    long c1 = c0 + stride;
                    DenseVector temp0 = output_state.col(c0);
                    DenseVector temp1 = output_state.col(c1);
                    output_state.col(c0) = (temp0 + temp1) * inv_sqrt_2;
                    output_state.col(c1) = (temp0 - temp1) * inv_sqrt_2;
                }
            }
        }

        // If we have a S on qubit i, we multiply the amplitude of all basis states where qubit i is 1 by i
    } else if (name == "S" && control_qubits.empty()) {
        if (output_state.cols() == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long i = base + offset;
                output_state(i + stride) *= imag;
            }
        } else if (application_type == MatrixFreeApplicationType::Left) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long r = 0; r < half; ++r) {
                long offset = r & offset_mask;
                long base = (r & block_mask) << 1;
                long i = base + offset;
                output_state.row(i + stride) *= imag;
            }
        } else if (application_type == MatrixFreeApplicationType::Right) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long c = 0; c < half; ++c) {
                long offset = c & offset_mask;
                long base = (c & block_mask) << 1;
                long i = base + offset;
                output_state.col(i + stride) *= imag_conj;
            }
        } else if (application_type == MatrixFreeApplicationType::LeftAndRight) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long r = 0; r < half; ++r) {
                    long offset = r & offset_mask;
                    long base = (r & block_mask) << 1;
                    long i = base + offset;
                    output_state.row(i + stride) *= imag;
                }
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long c = 0; c < half; ++c) {
                    long offset = c & offset_mask;
                    long base = (c & block_mask) << 1;
                    long i = base + offset;
                    output_state.col(i + stride) *= imag_conj;
                }
            }
        }

        // If we have a T on qubit i, we multiply the amplitude of all basis states where qubit i is 1 by exp(i*pi/4)
    } else if (name == "T" && control_qubits.empty()) {
        if (output_state.cols() == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long i = base + offset;
                output_state(i + stride) *= t_phase;
            }
        } else if (application_type == MatrixFreeApplicationType::Left) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long r = 0; r < half; ++r) {
                long offset = r & offset_mask;
                long base = (r & block_mask) << 1;
                long i = base + offset;
                output_state.row(i + stride) *= t_phase;
            }
        } else if (application_type == MatrixFreeApplicationType::Right) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long c = 0; c < half; ++c) {
                long offset = c & offset_mask;
                long base = (c & block_mask) << 1;
                long i = base + offset;
                output_state.col(i + stride) *= t_phase_conj;
            }
        } else if (application_type == MatrixFreeApplicationType::LeftAndRight) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long r = 0; r < half; ++r) {
                    long offset = r & offset_mask;
                    long base = (r & block_mask) << 1;
                    long i = base + offset;
                    output_state.row(i + stride) *= t_phase;
                }
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long c = 0; c < half; ++c) {
                    long offset = c & offset_mask;
                    long base = (c & block_mask) << 1;
                    long i = base + offset;
                    output_state.col(i + stride) *= t_phase_conj;
                }
            }
        }

        // If we have a SWAP between qubits i and j, we swap the amplitudes of all basis states where qubit i is 0 and qubit j is 1 with those where qubit i is 1 and qubit j is 0
    } else if (name == "SWAP" && target_qubits.size() == 2 && control_qubits.empty()) {
        long other_mask = 1L << (num_qubits - 1 - target_qubits[1]);
        long mask0 = mask;
        long mask1 = other_mask;
        if (mask0 > mask1) {
            std::swap(mask0, mask1);
        }
        long half_dim = dim >> 2;

        if (output_state.cols() == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half_dim; ++k) {
                long i = insert_zero_bit(insert_zero_bit(k, mask0), mask1) | mask1;
                long j = i ^ (mask0 | mask1);
                std::swap(output_state(i), output_state(j));
            }

        } else if (application_type == MatrixFreeApplicationType::Left) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half_dim; ++k) {
                long i = insert_zero_bit(insert_zero_bit(k, mask0), mask1) | mask1;
                long j = i ^ (mask0 | mask1);
                output_state.row(i).swap(output_state.row(j));
            }

        } else if (application_type == MatrixFreeApplicationType::Right) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half_dim; ++k) {
                long i = insert_zero_bit(insert_zero_bit(k, mask0), mask1) | mask1;
                long j = i ^ (mask0 | mask1);
                output_state.col(i).swap(output_state.col(j));
            }

        } else if (application_type == MatrixFreeApplicationType::LeftAndRight) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < half_dim; ++k) {
                    long i = insert_zero_bit(insert_zero_bit(k, mask0), mask1) | mask1;
                    long j = i ^ (mask0 | mask1);
                    output_state.row(i).swap(output_state.row(j));
                }
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < half_dim; ++k) {
                    long i = insert_zero_bit(insert_zero_bit(k, mask0), mask1) | mask1;
                    long j = i ^ (mask0 | mask1);
                    output_state.col(i).swap(output_state.col(j));
                }
            }
        }

        // If we have a multi-controlled SWAP between qubits i and j, we swap the amplitudes of all basis states where every control is 1, qubit i is 0 and qubit j is 1 with those where every control is 1, qubit i is 1 and qubit j is 0
    } else if (name == "SWAP" && target_qubits.size() == 2 && !control_qubits.empty()) {
        long other_mask = 1L << (num_qubits - 1 - target_qubits[1]);
        long mask0 = mask;
        long mask1 = other_mask;
        if (mask0 > mask1) {
            std::swap(mask0, mask1);
        }
        long half_dim = dim >> 2;
        long control_mask = 0;
        for (int control_qubit : control_qubits) {
            control_mask |= 1L << (num_qubits - 1 - control_qubit);
        }

        if (output_state.cols() == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half_dim; ++k) {
                long i = insert_zero_bit(insert_zero_bit(k, mask0), mask1) | mask1;
                if ((i & control_mask) == control_mask) {
                    long j = i ^ (mask0 | mask1);
                    std::swap(output_state(i), output_state(j));
                }
            }

        } else if (application_type == MatrixFreeApplicationType::Left) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half_dim; ++k) {
                long i = insert_zero_bit(insert_zero_bit(k, mask0), mask1) | mask1;
                if ((i & control_mask) == control_mask) {
                    long j = i ^ (mask0 | mask1);
                    output_state.row(i).swap(output_state.row(j));
                }
            }

        } else if (application_type == MatrixFreeApplicationType::Right) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half_dim; ++k) {
                long i = insert_zero_bit(insert_zero_bit(k, mask0), mask1) | mask1;
                if ((i & control_mask) == control_mask) {
                    long j = i ^ (mask0 | mask1);
                    output_state.col(i).swap(output_state.col(j));
                }
            }

        } else if (application_type == MatrixFreeApplicationType::LeftAndRight) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < half_dim; ++k) {
                    long i = insert_zero_bit(insert_zero_bit(k, mask0), mask1) | mask1;
                    if ((i & control_mask) == control_mask) {
                        long j = i ^ (mask0 | mask1);
                        output_state.row(i).swap(output_state.row(j));
                    }
                }
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < half_dim; ++k) {
                    long i = insert_zero_bit(insert_zero_bit(k, mask0), mask1) | mask1;
                    if ((i & control_mask) == control_mask) {
                        long j = i ^ (mask0 | mask1);
                        output_state.col(i).swap(output_state.col(j));
                    }
                }
            }
        }

        // If we have a multi-controlled X with target qubit i, we swap the amplitudes of all basis states where every control is 1 and qubit i is 0 with those where every control is 1 and qubit i is 1
    } else if (name == "X" && !control_qubits.empty()) {
        long control_mask = 0;
        for (int control_qubit : control_qubits) {
            control_mask |= 1L << (num_qubits - 1 - control_qubit);
        }
        if (output_state.cols() == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long i = ((k & block_mask) << 1) + offset;
                if ((i & control_mask) == control_mask) {
                    long j = i ^ mask;
                    if (i < j) {
                        std::swap(output_state(i), output_state(j));
                    }
                }
            }
        } else if (application_type == MatrixFreeApplicationType::Left) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long i = 0; i < long(dim); ++i) {
                if ((i & control_mask) == control_mask) {
                    long j = i ^ mask;
                    if (i < j) {
                        output_state.row(i).swap(output_state.row(j));
                    }
                }
            }
        } else if (application_type == MatrixFreeApplicationType::Right) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long i = 0; i < dim; ++i) {
                if ((i & control_mask) == control_mask) {
                    long j = i ^ mask;
                    if (i < j) {
                        output_state.col(i).swap(output_state.col(j));
                    }
                }
            }
        } else if (application_type == MatrixFreeApplicationType::LeftAndRight) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long i = 0; i < long(dim); ++i) {
                    if ((i & control_mask) == control_mask) {
                        long j = i ^ mask;
                        if (i < j) {
                            output_state.row(i).swap(output_state.row(j));
                        }
                    }
                }
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long i = 0; i < dim; ++i) {
                    if ((i & control_mask) == control_mask) {
                        long j = i ^ mask;
                        if (i < j) {
                            output_state.col(i).swap(output_state.col(j));
                        }
                    }
                }
            }
        }

        // If we have a multi-controlled Y with target qubit i, we apply the Y update (swap with phases -i and i) to all pairs of basis states where every control is 1
    } else if (name == "Y" && !control_qubits.empty()) {
        long control_mask = 0;
        for (int control_qubit : control_qubits) {
            control_mask |= 1L << (num_qubits - 1 - control_qubit);
        }
        if (output_state.cols() == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long i = ((k & block_mask) << 1) + offset;
                if ((i & control_mask) == control_mask) {
                    long j = i + stride;
                    Complex temp = output_state(i);
                    output_state(i) = output_state(j) * imag_conj;
                    output_state(j) = temp * imag;
                }
            }
        } else if (application_type == MatrixFreeApplicationType::Left) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long i = ((k & block_mask) << 1) + offset;
                if ((i & control_mask) == control_mask) {
                    long j = i + stride;
                    output_state.row(i).swap(output_state.row(j));
                    output_state.row(i) *= imag_conj;
                    output_state.row(j) *= imag;
                }
            }
        } else if (application_type == MatrixFreeApplicationType::Right) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < half; ++k) {
                long offset = k & offset_mask;
                long i = ((k & block_mask) << 1) + offset;
                if ((i & control_mask) == control_mask) {
                    long j = i + stride;
                    output_state.col(i).swap(output_state.col(j));
                    output_state.col(i) *= imag;
                    output_state.col(j) *= imag_conj;
                }
            }
        } else if (application_type == MatrixFreeApplicationType::LeftAndRight) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < half; ++k) {
                    long offset = k & offset_mask;
                    long i = ((k & block_mask) << 1) + offset;
                    if ((i & control_mask) == control_mask) {
                        long j = i + stride;
                        output_state.row(i).swap(output_state.row(j));
                        output_state.row(i) *= imag_conj;
                        output_state.row(j) *= imag;
                    }
                }
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < half; ++k) {
                    long offset = k & offset_mask;
                    long i = ((k & block_mask) << 1) + offset;
                    if ((i & control_mask) == control_mask) {
                        long j = i + stride;
                        output_state.col(i).swap(output_state.col(j));
                        output_state.col(i) *= imag;
                        output_state.col(j) *= imag_conj;
                    }
                }
            }
        }

        // If we have a multi-controlled Z with target qubit i, we multiply the amplitude of all basis states where every control is 1 and qubit i is 1 by -1
    } else if (name == "Z" && !control_qubits.empty()) {
        long control_mask = 0;
        for (int control_qubit : control_qubits) {
            control_mask |= 1L << (num_qubits - 1 - control_qubit);
        }
        if (output_state.cols() == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < long(half); ++k) {
                long offset = k & offset_mask;
                long i = ((k & block_mask) << 1) + offset;
                if ((i & control_mask) == control_mask) {
                    long j = i ^ mask;
                    if (i < j) {
                        output_state(j) *= -1.0;
                    }
                }
            }
        } else if (application_type == MatrixFreeApplicationType::Left) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long i = 0; i < long(dim); ++i) {
                if ((i & control_mask) == control_mask) {
                    long j = i ^ mask;
                    if (i < j) {
                        output_state.row(j) *= -1.0;
                    }
                }
            }
        } else if (application_type == MatrixFreeApplicationType::Right) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long i = 0; i < long(dim); ++i) {
                if ((i & control_mask) == control_mask) {
                    long j = i ^ mask;
                    if (i < j) {
                        output_state.col(j) *= -1.0;
                    }
                }
            }
        } else if (application_type == MatrixFreeApplicationType::LeftAndRight) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long i = 0; i < long(dim); ++i) {
                    if ((i & control_mask) == control_mask) {
                        long j = i ^ mask;
                        if (i < j) {
                            output_state.row(j) *= -1.0;
                        }
                    }
                }
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long i = 0; i < long(dim); ++i) {
                    if ((i & control_mask) == control_mask) {
                        long j = i ^ mask;
                        if (i < j) {
                            output_state.col(j) *= -1.0;
                        }
                    }
                }
            }
        }

        // If we have a 2x2 base matrix and one or more control qubits
    } else if (base_matrix.rows() == 2 && base_matrix.cols() == 2 && !control_qubits.empty()) {
        long control_mask = 0;
        for (int control_qubit : control_qubits) {
            control_mask |= 1L << (num_qubits - 1 - control_qubit);
        }
        if (output_state.cols() == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < long(half); ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long i = base + offset;
                if ((i & control_mask) == control_mask) {
                    long j = i ^ mask;
                    Complex temp_i = output_state(i);
                    Complex temp_j = output_state(j);
                    output_state(i) = base_matrix(0, 0) * temp_i + base_matrix(0, 1) * temp_j;
                    output_state(j) = base_matrix(1, 0) * temp_i + base_matrix(1, 1) * temp_j;
                }
            }
        } else if (application_type == MatrixFreeApplicationType::Left) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < long(half); ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long r0 = base + offset;
                long r1 = r0 + stride;
                if ((r0 & control_mask) == control_mask) {
                    DenseRowVector temp0 = output_state.row(r0);
                    DenseRowVector temp1 = output_state.row(r1);
                    output_state.row(r0) = base_matrix(0, 0) * temp0 + base_matrix(0, 1) * temp1;
                    output_state.row(r1) = base_matrix(1, 0) * temp0 + base_matrix(1, 1) * temp1;
                }
            }
        } else if (application_type == MatrixFreeApplicationType::Right) {
            DenseMatrix base_matrix_conj = base_matrix.conjugate().transpose();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < long(half); ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long c0 = base + offset;
                long c1 = c0 + stride;
                if ((c0 & control_mask) == control_mask) {
                    DenseVector temp0 = output_state.col(c0);
                    DenseVector temp1 = output_state.col(c1);
                    output_state.col(c0) = base_matrix_conj(0, 0) * temp0 + base_matrix_conj(1, 0) * temp1;
                    output_state.col(c1) = base_matrix_conj(0, 1) * temp0 + base_matrix_conj(1, 1) * temp1;
                }
            }
        } else if (application_type == MatrixFreeApplicationType::LeftAndRight) {
            DenseMatrix base_matrix_conj = base_matrix.conjugate().transpose();
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < long(half); ++k) {
                    long offset = k & offset_mask;
                    long base = (k & block_mask) << 1;
                    long r0 = base + offset;
                    long r1 = r0 + stride;
                    if ((r0 & control_mask) == control_mask) {
                        DenseRowVector temp0 = output_state.row(r0);
                        DenseRowVector temp1 = output_state.row(r1);
                        output_state.row(r0) = base_matrix(0, 0) * temp0 + base_matrix(0, 1) * temp1;
                        output_state.row(r1) = base_matrix(1, 0) * temp0 + base_matrix(1, 1) * temp1;
                    }
                }

#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < long(half); ++k) {
                    long offset = k & offset_mask;
                    long base = (k & block_mask) << 1;
                    long c0 = base + offset;
                    long c1 = c0 + stride;
                    if ((c0 & control_mask) == control_mask) {
                        DenseVector temp0 = output_state.col(c0);
                        DenseVector temp1 = output_state.col(c1);
                        output_state.col(c0) = base_matrix_conj(0, 0) * temp0 + base_matrix_conj(1, 0) * temp1;
                        output_state.col(c1) = base_matrix_conj(0, 1) * temp0 + base_matrix_conj(1, 1) * temp1;
                    }
                }
            }
        }

        // If we have a 2x2 base matrix, we apply it by treating the target qubit as the least significant bit and iterating through pairs of basis states
    } else if (base_matrix.rows() == 2 && base_matrix.cols() == 2) {
        if (output_state.cols() == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < long(half); ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long i = base + offset;
                long j = i + stride;
                Complex temp_i = output_state(i);
                Complex temp_j = output_state(j);
                output_state(i) = base_matrix(0, 0) * temp_i + base_matrix(0, 1) * temp_j;
                output_state(j) = base_matrix(1, 0) * temp_i + base_matrix(1, 1) * temp_j;
            }
        } else if (application_type == MatrixFreeApplicationType::Left) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < long(half); ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long r0 = base + offset;
                long r1 = r0 + stride;
                DenseRowVector temp0 = output_state.row(r0);
                DenseRowVector temp1 = output_state.row(r1);
                output_state.row(r0) = base_matrix(0, 0) * temp0 + base_matrix(0, 1) * temp1;
                output_state.row(r1) = base_matrix(1, 0) * temp0 + base_matrix(1, 1) * temp1;
            }
        } else if (application_type == MatrixFreeApplicationType::Right) {
            DenseMatrix base_matrix_conj = base_matrix.conjugate().transpose();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (long k = 0; k < long(half); ++k) {
                long offset = k & offset_mask;
                long base = (k & block_mask) << 1;
                long c0 = base + offset;
                long c1 = c0 + stride;
                DenseVector temp0 = output_state.col(c0);
                DenseVector temp1 = output_state.col(c1);
                output_state.col(c0) = base_matrix_conj(0, 0) * temp0 + base_matrix_conj(1, 0) * temp1;
                output_state.col(c1) = base_matrix_conj(0, 1) * temp0 + base_matrix_conj(1, 1) * temp1;
            }
        } else if (application_type == MatrixFreeApplicationType::LeftAndRight) {
            DenseMatrix base_matrix_conj = base_matrix.conjugate().transpose();
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < long(half); ++k) {
                    long offset = k & offset_mask;
                    long base = (k & block_mask) << 1;
                    long r0 = base + offset;
                    long r1 = r0 + stride;
                    DenseRowVector temp0 = output_state.row(r0);
                    DenseRowVector temp1 = output_state.row(r1);
                    output_state.row(r0) = base_matrix(0, 0) * temp0 + base_matrix(0, 1) * temp1;
                    output_state.row(r1) = base_matrix(1, 0) * temp0 + base_matrix(1, 1) * temp1;
                }
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long k = 0; k < long(half); ++k) {
                    long offset = k & offset_mask;
                    long base = (k & block_mask) << 1;
                    long c0 = base + offset;
                    long c1 = c0 + stride;
                    DenseVector temp0 = output_state.col(c0);
                    DenseVector temp1 = output_state.col(c1);
                    output_state.col(c0) = base_matrix_conj(0, 0) * temp0 + base_matrix_conj(1, 0) * temp1;
                    output_state.col(c1) = base_matrix_conj(0, 1) * temp0 + base_matrix_conj(1, 1) * temp1;
                }
            }
        }

        // A general gate acting on k target qubits (e.g. a fused block). We
        // iterate over the 2^(num_qubits - k) "anchors" (basis states with all
        // target bits zero); for each, gather the 2^k amplitudes that differ only
        // in the target bits, multiply by the gate matrix, and scatter back. This
        // touches the statevector once per fused block instead of once per gate.
    } else if (control_qubits.empty() && base_matrix.rows() == base_matrix.cols() && base_matrix.rows() == (1LL << target_qubits.size())) {
        int k = static_cast<int>(target_qubits.size());
        long dim_k = 1L << k;

        // Full-state bit position of each (sorted) target qubit
        std::vector<long> target_pos(k);
        for (int li = 0; li < k; ++li) {
            target_pos[li] = num_qubits - 1 - target_qubits[li];
        }

        // Precompute, for each matrix index m, the offset of its target bits
        std::vector<long> offsets(dim_k, 0);
        for (long m = 0; m < dim_k; ++m) {
            long off = 0;
            for (int li = 0; li < k; ++li) {
                if ((m >> (k - 1 - li)) & 1L) {
                    off |= 1L << target_pos[li];
                }
            }
            offsets[m] = off;
        }

        // Sort the target positions so we can compute the free_mask below
        std::vector<long> sorted_target_pos = target_pos;
        std::sort(sorted_target_pos.begin(), sorted_target_pos.end());
        long num_anchors = 1L << (num_qubits - k);

        // Mask of "free" (non-target) bit positions
        [[maybe_unused]] long free_mask = (num_qubits >= 64) ? ~0L : ((1L << num_qubits) - 1);
        for (int li = 0; li < k; ++li) {
            free_mask &= ~(1L << sorted_target_pos[li]);
        }

        // A diagonal block can be done more efficiently than a general block, so check for that
        bool is_diagonal = true;
        for (long r = 0; r < dim_k && is_diagonal; ++r) {
            for (long col = 0; col < dim_k; ++col) {
                if (col != r && base_matrix(r, col) != Complex(0.0, 0.0)) {
                    is_diagonal = false;
                    break;
                }
            }
        }

        // Diagonal phases (used by the diagonal fast path)
        std::vector<Real> diag_re;
        std::vector<Real> diag_im;

        // Compact CSR view of the gate matrix (general path)
        std::vector<long> row_start;
        std::vector<int> col_idx;
        std::vector<Real> val_re;
        std::vector<Real> val_im;

        // The diagonal fast path
        if (is_diagonal) {
            diag_re.resize(dim_k);
            diag_im.resize(dim_k);
            for (long m = 0; m < dim_k; ++m) {
                Complex v = base_matrix(m, m);
                diag_re[m] = v.real();
                diag_im[m] = v.imag();
            }
            // The more general sparse path for non-diagonal blocks
        } else {
            row_start.assign(dim_k + 1, 0);
            col_idx.reserve(dim_k * dim_k);
            val_re.reserve(dim_k * dim_k);
            val_im.reserve(dim_k * dim_k);
            for (long r = 0; r < dim_k; ++r) {
                row_start[r] = static_cast<long>(col_idx.size());
                for (long col = 0; col < dim_k; ++col) {
                    Complex v = base_matrix(r, col);
                    if (v != Complex(0.0, 0.0)) {
                        col_idx.push_back(static_cast<int>(col));
                        val_re.push_back(v.real());
                        val_im.push_back(v.imag());
                    }
                }
            }
            row_start[dim_k] = static_cast<long>(col_idx.size());
        }

        if (output_state.cols() == 1) {
            // Process anchors in batches
            constexpr long B = 8;

            // When the lowest log2(B) index bits are all free (not targets), it's consecutive and can be done more efficiently
            const bool contiguous_batch = ((free_mask & (B - 1)) == (B - 1));
#if defined(_OPENMP)
#pragma omp parallel
#endif
            {
                // Per-thread scratch, reused across gates instead of re-allocated
                static thread_local std::vector<Real> in_re;
                static thread_local std::vector<Real> in_im;
                static thread_local std::vector<Real> out_re;
                static thread_local std::vector<Real> out_im;
                static thread_local std::vector<long> anchors;
                anchors.resize(B);
                if (!is_diagonal) {
                    in_re.resize(dim_k * B);
                    in_im.resize(dim_k * B);
                    out_re.resize(dim_k * B);
                    out_im.resize(dim_k * B);
                }
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                for (long c0 = 0; c0 < num_anchors; c0 += B) {
                    const long bw = std::min<long>(B, num_anchors - c0);

                    // Full-state base index for each anchor in the batch
                    for (long b = 0; b < bw; ++b) {
#if defined(__BMI2__)
                        anchors[b] = static_cast<long>(_pdep_u64(static_cast<unsigned long>(c0 + b), static_cast<unsigned long>(free_mask)));
#else
                        long anchor = c0 + b;
                        for (int s = 0; s < k; ++s) {
                            long p = sorted_target_pos[s];
                            long lower = anchor & ((1L << p) - 1);
                            long upper = anchor & ~((1L << p) - 1);
                            anchor = lower | (upper << 1);
                        }
                        anchors[b] = anchor;
#endif
                    }

                    // Diagonal fast path: multiply each amplitude in place by its phase
                    if (is_diagonal) {
                        for (long m = 0; m < dim_k; ++m) {
                            const long off = offsets[m];
                            const Real dr = diag_re[m];
                            const Real di = diag_im[m];
                            if (contiguous_batch) {
                                Real* __restrict p = reinterpret_cast<Real*>(&output_state(anchors[0] + off));
                                QILISIM_OMP_SIMD
                                for (long b = 0; b < bw; ++b) {
                                    const Real re = p[2 * b];
                                    const Real im = p[2 * b + 1];
                                    p[2 * b] = re * dr - im * di;
                                    p[2 * b + 1] = re * di + im * dr;
                                }
                            } else {
                                for (long b = 0; b < bw; ++b) {
                                    Complex& a = output_state(anchors[b] + off);
                                    const Real re = a.real();
                                    const Real im = a.imag();
                                    a = Complex(re * dr - im * di, re * di + im * dr);
                                }
                            }
                        }
                        continue;
                    }

                    // Gather the 2^k amplitudes for every anchor in the batch
                    for (long m = 0; m < dim_k; ++m) {
                        const long off = offsets[m];
                        Real* ir = &in_re[m * B];
                        Real* ii = &in_im[m * B];
                        if (contiguous_batch) {
                            // anchors[0..bw) are consecutive, so the amplitudes form one contiguous [re,im,...] run
                            const Real* __restrict src = reinterpret_cast<const Real*>(&output_state(anchors[0] + off));
                            QILISIM_OMP_SIMD
                            for (long b = 0; b < bw; ++b) {
                                ir[b] = src[2 * b];
                                ii[b] = src[2 * b + 1];
                            }
                        } else {
                            for (long b = 0; b < bw; ++b) {
                                const Complex amp = output_state(anchors[b] + off);
                                ir[b] = amp.real();
                                ii[b] = amp.imag();
                            }
                        }
                    }

                    // Apply the gate matrix to each anchor's gathered amplitudes.
                    // The accumulators (sr/si) are kept in registers across the inner
                    // sparse loop so they are written out once per row instead of being
                    // stored and reloaded on every nonzero
#if defined(__AVX2__) && defined(__FMA__) && !defined(SINGLE_PRECISION)
                    static_assert(B == 8, "AVX2 SpMV kernel assumes B == 8 (two 4-wide __m256d lanes)");
                    for (long r = 0; r < dim_k; ++r) {
                        __m256d sr0 = _mm256_setzero_pd();
                        __m256d sr1 = _mm256_setzero_pd();
                        __m256d si0 = _mm256_setzero_pd();
                        __m256d si1 = _mm256_setzero_pd();
                        for (long j = row_start[r]; j < row_start[r + 1]; ++j) {
                            const int col = col_idx[j];
                            const __m256d vr = _mm256_set1_pd(val_re[j]);
                            const __m256d vi = _mm256_set1_pd(val_im[j]);
                            const Real* __restrict ir = &in_re[col * B];
                            const Real* __restrict ii = &in_im[col * B];
                            const __m256d ir0 = _mm256_loadu_pd(ir);
                            const __m256d ir1 = _mm256_loadu_pd(ir + 4);
                            const __m256d ii0 = _mm256_loadu_pd(ii);
                            const __m256d ii1 = _mm256_loadu_pd(ii + 4);
                            // sr += vr*ir - vi*ii
                            sr0 = _mm256_fmadd_pd(vr, ir0, sr0);
                            sr0 = _mm256_fnmadd_pd(vi, ii0, sr0);
                            sr1 = _mm256_fmadd_pd(vr, ir1, sr1);
                            sr1 = _mm256_fnmadd_pd(vi, ii1, sr1);
                            // si += vr*ii + vi*ir
                            si0 = _mm256_fmadd_pd(vr, ii0, si0);
                            si0 = _mm256_fmadd_pd(vi, ir0, si0);
                            si1 = _mm256_fmadd_pd(vr, ii1, si1);
                            si1 = _mm256_fmadd_pd(vi, ir1, si1);
                        }
                        _mm256_storeu_pd(&out_re[r * B], sr0);
                        _mm256_storeu_pd(&out_re[r * B + 4], sr1);
                        _mm256_storeu_pd(&out_im[r * B], si0);
                        _mm256_storeu_pd(&out_im[r * B + 4], si1);
                    }
#else
                    for (long r = 0; r < dim_k; ++r) {
                        Real sr[B];
                        Real si[B];
                        for (long b = 0; b < B; ++b) {
                            sr[b] = 0.0;
                            si[b] = 0.0;
                        }
                        for (long j = row_start[r]; j < row_start[r + 1]; ++j) {
                            const int col = col_idx[j];
                            const Real vr = val_re[j];
                            const Real vi = val_im[j];
                            const Real* __restrict ir = &in_re[col * B];
                            const Real* __restrict ii = &in_im[col * B];
                            QILISIM_OMP_SIMD
                            for (long b = 0; b < B; ++b) {
                                sr[b] += vr * ir[b];
                                sr[b] -= vi * ii[b];
                                si[b] += vr * ii[b];
                                si[b] += vi * ir[b];
                            }
                        }
                        Real* __restrict sro = &out_re[r * B];
                        Real* __restrict sio = &out_im[r * B];
                        for (long b = 0; b < B; ++b) {
                            sro[b] = sr[b];
                            sio[b] = si[b];
                        }
                    }
#endif

                    // Scatter the results back
                    for (long m = 0; m < dim_k; ++m) {
                        const long off = offsets[m];
                        const Real* sr = &out_re[m * B];
                        const Real* si = &out_im[m * B];
                        if (contiguous_batch) {
                            // Mirror of the contiguous gather: write the B results as one contiguous interleaved run
                            Real* __restrict dst = reinterpret_cast<Real*>(&output_state(anchors[0] + off));
                            QILISIM_OMP_SIMD
                            for (long b = 0; b < bw; ++b) {
                                dst[2 * b] = sr[b];
                                dst[2 * b + 1] = si[b];
                            }
                        } else {
                            for (long b = 0; b < bw; ++b) {
                                output_state(anchors[b] + off) = Complex(sr[b], si[b]);
                            }
                        }
                    }
                }
            }
        } else {
            // Fusion is only applied to statevectors, so a dense multi-qubit gate should never reach here
            throw std::invalid_argument("Dense multi-qubit (fused) operators are only supported for statevectors, not density matrices.");
        }

    } else {
        std::stringstream ss;
        ss << "Unknown operator: " << get_id();
        throw std::invalid_argument(ss.str());
    }
}

MatrixFreeOperator::MatrixFreeOperator(const std::string& name, const std::vector<int>& control_qubits, const std::vector<int>& target_qubits, const DenseMatrix& base_matrix) {
    /*
    Main constructor for MatrixFreeOperator.

    Args:
        name (const std::string&): The name of the operator, e.g. "X", "H", "CNOT", etc.
        control_qubits (const std::vector<int>&): The control qubits for the operator, if it is a controlled operator.
        target_qubits (const std::vector<int>&): The target qubits for the operator.
        base_matrix (const DenseMatrix&): The base matrix for the operator, if it is a custom operator defined by a 2x2 unitary.

    Returns:
        MatrixFreeOperator: The resulting operator after construction.

    Throws:
        py::value_error: If the operator has a number of target qubits not equal to 1 (other than SWAP)
        py::value_error: If a qubit appears more than once among the controls and targets

    */
    this->name = normalize_gate_name(name);
    this->control_qubits = control_qubits;
    this->target_qubits = target_qubits;
    this->base_matrix = base_matrix;

    // Check if it's a dense multi-qubit gate (i.e. a fused block)
    bool is_dense_multi_qubit = this->control_qubits.empty() && this->base_matrix.rows() == this->base_matrix.cols() && this->base_matrix.rows() == (1LL << this->target_qubits.size());

    // Checks
    if (this->target_qubits.size() != 1 && this->name != "SWAP" && this->name != "M" && this->name != "Reset" && !is_dense_multi_qubit) {
        throw py::value_error("MatrixFreeOperator requires a gate with exactly 1 target qubit (other than SWAP, M, Reset, or a dense multi-qubit gate).");
    }
    std::vector<int> all_qubits = this->control_qubits;
    all_qubits.insert(all_qubits.end(), this->target_qubits.begin(), this->target_qubits.end());
    std::sort(all_qubits.begin(), all_qubits.end());
    if (std::adjacent_find(all_qubits.begin(), all_qubits.end()) != all_qubits.end()) {
        throw py::value_error("MatrixFreeOperator requires its control and target qubits to all be distinct.");
    }
}

std::ostream& operator<<(std::ostream& os, const MatrixFreeOperator& op) {
    /*
    Output a human-readable representation of the operator, including its name and target/control qubits if applicable.
    Usage is like std::cout << op << std::endl;

    Args:
        os (std::ostream&): The output stream to write to.
        op (const MatrixFreeOperator&): The operator to output.

    Returns:
        std::ostream&: The output stream after writing the operator to it.
    */
    os << op.name << "(";
    for (size_t i = 0; i < op.target_qubits.size(); ++i) {
        os << op.target_qubits[i];
        if (i < op.target_qubits.size() - 1) {
            os << ",";
        }
    }
    os << ")";
    for (size_t i = 0; i < op.control_qubits.size(); ++i) {
        os << "_c" << op.control_qubits[i];
    }
    return os;
}

bool MatrixFreeOperator::operator==(const MatrixFreeOperator& other) const {
    /*
    Check if this operator is equal to another operator by comparing their names, target qubits, control qubits, and base matrices.

    Args:
        other (const MatrixFreeOperator&): The operator to compare to.

    Returns:
        bool: True if the operators are equal, false otherwise.
    */
    return name == other.name && target_qubits == other.target_qubits && control_qubits == other.control_qubits && base_matrix.isApprox(other.base_matrix);
}

std::string MatrixFreeOperator::get_id() const {
    /*
    Get a unique string identifier for the operator based on its name, target qubits and control qubits.

    Returns:
        std::string: The unique identifier for the operator.
    */
    std::stringstream id;
    id << *this;
    return id.str();
}

// GCOV_EXCL_BR_STOP