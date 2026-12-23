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
#pragma once

#include <complex>
#include <vector>
#include "../../../libs/eigen.h"
#include "../config/qilisim_config.h"

// GCOV_EXCL_BR_START

SparseMatrix exp_mat_action(const SparseMatrix& H, Complex dt, const SparseMatrix& e1);
DenseMatrix exp_mat_action(const SparseMatrix& H, Complex dt, const DenseMatrix& e1);
SparseMatrix exp_mat(const SparseMatrix& H, Complex dt);
Complex dot(const SparseMatrix& v1, const SparseMatrix& v2);
Complex dot(const DenseMatrix& v1, const DenseMatrix& v2);
Complex trace(const DenseMatrix& matrix);
Complex trace(const SparseMatrix& matrix);
SparseMatrix vectorize(const SparseMatrix& matrix, double atol);
DenseMatrix vectorize(const DenseMatrix& matrix);
SparseMatrix devectorize(const SparseMatrix& vec_matrix, double atol);
DenseMatrix devectorize(const DenseMatrix& vec_matrix);
SparseMatrix expand_operator(int qubit, int nqubits, const SparseMatrix& op);
SparseMatrix expand_operator(int nqubits, const SparseMatrix& op);
SparseMatrix expand_operator(const std::vector<int>& target_qubits, int nqubits, const SparseMatrix& op);
DenseMatrix kraus_superoperator(const std::vector<SparseMatrix>& kraus_operators);
void apply_superoperator(DenseMatrix& rho, const DenseMatrix& superoperator, int qubit, int nqubits);
void apply_kraus_channel(DenseMatrix& rho, const std::vector<SparseMatrix>& kraus_operators, int qubit, int nqubits);
void normalize_state(DenseMatrix& state, bool is_statevector, bool monte_carlo);
void normalize_state(SparseMatrix& state);
void normalize_state(SparseMatrixCol& state);

// GCOV_EXCL_BR_STOP
