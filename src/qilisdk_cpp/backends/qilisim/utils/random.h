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

#include <cstddef>
#include <map>
#include <string>
#include <tuple>
#include <vector>
#include "../../../libs/eigen.h"
#include "../representations/matrix_free_hamiltonian.h"

// GCOV_EXCL_BR_START

std::map<std::string, int> sample_from_probabilities(const std::vector<std::tuple<int, double>>& prob_entries, int n_qubits, int n_shots, int seed);
// Exported because QTensorCpp::sample calls it from the qtensor module, which on Windows is a separate DLL
QILISIM_EXPORT std::map<std::string, int> sample_from_probabilities(double* probabilities, std::size_t size, int n_qubits, int n_shots, int seed);
SparseMatrix sample_from_density_matrix(const SparseMatrix& rho, int n_trajectories, int seed, double atol = 1e-12);
DenseMatrix sample_from_density_matrix(const DenseMatrix& rho, int n_trajectories, int seed, double atol = 1e-12);
SparseMatrix replicate_state_vector(const SparseMatrix& state_vector, int n_trajectories);
SparseMatrix trajectories_to_density_matrix(const SparseMatrix& trajectories);
DenseMatrix trajectories_to_density_matrix(const DenseMatrix& trajectories);
SparseMatrix get_vector_from_density_matrix(const SparseMatrix& rho_t, double atol = 1e-12);
DenseMatrix get_vector_from_density_matrix(const DenseMatrix& rho_t, double atol = 1e-12);
DenseMatrix collapse_trajectories(const DenseMatrix& trajectories, unsigned long long measured_mask, int seed, std::vector<unsigned long long>* outcomes = nullptr);
DenseMatrix reset_trajectories(const DenseMatrix& trajectories, unsigned long long reset_mask, int seed);

// GCOV_EXCL_BR_STOP
