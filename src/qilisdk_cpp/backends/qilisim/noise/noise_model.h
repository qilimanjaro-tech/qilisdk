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

#include <deque>
#include <map>
#include <tuple>
#include <utility>
#include <vector>
#include "../../../libs/eigen.h"

// GCOV_EXCL_BR_START

class NoiseModelCpp {
   private:
    bool has_something = false;
    bool has_time_dependent_jumps = false;

    std::vector<SparseMatrix> cached_jump_operators;
    // Per-step sqrt(rate(t)) multiplier for each jump operator, aligned by index with
    // cached_jump_operators. An empty inner vector means the operator already has its (constant)
    // rate folded in and must not be re-scaled per step.
    std::vector<std::vector<double>> cached_jump_rate_series;
    std::vector<std::vector<SparseMatrix>> cached_kraus_operators_global;
    std::map<int, std::vector<std::vector<SparseMatrix>>> cached_kraus_operators_per_qubit;
    std::map<std::string, std::vector<std::vector<SparseMatrix>>> cached_kraus_operators_per_gate;
    std::map<std::pair<std::string, int>, std::vector<std::vector<SparseMatrix>>> cached_kraus_operators_per_gate_qubit;

    // Kraus operator sets expanded onto the full register, keyed by the source set, the qubit it is
    // applied to and the register size, so each set is only expanded once per qubit. Keys point into
    // the containers above, so this is cleared whenever a Kraus operator set is added.
    std::map<std::tuple<const std::vector<SparseMatrix>*, int, int>, std::vector<SparseMatrix>> cached_expanded_kraus_operators;
    // Expanded sets that did not fit in the cache, kept only until the next lookup. A deque, so
    // pointers to its elements stay valid as more are added.
    std::deque<std::vector<SparseMatrix>> uncached_expanded_kraus_operators;

    std::pair<double, double> readout_error_global = {0.0, 0.0};
    std::map<int, std::pair<double, double>> readout_error_per_qubit;

    void append_local_sets(std::vector<std::pair<int, const std::vector<SparseMatrix>*>>& out, const std::vector<std::vector<SparseMatrix>>& sets, const std::vector<int>& qubits, int nqubits, bool allow_full_register) const;

   public:
    bool is_empty() const;

    void add_jump_operator(const SparseMatrix& L);
    void add_jump_operator(const SparseMatrix& base, const std::vector<double>& sqrt_rate_series);
    void add_kraus_operators_global(const std::vector<SparseMatrix>& Ks);
    void add_kraus_operators_per_qubit(int qubit, const std::vector<SparseMatrix>& Ks);
    void add_kraus_operators_per_gate(const std::string& gate_name, const std::vector<SparseMatrix>& Ks);
    void add_kraus_operators_per_gate_qubit(const std::string& gate_name, int qubit, const std::vector<SparseMatrix>& Ks);
    void add_readout_error_global(double p01, double p10);
    void add_readout_error_per_qubit(int qubit, double p01, double p10);
    void extend_register(int n_extra_qubits);

    const std::vector<SparseMatrix>& get_jump_operators() const;
    const std::vector<std::vector<double>>& get_jump_rate_series() const;
    bool has_time_dependent_rates() const;
    const std::vector<std::vector<SparseMatrix>>& get_kraus_operators_global() const;
    const std::map<int, std::vector<std::vector<SparseMatrix>>>& get_kraus_operators_per_qubit() const;
    const std::map<std::string, std::vector<std::vector<SparseMatrix>>>& get_kraus_operators_per_gate() const;
    const std::map<std::pair<std::string, int>, std::vector<std::vector<SparseMatrix>>>& get_kraus_operators_per_gate_qubit() const;
    std::pair<double, double> get_relevant_readout_error(int qubit) const;
    std::vector<std::pair<int, const std::vector<SparseMatrix>*>> get_relevant_local_kraus_operators(const std::string& gate_name, int num_controls, const std::vector<int>& gate_qubits, int nqubits) const;
    std::vector<const std::vector<SparseMatrix>*> get_relevant_kraus_operators(const std::string& gate_name, int num_controls, const std::vector<int>& gate_qubits, int nqubits, int max_cache_size);
    static std::string make_gate_key(const std::string& base_name, int num_controls);
};

// GCOV_EXCL_BR_STOP