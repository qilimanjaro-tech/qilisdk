// Copyright 2026 Qilimanjaro Quantum Tech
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

#include <functional>
#include <map>
#include <vector>

#include "../../../libs/eigen.h"
#include "../config/qilisim_config.h"
#include "../noise/noise_model.h"
#include "gate.h"

// GCOV_EXCL_BR_START

bool has_conditioned_gates(const std::vector<Gate>& gates);

class ClassicalMemory {
    /*
    The quantum state together with the classical bits that the classically conditioned gates of a circuit read.

    Only the bits that some condition reads are kept, as a key with one bit each. Simulated exactly, the state is split
    into one unnormalized branch per value of the key, whose traces add up to one. Simulated with Monte Carlo, the state
    is a batch of trajectories, each of which holds its own key.
    */
   private:
    int n_qubits;
    bool trajectories;
    // The position in the key of each classical bit, or -1 for those that no condition reads
    std::vector<int> key_positions;
    // For each gate, the key bits and the values of them that its condition needs
    std::vector<std::pair<unsigned long long, unsigned long long>> conditions;
    // For each key bit, the index of the last gate that reads it
    std::vector<int> last_reads;
    // For each gate, the key bits that are no longer read after it
    std::vector<unsigned long long> forget_after;
    int max_live_bits = 0;
    // The branches of the exact simulation, keyed by the value of the tracked bits
    std::map<unsigned long long, DenseMatrix> branches;
    // The trajectories of the Monte Carlo simulation, and the key of each of them
    DenseMatrix batch;
    std::vector<unsigned long long> keys;
    // Scratch space for the sum of the branches
    DenseMatrix combined;

   public:
    ClassicalMemory(const std::vector<Gate>& gates, int n_qubits);
    int get_max_live_bits() const { return max_live_bits; }
    void start(DenseMatrix&& state, bool state_is_trajectories);
    const DenseMatrix& state();
    DenseMatrix release();
    void apply(int gate_index, const std::function<void(DenseMatrix&)>& apply_gate);
    void measure(const std::vector<Gate>& gates, int first, int count, const std::vector<bool>& qubits_to_collapse, const NoiseModelCpp& noise_model_cpp, const QiliSimConfig& config);
    void normalize(bool is_statevector);
};

// GCOV_EXCL_BR_STOP
