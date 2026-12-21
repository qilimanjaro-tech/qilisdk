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

#include "classical_memory.h"

#include <algorithm>
#include <random>
#include <string>

#include "../../../libs/pybind.h"
#include "../utils/matrix_utils.h"
#include "../utils/random.h"
#include "sampling.h"

// GCOV_EXCL_BR_START

namespace {

// Branches whose probability is below this fraction of the branch they split from are dropped
constexpr double kNegligibleBranch = 1e-14;

// The most classical bits that conditions can read, one per bit of a key
constexpr int kMaxKeyBits = 64;

void add_branch(std::map<unsigned long long, DenseMatrix>& branches, unsigned long long key, DenseMatrix&& branch) {
    /*
    Add a branch to a set of branches, summing it with any branch that already has the same key.

    Args:
        branches (std::map<unsigned long long, DenseMatrix>&): The branches, keyed by the value of the tracked bits.
        key (unsigned long long): The key of the new branch.
        branch (DenseMatrix&&): The unnormalized density matrix of the new branch.
    */
    auto existing = branches.find(key);
    if (existing == branches.end()) {
        branches.emplace(key, std::move(branch));
    } else {
        existing->second += branch;
    }
}

}  // namespace

bool has_conditioned_gates(const std::vector<Gate>& gates) {
    /*
    Whether any gate of a circuit is classically conditioned.

    Args:
        gates (std::vector<Gate>&): The gates of the circuit.

    Returns:
        bool: True if some gate is only applied depending on the value of classical bits.
    */
    return std::any_of(gates.begin(), gates.end(), [](const Gate& gate) { return gate.is_conditioned(); });
}

ClassicalMemory::ClassicalMemory(const std::vector<Gate>& gates, int n_qubits_) : n_qubits(n_qubits_), trajectories(false) {
    /*
    Work out which classical bits the conditions of a circuit read, and when each of them is no longer needed.

    Args:
        gates (std::vector<Gate>&): The gates of the circuit, in the order they are applied.
        n_qubits (int): The number of qubits in the circuit.

    Raises:
        py::value_error: If a condition reads a bit last written by a measurement that does not collapse the state,
            or the conditions read more than 64 different bits.
    */

    // Give a key position to every bit that a condition reads, checking that it holds a single outcome
    int n_bits = 0;
    for (const auto& gate : gates) {
        for (int bit : gate.get_classical_bits()) {
            n_bits = std::max(n_bits, bit + 1);
        }
    }
    key_positions.assign(n_bits, -1);
    std::vector<bool> holds_outcome(n_bits, true);
    int n_keys = 0;
    for (const auto& gate : gates) {
        if (gate.get_name() == "M") {
            for (int bit : gate.get_classical_bits()) {
                holds_outcome[bit] = gate.get_collapse();
            }
            continue;
        }
        for (int bit : gate.get_classical_bits()) {
            if (!holds_outcome[bit]) {
                throw py::value_error("The gate " + gate.get_name() + " is conditioned on a classical bit that was last written by a measurement with collapse=False. Such a measurement leaves the state as it was, so the outcome it records can't be acted on.");
            }
            if (key_positions[bit] < 0) {
                key_positions[bit] = n_keys++;
            }
        }
    }
    if (n_keys > kMaxKeyBits) {
        throw py::value_error("Classically conditioned gates can read at most " + std::to_string(kMaxKeyBits) + " different classical bits, but these read " + std::to_string(n_keys) + ".");
    }

    // Translate each condition into the key bits it reads and the values they must hold
    const int n_gates = static_cast<int>(gates.size());
    conditions.assign(n_gates, {0ULL, 0ULL});
    last_reads.assign(n_keys, -1);
    for (int i = 0; i < n_gates; ++i) {
        if (!gates[i].is_conditioned()) {
            continue;
        }
        const std::vector<int>& bits = gates[i].get_classical_bits();
        const int n_condition_bits = static_cast<int>(bits.size());
        for (int j = 0; j < n_condition_bits; ++j) {
            const int position = key_positions[bits[j]];
            const unsigned long long expected = (gates[i].get_condition_value() >> (n_condition_bits - 1 - j)) & 1ULL;
            conditions[i].first |= 1ULL << position;
            conditions[i].second |= expected << position;
            last_reads[position] = i;
        }
    }

    // A bit is forgotten after its last read, and only needs a branch from the first outcome stored in it until then
    forget_after.assign(n_gates, 0ULL);
    std::vector<int> first_writes(n_keys, n_gates);
    for (int i = 0; i < n_gates; ++i) {
        if (gates[i].get_name() != "M" || !gates[i].get_collapse()) {
            continue;
        }
        for (int bit : gates[i].get_classical_bits()) {
            const int position = key_positions[bit];
            if (position >= 0 && i < last_reads[position]) {
                first_writes[position] = std::min(first_writes[position], i);
            }
        }
    }
    for (int position = 0; position < n_keys; ++position) {
        forget_after[last_reads[position]] |= 1ULL << position;
    }
    for (int i = 0; i < n_gates; ++i) {
        int live = 0;
        for (int position = 0; position < n_keys; ++position) {
            live += (first_writes[position] <= i && i < last_reads[position]) ? 1 : 0;
        }
        max_live_bits = std::max(max_live_bits, live);
    }
}

void ClassicalMemory::start(DenseMatrix&& state, bool state_is_trajectories) {
    /*
    Take over the state at the start of the circuit, when every classical bit holds 0.

    Args:
        state (DenseMatrix&&): The initial state vector or density matrix, or a batch of trajectories.
        state_is_trajectories (bool): Whether the state is a batch of Monte Carlo trajectories, one per column.
    */
    trajectories = state_is_trajectories;
    branches.clear();
    if (trajectories) {
        batch = std::move(state);
        keys.assign(batch.cols(), 0ULL);
    } else {
        branches.emplace(0ULL, std::move(state));
    }
}

const DenseMatrix& ClassicalMemory::state() {
    /*
    The current state, regardless of the classical bits.

    Returns:
        const DenseMatrix&: The trajectories, or the sum of the branches.
    */
    if (trajectories) {
        return batch;
    }
    if (branches.size() == 1) {
        return branches.begin()->second;
    }
    combined = DenseMatrix::Zero(branches.begin()->second.rows(), branches.begin()->second.cols());
    for (const auto& [key, branch] : branches) {
        combined += branch;
    }
    return combined;
}

DenseMatrix ClassicalMemory::release() {
    /*
    Give back the state at the end of the circuit, regardless of the classical bits.

    Returns:
        DenseMatrix: The trajectories, or the sum of the branches.
    */
    if (trajectories) {
        return std::move(batch);
    }
    // Every bit is forgotten after its last read, which leaves a single branch
    return std::move(branches.begin()->second);
}

void ClassicalMemory::apply(int gate_index, const std::function<void(DenseMatrix&)>& apply_gate) {
    /*
    Apply a gate to the part of the state where its condition holds, which is all of it for a gate without one.

    Args:
        gate_index (int): The index of the gate in the circuit this memory was built for.
        apply_gate (std::function<void(DenseMatrix&)>): Applies the gate to a state vector, density matrix or batch of
            trajectories.
    */
    const auto [mask, value] = conditions[gate_index];

    // Only the trajectories whose bits hold the value of the condition
    if (trajectories) {
        std::vector<long> selected;
        for (long column = 0; column < static_cast<long>(keys.size()); ++column) {
            if ((keys[column] & mask) == value) {
                selected.push_back(column);
            }
        }
        if (selected.size() == keys.size()) {
            apply_gate(batch);
        } else if (!selected.empty()) {
            DenseMatrix part(batch.rows(), static_cast<long>(selected.size()));
            for (long j = 0; j < static_cast<long>(selected.size()); ++j) {
                part.col(j) = batch.col(selected[j]);
            }
            apply_gate(part);
            for (long j = 0; j < static_cast<long>(selected.size()); ++j) {
                batch.col(selected[j]) = part.col(j);
            }
        }
        return;
    }

    // Only the branches whose bits hold the value of the condition
    for (auto& [key, branch] : branches) {
        if ((key & mask) == value) {
            apply_gate(branch);
        }
    }

    // Merge the branches that only differ in bits that are no longer read
    const unsigned long long forget = forget_after[gate_index];
    if (forget != 0ULL && branches.size() > 1) {
        std::map<unsigned long long, DenseMatrix> merged;
        for (auto& [key, branch] : branches) {
            add_branch(merged, key & ~forget, std::move(branch));
        }
        branches = std::move(merged);
    }
}

void ClassicalMemory::measure(const std::vector<Gate>& gates, int first, int count, const std::vector<bool>& qubits_to_collapse, const NoiseModelCpp& noise_model_cpp, const QiliSimConfig& config) {
    /*
    Collapse the state after a block of mid-circuit measurements, and store the outcomes that conditions read.

    Each recorded outcome is flipped with the probability of the readout error of its qubit, while the state collapses
    onto the true outcome.

    Args:
        gates (std::vector<Gate>&): The gates of the circuit this memory was built for.
        first (int): The index of the first measurement of the block.
        count (int): The number of measurements in the block.
        qubits_to_collapse (std::vector<bool>&): Which qubits a measurement of the block collapses.
        noise_model_cpp (NoiseModelCpp&): The noise model, for the readout error of each qubit.
        config (QiliSimConfig&): The simulation configuration, for the random seeds.
    */

    // The key bits that are written and read later, with the qubit whose outcome each one stores
    std::vector<std::pair<int, int>> writes;
    for (int j = first; j < first + count; ++j) {
        if (!gates[j].get_collapse()) {
            continue;
        }
        const std::vector<int> targets = gates[j].get_target_qubits();
        const std::vector<int>& bits = gates[j].get_classical_bits();
        for (std::size_t t = 0; t < targets.size() && t < bits.size(); ++t) {
            const int position = key_positions[bits[t]];
            if (position >= 0 && j < last_reads[position]) {
                writes.emplace_back(targets[t], position);
            }
        }
    }
    unsigned long long write_mask = 0ULL;
    for (const auto& write : writes) {
        write_mask |= 1ULL << write.second;
    }

    // Each trajectory collapses onto one outcome, which its bits then store
    if (trajectories) {
        std::vector<unsigned long long> outcomes;
        batch = collapse_trajectories(batch, measured_qubit_mask(qubits_to_collapse), config.next_seed(), &outcomes);
        std::mt19937_64 generator(static_cast<unsigned long long>(config.next_seed()));
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        for (std::size_t column = 0; column < keys.size(); ++column) {
            for (const auto& [qubit, position] : writes) {
                unsigned long long outcome = (outcomes[column] >> (n_qubits - 1 - qubit)) & 1ULL;
                const auto [p01, p10] = noise_model_cpp.get_relevant_readout_error(qubit);
                if (uniform(generator) < (outcome == 1ULL ? p10 : p01)) {
                    outcome ^= 1ULL;
                }
                keys[column] = (keys[column] & ~(1ULL << position)) | (outcome << position);
            }
        }
        return;
    }

    // The distinct qubits whose outcomes are stored
    std::vector<int> written_qubits;
    for (const auto& write : writes) {
        written_qubits.push_back(write.first);
    }
    std::sort(written_qubits.begin(), written_qubits.end());
    written_qubits.erase(std::unique(written_qubits.begin(), written_qubits.end()), written_qubits.end());
    unsigned long long qubit_mask = 0ULL;
    for (int qubit : written_qubits) {
        qubit_mask |= 1ULL << (n_qubits - 1 - qubit);
    }

    // Split each branch by the outcome of the qubits whose outcomes are stored
    std::map<unsigned long long, DenseMatrix> next;
    for (auto& [key, branch] : branches) {
        DenseMatrix rho = collapse_state(branch, qubits_to_collapse);
        if (writes.empty()) {
            add_branch(next, key, std::move(rho));
            continue;
        }
        const double branch_probability = rho.trace().real();
        for (unsigned long long outcome = 0; outcome < (1ULL << written_qubits.size()); ++outcome) {
            // The part of the branch with this outcome, which is block diagonal after the collapse
            unsigned long long pattern = 0ULL;
            for (std::size_t w = 0; w < written_qubits.size(); ++w) {
                pattern |= ((outcome >> w) & 1ULL) << (n_qubits - 1 - written_qubits[w]);
            }
            DenseMatrix part = rho;
            for (long i = 0; i < part.rows(); ++i) {
                if ((static_cast<unsigned long long>(i) & qubit_mask) != pattern) {
                    part.row(i).setZero();
                    part.col(i).setZero();
                }
            }
            const double probability = part.trace().real();
            if (probability < kNegligibleBranch * branch_probability) {
                continue;
            }

            // Store the outcome in each bit, or the wrong one if its readout fails
            for (unsigned long long flips = 0; flips < (1ULL << writes.size()); ++flips) {
                double weight = 1.0;
                unsigned long long new_key = key & ~write_mask;
                for (std::size_t w = 0; w < writes.size(); ++w) {
                    const auto [qubit, position] = writes[w];
                    const std::size_t index = std::lower_bound(written_qubits.begin(), written_qubits.end(), qubit) - written_qubits.begin();
                    const unsigned long long measured = (outcome >> index) & 1ULL;
                    const auto [p01, p10] = noise_model_cpp.get_relevant_readout_error(qubit);
                    const double p_flip = measured == 1ULL ? p10 : p01;
                    const unsigned long long flipped = (flips >> w) & 1ULL;
                    weight *= flipped == 1ULL ? p_flip : 1.0 - p_flip;
                    new_key = (new_key & ~(1ULL << position)) | ((measured ^ flipped) << position);
                }
                if (weight > 0.0) {
                    add_branch(next, new_key, static_cast<Real>(weight) * part);
                }
            }
        }
    }
    branches = std::move(next);
}

void ClassicalMemory::normalize(bool is_statevector) {
    /*
    Normalize the state, keeping the relative weights of the branches.

    Args:
        is_statevector (bool): Whether the single branch of an exact simulation is a state vector.
    */
    if (trajectories) {
        normalize_state(batch, false, true);
        return;
    }
    if (branches.size() == 1) {
        normalize_state(branches.begin()->second, is_statevector, false);
        return;
    }
    double total = 0.0;
    for (const auto& [key, branch] : branches) {
        total += branch.trace().real();
    }
    check_valid_divisor(total);
    for (auto& [key, branch] : branches) {
        branch /= static_cast<Real>(total);
    }
}

// GCOV_EXCL_BR_STOP
