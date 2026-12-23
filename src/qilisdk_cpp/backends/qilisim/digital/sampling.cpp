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

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>

#include "../../../libs/logging.h"
#include "../../../libs/pybind.h"
#include "../digital/circuit_optimizations.h"
#include "../noise/monte_carlo.h"
#include "../noise/noise_model.h"
#include "../utils/matrix_utils.h"
#include "../utils/parsers.h"
#include "../utils/random.h"
#include "classical_memory.h"
#include "sampling.h"

#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__linux__) || defined(__APPLE__)
#include <unistd.h>
#endif

// GCOV_EXCL_BR_START

#pragma GCC visibility push(default)

DenseMatrix collapse_state(const DenseMatrix& state, const std::vector<bool>& qubits_measured) {
    /*
    Collapse the state based on the measurement result.

    Args:
        state (DenseMatrix&): the state to be collapsed, either as a statevector or density matrix.
        qubits_measured (std::vector<bool>): which qubits were measured.

    Returns:
        DenseMatrix: the collapsed state as a density matrix
    */

    // Determine if we are working with a statevector or density matrix
    bool is_statevector = (state.cols() == 1);

    // If it's a statevector, convert to density matrix
    DenseMatrix density_matrix;
    if (is_statevector) {
        density_matrix = state * state.adjoint();
    } else {
        density_matrix = state;
    }

    // For each measured qubit, apply the non-selective measurement: rho -> P0 * rho * P0 + P1 * rho * P1
    long dim = density_matrix.rows();
    int nqubits = static_cast<int>(std::ceil(std::log2(dim)));
    for (int qubit = 0; qubit < int(qubits_measured.size()); ++qubit) {
        if (!qubits_measured[qubit]) {
            continue;
        }
        long mask = 1L << (nqubits - 1 - qubit);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (long j = 0; j < dim; ++j) {
            long opposite_start = (j & mask) ? 0 : mask;
            for (long base = 0; base < dim; base += 2 * mask) {
                density_matrix.col(j).segment(base + opposite_start, mask).setZero();
            }
        }
    }

    return density_matrix;
}

unsigned long long measured_qubit_mask(const std::vector<bool>& qubits_measured) {
    /*
    Build the bitmask of the state-index bits belonging to a set of qubits.

    Args:
        qubits_measured (std::vector<bool>): Which qubits are in the set, indexed by qubit.

    Returns:
        unsigned long long: The mask of the corresponding state-index bits.
    */
    const int nqubits = static_cast<int>(qubits_measured.size());
    unsigned long long mask = 0ULL;
    for (int q = 0; q < nqubits; ++q) {
        if (qubits_measured[q]) {
            mask |= 1ULL << (nqubits - 1 - q);
        }
    }
    return mask;
}

bool has_resets(const std::vector<Gate>& gates) {
    /*
    Whether any gate of a circuit is a reset.

    Args:
        gates (std::vector<Gate>&): The gates of the circuit.

    Returns:
        bool: True if some gate returns its qubits to |0>.
    */
    return std::any_of(gates.begin(), gates.end(), [](const Gate& gate) { return gate.get_name() == "Reset"; });
}

unsigned long long target_qubit_mask(const Gate& gate, int n_qubits) {
    /*
    Build the bitmask of the state-index bits belonging to the target qubits of a gate.

    Args:
        gate (Gate&): The gate.
        n_qubits (int): The number of qubits of the state.

    Returns:
        unsigned long long: The mask of the corresponding state-index bits.
    */
    unsigned long long mask = 0ULL;
    for (int target : gate.get_target_qubits()) {
        mask |= 1ULL << (n_qubits - 1 - target);
    }
    return mask;
}

DenseMatrix reset_state(const DenseMatrix& state, unsigned long long reset_mask) {
    /*
    Trace out a set of qubits and put them back in |0>, which leaves the other qubits as they were.

    Args:
        state (DenseMatrix&): The state, either as a statevector or density matrix.
        reset_mask (unsigned long long): Mask of the state-index bits belonging to the qubits being reset.

    Returns:
        DenseMatrix: The resulting density matrix.
    */
    const bool is_statevector = (state.cols() == 1);
    const long dim = state.rows();
    DenseMatrix result = DenseMatrix::Zero(dim, dim);
#if defined(_OPENMP)
#pragma omp parallel for schedule(guided)
#endif
    for (long col = 0; col < dim; ++col) {
        if ((static_cast<unsigned long long>(col) & reset_mask) != 0ULL) {
            continue;
        }
        // Sum the blocks in which the reset qubits hold the same outcome on both sides, for each outcome
        unsigned long long outcome = 0ULL;
        do {
            const long source_col = col | static_cast<long>(outcome);
            for (long row = 0; row < dim; ++row) {
                if ((static_cast<unsigned long long>(row) & reset_mask) != 0ULL) {
                    continue;
                }
                const long source_row = row | static_cast<long>(outcome);
                result(row, col) += is_statevector ? state(source_row, 0) * std::conj(state(source_col, 0)) : state(source_row, source_col);
            }
            outcome = (outcome - reset_mask) & reset_mask;
        } while (outcome != 0ULL);
    }
    return result;
}

static bool has_mid_circuit_collapse(const std::vector<Gate>& gates) {
    /*
    Whether a collapsing measurement is followed by a gate that is not a measurement.

    Args:
        gates (std::vector<Gate>&): The gates of the circuit.

    Returns:
        bool: True if some collapsing measurement comes before the final block of measurements.
    */
    const auto is_measurement = [](const Gate& gate) { return gate.get_name() == "M"; };
    const auto final_block = std::find_if_not(gates.rbegin(), gates.rend(), is_measurement).base();
    return std::any_of(gates.begin(), final_block, [&](const Gate& gate) { return is_measurement(gate) && gate.get_collapse(); });
}

static void check_density_matrix_fits(int n_qubits, int branch_bits) {
    /*
    Check that a density matrix is not larger than the memory of the machine. Such an allocation may only fail once
    the memory is used, which gets the whole process killed rather than raising an error.

    Args:
        n_qubits (int): The number of qubits in the circuit.
        branch_bits (int): How many classical bits can split the state into separate density matrices at once.

    Raises:
        std::runtime_error: If the density matrices are too large.
    */
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    const double bytes_per_gib = 1024.0 * 1024.0 * 1024.0;
    const double available = double(sysconf(_SC_PHYS_PAGES)) * double(sysconf(_SC_PAGESIZE)) / bytes_per_gib;
    const double required = double(sizeof(DenseMatrix::Scalar)) * std::pow(4.0, n_qubits) * std::pow(2.0, branch_bits) / bytes_per_gib;
    if (available > 0.0 && required > available) {
        const std::string branches = branch_bits > 0 ? " and one per value of the " + std::to_string(branch_bits) + " classical bits that conditions read" : "";
        throw std::runtime_error("A reset, or a mid-circuit measurement that collapses the state, needs a density matrix" + branches + ", which for " + std::to_string(n_qubits) + " qubits takes " + std::to_string(std::llround(required)) + " GiB, more than the memory of this machine. Set a MonteCarloConfig in the ExecutionConfig to sample the outcomes with state vectors instead, or use M(..., collapse=False) for measurements that can leave the state as it is.");
    }
#endif
}

static int group_measurements(const std::vector<Gate>& gates, int start, std::vector<bool>& qubits_to_measure, std::vector<bool>* qubits_to_collapse = nullptr) {
    /*
    Group the run of adjacent measurement gates starting at a given index, so they can be done all at once.

    Args:
        gates (std::vector<Gate>&): The gates of the circuit.
        start (int): The index of the first measurement gate in the run.
        qubits_to_measure (std::vector<bool>&): Set to true for every qubit measured in the run.
        qubits_to_collapse (std::vector<bool>*): If given, set to true for every qubit measured by a collapsing measurement in the run.

    Returns:
        int: The number of adjacent measurement gates in the run.
    */
    int num_measurements = 0;
    for (int j = start; j < int(gates.size()) && gates[j].get_name() == "M"; ++j) {
        for (int target : gates[j].get_target_qubits()) {
            qubits_to_measure[target] = true;
            if (qubits_to_collapse != nullptr && gates[j].get_collapse()) {
                (*qubits_to_collapse)[target] = true;
            }
        }
        num_measurements++;
    }
    return num_measurements;
}

void sampling(const std::vector<Gate>& gates, int n_qubits, NoiseModelCpp& noise_model_cpp, DenseMatrix& state, std::vector<py::object>& intermediate_results, const QiliSimConfig& config, const py::object& readout, bool* output_is_trajectories, bool input_is_trajectories) {
    /*
    Execute a sampling functional using a simple statevector simulator.

    Args:
        gates (std::vector<Gate>&): The list of gates in the circuit.
        n_qubits (int): The number of qubits in the circuit.
        n_shots (int): The number of shots to sample.
        noise_model_cpp (NoiseModelCpp&): The noise model to apply during simulation.
        state (DenseMatrix&): On entry the initial state, on exit the final state after applying all gates (statevector or density matrix).
        intermediate_results (std::vector<py::object>&): A vector to store the intermediate results after each measurement.
        config (QiliSimConfig): The simulation configuration.
        readout (py::object): A list with readout information to determine when and what to measure.
        output_is_trajectories (bool*): Optional output parameter. If given, a Monte Carlo ensemble is
            returned as a batch of state vector columns instead of being averaged into a density
            matrix, and the flag is set to true when that is what `state` holds.
        input_is_trajectories (bool): Whether `state` is a batch of Monte Carlo trajectories (one state
            vector per column) rather than a state vector or density matrix.

    Raises:
        py::value_error: If functional is not a Sampling instance.
        py::value_error: If n_qubits is non-positive.
        py::value_error: If shots is non-positive.
    */

    // Set the number of threads
#if defined(_OPENMP)
    omp_set_num_threads(config.get_num_threads());
    Eigen::setNbThreads(config.get_num_threads());
#endif

    long dim = 1L << n_qubits;
    bool is_statevector = !input_is_trajectories && state.cols() == 1 && state.rows() == dim;
    bool initially_was_statevector = is_statevector;
    qilisdk::log_debug("[Sampling, C++] Preparing initial state for " + std::to_string(n_qubits) + " qubits (" + (is_statevector ? "statevector" : "density matrix") + ")");

    // If it's a density matrix, check if it's pure
    if (!is_statevector && !input_is_trajectories) {
        DenseMatrix state_squared = state.adjoint().cwiseProduct(state);
        double trace_squared = state_squared.trace().real();
        if (std::abs(trace_squared - 1.0) < config.get_atol()) {
            state = get_vector_from_density_matrix(state);
            is_statevector = true;
        }
    }

    // Check if we have noise
    bool has_noise = !noise_model_cpp.is_empty();

    // Whether we should do monte-carlo sampling, which is only useful if the state is or becomes mixed
    const bool becomes_mixed = has_mid_circuit_collapse(gates) || has_resets(gates);
    bool monte_carlo = input_is_trajectories || (config.get_monte_carlo() && (!is_statevector || has_noise || becomes_mixed));

    // If we have noise but start with a statevector, convert to density matrix
    if (has_noise && is_statevector && !monte_carlo) {
        qilisdk::log_debug("[Sampling, C++] Noise model present, promoting statevector to density matrix");
        state = state * state.adjoint();
        is_statevector = false;
    }

    // Build the trajectory ensemble
    if (monte_carlo && !input_is_trajectories) {
        qilisdk::log_debug("[Sampling, C++] Monte-Carlo sampling with " + std::to_string(config.get_num_monte_carlo_trajectories()) + " trajectories");
        if (is_statevector) {
            state = state.replicate(1, config.get_num_monte_carlo_trajectories()).eval();
        } else {
            state = sample_from_density_matrix(state, config.get_num_monte_carlo_trajectories(), config.next_seed());
        }
        is_statevector = false;
    }

    // Object for handling the seeds of each trajectory, only drawing a seed when noise is unravelled
    bool use_kraus_unraveling = monte_carlo && has_noise;
    TrajectoryUnraveling unraveling(use_kraus_unraveling ? config.next_seed() : 0);

    // Whether the columns of `state` are currently Monte Carlo trajectories
    bool state_is_trajectories = monte_carlo;
    bool keep_trajectories = (output_is_trajectories != nullptr);
    if (keep_trajectories) {
        *output_is_trajectories = false;
    }

    // Combine single-qubit gates for speed if not using noise models
    std::vector<Gate> optimized_gates = gates;
    if (!has_noise && config.get_combine_single_qubit_gates()) {
        optimized_gates = combine_single_qubit_gates(optimized_gates);
        qilisdk::log_debug("[Sampling, C++] Combined single-qubit gates: " + std::to_string(gates.size()) + " -> " + std::to_string(optimized_gates.size()) + " gates");
    }

    // Conditioned gates need the classical bits measured so far, which then hold the state
    const bool track_bits = has_conditioned_gates(optimized_gates);
    ClassicalMemory memory(optimized_gates, n_qubits);

    // Fail early if collapsing the statevector, or splitting it by the classical bits, can't possibly work
    if (!monte_carlo && ((is_statevector && becomes_mixed) || memory.get_max_live_bits() > 0)) {
        check_density_matrix_fits(n_qubits, memory.get_max_live_bits());
    }
    if (track_bits) {
        memory.start(std::move(state), state_is_trajectories);
    }

    // Determine the start/end use of each gate
    std::map<std::string, std::pair<int, int>> gate_first_last_use;
    for (int i = 0; i < int(optimized_gates.size()); ++i) {
        std::string gate_id = optimized_gates[i].get_id();
        if (gate_first_last_use.find(gate_id) == gate_first_last_use.end()) {
            gate_first_last_use[gate_id] = std::make_pair(i, i);
        } else {
            gate_first_last_use[gate_id].second = i;
        }
    }

    // Pre-cache up to the limit (in parallel)
    int initial_cache_size = std::min(int(optimized_gates.size()), config.get_max_cache_size());
    qilisdk::log_debug("[Sampling, C++] Pre-caching " + std::to_string(initial_cache_size) + " of " + std::to_string(optimized_gates.size()) + " gate matrices");
    std::vector<std::pair<std::string, SparseMatrix>> precomputed_gates(initial_cache_size);
#if defined(_OPENMP)
    Eigen::setNbThreads(1);
    omp_set_num_threads(config.get_num_threads());
#pragma omp parallel for
#endif
    for (int i = 0; i < initial_cache_size; ++i) {
        const auto& gate = optimized_gates[i];
        std::string gate_id = gate.get_id();
        SparseMatrix gate_matrix = gate.get_full_matrix(n_qubits);
        precomputed_gates[i] = std::make_pair(gate_id, gate_matrix);
    }
#if defined(_OPENMP)
    Eigen::setNbThreads(config.get_num_threads());
    omp_set_num_threads(config.get_num_threads());
#endif

    // Convert pre-cached gates to a map for easier access (in serial)
    std::map<std::string, SparseMatrix> gate_cache;
    for (int i = 0; i < initial_cache_size; ++i) {
        const auto& pair = precomputed_gates[i];
        gate_cache[pair.first] = pair.second;
        precomputed_gates[i] = std::make_pair("", SparseMatrix());
    }

    // Apply each gate (caching as needed)
    SparseMatrix gate_matrix;
    std::string gate_id = "";
    int gate_count = 0;
    bool gate_is_new = false;
    for (int i = 0; i < int(optimized_gates.size()); ++i) {
        const auto& gate = optimized_gates[i];

        // Let Ctrl-C interrupt the circuit between gates
        check_signals();

        // If it's a measurement
        if (gate.get_name() == "M") {
            // Check for adjacent measurements and if we have any, do them all at once
            std::vector<bool> qubits_to_measure_after_gate(n_qubits, false);
            std::vector<bool> qubits_to_collapse(n_qubits, false);
            int num_measurements = group_measurements(optimized_gates, i, qubits_to_measure_after_gate, &qubits_to_collapse);
            bool are_final_measurements = (i + num_measurements == int(optimized_gates.size()));

            qilisdk::log_trace("[Sampling, C++] Measuring " + std::to_string(num_measurements) + " qubits at gate index " + std::to_string(i));

            // Construct the result
            if (!are_final_measurements) {
                py::object result = construct_result_object(track_bits ? memory.state() : state, readout, noise_model_cpp, n_qubits, config, qubits_to_measure_after_gate, state_is_trajectories);
                intermediate_results.push_back(result);

                // Collapse the qubits whose measurements ask for it, storing the outcomes that conditions read
                if (std::find(qubits_to_collapse.begin(), qubits_to_collapse.end(), true) != qubits_to_collapse.end()) {
                    if (track_bits) {
                        memory.measure(optimized_gates, i, num_measurements, qubits_to_collapse, noise_model_cpp, config);
                        is_statevector = false;
                    } else if (state_is_trajectories) {
                        state = collapse_trajectories(state, measured_qubit_mask(qubits_to_collapse), config.next_seed());
                    } else {
                        state = collapse_state(state, qubits_to_collapse);
                        is_statevector = false;
                    }
                }
            }

            // Skip the next measurements since we did them all at once
            i += (num_measurements - 1);
            continue;
        }

        // Get the id of the gate
        gate_id = gate.get_id();

        // If we already have it in the cache, use it, otherwise generate it
        if (gate_cache.find(gate_id) != gate_cache.end()) {
            gate_is_new = false;
            gate_matrix = gate_cache[gate_id];
        } else {
            gate_is_new = true;
            gate_matrix = gate.get_full_matrix(n_qubits);
        }

        qilisdk::log_trace("[Sampling, C++] Applying gate " + gate.get_id() + (gate_is_new ? " (cache miss)" : " (cache hit)"));

        // If it will be used again later and we have space, cache it
        if (gate_is_new && gate_first_last_use[gate_id].second > gate_count && int(gate_cache.size()) < config.get_max_cache_size()) {
            gate_cache[gate_id] = gate_matrix;
        }

        // Apply the gate (Sparse-Dense multiplication, already OpenMP parallel if enabled) and any relevant Kraus operators
        const bool is_reset = gate.get_name() == "Reset";
        auto apply_gate = [&](DenseMatrix& target) {
            if (is_reset) {
                const unsigned long long reset_mask = target_qubit_mask(gate, n_qubits);
                target = state_is_trajectories ? reset_trajectories(target, reset_mask, config.next_seed()) : reset_state(target, reset_mask);
            } else if (is_statevector || state_is_trajectories) {
                target = gate_matrix * target;
            } else {
                target = gate_matrix * target * gate_matrix.adjoint();
            }
            if (has_noise) {
                for (const auto& operator_set : noise_model_cpp.get_relevant_kraus_operators(gate.get_name(), static_cast<int>(gate.get_control_qubits().size()), gate.get_qubits(), n_qubits)) {
                    if (state_is_trajectories) {
                        unraveling.apply_kraus(target, operator_set);
                        continue;
                    }
                    DenseMatrix new_state(target.rows(), target.cols());
                    new_state.setZero();
                    for (const auto& K : operator_set) {
                        new_state += K * target * K.adjoint();
                    }
                    target = new_state;
                }
            }
        };
        if (track_bits) {
            memory.apply(i, apply_gate);
        } else {
            apply_gate(state);
        }

        // A reset can leave the other qubits mixed, so its result is always a density matrix
        is_statevector = is_statevector && !is_reset;

        // Renormalize the state
        if (config.get_normalize_state() && config.get_normalize_after_gate()) {
            if (track_bits) {
                memory.normalize(is_statevector);
            } else {
                normalize_state(state, is_statevector, state_is_trajectories);
            }
        }

        // Clear the gate from the cache if this was its last use
        if (gate_first_last_use[gate_id].second <= gate_count) {
            gate_cache.erase(gate_id);
        }
        gate_count++;
    }
    if (track_bits) {
        state = memory.release();
    }

    // If we have statevectors but we should return a density matrix, unless we are keeping the trajectories
    if (state_is_trajectories && keep_trajectories) {
        *output_is_trajectories = true;
    } else if (state_is_trajectories && !input_is_trajectories) {
        state = trajectories_to_density_matrix(state);
    }

    // If we started with a density matrix and ended with a statevector, convert back
    if (!initially_was_statevector && is_statevector) {
        state = state * state.adjoint();
    }

    // Make sure we haven't diverged
    check_state_diverged(state);

    qilisdk::log_debug("[Sampling, C++] Applied " + std::to_string(gate_count) + " gates, circuit sampling complete");
}

void sampling_matrix_free(const std::vector<Gate>& gates, int n_qubits, NoiseModelCpp& noise_model_cpp, DenseMatrix& state, std::vector<py::object>& intermediate_results, const QiliSimConfig& config, const py::object& readout, bool* output_is_trajectories, bool input_is_trajectories) {
    /*
    Execute a sampling functional using a matrix-free simulator.

    Args:
        gates (std::vector<Gate>&): The list of gates in the circuit.
        n_qubits (int): The number of qubits in the circuit.
        n_shots (int): The number of shots to sample.
        noise_model_cpp (NoiseModelCpp&): The noise model to apply during simulation.
        state (DenseMatrix&): On entry the initial state, on exit the final state after applying all gates (statevector or density matrix).
        intermediate_results (std::vector<py::object>&): A vector to store intermediate results after each set of measurements.
        config (QiliSimConfig): The simulation configuration.
        readout (py::object): A list with readout information to determine when and what to measure.
        output_is_trajectories (bool*): Optional output parameter. If given, a Monte Carlo ensemble is
            returned as a batch of state vector columns instead of being averaged into a density
            matrix, and the flag is set to true when that is what `state` holds.
        input_is_trajectories (bool): Whether `state` is a batch of Monte Carlo trajectories (one state
            vector per column) rather than a state vector or density matrix.

    Raises:
        py::value_error: If functional is not a Sampling instance.
        py::value_error: If n_qubits is non-positive.
        py::value_error: If shots is non-positive.
    */

    // Set the number of threads
#if defined(_OPENMP)
    omp_set_num_threads(config.get_num_threads());
    Eigen::setNbThreads(config.get_num_threads());
#endif

    bool is_statevector = !input_is_trajectories && state.cols() == 1 && state.rows() == (1L << n_qubits);
    bool initially_was_statevector = is_statevector;
    qilisdk::log_debug("[Sampling, C++] Preparing initial state for " + std::to_string(n_qubits) + " qubits (matrix-free, " + (is_statevector ? "statevector" : "density matrix") + ")");

    // Check if we have noise
    bool has_noise = !noise_model_cpp.is_empty();

    // If it's a density matrix, check if it's pure
    if (!is_statevector && !input_is_trajectories) {
        DenseMatrix state_squared = state.adjoint().cwiseProduct(state);
        double trace_squared = state_squared.trace().real();
        if (std::abs(trace_squared - 1.0) < config.get_atol()) {
            state = get_vector_from_density_matrix(state);
            is_statevector = true;
        }
    }

    // Whether we should do monte-carlo sampling, which is only useful if the state is or becomes mixed
    const bool becomes_mixed = has_mid_circuit_collapse(gates) || has_resets(gates);
    bool monte_carlo = input_is_trajectories || (config.get_monte_carlo() && (!is_statevector || has_noise || becomes_mixed));

    // If we have noise but start with a statevector, convert to density matrix
    if (has_noise && is_statevector && !monte_carlo) {
        qilisdk::log_debug("[Sampling, C++] Noise model present, promoting statevector to density matrix");
        state = state * state.adjoint();
        is_statevector = false;
    }

    // Build the trajectory ensemble
    if (monte_carlo && !input_is_trajectories) {
        qilisdk::log_debug("[Sampling, C++] Monte-Carlo sampling with " + std::to_string(config.get_num_monte_carlo_trajectories()) + " trajectories");
        if (is_statevector) {
            state = state.replicate(1, config.get_num_monte_carlo_trajectories()).eval();
        } else {
            state = sample_from_density_matrix(state, config.get_num_monte_carlo_trajectories(), config.next_seed());
        }
        is_statevector = false;
    }

    // Draws the noise outcome of each individual trajectory, only drawing a seed when noise is unravelled
    bool use_kraus_unraveling = monte_carlo && has_noise;
    TrajectoryUnraveling unraveling(use_kraus_unraveling ? config.next_seed() : 0);

    // Whether the columns of `state` are currently Monte Carlo trajectories
    bool state_is_trajectories = monte_carlo;
    bool keep_trajectories = (output_is_trajectories != nullptr);
    if (keep_trajectories) {
        *output_is_trajectories = false;
    }

    // Fuse gates for speed if not using noise models, either in groups of single-qubit gates or multi-qubit gates (up to a limit)
    const int min_threads_for_fusion = 4;
    // A reset or a collapsing mid-circuit measurement turns a statevector into a density matrix, which fused gates cannot act on
    bool use_fusion = !has_noise && config.get_fuse_gates() && ((is_statevector && !becomes_mixed) || monte_carlo) && config.get_num_threads() >= min_threads_for_fusion;
    std::vector<Gate> optimized_gates = gates;
    if (use_fusion) {
        // A configured value of <= 0 means auto pick the depth from the qubit count
        int max_fused = config.get_max_fused_qubits();
        if (max_fused <= 0) {
            max_fused = auto_max_fused_qubits(n_qubits);
        }
        // Pre-combine consecutive single-qubit gates on the same qubit first
        if (config.get_combine_single_qubit_gates()) {
            optimized_gates = fuse_gates(combine_single_qubit_gates(gates), max_fused);
        } else {
            optimized_gates = fuse_gates(gates, max_fused);
        }
    } else if (!has_noise && config.get_combine_single_qubit_gates()) {
        optimized_gates = combine_single_qubit_gates(optimized_gates);
        qilisdk::log_debug("[Sampling, C++] Combined single-qubit gates: " + std::to_string(gates.size()) + " -> " + std::to_string(optimized_gates.size()) + " gates");
    }

    // Conditioned gates need the classical bits measured so far, which then hold the state
    const bool track_bits = has_conditioned_gates(optimized_gates);
    ClassicalMemory memory(optimized_gates, n_qubits);

    // Fail early if collapsing the statevector, or splitting it by the classical bits, can't possibly work
    if (!monte_carlo && ((is_statevector && becomes_mixed) || memory.get_max_live_bits() > 0)) {
        check_density_matrix_fits(n_qubits, memory.get_max_live_bits());
    }
    if (track_bits) {
        memory.start(std::move(state), state_is_trajectories);
    }

    // Apply each gate
    for (int i = 0; i < int(optimized_gates.size()); ++i) {
        const auto& gate = optimized_gates[i];

        // Let Ctrl-C interrupt the circuit between gates
        check_signals();

        // Convert gate to a matrix-free operator
        MatrixFreeOperator op(gate);

        // If it's a measurement
        if (gate.get_name() == "M") {
            // Check for adjacent measurements and if we have any, do them all at once
            std::vector<bool> qubits_to_measure_after_gate(n_qubits, false);
            std::vector<bool> qubits_to_collapse(n_qubits, false);
            int num_measurements = group_measurements(optimized_gates, i, qubits_to_measure_after_gate, &qubits_to_collapse);
            bool are_final_measurements = (i + num_measurements == int(optimized_gates.size()));

            // Construct the result
            if (!are_final_measurements) {
                py::object result = construct_result_object(track_bits ? memory.state() : state, readout, noise_model_cpp, n_qubits, config, qubits_to_measure_after_gate, state_is_trajectories);
                intermediate_results.push_back(result);

                // Collapse the qubits whose measurements ask for it, storing the outcomes that conditions read
                if (std::find(qubits_to_collapse.begin(), qubits_to_collapse.end(), true) != qubits_to_collapse.end()) {
                    if (track_bits) {
                        memory.measure(optimized_gates, i, num_measurements, qubits_to_collapse, noise_model_cpp, config);
                        is_statevector = false;
                    } else if (state_is_trajectories) {
                        state = collapse_trajectories(state, measured_qubit_mask(qubits_to_collapse), config.next_seed());
                    } else {
                        state = collapse_state(state, qubits_to_collapse);
                        is_statevector = false;
                    }
                }
            }

            qilisdk::log_trace("[Sampling, C++] Measuring " + std::to_string(num_measurements) + " qubits at gate index " + std::to_string(i));

            // Skip the next measurements since we did them all at once
            i += (num_measurements - 1);
            continue;
        }

        qilisdk::log_trace("[Sampling, C++] Applying gate " + gate.get_id() + " (matrix-free)");

        // Apply the gate and any noise
        const bool is_reset = gate.get_name() == "Reset";
        auto apply_gate = [&](DenseMatrix& target) {
            if (is_reset) {
                const unsigned long long reset_mask = target_qubit_mask(gate, n_qubits);
                target = state_is_trajectories ? reset_trajectories(target, reset_mask, config.next_seed()) : reset_state(target, reset_mask);
            } else if (state_is_trajectories) {
                for (int col = 0; col < target.cols(); ++col) {
                    DenseMatrix traj = target.col(col);
                    op.apply(traj, MatrixFreeApplicationType::Left);
                    target.col(col) = traj;
                }
            } else if (is_statevector) {
                op.apply(target, MatrixFreeApplicationType::Left);
            } else {
                op.apply(target, MatrixFreeApplicationType::LeftAndRight);
            }
            if (!noise_model_cpp.is_empty()) {
                for (const auto& operator_set : noise_model_cpp.get_relevant_kraus_operators(gate.get_name(), static_cast<int>(gate.get_control_qubits().size()), gate.get_qubits(), n_qubits)) {
                    if (state_is_trajectories) {
                        unraveling.apply_kraus(target, operator_set);
                        continue;
                    }
                    DenseMatrix new_state(target.rows(), target.cols());
                    new_state.setZero();
                    for (const auto& K : operator_set) {
                        new_state += K * target * K.adjoint();
                    }
                    target = new_state;
                }
            }
        };
        if (track_bits) {
            memory.apply(i, apply_gate);
        } else {
            apply_gate(state);
        }

        // A reset can leave the other qubits mixed, so its result is always a density matrix
        is_statevector = is_statevector && !is_reset;

        // Renormalize the state
        if (config.get_normalize_state() && config.get_normalize_after_gate()) {
            if (track_bits) {
                memory.normalize(is_statevector);
            } else {
                normalize_state(state, is_statevector, state_is_trajectories);
            }
        }
    }
    if (track_bits) {
        state = memory.release();
    }

    // If we have statevectors but we should return a density matrix, unless we are keeping the trajectories
    if (state_is_trajectories && keep_trajectories) {
        *output_is_trajectories = true;
    } else if (state_is_trajectories && !input_is_trajectories) {
        state = trajectories_to_density_matrix(state);
    }

    // If we started with a density matrix and ended with a statevector, convert back
    if (!initially_was_statevector && is_statevector) {
        state = state * state.adjoint();
    }

    // Make sure we haven't diverged
    check_state_diverged(state);

    qilisdk::log_debug("[Sampling, C++] Applied " + std::to_string(optimized_gates.size()) + " gates, matrix-free circuit sampling complete");
}

#include <iostream>

void sampling_stabilizer(const std::vector<Gate>& gates, int n_qubits, const StabilizerStateSum& initial_state, NoiseModelCpp& noise_model_cpp, StabilizerStateSum& state, std::vector<py::object>& intermediate_results, const QiliSimConfig& config, const py::object& readout) {
    /*
    Execute a sampling functional using a stabilizer simulator.

    Args:
        gates (std::vector<Gate>&): The list of gates in the circuit.
        n_qubits (int): The number of qubits in the circuit.
        initial_state (StabilizerStateSum&): The initial state of the system as a sum of stabilizer states.
        noise_model_cpp (NoiseModelCpp&): The noise model to apply during simulation.
        state (StabilizerStateSum&): The final state after applying all gates as a sum of stabilizer states.
        intermediate_results (std::vector<py::object>&): A vector to store intermediate results after each set of measurements.
        config (QiliSimConfig): The simulation configuration.
        readout (py::object): A list with readout information to determine when and what to measure.
    */

    // Set the number of threads
#if defined(_OPENMP)
    omp_set_num_threads(config.get_num_threads());
    Eigen::setNbThreads(config.get_num_threads());
#endif

    // A stabilizer sum can't be split by the outcome of a measurement
    if (has_conditioned_gates(gates)) {
        throw py::value_error("Classically conditioned gates are not supported by the stabilizer method. Use a statevector method instead.");
    }

    // Nor can it hold the mixed state that a reset can leave
    if (has_resets(gates)) {
        throw py::value_error("Resets are not supported by the stabilizer method. Use a statevector method instead.");
    }

    // Throw a warning if we have noise, since the stabilizer simulator does not support noise models
    if (!noise_model_cpp.is_empty()) {
        warning("Noise models are not supported in the stabilizer simulator. Noise will be ignored.");
    }

    // Throw a warning if we are using monte-carlo sampling, since the stabilizer simulator does not support it
    if (config.get_monte_carlo()) {
        warning("Monte Carlo sampling is not supported in the stabilizer simulator. Monte Carlo will be ignored.");
    }

    // Throw a warning if we are using measurement collapse, since a stabilizer sum cannot represent the resulting mixed state
    if (has_mid_circuit_collapse(gates)) {
        warning("Measurement collapse is not supported in the stabilizer simulator. Measurement collapse will be ignored.");
    }

    // We start with the initial state
    state = initial_state;
    state.set_max_terms(config.get_stabilizer_max_states());

    // Then we apply each gate
    for (int i = 0; i < int(gates.size()); ++i) {
        const auto& gate = gates[i];

        // Let Ctrl-C interrupt the circuit between gates
        check_signals();

        // If it's a measurement
        if (gate.get_name() == "M") {
            // Check for adjacent measurements and if we have any, do them all at once
            std::vector<bool> qubits_to_measure_after_gate(n_qubits, false);
            int num_measurements = group_measurements(gates, i, qubits_to_measure_after_gate);
            bool are_final_measurements = (i + num_measurements == int(gates.size()));

            // Construct the result
            if (!are_final_measurements) {
                py::object result = construct_result_object(state, readout, noise_model_cpp, n_qubits, config, qubits_to_measure_after_gate);
                intermediate_results.push_back(result);
            }

            qilisdk::log_trace("[Sampling, C++] Measuring " + std::to_string(num_measurements) + " qubits at gate index " + std::to_string(i));

            // Skip the next measurements since we did them all at once
            i += (num_measurements - 1);
            continue;
        }

        state.apply_gate(gate);
    }
}

void sampling_mps(const std::vector<Gate>& gates, int n_qubits, const MPSState& initial_state, NoiseModelCpp& noise_model_cpp, MPSState& state, std::vector<py::object>& intermediate_results, const QiliSimConfig& config, const py::object& readout) {
    /*
    Execute a sampling functional using a matrix product state simulator.

    Args:
        gates (std::vector<Gate>&): The list of gates in the circuit.
        n_qubits (int): The number of qubits in the circuit.
        initial_state (MPSState&): The initial state of the system as an MPS.
        noise_model_cpp (NoiseModelCpp&): The noise model, of which only readout error is supported.
        state (MPSState&): The final state after applying all gates.
        intermediate_results (std::vector<py::object>&): A vector to store intermediate results after each set of measurements.
        config (QiliSimConfig): The simulation configuration.
        readout (py::object): A list with readout information to determine when and what to measure.

    Raises:
        py::value_error: If the noise model has Kraus or Lindblad terms, or if the state diverges to NaN during the simulation.
    */

    // Set the number of threads
#if defined(_OPENMP)
    omp_set_num_threads(config.get_num_threads());
    Eigen::setNbThreads(config.get_num_threads());
#endif

    // Sanity checks
    if (initial_state.get_nqubits() != n_qubits) {
        throw py::value_error("The initial MPS has " + std::to_string(initial_state.get_nqubits()) + " qubits but the circuit has " + std::to_string(n_qubits) + ".");
    }

    // An MPS can't be split by the outcome of a measurement
    if (has_conditioned_gates(gates)) {
        throw py::value_error("Classically conditioned gates are not supported by the MPS method. Use a statevector method instead.");
    }

    // Nor can it hold the mixed state that a reset can leave
    if (has_resets(gates)) {
        throw py::value_error("Resets are not supported by the MPS method. Use a statevector method instead.");
    }

    // Kraus and Lindblad noise would make the state mixed, which an MPS cannot hold
    bool has_kraus = !noise_model_cpp.get_kraus_operators_global().empty() || !noise_model_cpp.get_kraus_operators_per_qubit().empty() || !noise_model_cpp.get_kraus_operators_per_gate().empty() || !noise_model_cpp.get_kraus_operators_per_gate_qubit().empty();
    if (has_kraus || !noise_model_cpp.get_jump_operators().empty()) {
        throw py::value_error("The MPS simulator only supports readout error and parameter perturbation noise, not Kraus or Lindblad noise. Use a statevector method instead.");
    }

    // Monte Carlo is not supported
    if (config.get_monte_carlo()) {
        warning("Monte Carlo sampling is not supported in the MPS simulator. Monte Carlo will be ignored.");
    }

    // Throw a warning if we are using measurement collapse, since an MPS cannot represent the resulting mixed state
    if (has_mid_circuit_collapse(gates)) {
        warning("Measurement collapse is not supported in the MPS simulator. Measurement collapse will be ignored.");
    }

    // We start with the initial state, with the settings from the config
    state = initial_state;
    state.set_max_bond_dimension(config.get_mps_max_bond_dimension());
    state.set_truncation_cutoff(config.get_mps_truncation_cutoff());

    // Some small circuit optimizations, since we don't have noise
    std::vector<Gate> optimized_gates = gates;
    if (config.get_combine_single_qubit_gates()) {
        optimized_gates = combine_single_qubit_gates(optimized_gates);
        qilisdk::log_debug("[Sampling, C++] Combined single-qubit gates: " + std::to_string(gates.size()) + " -> " + std::to_string(optimized_gates.size()) + " gates");
    }

    // Fused blocks are capped at two qubits, since apply_gate only takes one- and two-qubit gates
    const int mps_max_fused_qubits = 2;
    if (config.get_fuse_gates()) {
        size_t before_fusion = optimized_gates.size();
        optimized_gates = fuse_gates(optimized_gates, mps_max_fused_qubits);
        qilisdk::log_debug("[Sampling, C++] Fused gates: " + std::to_string(before_fusion) + " -> " + std::to_string(optimized_gates.size()) + " gates");
    }

    // Then we apply each gate
    for (int i = 0; i < int(optimized_gates.size()); ++i) {
        const auto& gate = optimized_gates[i];

        // Let Ctrl-C interrupt the circuit between gates
        check_signals();

        // If it's a measurement
        if (gate.get_name() == "M") {
            // Check for adjacent measurements and if we have any, do them all at once
            std::vector<bool> qubits_to_measure_after_gate(n_qubits, false);
            int num_measurements = group_measurements(optimized_gates, i, qubits_to_measure_after_gate);
            bool are_final_measurements = (i + num_measurements == int(optimized_gates.size()));

            // Construct the result
            if (!are_final_measurements) {
                py::object result = construct_result_object(state, readout, noise_model_cpp, n_qubits, config, qubits_to_measure_after_gate);
                intermediate_results.push_back(result);
            }

            qilisdk::log_trace("[Sampling, C++] Measuring " + std::to_string(num_measurements) + " qubits at gate index " + std::to_string(i));

            // Skip the next measurements since we did them all at once
            i += (num_measurements - 1);
            continue;
        }

        // Apply the gate
        state.apply_gate(gate);

        // Check for nan anywhere the gate touched, before normalizing would hide it
        std::vector<int> qubits = gate.get_qubits();
        int first = *std::min_element(qubits.begin(), qubits.end());
        int last = *std::max_element(qubits.begin(), qubits.end());
        for (int q = first; q <= last; ++q) {
            if (state.get_site_tensor(q).has_nan()) {
                throw py::value_error("State has become NaN while applying gate " + gate.get_id() + ".");
            }
        }

        // Normalize
        if (config.get_normalize_state() && config.get_normalize_after_gate()) {
            state.normalize();
        }
    }

    // Make sure we're normalized at the end
    if (config.get_normalize_state()) {
        state.normalize();
    }

    // Log some debug info
    qilisdk::log_debug("[QiliSim, C++] MPS simulation complete: max bond dimension " + std::to_string(state.get_max_bond_dimension_used()) + " of " + std::to_string(config.get_mps_max_bond_dimension()) + ", accumulated truncation error " + std::to_string(state.get_truncation_error()));
    if (state.get_truncation_error() > MPSState::TRUNCATION_WARNING_THRESHOLD) {
        warning("The MPS simulation discarded a total weight of " + std::to_string(state.get_truncation_error()) + " when truncating, increase mps_max_bond_dimension for a more accurate result.");
    }
}

// GCOV_EXCL_BR_STOP
