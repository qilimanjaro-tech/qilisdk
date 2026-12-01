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

#include "branching.h"
#include <algorithm>
#include <map>
#include <random>
#include <string>
#include "../../../libs/logging.h"
#include "../representations/matrix_free_hamiltonian.h"
#include "../representations/mps.h"
#include "../representations/stabilizer_state.h"
#include "../utils/parsers.h"
#include "../utils/sample.h"
#include "sampling.h"

// GCOV_EXCL_BR_START

/*
Per-shot simulation of circuits that measure onto classical bits.

A measurement onto a bit has to record, shot by shot, the outcome that the rest of that shot then
evolves from, which the averaged-state simulation cannot provide. Rather than simulating every shot
separately, the shots are kept in branches: a branch holds one state and the shots that share it,
grouped by the classical bits recorded so far. At each measurement every branch splits by outcome,
its shots drawn binomially from the outcome probability and its state projected and renormalized.
The cost therefore grows with the number of distinct measurement histories, at most
min(nshots, 2^measurements), rather than with the number of shots.

Each simulation method provides the same four operations on its own state type, below: evolving a
segment of gates, the probability of measuring a qubit as 1, projecting onto an outcome, and drawing
the final samples.
*/

namespace {

// The shots of a branch, as the number of shots for each classical register value recorded so far
using Records = std::map<std::string, int>;

template <typename State>
struct Branch {
    State state;
    Records records;
};

int total_shots(const Records& records) {
    int total = 0;
    for (const auto& [bits, count] : records) {
        total += count;
    }
    return total;
}

long qubit_mask(int q, int n_qubits) {
    return 1L << (n_qubits - 1 - q);
}

// Dense states: a state vector, a density matrix, or a batch of Monte Carlo trajectories (one state vector per column)
struct DenseState {
    DenseMatrix matrix;
    bool trajectories = false;
};

struct DenseMethod {
    bool matrix_free = false;
    static constexpr bool applies_readout_error = true;

    void evolve(DenseState& state, const std::vector<Gate>& segment, int n_qubits, NoiseModelCpp& noise_model_cpp, const QiliSimConfig& config, const py::object& readout) const {
        std::vector<py::object> unused_intermediate_results;
        bool output_is_trajectories = false;
        if (matrix_free) {
            sampling_matrix_free(segment, n_qubits, noise_model_cpp, state.matrix, unused_intermediate_results, config, readout, &output_is_trajectories, state.trajectories);
        } else {
            sampling(segment, n_qubits, noise_model_cpp, state.matrix, unused_intermediate_results, config, readout, &output_is_trajectories, state.trajectories);
        }
        state.trajectories = output_is_trajectories;
    }

    static Eigen::VectorXd column_probabilities_of_one(const DenseMatrix& columns, int q, int n_qubits) {
        // For each state vector column, the probability that qubit q is 1
        const long mask = qubit_mask(q, n_qubits);
        Eigen::VectorXd probabilities(columns.cols());
        for (long c = 0; c < columns.cols(); ++c) {
            double one = 0.0;
            double total = 0.0;
            for (long i = 0; i < columns.rows(); ++i) {
                const double p = std::norm(columns(i, c));
                total += p;
                if (i & mask) {
                    one += p;
                }
            }
            probabilities(c) = total > 0.0 ? one / total : 0.0;
        }
        return probabilities;
    }

    static double probability_of_one(const DenseState& state, int q, int n_qubits) {
        if (state.trajectories || state.matrix.cols() == 1) {
            return column_probabilities_of_one(state.matrix, q, n_qubits).mean();
        }
        const long mask = qubit_mask(q, n_qubits);
        double one = 0.0;
        double total = 0.0;
        for (long i = 0; i < state.matrix.rows(); ++i) {
            const double p = std::real(state.matrix(i, i));
            total += p;
            if (i & mask) {
                one += p;
            }
        }
        return total > 0.0 ? one / total : 0.0;
    }

    static void project(DenseState& state, int q, bool outcome, double, int n_qubits, QiliSimConfig& config) {
        const long mask = qubit_mask(q, n_qubits);
        auto discarded = [&](long i) { return bool(i & mask) != outcome; };

        // A trajectory ensemble is resampled, each trajectory kept in proportion to its probability of the outcome
        if (state.trajectories) {
            Eigen::VectorXd p_one = column_probabilities_of_one(state.matrix, q, n_qubits);
            std::vector<double> weights(p_one.size());
            for (long c = 0; c < p_one.size(); ++c) {
                weights[c] = outcome ? p_one(c) : 1.0 - p_one(c);
            }
            std::discrete_distribution<long> pick(weights.begin(), weights.end());
            std::mt19937_64 engine(static_cast<uint64_t>(config.next_seed()));
            DenseMatrix resampled(state.matrix.rows(), state.matrix.cols());
            for (long c = 0; c < resampled.cols(); ++c) {
                resampled.col(c) = state.matrix.col(pick(engine));
            }
            state.matrix = resampled;
        }

        // Zero every amplitude (or density matrix row and column) of the other outcome, then renormalize
        for (long i = 0; i < state.matrix.rows(); ++i) {
            if (!discarded(i)) {
                continue;
            }
            state.matrix.row(i).setZero();
            if (!state.trajectories && state.matrix.cols() > 1) {
                state.matrix.col(i).setZero();
            }
        }
        if (state.trajectories) {
            state.matrix.colwise().normalize();
        } else if (state.matrix.cols() == 1) {
            state.matrix.normalize();
        } else {
            state.matrix /= state.matrix.trace();
        }
    }

    static std::map<std::string, int> final_samples(const DenseState& state, int n_qubits, int n_shots, NoiseModelCpp& noise_model_cpp, QiliSimConfig& config) {
        const std::vector<bool> every_qubit(n_qubits, true);
        if (state.trajectories) {
            return construct_samples_trajectories(state.matrix, n_qubits, n_shots, noise_model_cpp, config, every_qubit);
        }
        return construct_samples(state.matrix, n_qubits, n_shots, noise_model_cpp, config, every_qubit);
    }
};

struct StabilizerMethod {
    static constexpr bool applies_readout_error = false;

    void evolve(StabilizerStateSum& state, const std::vector<Gate>& segment, int n_qubits, NoiseModelCpp& noise_model_cpp, const QiliSimConfig& config, const py::object& readout) const {
        std::vector<py::object> unused_intermediate_results;
        StabilizerStateSum evolved(n_qubits);
        sampling_stabilizer(segment, n_qubits, state, noise_model_cpp, evolved, unused_intermediate_results, config, readout);
        state = evolved;
    }

    static double probability_of_one(const StabilizerStateSum& state, int q, int n_qubits) { return (1.0 - state.expectation_value(MatrixFreeHamiltonian(n_qubits, PauliString(n_qubits, 'Z', q)))) / 2.0; }

    static void project(StabilizerStateSum& state, int q, bool outcome, double probability, int, QiliSimConfig&) { state.project_z(q, outcome, probability); }

    static std::map<std::string, int> final_samples(const StabilizerStateSum& state, int, int n_shots, NoiseModelCpp&, QiliSimConfig& config) {
        state.set_seed(static_cast<uint64_t>(config.next_seed()));
        return state.sample(n_shots);
    }
};

struct MPSMethod {
    static constexpr bool applies_readout_error = true;

    void evolve(MPSState& state, const std::vector<Gate>& segment, int n_qubits, NoiseModelCpp& noise_model_cpp, const QiliSimConfig& config, const py::object& readout) const {
        std::vector<py::object> unused_intermediate_results;
        MPSState evolved = state;
        sampling_mps(segment, n_qubits, state, noise_model_cpp, evolved, unused_intermediate_results, config, readout);
        state = evolved;
    }

    static DenseMatrix projector(bool outcome) {
        DenseMatrix p = DenseMatrix::Zero(2, 2);
        p(outcome ? 1 : 0, outcome ? 1 : 0) = 1.0;
        return p;
    }

    static double probability_of_one(const MPSState& state, int q, int) { return std::real(state.expectation_value(projector(true), {q})); }

    static void project(MPSState& state, int q, bool outcome, double, int, QiliSimConfig&) {
        state.apply_one_site(projector(outcome), q);
        state.normalize();
    }

    static std::map<std::string, int> final_samples(const MPSState& state, int n_qubits, int n_shots, NoiseModelCpp& noise_model_cpp, QiliSimConfig& config) {
        state.set_seed(static_cast<uint64_t>(config.next_seed()));
        return apply_readout_error(state.sample(n_shots), noise_model_cpp, n_qubits, config.next_seed());
    }
};

// The (qubit, bit) pairs of one measurement gate, with bit -1 for a qubit whose outcome is not stored
using Measurement = std::vector<std::pair<int, int>>;

std::vector<Measurement> parse_classical_bits(const py::object& circuit) {
    std::vector<Measurement> measurements;
    for (py::handle py_gate : circuit.attr("gates")) {
        if (py_gate.attr("name").cast<std::string>() != "M") {
            continue;
        }
        std::vector<int> qubits;
        for (py::handle q : py_gate.attr("target_qubits")) {
            qubits.push_back(q.cast<int>());
        }
        std::vector<int> bits;
        for (py::handle bit : py_gate.attr("bits")) {
            bits.push_back(bit.cast<int>());
        }
        Measurement measurement;
        for (size_t k = 0; k < qubits.size(); ++k) {
            measurement.emplace_back(qubits[k], bits.empty() ? -1 : bits[k]);
        }
        measurements.push_back(measurement);
    }
    return measurements;
}

template <typename Method, typename State>
std::map<std::string, int> run_branches(const Method& method, State initial_state, const std::vector<Gate>& gates, const std::vector<Measurement>& measurements, int n_qubits, int n_bits, int n_shots, bool expand_samples, const std::vector<bool>& final_qubits_to_measure, NoiseModelCpp& noise_model_cpp, QiliSimConfig& config, const py::object& readout) {
    std::mt19937_64 engine(static_cast<uint64_t>(config.next_seed()));
    std::vector<Branch<State>> branches;
    branches.push_back({std::move(initial_state), {{std::string(n_bits, '0'), n_shots}}});

    // Walk the circuit segment by segment, splitting the branches at every measurement before the final ones
    size_t gate_index = 0;
    size_t measurement_index = 0;
    while (gate_index < gates.size()) {
        std::vector<Gate> segment;
        while (gate_index < gates.size() && gates[gate_index].get_name() != "M") {
            segment.push_back(gates[gate_index++]);
        }
        if (!segment.empty()) {
            for (auto& branch : branches) {
                check_signals();
                method.evolve(branch.state, segment, n_qubits, noise_model_cpp, config, readout);
            }
        }
        size_t block_end = gate_index;
        while (block_end < gates.size() && gates[block_end].get_name() == "M") {
            ++block_end;
        }
        if (block_end == gates.size()) {
            break;
        }

        for (; gate_index < block_end; ++gate_index) {
            for (const auto& [q, bit] : measurements[measurement_index++]) {
                const auto [p01, p10] = noise_model_cpp.get_relevant_readout_error(q);
                std::vector<Branch<State>> split;
                for (auto& branch : branches) {
                    // Rounding-level probabilities are snapped to 0 or 1, so no shot projects onto an outcome with zero norm
                    double p_one = std::clamp(Method::probability_of_one(branch.state, q, n_qubits), 0.0, 1.0);
                    if (p_one < config.get_atol()) {
                        p_one = 0.0;
                    } else if (p_one > 1.0 - config.get_atol()) {
                        p_one = 1.0;
                    }
                    Records by_outcome[2];
                    for (const auto& [bits, count] : branch.records) {
                        const int ones = std::binomial_distribution<int>(count, p_one)(engine);
                        for (int outcome = 0; outcome < 2; ++outcome) {
                            const int shots = outcome ? ones : count - ones;
                            if (shots == 0) {
                                continue;
                            }
                            if (bit < 0) {
                                by_outcome[outcome][bits] += shots;
                                continue;
                            }
                            // A readout error flips the recorded outcome, but not the state it collapses to
                            const double p_flip = Method::applies_readout_error ? (outcome ? p10 : p01) : 0.0;
                            const int flipped = p_flip > 0.0 ? std::binomial_distribution<int>(shots, p_flip)(engine) : 0;
                            std::string recorded = bits;
                            recorded[bit] = outcome ? '1' : '0';
                            by_outcome[outcome][recorded] += shots - flipped;
                            if (flipped > 0) {
                                recorded[bit] = outcome ? '0' : '1';
                                by_outcome[outcome][recorded] += flipped;
                            }
                        }
                    }
                    const bool both = !by_outcome[0].empty() && !by_outcome[1].empty();
                    for (int outcome = 0; outcome < 2; ++outcome) {
                        if (by_outcome[outcome].empty()) {
                            continue;
                        }
                        // Only copy the state when the branch really splits
                        State state = (both && outcome == 0) ? branch.state : std::move(branch.state);
                        Method::project(state, q, outcome == 1, outcome ? p_one : 1.0 - p_one, n_qubits, config);
                        split.push_back({std::move(state), std::move(by_outcome[outcome])});
                    }
                }
                branches = std::move(split);
            }
        }
    }
    qilisdk::log_debug("[Branching, C++] Simulated " + std::to_string(branches.size()) + " distinct measurement histories");

    // The final measurements store the final value of their qubits, later ones overwriting earlier ones
    std::vector<std::pair<int, int>> final_writes;
    for (; measurement_index < measurements.size(); ++measurement_index) {
        for (const auto& [q, bit] : measurements[measurement_index]) {
            if (bit >= 0) {
                final_writes.emplace_back(q, bit);
            }
        }
    }

    // Draw each branch's final samples and pair them at random with the branch's recorded bits
    std::map<std::string, int> samples;
    for (const auto& branch : branches) {
        const int shots = total_shots(branch.records);
        std::vector<std::string> outcomes;
        outcomes.reserve(shots);
        for (const auto& [bitstring, count] : Method::final_samples(branch.state, n_qubits, shots, noise_model_cpp, config)) {
            outcomes.insert(outcomes.end(), count, bitstring);
        }
        std::shuffle(outcomes.begin(), outcomes.end(), engine);
        size_t next = 0;
        for (const auto& [bits, count] : branch.records) {
            for (int shot = 0; shot < count; ++shot) {
                const std::string& outcome = outcomes[next++];
                std::string key;
                for (int q = 0; q < n_qubits; ++q) {
                    if (final_qubits_to_measure[q]) {
                        key += outcome[q];
                    } else if (expand_samples) {
                        key += '_';
                    }
                }
                std::string register_bits = bits;
                for (const auto& [q, bit] : final_writes) {
                    register_bits[bit] = outcome[q];
                }
                samples[key + "|" + register_bits] += 1;
            }
        }
    }
    return samples;
}

}  // namespace

bool has_classical_bit_measurements(const py::object& circuit) {
    /*
    Whether any measurement of a circuit stores its outcome in the classical register.

    Args:
        circuit (py::object): The Circuit object.

    Returns:
        bool: True if some measurement has classical bits.
    */
    for (py::handle py_gate : circuit.attr("gates")) {
        if (py_gate.attr("name").cast<std::string>() == "M" && py::len(py_gate.attr("bits")) > 0) {
            return true;
        }
    }
    return false;
}

py::object execute_branched_digital_propagation(const py::object& functional, const py::object& readout, NoiseModelCpp& noise_model_cpp, const std::vector<Gate>& gates, const std::vector<bool>& final_qubits_to_measure, const py::object& initial_state, QiliSimConfig& config) {
    /*
    Execute a digital propagation shot by shot, for circuits that measure onto classical bits.

    Every measurement, stored or not, collapses each shot onto its own outcome, so the samples hold
    the measured qubits at the end of the circuit followed by the classical register, as "qubits|bits".

    Args:
        functional (py::object): The DigitalPropagation functional to execute.
        readout (py::object): The list of readout methods, which must hold a single sampling readout.
        noise_model_cpp (NoiseModelCpp&): The noise model to apply during simulation.
        gates (std::vector<Gate>&): The parsed gates of the circuit.
        final_qubits_to_measure (std::vector<bool>&): Which qubits the final measurements read.
        initial_state (py::object): The initial state as a QTensor or None.
        config (QiliSimConfig&): The simulation configuration.

    Returns:
        FunctionalResult: The result, holding the sampling result.

    Raises:
        py::value_error: If the readout is not a single sampling readout, or the simulation method cannot sample.
    */
    if (py::len(readout) != 1 || !py::isinstance(readout[py::int_(0)], SamplingReadout)) {
        throw py::value_error("QiliSim only supports a single sampling readout for circuits that measure onto classical bits.");
    }
    const py::object sampling_readout = readout[py::int_(0)];
    const py::object circuit = functional.attr("circuit");
    const int n_qubits = circuit.attr("nqubits").cast<int>();
    const int n_bits = circuit.attr("nbits").cast<int>();
    const int n_shots = sampling_readout.attr("nshots").cast<int>();
    const bool expand_samples = sampling_readout.attr("expand_samples").cast<bool>();
    const std::vector<Measurement> measurements = parse_classical_bits(circuit);
    const std::string method = config.get_digital_method();

    // Every shot collapses at every measurement, and only the final samples are returned
    const auto is_measurement = [](const Gate& gate) { return gate.get_name() == "M"; };
    const size_t n_final_measurements = std::find_if_not(gates.rbegin(), gates.rend(), is_measurement) - gates.rbegin();
    const bool has_unstored_mid_circuit_measurement = std::any_of(measurements.begin(), measurements.end() - n_final_measurements, [](const Measurement& measurement) { return !measurement.empty() && measurement.front().second < 0; });
    if (has_unstored_mid_circuit_measurement) {
        warning(std::string("In circuits that measure onto classical bits, mid-circuit measurements that store no bit are not reported as intermediate results") + (config.get_measurement_collapse() ? "." : ", and they collapse the state although measurement_collapse is False."));
    }
    qilisdk::log_debug("[Branching, C++] Per-shot simulation of " + std::to_string(n_shots) + " shots with method=" + method);

    std::map<std::string, int> samples;
    if (method == "statevector" || method == "statevector_matrix_free") {
        DenseState state{parse_initial_state_as_dense(initial_state, n_qubits, config), false};
        samples = run_branches(DenseMethod{method == "statevector_matrix_free"}, std::move(state), gates, measurements, n_qubits, n_bits, n_shots, expand_samples, final_qubits_to_measure, noise_model_cpp, config, readout);
    } else if (method == "stabilizer") {
        samples = run_branches(StabilizerMethod{}, parse_initial_state_stabilizer(initial_state, n_qubits), gates, measurements, n_qubits, n_bits, n_shots, expand_samples, final_qubits_to_measure, noise_model_cpp, config, readout);
    } else if (method == "mps") {
        samples = run_branches(MPSMethod{}, parse_initial_state_mps(initial_state, n_qubits), gates, measurements, n_qubits, n_bits, n_shots, expand_samples, final_qubits_to_measure, noise_model_cpp, config, readout);
    } else {
        // Only reachable by a method that cannot sample, which the config validation currently rejects
        throw py::value_error("The " + method + " method does not support sampling, so it cannot simulate measurements onto classical bits.");  // GCOV_EXCL_LINE
    }

    py::dict samples_py;
    py::dict probabilities_py;
    for (const auto& [key, count] : samples) {
        samples_py[py::cast(key)] = count;
        probabilities_py[py::cast(key)] = double(count) / n_shots;
    }
    py::list results;
    results.append(SamplingReadoutResult("samples"_a = samples_py, "probabilities"_a = probabilities_py));
    return FunctionalResult("readout_results"_a = ReadoutCompositeResults.attr("from_list")(results));
}

// GCOV_EXCL_BR_STOP
