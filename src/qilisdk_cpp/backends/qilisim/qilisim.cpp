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

#include <cstdint>
#include <iomanip>
#include <random>
#include <sstream>

#include "../../libs/logging.h"
#include "../../libs/numpy.h"
#include "analog/time_evolution.h"
#include "config/qilisim_config.h"
#include "digital/branching.h"
#include "digital/gate.h"
#include "digital/sampling.h"
#include "noise/noise_model.h"
#include "qilisim.h"
#include "representations/exponential_ansatz.h"
#include "representations/matrix_free_hamiltonian.h"
#include "representations/mps.h"
#include "utils/matrix_utils.h"
#include "utils/parsers.h"
#include "utils/random.h"
#include "utils/sample.h"

// GCOV_EXCL_BR_START

#pragma GCC visibility push(default)

#include <iostream>

namespace {

py::object execute_digital_propagation_with_non_markovian_noise(const py::object& functional, const py::object& readout, const py::object& noise_model, const py::object& initial_state, QiliSimConfig& config) {
    /*
    Execute a digital propagation with non-Markovian noise. The circuit is lowered to a schedule using the
    NoiseConfig gate times and evolved as a density matrix on the register enlarged by the environment,
    which is traced out before the results are built. Each gate's generator and the environment are
    constant during the gate, so the direct method exponentiates every gate exactly in a single step.
    Mid-circuit measurements split the circuit into segments, as in the statevector simulation.

    Args:
        functional (py::object): The DigitalPropagation functional to execute.
        readout (py::object): A list with readout
        noise_model (py::object): The noise model, containing non-Markovian noise.
        initial_state (py::object): The initial state as a QTensor or none.
        config (QiliSimConfig&): The config for this execution.

    Returns:
        FunctionalResult: The results of the propagation.

    Raises:
        py::value_error: If any gate in the circuit has a non-positive gate time.
    */
    py::object circuit = functional.attr("circuit");
    int n_qubits = circuit.attr("nqubits").cast<int>();
    EnvironmentCpp environment = parse_environment_noise(noise_model, n_qubits, config.get_atol());
    int n_total_qubits = environment.get_n_total_qubits();
    qilisdk::log_debug("[QiliSim, C++] Digital propagation with non-Markovian noise: " + std::to_string(n_qubits) + " system qubits, " + std::to_string(n_total_qubits) + " total qubits");

    // Markovian noise as jump operators, as in the analog path, but with no time axis for time-dependent rates
    NoiseModelCpp noise_model_cpp = parse_noise_model(noise_model, n_qubits, config.get_atol());
    noise_model_cpp.extend_register(environment.get_n_environment_qubits());

    // One step per gate, since each step is exponentiated exactly
    std::vector<bool> final_qubits_to_measure = parse_measurements(circuit);
    std::vector<Gate> gates = parse_gates(circuit, config.get_atol(), noise_model);
    std::map<std::string, float> gate_durations = resolve_gate_durations(circuit, noise_model.attr("noise_config"));
    double dt = 0.0;
    for (const auto& [key, duration] : gate_durations) {
        if (!(duration > 0.0f)) {
            throw py::value_error("Non-Markovian noise needs positive gate times, but gate " + key + " has time " + std::to_string(duration) + ".");
        }
        dt = std::max(dt, double(duration));
    }
    config.set_time_evolution_method("direct");

    // The initial state of the full register
    SparseMatrix rho_0 = parse_initial_state(initial_state, config.get_atol(), n_qubits);
    if (config.get_normalize_state()) {
        normalize_state(rho_0);
    }
    DenseMatrix rho(environment.attach_to(rho_0));

    // Evolve each segment of gates between measurements
    std::vector<py::object> intermediate_results;
    size_t gate_index = 0;
    while (gate_index < gates.size()) {
        std::vector<Gate> segment;
        while (gate_index < gates.size() && gates[gate_index].get_name() != "M") {
            segment.push_back(gates[gate_index++]);
        }
        if (!segment.empty()) {
            std::vector<SparseMatrix> hamiltonians;
            std::vector<std::vector<double>> parameters_list;
            std::vector<double> step_list;
            circuit_to_schedule(segment, gate_durations, n_total_qubits, dt, hamiltonians, parameters_list, step_list);
            NoiseModelCpp segment_noise_model_cpp = noise_model_cpp;
            environment.add_to_evolution(hamiltonians, parameters_list, segment_noise_model_cpp);
            DenseMatrix rho_t;
            std::vector<DenseMatrix> intermediate_rhos;
            time_evolution(rho.sparseView(), hamiltonians, parameters_list, step_list, segment_noise_model_cpp, config, rho_t, intermediate_rhos);
            rho = rho_t;
        }

        // A block of measurements, unless it ends the circuit (those are the final readout)
        std::vector<bool> qubits_measured(n_qubits, false);
        while (gate_index < gates.size() && gates[gate_index].get_name() == "M") {
            for (int target : gates[gate_index++].get_target_qubits()) {
                qubits_measured[target] = true;
            }
        }
        bool any_measured = std::find(qubits_measured.begin(), qubits_measured.end(), true) != qubits_measured.end();
        if (any_measured && gate_index < gates.size()) {
            intermediate_results.push_back(construct_result_object(environment.trace_out(rho), readout, noise_model_cpp, n_qubits, config, qubits_measured, false));
            if (config.get_measurement_collapse()) {
                rho = collapse_state(rho, qubits_measured);
            }
        }
    }

    // Construct the final result object after tracing out the environment
    py::object result = construct_result_object(environment.trace_out(rho), readout, noise_model_cpp, n_qubits, config, final_qubits_to_measure, false);
    if (!intermediate_results.empty()) {
        py::list intermediate_results_py;
        for (const auto& intermediate_result : intermediate_results) {
            intermediate_results_py.append(intermediate_result);
        }
        return FunctionalResult("readout_results"_a = result, "intermediate_results"_a = intermediate_results_py);
    }
    return FunctionalResult("readout_results"_a = result);
}

py::object execute_analog_evolution_with_non_markovian_noise(const py::object& functional, const py::object& schedule, const py::object& readout, const py::object& noise_model, QiliSimConfig& config) {
    /*
    Execute an analog evolution with non-Markovian noise. The schedule is evolved as a density matrix on the
    register enlarged by the environment, which is traced out before the results are built.

    Args:
        functional (py::object): The AnalogEvolution functional to execute.
        schedule (py::object): The schedule to evolve, with any parameter perturbations already applied.
        readout (py::object): A list with readout
        noise_model (py::object): The noise model, containing non-Markovian noise.
        config (QiliSimConfig&): The config for this execution.

    Returns:
        FunctionalResult: The results of the evolution.

    Raises:
        py::value_error: If the variational exponential method is requested.
    */
    if (config.get_time_evolution_method() == "variational_exponential") {
        throw py::value_error("The variational exponential method does not support non-Markovian noise.");
    }
    int n_qubits = schedule.attr("nqubits").cast<int>();
    EnvironmentCpp environment = parse_environment_noise(noise_model, n_qubits, config.get_atol());
    int n_total_qubits = environment.get_n_total_qubits();
    qilisdk::log_debug("[QiliSim, C++] Analog evolution with non-Markovian noise: " + std::to_string(n_qubits) + " system qubits, " + std::to_string(n_total_qubits) + " total qubits");

    // The initial state of the full register
    SparseMatrix rho_0 = parse_initial_state(functional.attr("initial_state"), config.get_atol(), n_qubits);
    if (config.get_normalize_state()) {
        normalize_state(rho_0);
    }
    rho_0 = environment.attach_to(rho_0);

    // The schedule and Markovian noise on the full register
    py::object hamiltonians_full = schedule.attr("hamiltonians");
    py::list hamiltonians_keys = hamiltonians_full.attr("keys")();
    py::list hamiltonians_values = hamiltonians_full.attr("values")();
    py::object steps = schedule.attr("tlist");
    std::vector<double> step_list = parse_time_steps(steps);
    std::vector<std::vector<double>> parameters_list = parse_coefficients(schedule, hamiltonians_keys, steps);
    NoiseModelCpp noise_model_cpp = parse_noise_model(noise_model, n_qubits, config.get_atol(), py::none(), &step_list);
    noise_model_cpp.extend_register(environment.get_n_environment_qubits());

    // Evolve the full register together with the environment
    DenseMatrix rho_t;
    std::vector<DenseMatrix> intermediate_rhos;
    const std::string& method = config.get_time_evolution_method();
    if (method == "integrate_rk4_matrix_free" || method == "integrate_rk45_matrix_free" || method == "arnoldi_matrix_free") {
        std::vector<MatrixFreeHamiltonian> hamiltonians = parse_hamiltonians_matrix_free(n_total_qubits, hamiltonians_values);
        environment.add_to_evolution(hamiltonians, parameters_list, noise_model_cpp);
        rho_t = DenseMatrix(rho_0);
        time_evolution_matrix_free(hamiltonians, parameters_list, step_list, noise_model_cpp, config, rho_t, intermediate_rhos);
    } else {
        std::vector<SparseMatrix> hamiltonians = parse_hamiltonians(hamiltonians_values, config.get_atol(), n_total_qubits);
        environment.add_to_evolution(hamiltonians, parameters_list, noise_model_cpp);
        time_evolution(rho_0, hamiltonians, parameters_list, step_list, noise_model_cpp, config, rho_t, intermediate_rhos);
    }

    // Construct the final result object after tracing out the environment
    std::vector<bool> qubits_to_measure(n_qubits, true);
    py::object result = construct_result_object(environment.trace_out(rho_t), readout, noise_model_cpp, n_qubits, config, qubits_to_measure, false);
    if (functional.attr("store_intermediate_results").cast<bool>()) {
        py::list intermediate_results;
        for (const auto& rho_intermediate : intermediate_rhos) {
            intermediate_results.append(construct_result_object(environment.trace_out(rho_intermediate), readout, noise_model_cpp, n_qubits, config, qubits_to_measure, false));
        }
        return FunctionalResult("readout_results"_a = result, "intermediate_results"_a = intermediate_results);
    }
    return FunctionalResult("readout_results"_a = result);
}

}  // namespace

void QiliSimCpp::set_seed_from_config(QiliSimConfig& config) {
    /*
    Get the root seed from the config and use it to seed the persistent random
    stream if it hasn't already.

    Args:
        config (QiliSimConfig&): The config for this execution; its seed is overwritten.
    */
    const int seed = config.get_seed();
    if (!seed_rng_initialised || seed != root_seed) {
        root_seed = seed;
        reset_seed();
    }
    config.set_seed(static_cast<int>(seed_rng() & 0x7fffffffULL));
}

// The public execute_sampling
py::object QiliSimCpp::execute_digital_propagation(const py::object& functional, const py::object& readout, const py::object& noise_model, const py::object& initial_state, const py::dict& solver_params) {
    /*
    Execute a sampling functional using a simple statevector simulator.
    Note that this is just the wrapper mapping the Python objects to C++ objects.
    For the actual implementation, see the method execute_sampling_internal.

    Args:
        functional (py::object): The Sampling functional to execute.
        readout (py::object): A list with readout
        noise_model (py::object): The noise model to apply during simulation.
        initial_state (py::object): The initial state as a QTensor or none.
        solver_params (py::dict): Solver parameters, including 'max_cache_size'.

    Returns:
        SamplingResult: A result object containing the measurement samples and computed probabilities.

    Raises:
        py::value_error: If functional is not a Sampling instance.
        py::value_error: If nqubits is non-positive.
        py::value_error: If shots is non-positive.
    */

    // Ensure that the functional is of the correct type
    if (!py::isinstance(functional, DigitalPropagation)) {
        throw py::value_error("The provided functional is not a DigitalPropagation instance");
    }

    // Get info from the functional
    int n_qubits = functional.attr("circuit").attr("nqubits").cast<int>();

    // Get parameters
    QiliSimConfig config = parse_solver_params(solver_params);
    set_seed_from_config(config);

    // Sanity checks
    if (n_qubits <= 0) {
        throw py::value_error("nqubits must be positive.");
    }

    // Circuits that measure onto classical bits are simulated shot by shot, which the non-Markovian path cannot do
    const bool measures_onto_bits = has_classical_bit_measurements(functional.attr("circuit"));
    if (measures_onto_bits && has_non_markovian_noise(noise_model)) {
        PyErr_SetString(PyExc_NotImplementedError, "QiliSim cannot simulate measurements onto classical bits with non-Markovian noise.");
        throw py::error_already_set();
    }

    // Non-Markovian noise can't be applied as per-gate channels, so it has its own path
    if (has_non_markovian_noise(noise_model)) {
        return execute_digital_propagation_with_non_markovian_noise(functional, readout, noise_model, initial_state, config);
    }

    // Parse the Python objects into C++ objects
    std::vector<bool> final_qubits_to_measure = parse_measurements(functional.attr("circuit"));
    NoiseModelCpp noise_model_cpp = parse_noise_model(noise_model, n_qubits, config.get_atol(), functional.attr("circuit"));
    std::vector<Gate> gates = parse_gates(functional.attr("circuit"), config.get_atol(), noise_model);

    qilisdk::log_debug("[QiliSim, C++] Digital propagation: " + std::to_string(n_qubits) + " qubits, " + std::to_string(gates.size()) + " gates, method=" + config.get_digital_method());

    // If we have any exponential gates, we need to force renormalization
    // (unless the user has explicitly disabled state normalization altogether)
    if (config.get_normalize_state()) {
        for (const auto& gate : gates) {
            if (!gate.is_normalized()) {
                config.set_normalize_after_gate(true);
                qilisdk::log_trace("[QiliSim, C++] Non-unitary gate detected, forcing renormalization after each gate");
                break;
            }
        }
    }

    if (measures_onto_bits) {
        return execute_branched_digital_propagation(functional, readout, noise_model_cpp, gates, final_qubits_to_measure, initial_state, config);
    }

    // Pass everything to the internal implementation
    std::map<std::string, int> counts;
    std::vector<py::object> intermediate_results;

    // Depending on the method
    py::object result;
    if (config.get_digital_method() == "stabilizer") {
        // Parse the initial state as a stabilizer state
        StabilizerStateSum initial_state_stabilizer = parse_initial_state_stabilizer(initial_state, n_qubits);
        StabilizerStateSum state_stabilizer = initial_state_stabilizer;

        // Run the simulation
        sampling_stabilizer(gates, n_qubits, initial_state_stabilizer, noise_model_cpp, state_stabilizer, intermediate_results, config, readout);

        // Construct the final result object
        result = construct_result_object(state_stabilizer, readout, noise_model_cpp, n_qubits, config, final_qubits_to_measure);

    } else if (config.get_digital_method() == "mps") {
        // Parse the initial state as a matrix product state
        MPSState initial_state_mps = parse_initial_state_mps(initial_state, n_qubits);
        MPSState state_mps = initial_state_mps;

        // Run the simulation
        sampling_mps(gates, n_qubits, initial_state_mps, noise_model_cpp, state_mps, intermediate_results, config, readout);

        // Construct the final result object
        result = construct_result_object(state_mps, readout, noise_model_cpp, n_qubits, config, final_qubits_to_measure);

    } else {
        DenseMatrix state_dense = parse_initial_state_as_dense(initial_state, n_qubits, config);

        // Run the simulation
        bool state_is_trajectories = false;
        if (config.get_digital_method() == "statevector_matrix_free") {
            sampling_matrix_free(gates, n_qubits, noise_model_cpp, state_dense, intermediate_results, config, readout, &state_is_trajectories);
        } else {
            sampling(gates, n_qubits, noise_model_cpp, state_dense, intermediate_results, config, readout, &state_is_trajectories);
        }
        qilisdk::log_debug("[QiliSim, C++] Statevector simulation complete, constructing result");

        // Construct the final result object
        result = construct_result_object(state_dense, readout, noise_model_cpp, n_qubits, config, final_qubits_to_measure, state_is_trajectories);
    }

    // If we have intermediate results, return them as well
    if (intermediate_results.size() > 0) {
        py::list intermediate_results_py;
        for (size_t i = 0; i < intermediate_results.size(); ++i) {
            intermediate_results_py.append(intermediate_results[i]);
        }
        return FunctionalResult("readout_results"_a = result, "intermediate_results"_a = intermediate_results_py);
    }

    return FunctionalResult("readout_results"_a = result);
}

// The public execute_time_evolution
py::object QiliSimCpp::execute_analog_evolution(const py::object& functional, const py::object& readout, const py::object& noise_model, const py::dict& solver_params) {
    /*
    Execute a time evolution functional.
    Note that this is just the wrapper mapping the Python objects to C++ objects.

    Args:
        functional (py::object): The TimeEvolution functional to execute.
        noise_model (py::object): The noise model to apply during evolution.
        params (py::dict): Additional parameters for the method. See the Python wrapper for details.

    Returns:
        TimeEvolutionResult: The results of the evolution.

    Raises:
        py::value_error: If the functional is not a TimeEvolution instance.
        py::value_error: If no Hamiltonians are provided.
        py::value_error: If no time steps are provided.
        py::value_error: If number of parameters for any Hamiltonian does not match number of time steps.
        py::value_error: If an unknown time evolution method is specified.
    */

    // Ensure that the functional is of the correct type
    if (!py::isinstance(functional, AnalogEvolution)) {
        throw py::value_error("The provided functional is not a AnalogEvolution instance");
    }

    // Check if we need to perturb the parameters
    py::object schedule = functional.attr("schedule");
    if (!noise_model.is_none()) {
        schedule = py::module_::import("copy").attr("deepcopy")(schedule);
        py::dict schedule_parameters = schedule.attr("get_parameters")();
        py::dict global_noise_map = noise_model.attr("global_perturbations");
        for (auto item : global_noise_map) {
            py::handle param_name = item.first;
            if (schedule_parameters.contains(param_name)) {
                for (auto perturbation : global_noise_map[param_name]) {
                    double original_value = schedule_parameters[param_name].cast<double>();
                    double new_value = perturbation.attr("perturb")(original_value).cast<double>();
                    schedule_parameters[param_name] = new_value;
                }
            }
        }
        schedule.attr("set_parameters")(schedule_parameters);
        schedule_parameters = schedule.attr("get_parameters")();
    }

    // Pre-process the Python objects
    py::object initial_state = functional.attr("initial_state");
    py::object hamiltonians_full = schedule.attr("hamiltonians");
    py::list hamiltonians_keys = hamiltonians_full.attr("keys")();
    py::list hamiltonians_values = hamiltonians_full.attr("values")();
    py::object steps = schedule.attr("tlist");
    int n_qubits = schedule.attr("nqubits").cast<int>();

    // Get parameters
    QiliSimConfig config = parse_solver_params(solver_params);
    set_seed_from_config(config);
    if (functional.attr("store_intermediate_results").cast<bool>()) {
        config.set_store_intermediate_results(true);
    }

    qilisdk::log_debug("[QiliSim, C++] Analog evolution: " + std::to_string(n_qubits) + " qubits, " + std::to_string(py::len(steps)) + " time steps, method=" + config.get_time_evolution_method());

    // Non-Markovian noise can't be applied as per-gate channels, so it has its own path
    if (has_non_markovian_noise(noise_model)) {
        return execute_analog_evolution_with_non_markovian_noise(functional, schedule, readout, noise_model, config);
    }

    // A scalable method, so we should never construct any matrix or state
    if (config.get_time_evolution_method() == "variational_exponential") {
        qilisdk::log_trace("[QiliSim, C++] Using matrix-free variational exponential ansatz");
        // Ensure that the initial state is a plus state (a InitialState)
        if (!py::isinstance(initial_state, InitialState) || initial_state.attr("name").cast<std::string>() != "UNIFORM") {
            throw py::value_error("Initial state must be a InitialState.UNIFORM instance for the variational annealing method.");
        }

        // Parse things
        std::vector<MatrixFreeHamiltonian> hamiltonians = parse_hamiltonians_matrix_free(n_qubits, hamiltonians_values);
        ExponentialAnsatz rho_t(n_qubits, config.get_order(), config.get_shots(), config.get_warmups());
        std::vector<std::vector<double>> parameters_list = parse_coefficients(schedule, hamiltonians_keys, steps);
        std::vector<double> step_list = parse_time_steps(steps);

        // Make sure the first Hamiltonian only has X terms
        for (const auto& [ps, coeff] : hamiltonians[0].get_operators()) {
            if ((ps.x_mask.count() + ps.z_mask.count()) != ps.x_mask.count()) {
                throw py::value_error("The first Hamiltonian in the schedule must only contain X terms for the variational annealing method.");
            }
        }

        // Make sure the last Hamiltonian only has Z terms
        for (const auto& [ps, coeff] : hamiltonians.back().get_operators()) {
            if ((ps.x_mask.count() + ps.z_mask.count()) != ps.z_mask.count()) {
                throw py::value_error("The last Hamiltonian in the schedule must only contain Z terms for the variational annealing method.");
            }
        }

        // Run the evolution
        std::vector<ExponentialAnsatz> intermediate_states;
        time_evolution_variational_exponential(rho_t, hamiltonians, parameters_list, step_list, config, intermediate_states);

        // Construct the result object
        py::object result = construct_result_object(rho_t, readout, n_qubits);

        // If we have intermediates, process them too
        if (config.get_store_intermediate_results()) {
            py::list inter_results;
            for (const auto& state_intermediate : intermediate_states) {
                inter_results.append(construct_result_object(state_intermediate, readout, n_qubits));
            }
            return FunctionalResult("readout_results"_a = result, "intermediate_results"_a = inter_results);
        }
        return FunctionalResult("readout_results"_a = result);

        // In all of these methods the state is fully stored
    } else {
        qilisdk::log_trace("[QiliSim, C++] Using full-state evolution (method=" + config.get_time_evolution_method() + ")");
        // Matrix-free methods keep the state dense throughout, the others need it as a sparse matrix
        bool matrix_free = config.get_time_evolution_method() == "integrate_rk4_matrix_free" || config.get_time_evolution_method() == "integrate_rk45_matrix_free" || config.get_time_evolution_method() == "arnoldi_matrix_free";
        SparseMatrix rho_0;
        DenseMatrix rho_t;
        if (matrix_free) {
            rho_t = parse_initial_state_as_dense(initial_state, n_qubits, config);
        } else {
            rho_0 = parse_initial_state(initial_state, config.get_atol(), n_qubits);

            // Start the evolution from a normalized state, unless the user opts out
            if (config.get_normalize_state()) {
                normalize_state(rho_0);
            }
        }
        int nqubits = static_cast<int>(std::log2(matrix_free ? rho_t.rows() : rho_0.rows()));
        // Parse the time steps before the noise model so time-dependent Lindblad rates can be
        // evaluated at the schedule time points.
        std::vector<double> step_list = parse_time_steps(steps);
        NoiseModelCpp noise_model_cpp = parse_noise_model(noise_model, nqubits, config.get_atol(), py::none(), &step_list);
        std::vector<std::vector<double>> parameters_list = parse_coefficients(schedule, hamiltonians_keys, steps);

        // Depending on the method, call the internal implementation
        std::vector<DenseMatrix> intermediate_rhos;
        bool state_is_trajectories = false;
        std::vector<double> expectation_values;
        if (matrix_free) {
            // Parse the Hamiltonians
            std::vector<MatrixFreeHamiltonian> hamiltonians = parse_hamiltonians_matrix_free(nqubits, hamiltonians_values);
            if (hamiltonians.size() != parameters_list.size()) {
                throw py::value_error("Number of Hamiltonians does not match number of parameter lists");
            }

            // Call the implementation
            time_evolution_matrix_free(hamiltonians, parameters_list, step_list, noise_model_cpp, config, rho_t, intermediate_rhos, &state_is_trajectories);

        } else if (config.get_time_evolution_method() == "integrate_rk4" || config.get_time_evolution_method() == "arnoldi" || config.get_time_evolution_method() == "direct") {
            // Parse the Hamiltonians
            std::vector<SparseMatrix> hamiltonians = parse_hamiltonians(hamiltonians_values, config.get_atol(), nqubits);
            if (hamiltonians.size() != parameters_list.size()) {
                throw py::value_error("Number of Hamiltonians does not match number of parameter lists");
            }

            // Call the implementation
            time_evolution(rho_0, hamiltonians, parameters_list, step_list, noise_model_cpp, config, rho_t, intermediate_rhos, &state_is_trajectories);

        } else {
            throw py::value_error("Unknown time evolution method: " + config.get_time_evolution_method());  // GCOV_EXCL_LINE
        }

        // Construct the result object
        std::vector<bool> qubits_to_measure(n_qubits, true);
        py::object result = construct_result_object(rho_t, readout, noise_model_cpp, n_qubits, config, qubits_to_measure, state_is_trajectories);
        bool store_intermediate_results = functional.attr("store_intermediate_results").cast<bool>();

        // If we have intermediates, process them too
        if (store_intermediate_results) {
            py::list inter_results;
            for (size_t step = 0; step < intermediate_rhos.size(); ++step) {
                auto& rho_intermediate = intermediate_rhos[step];
                inter_results.append(construct_result_object(rho_intermediate, readout, noise_model_cpp, n_qubits, config, qubits_to_measure, state_is_trajectories));
            }
            return FunctionalResult("readout_results"_a = result, "intermediate_results"_a = inter_results);
        }
        return FunctionalResult("readout_results"_a = result);
    }
}

// The public execute_sampling
py::object QiliSimCpp::execute_quantum_reservoir(const py::object& functional, const py::object& readout, const py::object& noise_model, const py::dict& solver_params) {
    /*
    Execute a sampling functional using a simple statevector simulator.
    Note that this is just the wrapper mapping the Python objects to C++ objects.
    For the actual implementation, see the method execute_sampling_internal.

    Args:
        functional (py::object): The Sampling functional to execute.
        readout (py::object): A list with readout
        noise_model (py::object): The noise model to apply during simulation.
        initial_state (py::object): The initial state as a QTensor or none.
        solver_params (py::dict): Solver parameters, including 'max_cache_size'.

    Returns:
        SamplingResult: A result object containing the measurement samples and computed probabilities.

    Raises:
        py::value_error: If functional is not a Sampling instance.
        py::value_error: If nqubits is non-positive.
        py::value_error: If shots is non-positive.
    */

    // Ensure that the functional is of the correct type
    if (!py::isinstance(functional, QuantumReservoir)) {
        throw py::value_error("The provided functional is not a QuantumReservoir instance");
    }

    // Get info from the functional
    int n_qubits = functional.attr("nqubits").cast<int>();

    // Get parameters
    QiliSimConfig config = parse_solver_params(solver_params);
    set_seed_from_config(config);

    // Sanity checks
    if (n_qubits <= 0) {
        throw py::value_error("nqubits must be positive.");
    }

    // For now we don't support non-Markovian noise for quantum reservoirs
    if (has_non_markovian_noise(noise_model)) {
        throw py::value_error("Non-Markovian noise is not supported for quantum reservoirs yet");
    }

    // Reservoirs carry a density matrix between layers, so only the statevector methods can run their circuits
    bool statevector_method = config.get_digital_method() == "statevector" || config.get_digital_method() == "statevector_matrix_free";
    for (py::handle step : functional.attr("reservoir_layer")) {
        if (!statevector_method && py::isinstance(step, Circuit)) {
            throw py::value_error("Unsupported digital method for reservoirs: " + config.get_digital_method() + ". Use a statevector method instead.");
        }
    }

    qilisdk::log_debug("[QiliSim, C++] Quantum reservoir: " + std::to_string(n_qubits) + " qubits, " + std::to_string(py::len(functional.attr("input_per_layer"))) + " layers");

    // Parse the Python objects into C++ objects
    std::vector<bool> qubits_to_measure(n_qubits, true);
    NoiseModelCpp noise_model_cpp = parse_noise_model(noise_model, n_qubits, config.get_atol());
    py::object initial_state = functional.attr("initial_state");
    SparseMatrix rho_0 = parse_initial_state(initial_state, config.get_atol(), n_qubits);

    // Start the evolution from a normalized state, unless the user opts out
    if (config.get_normalize_state()) {
        normalize_state(rho_0);
    }

    // Ensure state is always a density matrix
    DenseMatrix state;
    if (rho_0.cols() == 1) {
        DenseMatrix ket = DenseMatrix(rho_0);
        state = ket * ket.adjoint();
    } else {
        state = DenseMatrix(rho_0);
    }

    // In Monte Carlo mode we sample once and then carry that ensemble through each layer
    bool trajectory_mode = config.get_monte_carlo();
    if (trajectory_mode) {
        state = sample_from_density_matrix(state, config.get_num_monte_carlo_trajectories(), config.next_seed());
    }

    // For each layer of the reservoir
    py::list inter_results;
    int layer_index = 0;
    for (py::handle input_handler : functional.attr("input_per_layer")) {
        qilisdk::log_trace("[QiliSim, C++] Reservoir layer " + std::to_string(++layer_index));
        py::object input_dict = py::reinterpret_borrow<py::object>(input_handler);
        functional.attr("reservoir_layer").attr("set_parameters")(input_dict);

        // For everything in this layer
        for (py::handle step_handler : functional.attr("reservoir_layer")) {
            py::object step = py::reinterpret_borrow<py::object>(step_handler);

            // If it's a digital layer
            if (py::isinstance(step, Circuit)) {
                // Get the gate list
                std::vector<Gate> gates = parse_gates(step, config.get_atol(), noise_model);

                // If we have any exponential gates, we need to force renormalization
                // (unless the user has explicitly disabled state normalization altogether)
                if (config.get_normalize_state()) {
                    for (const auto& gate : gates) {
                        if (!gate.is_normalized()) {
                            config.set_normalize_after_gate(true);
                            break;
                        }
                    }
                }

                // Pass everything to the internal implementation
                std::map<std::string, int> counts;
                std::vector<py::object> intermediate_results;
                if (config.get_digital_method() == "statevector_matrix_free") {
                    sampling_matrix_free(gates, n_qubits, noise_model_cpp, state, intermediate_results, config, readout, nullptr, trajectory_mode);
                } else if (config.get_digital_method() == "statevector") {
                    sampling(gates, n_qubits, noise_model_cpp, state, intermediate_results, config, readout, nullptr, trajectory_mode);
                } else {
                    // GCOV_EXCL_START (any other method is rejected before the first layer runs)
                    throw py::value_error("Unsupported sampling method for reservoirs: " + config.get_digital_method());
                    // GCOV_EXCL_STOP
                }

                // If we have a time evolution layer
            } else if (py::isinstance(step, Schedule)) {
                // Check if we need to perturb the parameters
                if (!noise_model.is_none()) {
                    step = py::module_::import("copy").attr("deepcopy")(step);
                    py::dict schedule_parameters = step.attr("get_parameters")();
                    py::dict global_noise_map = noise_model.attr("global_perturbations");
                    for (auto item : global_noise_map) {
                        py::handle param_name = item.first;
                        if (schedule_parameters.contains(param_name)) {
                            for (auto perturbation : global_noise_map[param_name]) {
                                double original_value = schedule_parameters[param_name].cast<double>();
                                double new_value = perturbation.attr("perturb")(original_value).cast<double>();
                                schedule_parameters[param_name] = new_value;
                            }
                        }
                    }
                    step.attr("set_parameters")(schedule_parameters);
                    schedule_parameters = step.attr("get_parameters")();
                }

                // Parse the objects
                py::object hamiltonians_full = step.attr("hamiltonians");
                py::list hamiltonians_keys = hamiltonians_full.attr("keys")();
                py::list hamiltonians_values = hamiltonians_full.attr("values")();
                py::object steps = step.attr("tlist");
                std::vector<std::vector<double>> parameters_list = parse_coefficients(step, hamiltonians_keys, steps);
                std::vector<double> step_list = parse_time_steps(steps);

                // Depending on the method, call the internal implementation
                std::vector<DenseMatrix> intermediate_rhos;
                if (config.get_time_evolution_method() == "integrate_rk4_matrix_free" || config.get_time_evolution_method() == "integrate_rk45_matrix_free" || config.get_time_evolution_method() == "arnoldi_matrix_free") {
                    // Parse the Hamiltonians
                    int n_qubits = functional.attr("nqubits").cast<int>();
                    std::vector<MatrixFreeHamiltonian> hamiltonians = parse_hamiltonians_matrix_free(n_qubits, hamiltonians_values);
                    if (hamiltonians.size() != parameters_list.size()) {
                        throw py::value_error("Number of Hamiltonians does not match number of parameter lists");
                    }
                    for (size_t h_ind = 0; h_ind < hamiltonians.size(); ++h_ind) {
                        if (parameters_list[h_ind].size() != step_list.size()) {
                            throw py::value_error("Number of parameters for Hamiltonian " + std::to_string(h_ind) + " does not match number of time steps");
                        }
                    }

                    // Call the implementation
                    time_evolution_matrix_free(hamiltonians, parameters_list, step_list, noise_model_cpp, config, state, intermediate_rhos, nullptr, trajectory_mode);

                } else if (config.get_time_evolution_method() == "integrate_rk4" || config.get_time_evolution_method() == "arnoldi" || config.get_time_evolution_method() == "direct") {
                    // Parse the Hamiltonians
                    std::vector<SparseMatrix> hamiltonians = parse_hamiltonians(hamiltonians_values, config.get_atol(), n_qubits);
                    if (hamiltonians.size() != parameters_list.size()) {
                        throw py::value_error("Number of Hamiltonians does not match number of parameter lists");
                    }
                    for (size_t h_ind = 0; h_ind < hamiltonians.size(); ++h_ind) {
                        if (parameters_list[h_ind].size() != step_list.size()) {
                            throw py::value_error("Number of parameters for Hamiltonian " + std::to_string(h_ind) + " does not match number of time steps");
                        }
                    }

                    // Call the implementation
                    time_evolution(state.sparseView(), hamiltonians, parameters_list, step_list, noise_model_cpp, config, state, intermediate_rhos, nullptr, trajectory_mode);

                } else {
                    throw py::value_error("Unknown time evolution method: " + config.get_time_evolution_method());
                }
            }

            // Stop if it's NaN
            if (!state.allFinite()) {
                throw py::value_error("State has become NaN during evolution. Consider increasing the atol or adaptive_tol parameters.");
            }
        }

        // Ensure state is a density matrix after each layer
        if (!trajectory_mode && state.cols() == 1) {
            state = state * state.adjoint();
        }

        // Set the number of threads (to construct the density matrix faster)
        Eigen::setNbThreads(config.get_num_threads());

        // Build the layer result
        inter_results.append(construct_result_object(state, readout, noise_model_cpp, n_qubits, config, qubits_to_measure, trajectory_mode));

        // Reset qubits
        if (!functional.attr("reservoir_layer").attr("qubits_to_reset").is_none()) {
            std::set<int> qubits_set;
            for (const auto& item : functional.attr("reservoir_layer").attr("qubits_to_reset")) {
                qubits_set.insert(item.cast<int>());
            }
            if (!qubits_set.empty()) {
                uint64_t reset_mask = 0ULL;
                for (int q : qubits_set) {
                    if (q < 0 || q >= n_qubits) {
                        throw py::value_error("Invalid qubit indices in qubits_to_reset");
                    }
                    reset_mask |= (1ULL << (n_qubits - 1 - q));
                }
                if (trajectory_mode) {
                    state = reset_trajectories(state, reset_mask, config.next_seed());
                } else {
                    DenseMatrix reset_rho = DenseMatrix::Zero(state.rows(), state.cols());
                    for (Eigen::Index row = 0; row < state.rows(); ++row) {
                        for (Eigen::Index col = 0; col < state.cols(); ++col) {
                            if (state(row, col) == Complex(0.0, 0.0)) {
                                continue;
                            }
                            const uint64_t urow = static_cast<uint64_t>(row);
                            const uint64_t ucol = static_cast<uint64_t>(col);
                            if (((urow ^ ucol) & reset_mask) != 0ULL) {
                                continue;
                            }
                            const Eigen::Index out_row = static_cast<Eigen::Index>(urow & ~reset_mask);
                            const Eigen::Index out_col = static_cast<Eigen::Index>(ucol & ~reset_mask);
                            reset_rho(out_row, out_col) += state(row, col);
                        }
                    }
                    state = std::move(reset_rho);
                }
            }
        }
    }

    // Construct the final result object
    py::slice slice(0, -1, 1);
    return FunctionalResult(py::arg("readout_results") = inter_results[py::int_(-1)], py::arg("intermediate_results") = inter_results[slice]);
}

#pragma GCC visibility pop

// GCOV_EXCL_BR_STOP
