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
#include "pybind.h"
#include "logging.h"

// GCOV_EXCL_BR_START

#pragma GCC visibility push(default)

py::object numpy_array;
py::object numpy_array_type;
py::object csrmatrix;
py::object cscmatrix;
py::object coomatrix;
py::object sparray;
py::dtype dtype;
py::object py_complex;
py::object logger;
py::object logger_core;
py::object QUBO;
py::object BaseVariable;
py::object QTensor;
py::object InitialState;
py::object Hamiltonian;
py::object PauliOperator;
py::object NoiseModel;
py::object SupportsStaticKraus;
py::object SupportsStaticLindblad;
py::object SupportsTimeDerivedKraus;
py::object SupportsTimeDerivedLindblad;
py::object ReadoutAssignment;
py::object EnvironmentNoise;
py::object NoiseConfig;
py::object Circuit;
py::object ClassicallyConditioned;
py::object Schedule;
py::object DigitalPropagation;
py::object AnalogEvolution;
py::object QuantumReservoir;
py::object FunctionalResult;
py::object ExpectationReadout;
py::object ReadoutMethod;
py::object SamplingReadout;
py::object StateTomographyReadout;
py::object SamplingReadoutResult;
py::object ExpectationReadoutResult;
py::object StateTomographyReadoutResult;
py::object ReadoutResult;
py::object ReadoutCompositeResults;

void initialize_all_pybind_types() {
    QUBO = py::module_::import("qilisdk.core.model").attr("QUBO");
    BaseVariable = py::module_::import("qilisdk.core.variables").attr("BaseVariable");
    Circuit = py::module_::import("qilisdk.digital.circuit").attr("Circuit");
    ClassicallyConditioned = py::module_::import("qilisdk.digital.gates").attr("ClassicallyConditioned");
    Schedule = py::module_::import("qilisdk.analog.schedule").attr("Schedule");
    DigitalPropagation = py::module_::import("qilisdk.functionals.digital_propagation").attr("DigitalPropagation");
    AnalogEvolution = py::module_::import("qilisdk.functionals.analog_evolution").attr("AnalogEvolution");
    QuantumReservoir = py::module_::import("qilisdk.algorithms.quantum_reservoirs").attr("QuantumReservoir");
    FunctionalResult = py::module_::import("qilisdk.functionals.functional_result").attr("FunctionalResult");
    ExpectationReadout = py::module_::import("qilisdk.readout.readout").attr("ExpectationReadout");
    ReadoutMethod = py::module_::import("qilisdk.readout.readout").attr("ReadoutMethod");
    SamplingReadout = py::module_::import("qilisdk.readout.readout").attr("SamplingReadout");
    StateTomographyReadout = py::module_::import("qilisdk.readout.readout").attr("StateTomographyReadout");
    ExpectationReadoutResult = py::module_::import("qilisdk.readout.readout_result").attr("ExpectationReadoutResult");
    ReadoutResult = py::module_::import("qilisdk.readout.readout_result").attr("ReadoutResult");
    SamplingReadoutResult = py::module_::import("qilisdk.readout.readout_result").attr("SamplingReadoutResult");
    StateTomographyReadoutResult = py::module_::import("qilisdk.readout.readout_result").attr("StateTomographyReadoutResult");
    ReadoutCompositeResults = py::module_::import("qilisdk.readout.readout_result").attr("ReadoutCompositeResults");
    QTensor = py::module_::import("qilisdk.core.qtensor").attr("QTensor");
    InitialState = py::module_::import("qilisdk.core.qtensor").attr("InitialState");
    Hamiltonian = py::module_::import("qilisdk.analog.hamiltonian").attr("Hamiltonian");
    PauliOperator = py::module_::import("qilisdk.analog.hamiltonian").attr("PauliOperator");
    NoiseModel = py::module_::import("qilisdk.noise.noise_model").attr("NoiseModel");
    SupportsStaticKraus = py::module_::import("qilisdk.noise.protocols").attr("SupportsStaticKraus");
    SupportsStaticLindblad = py::module_::import("qilisdk.noise.protocols").attr("SupportsStaticLindblad");
    SupportsTimeDerivedKraus = py::module_::import("qilisdk.noise.protocols").attr("SupportsTimeDerivedKraus");
    SupportsTimeDerivedLindblad = py::module_::import("qilisdk.noise.protocols").attr("SupportsTimeDerivedLindblad");
    ReadoutAssignment = py::module_::import("qilisdk.noise.readout_assignment").attr("ReadoutAssignment");
    EnvironmentNoise = py::module_::import("qilisdk.noise.environment_noise").attr("EnvironmentNoise");
    NoiseConfig = py::module_::import("qilisdk.noise.noise_config").attr("NoiseConfig");
    initialize_external_pybind_types();
}

void initialize_external_pybind_types() {
    numpy_array = py::module_::import("numpy").attr("array");
    numpy_array_type = py::module_::import("numpy").attr("ndarray");
    csrmatrix = py::module_::import("scipy.sparse").attr("csr_matrix");
    cscmatrix = py::module_::import("scipy.sparse").attr("csc_matrix");
    coomatrix = py::module_::import("scipy.sparse").attr("coo_matrix");
    sparray = py::module_::import("scipy.sparse").attr("sparray");
    dtype = py::dtype("complex128");
    py_complex = py::module_::import("builtins").attr("complex");
    logger = py::module_::import("loguru").attr("logger");
    logger_core = logger.attr("_core");
    qilisdk::refresh_log_level();
}

// Logging functions
void warning(std::string message) {
    if (logger) {
        logger.attr("warning")(message);
    }
}
void info(std::string message) {
    if (logger) {
        logger.attr("info")(message);
    }
}
void error(std::string message) {
    if (logger) {
        logger.attr("error")(message);
    }
}

void check_signals() {
    /*
    Run any pending Python signal handlers, so that a Ctrl-C (or any other signal) interrupts a
    long-running C++ routine instead of only being raised once it returns to Python.

    Cheap enough to call once per iteration of a simulation loop: with no signal pending it is a
    flag check, and it is a no-op when called from a thread other than the main one.

    Raises:
        py::error_already_set: If a signal handler raised, e.g. KeyboardInterrupt for SIGINT.
    */
    if (PyErr_CheckSignals() != 0) {
        throw py::error_already_set();
    }
}

// GCOVR_EXCL_START
void finalize_all_pybind_types() {
    QUBO = py::object();
    BaseVariable = py::object();
    Circuit = py::object();
    ClassicallyConditioned = py::object();
    Schedule = py::object();
    DigitalPropagation = py::object();
    AnalogEvolution = py::object();
    QuantumReservoir = py::object();
    FunctionalResult = py::object();
    ExpectationReadout = py::object();
    ReadoutMethod = py::object();
    SamplingReadout = py::object();
    StateTomographyReadout = py::object();
    ExpectationReadoutResult = py::object();
    ReadoutResult = py::object();
    SamplingReadoutResult = py::object();
    StateTomographyReadoutResult = py::object();
    ReadoutCompositeResults = py::object();
    QTensor = py::object();
    InitialState = py::object();
    Hamiltonian = py::object();
    PauliOperator = py::object();
    NoiseModel = py::object();
    SupportsStaticKraus = py::object();
    SupportsStaticLindblad = py::object();
    SupportsTimeDerivedKraus = py::object();
    SupportsTimeDerivedLindblad = py::object();
    ReadoutAssignment = py::object();
    EnvironmentNoise = py::object();
    NoiseConfig = py::object();
    numpy_array = py::object();
    numpy_array_type = py::object();
    csrmatrix = py::object();
    cscmatrix = py::object();
    coomatrix = py::object();
    sparray = py::object();
    dtype = py::object();
    py_complex = py::object();
    logger = py::object();
    logger_core = py::object();
    qilisdk::refresh_log_level();
}
// GCOVR_EXCL_STOP

#pragma GCC visibility pop

// GCOV_EXCL_BR_STOP
