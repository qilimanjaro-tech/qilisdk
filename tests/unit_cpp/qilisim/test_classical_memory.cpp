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

// GCOV_EXCL_BR_START

#include <gtest/gtest.h>

#include "../../../src/qilisdk_cpp/backends/qilisim/digital/classical_memory.h"
#include "../../../src/qilisdk_cpp/backends/qilisim/digital/sampling.h"
#include "../../../src/qilisdk_cpp/backends/qilisim/utils/random.h"

#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

#include <pybind11/embed.h>

namespace {

using cx = std::complex<double>;
constexpr double kTol = 1e-6;
constexpr double kLoose = 0.05;

SparseMatrix pauliX() {
    SparseMatrix m(2, 2);
    m.insert(0, 1) = cx(1, 0);
    m.insert(1, 0) = cx(1, 0);
    m.makeCompressed();
    return m;
}

SparseMatrix hadamard() {
    double v = 1.0 / std::sqrt(2.0);
    SparseMatrix m(2, 2);
    m.insert(0, 0) = cx(v, 0);
    m.insert(0, 1) = cx(v, 0);
    m.insert(1, 0) = cx(v, 0);
    m.insert(1, 1) = cx(-v, 0);
    m.makeCompressed();
    return m;
}

Gate makeX(int qubit) {
    return Gate("X", pauliX(), {}, {qubit}, {});
}

Gate makeH(int qubit) {
    return Gate("H", hadamard(), {}, {qubit}, {});
}

// A measurement of one qubit that stores its outcome in a classical bit
Gate makeM(int qubit, int bit, bool collapse = true) {
    Gate gate("M", SparseMatrix(), {}, {qubit}, {});
    gate.set_classical_bits({bit});
    gate.set_collapse(collapse);
    return gate;
}

// An X gate only applied when the given bits hold a value, the first bit being the most significant
Gate conditionedX(int qubit, const std::vector<int>& bits, unsigned long long value = 1) {
    Gate gate = makeX(qubit);
    gate.set_condition(bits, value);
    return gate;
}

DenseMatrix zeroState(int n_qubits) {
    DenseMatrix state = DenseMatrix::Zero(1L << n_qubits, 1);
    state(0, 0) = cx(1, 0);
    return state;
}

// The probability of each basis state, from a state vector or a density matrix
std::vector<double> populations(const DenseMatrix& state) {
    std::vector<double> result(state.rows());
    for (long i = 0; i < state.rows(); ++i) {
        result[i] = state.cols() == 1 ? std::norm(state(i, 0)) : std::real(state(i, i));
    }
    return result;
}

NoiseModelCpp dampingNoise(double p) {
    DenseMatrix K0 = DenseMatrix::Zero(2, 2);
    K0(0, 0) = cx(1, 0);
    K0(1, 1) = cx(std::sqrt(1.0 - p), 0);
    DenseMatrix K1 = DenseMatrix::Zero(2, 2);
    K1(0, 1) = cx(std::sqrt(p), 0);
    NoiseModelCpp noise_model;
    noise_model.add_kraus_operators_global({SparseMatrix(K0.sparseView()), SparseMatrix(K1.sparseView())});
    return noise_model;
}

QiliSimConfig baseConfig() {
    QiliSimConfig config;
    config.set_combine_single_qubit_gates(false);
    config.set_normalize_after_gate(false);
    config.set_monte_carlo(false);
    config.set_seed(42);
    config.set_atol(1e-8);
    config.set_max_cache_size(64);
    config.set_num_threads(1);
    return config;
}

QiliSimConfig monteCarloConfig() {
    QiliSimConfig config = baseConfig();
    config.set_monte_carlo(true);
    config.set_num_monte_carlo_trajectories(4000);
    return config;
}

// Run a circuit with the dense or the matrix-free statevector simulator, returning the final density matrix
DenseMatrix run(const std::vector<Gate>& gates, int n_qubits, const QiliSimConfig& config, bool matrix_free, NoiseModelCpp noise_model = NoiseModelCpp(), DenseMatrix state = DenseMatrix()) {
    if (state.size() == 0) {
        state = zeroState(n_qubits);
    }
    std::vector<py::object> intermediate_results;
    py::list readout;
    if (matrix_free) {
        sampling_matrix_free(gates, n_qubits, noise_model, state, intermediate_results, config, readout);
    } else {
        sampling(gates, n_qubits, noise_model, state, intermediate_results, config, readout);
    }
    return state.cols() == 1 ? DenseMatrix(state * state.adjoint()) : state;
}

}  // namespace

TEST(ClassicalMemoryTest, FindsConditionedGates) {
    EXPECT_FALSE(has_conditioned_gates({makeX(0), makeM(0, 0)}));
    EXPECT_TRUE(has_conditioned_gates({makeX(0), conditionedX(0, {0})}));
}

TEST(ClassicalMemoryTest, ConditionOnANonCollapsingMeasurementThrows) {
    EXPECT_THROW(ClassicalMemory({makeM(0, 0, false), conditionedX(0, {0})}, 1), py::value_error);
}

TEST(ClassicalMemoryTest, ConditionAfterTheBitIsOverwrittenByACollapsingMeasurementIsFine) {
    EXPECT_NO_THROW(ClassicalMemory({makeM(0, 0, false), makeM(0, 0), conditionedX(0, {0})}, 1));
}

TEST(ClassicalMemoryTest, MoreThan64ConditionBitsThrows) {
    std::vector<Gate> gates;
    for (int bit = 0; bit < 65; ++bit) {
        gates.push_back(conditionedX(0, {bit}));
    }
    EXPECT_THROW(ClassicalMemory(gates, 1), py::value_error);
}

TEST(ClassicalMemoryTest, CountsTheBitsThatAreLiveAtOnce) {
    // Bits 0 and 1 are written before either is read, while bit 2 is only written after bit 0 is no longer needed
    std::vector<Gate> gates = {makeM(0, 0), makeM(1, 1), conditionedX(2, {0}), makeM(0, 2), conditionedX(2, {1}), conditionedX(2, {2})};
    EXPECT_EQ(ClassicalMemory(gates, 3).get_max_live_bits(), 2);
    // A bit that conditions read but no measurement writes never splits the state
    EXPECT_EQ(ClassicalMemory({conditionedX(0, {0})}, 1).get_max_live_bits(), 0);
}

TEST(ClassicalMemoryTest, BitsThatAreNeverWrittenHoldZero) {
    std::vector<Gate> gates = {conditionedX(0, {0}, 0), conditionedX(1, {0}, 1)};
    for (bool matrix_free : {false, true}) {
        std::vector<double> p = populations(run(gates, 2, baseConfig(), matrix_free));
        EXPECT_NEAR(p[2], 1.0, kTol);
    }
}

// Measuring a qubit in |+> and flipping a second one on the outcome copies the outcome onto it
TEST(ClassicalMemoryTest, ExactSimulationSplitsTheStateByTheOutcome) {
    std::vector<Gate> gates = {makeH(0), makeM(0, 0), conditionedX(1, {0})};
    QiliSimConfig config = baseConfig();
    config.set_normalize_after_gate(true);
    for (bool matrix_free : {false, true}) {
        DenseMatrix rho = run(gates, 2, config, matrix_free);
        EXPECT_NEAR(std::real(rho(0, 0)), 0.5, kTol);
        EXPECT_NEAR(std::real(rho(3, 3)), 0.5, kTol);
        EXPECT_NEAR(std::abs(rho(0, 3)), 0.0, kTol);
    }
}

TEST(ClassicalMemoryTest, MonteCarloSimulationGivesEachTrajectoryItsOwnBits) {
    std::vector<Gate> gates = {makeH(0), makeM(0, 0), conditionedX(1, {0})};
    QiliSimConfig config = monteCarloConfig();
    config.set_normalize_after_gate(true);
    for (bool matrix_free : {false, true}) {
        DenseMatrix rho = run(gates, 2, config, matrix_free, dampingNoise(0.0));
        EXPECT_NEAR(std::real(rho(0, 0)), 0.5, kLoose);
        EXPECT_NEAR(std::real(rho(3, 3)), 0.5, kLoose);
        EXPECT_NEAR(std::real(rho(1, 1)) + std::real(rho(2, 2)), 0.0, kTol);
    }
}

TEST(ClassicalMemoryTest, MonteCarloWithFusedGatesKeepsConditionedGatesApart) {
    std::vector<Gate> gates = {makeH(0), makeM(0, 0), makeH(1), conditionedX(1, {0}), makeH(1)};
    QiliSimConfig config = monteCarloConfig();
    config.set_num_threads(4);
    config.set_fuse_gates(true);
    DenseMatrix rho = run(gates, 2, config, true, dampingNoise(0.0));
    // H X H is Z, which leaves |0> on qubit 1 alone, so qubit 1 ends in |0> whatever the outcome
    EXPECT_NEAR(std::real(rho(0, 0)) + std::real(rho(2, 2)), 1.0, kLoose);
}

TEST(ClassicalMemoryTest, ConditionOnARegisterValue) {
    // Qubits 0 and 1 are measured into bits 0 and 1, and qubit 2 is only flipped when they hold 10
    std::vector<Gate> gates = {makeH(0), makeH(1), makeM(0, 0), makeM(1, 1), conditionedX(2, {0, 1}, 2)};
    for (bool matrix_free : {false, true}) {
        std::vector<double> p = populations(run(gates, 3, baseConfig(), matrix_free));
        EXPECT_NEAR(p[0b000], 0.25, kTol);
        EXPECT_NEAR(p[0b010], 0.25, kTol);
        EXPECT_NEAR(p[0b101], 0.25, kTol);
        EXPECT_NEAR(p[0b110], 0.25, kTol);
    }
}

TEST(ClassicalMemoryTest, NonCollapsingMeasurementBesideATrackedOneLeavesItsQubitAlone) {
    // Qubit 1 is measured in the same block as qubit 0, but without collapse, so it stays in |+>
    std::vector<Gate> gates = {makeH(0), makeH(1), makeM(0, 0), makeM(1, 1, false), conditionedX(2, {0})};
    for (bool matrix_free : {false, true}) {
        DenseMatrix rho = run(gates, 3, baseConfig(), matrix_free);
        EXPECT_NEAR(std::real(rho(0b000, 0b000)), 0.25, kTol);
        EXPECT_NEAR(std::real(rho(0b111, 0b111)), 0.25, kTol);
        EXPECT_NEAR(std::real(rho(0b000, 0b010)), 0.25, kTol);
        EXPECT_NEAR(std::abs(rho(0b000, 0b101)), 0.0, kTol);
    }
}

TEST(ClassicalMemoryTest, ReadoutErrorFlipsTheStoredOutcome) {
    // Resetting |1> on its outcome fails whenever the readout reports 0
    NoiseModelCpp noise_model;
    noise_model.add_readout_error_per_qubit(0, 0.1, 0.1);
    std::vector<Gate> gates = {makeX(0), makeM(0, 0), conditionedX(0, {0})};
    for (bool matrix_free : {false, true}) {
        std::vector<double> exact = populations(run(gates, 1, baseConfig(), matrix_free, noise_model));
        EXPECT_NEAR(exact[0], 0.9, kTol);
        std::vector<double> sampled = populations(run(gates, 1, monteCarloConfig(), matrix_free, noise_model));
        EXPECT_NEAR(sampled[0], 0.9, kLoose);
    }
}

TEST(ClassicalMemoryTest, ResetWithDampingNoiseEndsInZero) {
    // Damping after each gate never undoes a reset, so the qubit always ends in |0>
    std::vector<Gate> gates = {makeH(0), makeM(0, 0), conditionedX(0, {0})};
    for (bool matrix_free : {false, true}) {
        EXPECT_NEAR(populations(run(gates, 1, baseConfig(), matrix_free, dampingNoise(0.5)))[0], 1.0, kTol);
        EXPECT_NEAR(populations(run(gates, 1, monteCarloConfig(), matrix_free, dampingNoise(0.5)))[0], 1.0, kTol);
    }
}

TEST(ClassicalMemoryTest, MonteCarloConditionThatNoTrajectoryMeetsChangesNothing) {
    DenseMatrix mixed = DenseMatrix::Zero(2, 2);
    mixed(0, 0) = cx(0.5, 0);
    mixed(1, 1) = cx(0.5, 0);
    std::vector<Gate> gates = {conditionedX(0, {0})};
    for (bool matrix_free : {false, true}) {
        DenseMatrix rho = run(gates, 1, monteCarloConfig(), matrix_free, NoiseModelCpp(), mixed);
        EXPECT_NEAR(std::real(rho(0, 0)), 0.5, kLoose);
    }
}

TEST(ClassicalMemoryTest, IntermediateResultsSeeEveryBranch) {
    // Qubit 1 is measured while the state is split by the outcome of qubit 0
    std::vector<Gate> gates = {makeH(0), makeM(0, 0), makeH(1), makeM(1, 1), conditionedX(1, {0})};
    for (bool matrix_free : {false, true}) {
        DenseMatrix state = zeroState(2);
        std::vector<py::object> intermediate_results;
        py::list readout;
        readout.append(SamplingReadout("nshots"_a = 100));
        NoiseModelCpp noise_model;
        if (matrix_free) {
            sampling_matrix_free(gates, 2, noise_model, state, intermediate_results, baseConfig(), readout);
        } else {
            sampling(gates, 2, noise_model, state, intermediate_results, baseConfig(), readout);
        }
        ASSERT_EQ(intermediate_results.size(), 2u);
        EXPECT_NEAR(std::real(state.trace()), 1.0, kTol);
    }
}

TEST(ClassicalMemoryTest, NormalizationKeepsTheWeightOfEachBranch) {
    ClassicalMemory memory({makeH(0), makeM(0, 0), makeX(1), conditionedX(1, {0})}, 2);
    memory.start(zeroState(2), false);
    QiliSimConfig config = baseConfig();
    NoiseModelCpp noise_model;
    const SparseMatrix h = makeH(0).get_full_matrix(2);
    memory.apply(0, [&](DenseMatrix& target) { target = h * target; });
    memory.measure({makeH(0), makeM(0, 0), makeX(1), conditionedX(1, {0})}, 1, 1, {true, false}, noise_model, config);
    // Halve the weight of every branch, which normalizing has to undo without changing their ratio
    memory.apply(2, [&](DenseMatrix& target) { target *= 0.5; });
    memory.normalize(false);
    const DenseMatrix& rho = memory.state();
    EXPECT_NEAR(std::real(rho.trace()), 1.0, kTol);
    EXPECT_NEAR(std::real(rho(0, 0)), 0.5, kTol);
    EXPECT_NEAR(std::real(rho(2, 2)), 0.5, kTol);
}

TEST(ClassicalMemoryTest, SplittingTooLargeAStateThrows) {
    // A density matrix of 20 qubits per value of the bit does not fit in any machine
    std::vector<Gate> gates = {makeH(0), makeM(0, 0), conditionedX(1, {0})};
    for (bool matrix_free : {false, true}) {
        DenseMatrix state = zeroState(20);
        std::vector<py::object> intermediate_results;
        py::list readout;
        NoiseModelCpp noise_model;
        if (matrix_free) {
            EXPECT_THROW(sampling_matrix_free(gates, 20, noise_model, state, intermediate_results, baseConfig(), readout), std::runtime_error);
        } else {
            EXPECT_THROW(sampling(gates, 20, noise_model, state, intermediate_results, baseConfig(), readout), std::runtime_error);
        }
    }
}

TEST(ClassicalMemoryTest, CollapsedTrajectoriesReportTheirOutcomes) {
    DenseMatrix trajectories = DenseMatrix::Zero(2, 2);
    trajectories(0, 0) = cx(1, 0);
    trajectories(1, 1) = cx(1, 0);
    std::vector<unsigned long long> outcomes;
    collapse_trajectories(trajectories, 1ULL, 7, &outcomes);
    ASSERT_EQ(outcomes.size(), 2u);
    EXPECT_EQ(outcomes[0], 0ULL);
    EXPECT_EQ(outcomes[1], 1ULL);
}

// GCOV_EXCL_BR_STOP
