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
#include <pybind11/embed.h>
#include <map>
#include <string>
#include "../../../src/qilisdk_cpp/backends/qilisim/qilisim.h"

namespace py = pybind11;

// Per-shot simulation of circuits that measure onto classical bits
class BranchingTest : public ::testing::Test {
   protected:
    QiliSimCpp sim;

    void SetUp() override {
        py::gil_scoped_acquire gil;
        py::exec(R"(
from qilisdk.analog.hamiltonian import Z as PauliZ
from qilisdk.digital.circuit import Circuit
from qilisdk.digital.gates import CNOT, H, M, T, X
from qilisdk.functionals.digital_propagation import DigitalPropagation
from qilisdk.noise import BitFlip, EnvironmentNoise, NoiseModel, ReadoutAssignment
from qilisdk.readout import SamplingReadout, StateTomographyReadout
        )");
    }

    // Run the circuit built by the given Python code into `_circuit`, and return its samples
    std::map<std::string, int> run(const std::string& circuit_code, py::dict params, int nshots = 400, bool expand_samples = true, py::object noise_model = py::none()) {
        py::gil_scoped_acquire gil;
        py::exec(circuit_code);
        params["seed"] = 11;
        py::list readout;
        readout.append(py::globals()["SamplingReadout"](nshots, expand_samples));
        py::object functional = py::globals()["DigitalPropagation"](py::globals()["_circuit"]);
        py::object result = sim.execute_digital_propagation(functional, readout, noise_model, py::none(), params);
        std::map<std::string, int> samples;
        for (auto item : result.attr("get_samples")().cast<py::dict>()) {
            samples[item.first.cast<std::string>()] = item.second.cast<int>();
        }
        return samples;
    }

    static py::dict method(const std::string& name) {
        py::dict params;
        params["digital_method"] = py::str(name);
        return params;
    }
};

// The CNOT copies whatever the mid-circuit measurement found, so the bit agrees with both final qubits
static const char* COPY_CIRCUIT = R"(
_circuit = Circuit(2, nbits=1)
_circuit.add([H(0), M(0, onto=0), CNOT(0, 1), M(0, 1)])
)";

static void expect_correlated_copy(const std::map<std::string, int>& samples) {
    ASSERT_EQ(samples.size(), 2u);
    EXPECT_GT(samples.at("00|0"), 140);
    EXPECT_GT(samples.at("11|1"), 140);
}

TEST_F(BranchingTest, Statevector_MidCircuitBitIsCorrelatedWithItsShot) {
    expect_correlated_copy(run(COPY_CIRCUIT, method("statevector")));
}

TEST_F(BranchingTest, MatrixFree_MidCircuitBitIsCorrelatedWithItsShot) {
    expect_correlated_copy(run(COPY_CIRCUIT, method("statevector_matrix_free")));
}

TEST_F(BranchingTest, Stabilizer_MidCircuitBitIsCorrelatedWithItsShot) {
    expect_correlated_copy(run(COPY_CIRCUIT, method("stabilizer")));
}

TEST_F(BranchingTest, MPS_MidCircuitBitIsCorrelatedWithItsShot) {
    expect_correlated_copy(run(COPY_CIRCUIT, method("mps")));
}

TEST_F(BranchingTest, Stabilizer_SumOfStatesKeepsAndDropsDeterministicTerms) {
    // H T H is a sum of |0> and |1> terms, each of which has a deterministic outcome
    auto samples = run(R"(
_circuit = Circuit(2, nbits=1)
_circuit.add([H(0), T(0), H(0), M(0, onto=0), CNOT(0, 1), M(1)])
)",
                       method("stabilizer"), 2000);
    ASSERT_EQ(samples.size(), 2u);
    EXPECT_NEAR(samples.at("_0|0") / 2000.0, 0.854, 0.04);
}

TEST_F(BranchingTest, MeasurementAtStartAndNoFinalMeasurementsReadEveryQubit) {
    // With no gates before it the first segment is empty, and with no final measurements every qubit is read
    auto samples = run(R"(
_circuit = Circuit(2, nbits=2)
_circuit.add([M(0, onto=1), X(0), X(1)])
)",
                       method("statevector"), 50, false);
    EXPECT_EQ(samples, (std::map<std::string, int>{{"11|00", 50}}));
}

TEST_F(BranchingTest, UnstoredMidCircuitMeasurementStillCollapses) {
    auto samples = run(R"(
_circuit = Circuit(1, nbits=1)
_circuit.add([H(0), M(0), H(0), M(0, onto=0)])
)",
                       method("statevector"));
    ASSERT_EQ(samples.size(), 2u);
    EXPECT_GT(samples.at("0|0"), 140);
}

TEST_F(BranchingTest, DensityMatrixAndTrajectoryNoiseAreProjected) {
    // The bit flip after X leaves qubit 0 as 0 one time in five
    const char* circuit = R"(
_circuit = Circuit(2, nbits=1)
_circuit.add([X(0), M(0, onto=0), CNOT(0, 1), M(0, 1)])
_noise = NoiseModel()
_noise.add(BitFlip(probability=0.2), gate=X)
)";
    py::dict density_matrix = method("statevector");
    py::dict trajectories = method("statevector");
    trajectories["monte_carlo"] = true;
    trajectories["num_monte_carlo_trajectories"] = 400;
    for (py::dict params : {density_matrix, trajectories}) {
        py::gil_scoped_acquire gil;
        py::exec(circuit);
        auto samples = run(circuit, params, 1000, true, py::globals()["_noise"]);
        ASSERT_EQ(samples.size(), 2u);
        EXPECT_NEAR(samples.at("00|0") / 1000.0, 0.2, 0.05);
        EXPECT_NEAR(samples.at("11|1") / 1000.0, 0.8, 0.05);
    }
}

TEST_F(BranchingTest, ReadoutErrorFlipsTheRecordedBitWhereTheMethodAppliesIt) {
    const char* circuit = R"(
_circuit = Circuit(2, nbits=1)
_circuit.add([M(0, onto=0), CNOT(0, 1), M(1)])
_noise = NoiseModel()
_noise.add(ReadoutAssignment(p01=0.3, p10=0.0), qubits=[0])
)";
    py::object noise;
    {
        py::gil_scoped_acquire gil;
        py::exec(circuit);
        noise = py::globals()["_noise"];
    }
    auto flipped = run(circuit, method("statevector"), 1000, true, noise);
    ASSERT_EQ(flipped.size(), 2u);
    EXPECT_NEAR(flipped.at("_0|1") / 1000.0, 0.3, 0.05);

    auto unflipped = run(circuit, method("stabilizer"), 1000, true, noise);
    EXPECT_EQ(unflipped, (std::map<std::string, int>{{"_0|0", 1000}}));
}

TEST_F(BranchingTest, OnlySamplingReadoutsAreSupported) {
    py::gil_scoped_acquire gil;
    py::exec(COPY_CIRCUIT);
    py::list readout;
    readout.append(py::globals()["StateTomographyReadout"]());
    py::object functional = py::globals()["DigitalPropagation"](py::globals()["_circuit"]);
    EXPECT_THROW(sim.execute_digital_propagation(functional, readout, py::none(), py::none(), method("statevector")), py::value_error);
}

TEST_F(BranchingTest, NonMarkovianNoiseIsNotSupported) {
    py::gil_scoped_acquire gil;
    py::exec(R"(
_circuit = Circuit(1, nbits=1)
_circuit.add([X(0), M(0, onto=0)])
_noise = NoiseModel()
_noise.add(EnvironmentNoise(n_environment_qubits=1, couplings=[(1.0, PauliZ(0), PauliZ(0))]))
_noise.noise_config.set_gate_time(X, 0.1)
    )");
    py::list readout;
    readout.append(py::globals()["SamplingReadout"](10));
    py::object functional = py::globals()["DigitalPropagation"](py::globals()["_circuit"]);
    try {
        sim.execute_digital_propagation(functional, readout, py::globals()["_noise"], py::none(), py::dict());
        FAIL() << "Expected NotImplementedError";  // GCOV_EXCL_LINE
    } catch (py::error_already_set& e) {
        EXPECT_TRUE(e.matches(PyExc_NotImplementedError));
    }
}

// GCOV_EXCL_BR_STOP
