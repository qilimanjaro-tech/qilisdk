# Copyright 2026 Qilimanjaro Quantum Tech
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A circuit has to give the same samples however it is simulated, transpiled or exported."""

import numpy as np
import pytest

from qilisdk.backends import DigitalMethod, ExecutionConfig, MonteCarloConfig, QiliSim
from qilisdk.digital import CNOT, Barrier, Circuit, CircuitTranspiler, ClassicalRegister, H, M, S, X, Z
from qilisdk.functionals import DigitalPropagation
from qilisdk.readout import Readout
from qilisdk.utils.openqasm import from_qasm2, from_qasm3, to_qasm2, to_qasm3

_SEEDS = range(40)


def _random_circuit(seed: int) -> Circuit:
    """Build a circuit of basis states only, so that its samples are certain, which ends with a measurement."""
    rng = np.random.default_rng(seed)
    registers = [ClassicalRegister(3, "default"), ClassicalRegister(2, "a"), ClassicalRegister(3, "b")]
    circuit = Circuit(3)
    for choice in [*rng.integers(5, size=12), 4]:
        first, second, _ = (int(q) for q in rng.permutation(3))
        if choice == 0:
            circuit.add(X(first))
        elif choice == 1:
            circuit.add([H(first), Z(first), H(first)])
        elif choice == 2:
            circuit.add(CNOT(first, second))
        elif choice == 3:
            circuit.add(Barrier())
        else:
            register = registers[rng.integers(3)]
            bits = [register[int(i)] for i in rng.permutation(len(register))[:2]]
            # The S has no effect on the samples, but is never cancelled so it keeps blocks of measurements apart
            circuit.add([S(first), M(first, second, onto=bits)])
    return circuit


def _samples(circuit: Circuit, **config) -> list[dict[str, int]]:
    result = QiliSim(**config).execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=10))
    return [step.get_samples() for step in (*result.intermediate_results, result)]


@pytest.mark.parametrize("seed", _SEEDS)
def test_samples_do_not_depend_on_the_simulation_method(seed):
    circuit = _random_circuit(seed)
    expected = _samples(
        circuit, digital_simulation_method=DigitalMethod.statevector(combine_single_qubit_gates=False, fuse_gates=False)
    )
    configs = [
        {"execution_config": ExecutionConfig(num_threads=1)},
        {"execution_config": ExecutionConfig(num_threads=4)},
        {"execution_config": ExecutionConfig(monte_carlo=MonteCarloConfig(trajectories=3))},
        {"digital_simulation_method": DigitalMethod.statevector(matrix_free=False)},
        {"digital_simulation_method": DigitalMethod.stabilizer()},
        {"digital_simulation_method": DigitalMethod.mps()},
    ]
    for config in configs:
        assert _samples(circuit, **config) == expected


@pytest.mark.parametrize("seed", _SEEDS)
def test_samples_do_not_depend_on_the_transpiler(seed):
    circuit = _random_circuit(seed)
    expected = _samples(circuit)
    for transpiler in (
        CircuitTranspiler.default(),
        CircuitTranspiler.default(topology=[(0, 1), (1, 2)]),
        CircuitTranspiler.default(topology=[(0, 1), (1, 2), (2, 3), (3, 4)], qubit_mapping={0: 4, 1: 2, 2: 3}),
    ):
        transpiled = transpiler.transpile(circuit).circuit
        assert _samples(transpiled) == expected


@pytest.mark.parametrize("seed", _SEEDS)
def test_samples_do_not_depend_on_an_openqasm_round_trip(seed):
    circuit = _random_circuit(seed)
    expected = _samples(circuit)
    assert _samples(from_qasm2(to_qasm2(circuit))) == expected
    assert _samples(from_qasm3(to_qasm3(circuit))) == expected


def test_transpiling_keeps_a_partial_measurement_final():
    # The gate on qubit 1 used to be moved after the measurement, which then no longer was the final one
    circuit = Circuit(2)
    circuit.add([X(1), M(0)])
    transpiled = CircuitTranspiler.default().transpile(circuit).circuit
    assert isinstance(transpiled.gates[-1], M)
    assert _samples(transpiled) == [{"0_": 10}]


def test_measurements_merge_if_transpiling_cancels_everything_between_them():
    circuit = Circuit(2)
    circuit.add([M(0), X(1), X(1), M(1)])
    assert _samples(circuit) == [{"0_": 10}, {"_0": 10}]
    assert _samples(CircuitTranspiler.default().transpile(circuit).circuit) == [{"00": 10}]


def test_plain_measurement_after_layout_shares_the_bit_of_the_qubit_that_moved():
    # Qubit 0 moved to 2 but keeps storing into bit 0, which is also the bit of the physical qubit 0
    circuit = Circuit(1)
    circuit.add([X(0), M(0)])
    transpiler = CircuitTranspiler.default(topology=[(0, 1), (1, 2)], qubit_mapping={0: 2})
    transpiled = transpiler.transpile(circuit).circuit
    assert _samples(transpiled) == [{"1": 10}]
    transpiled.add(M(1))
    assert _samples(transpiled) == [{"10_": 10}]
    transpiled.add(M(0))
    assert _samples(transpiled) == [{"00_": 10}]
