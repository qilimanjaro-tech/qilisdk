# Copyright 2025 Qilimanjaro Quantum Tech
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

"""Random dynamic circuits run by QiliSim, checked against a reference that tracks every value of the classical bits."""

import numpy as np
import pytest

from qilisdk.backends.backend_config import DigitalMethod, ExecutionConfig, MonteCarloConfig
from qilisdk.backends.qilisim import QiliSim
from qilisdk.digital import CNOT, RX, RY, Circuit, ClassicalRegister, H, M, Reset, X, Z
from qilisdk.digital.gates import ClassicallyConditioned, Controlled, Gate
from qilisdk.functionals import DigitalPropagation
from qilisdk.noise import NoiseModel, ReadoutAssignment
from qilisdk.readout import Readout

NQUBITS = 3
DATA, FLAG, PEEK = ClassicalRegister(2, "data"), ClassicalRegister(1, "flag"), ClassicalRegister(1, "peek")
CONDITION_BITS = [*DATA, *FLAG]
# Probability of reporting 1 for a 0, and 0 for a 1, on each qubit
READOUT_ERRORS = {0: (0.1, 0.2), 2: (0.05, 0.0)}
_RESET_KRAUS = (np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]]))


def _random_unitary(rng: np.random.Generator) -> Gate:
    q, other = rng.choice(NQUBITS, size=2, replace=False).tolist()
    kind = rng.integers(6)
    if kind == 0:
        return H(q)
    if kind == 1:
        return X(q)
    if kind == 2:
        return RY(q, theta=float(rng.uniform(0, np.pi)))
    if kind == 3:
        return RX(q, theta=float(rng.uniform(0, np.pi)))
    if kind == 4:
        return CNOT(other, q)
    return Controlled(other, basic_gate=Z(q))


def _random_circuit(seed: int) -> Circuit:
    rng = np.random.default_rng(seed)
    circuit = Circuit(NQUBITS)
    for _ in range(14):
        roll = rng.random()
        if roll < 0.2:
            # Collapsing measurements of one or two qubits onto random condition bits
            qubits = rng.choice(NQUBITS, size=int(rng.integers(1, 3)), replace=False).tolist()
            bits = rng.choice(len(CONDITION_BITS), size=len(qubits), replace=False).tolist()
            circuit.add(M(*qubits, onto=[CONDITION_BITS[b] for b in bits]))
        elif roll < 0.25:
            circuit.add(M(int(rng.integers(NQUBITS)), onto=PEEK, collapse=False))
        elif roll < 0.33:
            circuit.add(Reset(*rng.choice(NQUBITS, size=int(rng.integers(1, 3)), replace=False).tolist()))
        elif roll < 0.65:
            gate = _random_unitary(rng)
            choice = rng.integers(3)
            if choice == 0:
                circuit.add(gate.conditioned_on(DATA, value=int(rng.integers(4))))
            else:
                bit = CONDITION_BITS[int(rng.integers(len(CONDITION_BITS)))]
                circuit.add(gate.conditioned_on(bit, value=int(rng.integers(2))))
        else:
            circuit.add(_random_unitary(rng))
    # End on a gate, so the last measurements are mid-circuit ones and the state is returned after them
    circuit.add(H(0))
    return circuit


def _embed(gate: Gate) -> np.ndarray:
    """The matrix of a gate on every qubit, with qubit 0 as the most significant one."""
    matrix, qubits = gate.matrix.dense(), list(gate.qubits)
    full = np.zeros((2**NQUBITS, 2**NQUBITS), dtype=complex)
    for column in range(2**NQUBITS):
        bits = [(column >> (NQUBITS - 1 - q)) & 1 for q in range(NQUBITS)]
        sub_column = int("".join(str(bits[q]) for q in qubits), 2)
        for sub_row in range(2 ** len(qubits)):
            row_bits = list(bits)
            for position, q in enumerate(qubits):
                row_bits[q] = (sub_row >> (len(qubits) - 1 - position)) & 1
            full[int("".join(map(str, row_bits)), 2), column] += matrix[sub_row, sub_column]
    return full


def _reference(circuit: Circuit, readout_errors: dict[int, tuple[float, float]]) -> np.ndarray:
    """Simulate with one density matrix per value of every condition bit, which start at 0."""
    initial = np.zeros((2**NQUBITS, 2**NQUBITS), dtype=complex)
    initial[0, 0] = 1
    branches: dict[tuple[int, ...], np.ndarray] = {(0,) * len(CONDITION_BITS): initial}
    for gate in circuit.gates:
        if isinstance(gate, M):
            if not gate.collapse:
                continue
            for q, bit in zip(gate.qubits, gate.bits):
                position = CONDITION_BITS.index(bit)
                split: dict[tuple[int, ...], np.ndarray] = {}
                for key, rho in branches.items():
                    for outcome in (0, 1):
                        projector = np.diag(
                            [float(((i >> (NQUBITS - 1 - q)) & 1) == outcome) for i in range(2**NQUBITS)]
                        )
                        part = projector @ rho @ projector
                        flip = readout_errors.get(q, (0.0, 0.0))[outcome]
                        for reported, weight in ((outcome, 1 - flip), (1 - outcome, flip)):
                            new_key = (*key[:position], reported, *key[position + 1 :])
                            split[new_key] = split.get(new_key, 0) + weight * part
                branches = split
        elif isinstance(gate, Reset):
            for q in gate.qubits:
                # The Kraus operators |0><0| and |0><1| on the qubit
                kraus = [np.kron(np.kron(np.eye(2**q), k), np.eye(2 ** (NQUBITS - 1 - q))) for k in _RESET_KRAUS]
                branches = {key: sum(k @ rho @ k.T for k in kraus) for key, rho in branches.items()}
        elif isinstance(gate, ClassicallyConditioned):
            unitary = _embed(gate.gate)
            positions = [CONDITION_BITS.index(bit) for bit in gate.bits]
            for key, rho in branches.items():
                if int("".join(str(key[p]) for p in positions), 2) == gate.value:
                    branches[key] = unitary @ rho @ unitary.conj().T
        else:
            unitary = _embed(gate)
            branches = {key: unitary @ rho @ unitary.conj().T for key, rho in branches.items()}
    return sum(branches.values())


def _qilisim_state(circuit: Circuit, readout_errors, method: DigitalMethod, **config) -> np.ndarray:
    noise_model = NoiseModel()
    for qubit, (p01, p10) in readout_errors.items():
        noise_model.add(ReadoutAssignment(p01=p01, p10=p10), qubits=[qubit])
    backend = QiliSim(
        noise_model=noise_model,
        digital_simulation_method=method,
        execution_config=ExecutionConfig(seed=7, **config),
    )
    result = backend.execute(DigitalPropagation(circuit), Readout().with_state_tomography())
    state = result.get_state().dense()
    return state @ state.conj().T if state.shape[1] == 1 else state


def test_reference_matches_a_hand_computed_reset():
    circuit = Circuit(NQUBITS)
    circuit.add([H(0), M(0, onto=FLAG), X(0).conditioned_on(FLAG)])
    expected = np.zeros((8, 8))
    expected[0, 0] = 1
    np.testing.assert_allclose(_reference(circuit, {}), expected, atol=1e-12)


@pytest.mark.parametrize("readout_errors", [{}, READOUT_ERRORS], ids=["ideal", "readout_error"])
@pytest.mark.parametrize("matrix_free", [False, True])
@pytest.mark.parametrize("seed", range(25))
def test_random_dynamic_circuits_match_the_reference(seed, matrix_free, readout_errors):
    circuit = _random_circuit(seed)
    expected = _reference(circuit, readout_errors)
    state = _qilisim_state(circuit, readout_errors, DigitalMethod.statevector(matrix_free=matrix_free))
    np.testing.assert_allclose(state, expected, atol=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_random_dynamic_circuits_match_the_reference_with_monte_carlo(seed):
    circuit = _random_circuit(seed)
    expected = _reference(circuit, READOUT_ERRORS)
    state = _qilisim_state(
        circuit, READOUT_ERRORS, DigitalMethod.statevector(), monte_carlo=MonteCarloConfig(trajectories=4000)
    )
    # The trace distance between the sampled and exact states shrinks as one over the square root of the trajectories
    assert 0.5 * np.abs(np.linalg.eigvalsh(state - expected)).sum() < 0.08


def test_random_circuits_use_every_kind_of_condition():
    gates = [gate for seed in range(25) for gate in _random_circuit(seed).gates]
    conditioned = [gate for gate in gates if isinstance(gate, ClassicallyConditioned)]
    assert {len(gate.bits) for gate in conditioned} == {1, 2}
    assert {gate.value for gate in conditioned} == {0, 1, 2, 3}
    assert any(isinstance(gate, M) and not gate.collapse for gate in gates)
    assert any(isinstance(gate, M) and len(gate.qubits) == 2 for gate in gates)
    assert {len(gate.qubits) for gate in gates if isinstance(gate, Reset)} == {1, 2}
