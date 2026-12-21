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
import numpy as np
import pytest
from loguru_caplog import loguru_caplog as caplog  # ruff: ignore[unused-import]

from qilisdk.algorithms import RepetitionCode
from qilisdk.analog import Z as PauliZ
from qilisdk.backends import ExecutionConfig, MonteCarloConfig, QiliSim
from qilisdk.core import Parameter
from qilisdk.core.qtensor import InitialState
from qilisdk.digital import CNOT, CZ, RX, RY, RZ, SWAP, U1, Barrier, Circuit, ClassicalRegister, H, I, M, S, T, X, Y, Z
from qilisdk.digital.gates import Controlled
from qilisdk.functionals import DigitalPropagation
from qilisdk.noise import BitFlip, NoiseModel, PhaseFlip, ReadoutAssignment
from qilisdk.readout import Readout
from qilisdk.utils.serialization import deserialize, serialize

SAMPLING = Readout().with_sampling(nshots=200)
# Decoding, then encoding again, logical qubits 0 and 1 at distance 3
LADDER = [CNOT(0, 1), CNOT(0, 2), CNOT(3, 4), CNOT(3, 5)]
# Flipping the first data qubit of logical qubits 0 and 1 when both others disagree with it
MAJORITY = [Controlled(1, 2, basic_gate=X(0)), Controlled(4, 5, basic_gate=X(3))]
DECODE_0 = [*LADDER[:2], MAJORITY[0]]
DECODE_01 = [*LADDER, *MAJORITY]
# The majority gates of the phase-flip code are wrapped in Hadamards
WRAPPED_MAJORITY_0 = [H(1), H(2), H(0), MAJORITY[0], H(1), H(2), H(0)]
WRAPPED_MAJORITY_1 = [H(4), H(5), H(3), MAJORITY[1], H(4), H(5), H(3)]


def _code(*gates, nqubits: int = 1, final_round: bool = True, **options) -> RepetitionCode:
    """A code for the gates, with a final round so that circuits of one layer still have a round to inspect."""
    circuit = Circuit(nqubits)
    circuit.add(list(gates))
    return RepetitionCode(DigitalPropagation(circuit), final_round=final_round, **options)


def test_only_a_digital_propagation_can_be_encoded():
    inner = _code(X(0))
    with pytest.raises(TypeError, match="got a RepetitionCode"):
        RepetitionCode(inner)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("distance", [1, 2, 4])
def test_distance_has_to_be_odd_and_at_least_three(distance):
    circuit = Circuit(1)
    with pytest.raises(ValueError, match="odd number of at least 3"):
        RepetitionCode(DigitalPropagation(circuit), distance=distance)


def test_syndrome_has_to_be_measured_at_least_once():
    circuit = Circuit(1)
    with pytest.raises(ValueError, match="at least once"):
        RepetitionCode(DigitalPropagation(circuit), syndrome_repeats=0)


def test_basis_has_to_be_bit_or_phase():
    circuit = Circuit(1)
    with pytest.raises(ValueError, match="either 'bit' or 'phase'"):
        RepetitionCode(DigitalPropagation(circuit), basis="sign")  # ty: ignore[invalid-argument-type]


def test_rounds_have_to_be_at_least_one_layer_apart():
    circuit = Circuit(1)
    with pytest.raises(ValueError, match="at least one layer apart"):
        RepetitionCode(DigitalPropagation(circuit), every=0)


def test_properties():
    code = _code(X(0), distance=5, syndrome_repeats=3, basis="phase", every=4)
    assert code.distance == 5
    assert code.syndrome_repeats == 3
    assert code.basis == "phase"
    assert code.every == 4
    assert code.final_round
    assert code.functional.circuit.gates == [X(0)]
    default = RepetitionCode(DigitalPropagation(Circuit(1)))
    assert (default.basis, default.every, default.final_round) == ("bit", 1, False)


def test_no_round_after_the_last_layer_by_default():
    physical = _code(X(0), M(0), final_round=False).encode_circuit()
    assert physical.gates == [X(0), X(1), X(2), M(0, 1, 2, onto=ClassicalRegister(3, "data"))]


@pytest.mark.parametrize(
    ("every", "final_round", "rounds"),
    [(1, False, 6), (3, False, 2), (3, True, 3), (7, True, 1), (None, False, 0), (None, True, 1)],
)
def test_rounds_run_every_few_layers(every, final_round, rounds):
    physical = _code(*[X(0)] * 7, every=every, final_round=final_round).encode_circuit()
    # Each round measures the syndrome twice
    assert sum(isinstance(gate, M) for gate in physical.gates[:-1]) == 2 * rounds


def test_encoded_circuit_layout():
    physical = _code(X(0), nqubits=2, distance=5).encode_circuit()
    assert physical.nqubits == 2 * 5 + 4
    assert {register.name for register in physical.classical_registers} == {"syndrome", "data"}
    assert physical.gates[-1] == M(*range(10), onto=ClassicalRegister(10, "data"))


@pytest.mark.parametrize(
    ("gate", "expected"),
    [
        (X(0), [X(0), X(1), X(2)]),
        (Y(0), [Z(0), X(0), X(1), X(2)]),
        (Z(0), [Z(0)]),
        (I(0), [I(0)]),
        (RZ(0, phi=0.3), [*DECODE_0, RZ(0, phi=0.3), *reversed(DECODE_0)]),
        (S(0), [*DECODE_0, S(0), *reversed(DECODE_0)]),
        (H(0), [*DECODE_0, H(0), *reversed(DECODE_0)]),
    ],
)
def test_single_qubit_gates_are_encoded(gate, expected):
    physical = _code(gate).encode_circuit()
    # Each syndrome round starts with two CNOTs per ancilla
    assert physical.gates[: len(expected)] == expected
    assert physical.gates[len(expected)] == CNOT(0, 3)


@pytest.mark.parametrize(
    ("gate", "expected"),
    [
        (CNOT(0, 1), [CNOT(0, 3), CNOT(1, 4), CNOT(2, 5)]),
        (CZ(0, 1), [*DECODE_01, CZ(0, 3), *reversed(DECODE_01)]),
        (
            Controlled(0, basic_gate=H(1)),
            [*DECODE_01, Controlled(0, basic_gate=H(3)), *reversed(DECODE_01)],
        ),
    ],
)
def test_two_qubit_gates_are_encoded(gate, expected):
    physical = _code(gate, nqubits=2).encode_circuit()
    assert physical.gates[: len(expected)] == expected
    assert physical.gates[len(expected)] == CNOT(0, 6)


def test_syndrome_round():
    physical = _code(distance=3).encode_circuit()
    syndrome = ClassicalRegister(4, "syndrome")
    extraction = [CNOT(0, 3), CNOT(1, 3), CNOT(1, 4), CNOT(2, 4)]
    assert physical.gates[:-1] == [
        *extraction,
        M(3, 4, onto=syndrome[:2]),
        X(3).conditioned_on(syndrome[0]),
        X(4).conditioned_on(syndrome[1]),
        *extraction,
        M(3, 4, onto=syndrome[2:]),
        X(3).conditioned_on(syndrome[2]),
        X(4).conditioned_on(syndrome[3]),
        X(2).conditioned_on(syndrome, 0b0101),
        X(0).conditioned_on(syndrome, 0b1010),
        X(1).conditioned_on(syndrome, 0b1111),
    ]


def test_single_syndrome_measurement():
    physical = _code(syndrome_repeats=1).encode_circuit()
    syndrome = ClassicalRegister(2, "syndrome")
    assert physical.gates[:-1] == [
        CNOT(0, 3),
        CNOT(1, 3),
        CNOT(1, 4),
        CNOT(2, 4),
        M(3, 4, onto=syndrome),
        X(3).conditioned_on(syndrome[0]),
        X(4).conditioned_on(syndrome[1]),
        X(2).conditioned_on(syndrome, 0b01),
        X(0).conditioned_on(syndrome, 0b10),
        X(1).conditioned_on(syndrome, 0b11),
    ]


def test_corrections_need_every_repeat_to_agree():
    physical = _code(syndrome_repeats=3).encode_circuit()
    assert physical.gates[-2] == X(1).conditioned_on(ClassicalRegister(6, "syndrome"), 0b111111)


@pytest.mark.parametrize("position", [1, 6], ids=["first", "second"])
def test_flip_during_a_round_is_not_miscorrected(position):
    # Flipping data qubit 1 between its two parity checks reads as a flip of qubit 0 or 2 in that measurement only
    physical = _code(distance=3).encode_circuit()
    physical.insert(X(1), position + 1)
    result = QiliSim().execute(DigitalPropagation(physical), Readout().with_sampling(nshots=10))
    assert result.get_samples("data") == {"010": 10}


def test_one_syndrome_round_per_layer_and_logical_qubit():
    physical = _code(X(0), X(0), Barrier(0, 1), X(1), M(0), nqubits=2).encode_circuit()
    rounds = [gate for gate in physical.gates[:-1] if isinstance(gate, M)]
    # The barrier pushes X(1) into a third layer
    assert len(rounds) == 3 * 2 * 2
    assert not any(isinstance(gate, Barrier) for gate in physical.gates)


@pytest.mark.parametrize(
    "gate", [M(0), X(0).conditioned_on(ClassicalRegister(1, "flag")), M(0, collapse=False)], ids=repr
)
def test_mid_circuit_measurements_and_conditions_are_rejected(gate):
    code = _code(gate, X(0))
    with pytest.raises(ValueError, match="only supports measurements at the end"):
        code.encode_circuit()


@pytest.mark.parametrize("distance", [3, 5])
def test_every_correctable_flip_is_corrected(distance):
    physical = _code(X(0), M(0), distance=distance).encode_circuit()
    for flips in [[0], [distance - 1], list(range(distance // 2))]:
        flipped = Circuit(physical.nqubits)
        flipped.add([X(q) for q in flips])
        flipped.append(physical)
        result = QiliSim().execute(DigitalPropagation(flipped), Readout().with_sampling(nshots=10))
        assert result.get_samples("data") == {"1" * distance: 10}


# Puts both logical qubits in generic states first, and turns phases into populations after
PREPARE = [RY(0, theta=0.7), RY(1, theta=1.9)]
REVEAL = [RX(0, theta=1.1), RX(1, theta=0.4)]


@pytest.mark.parametrize("basis", ["bit", "phase"])
@pytest.mark.parametrize(
    "gate",
    [
        Z(0),
        Y(0),
        S(0),
        T(1),
        RZ(0, phi=1.0),
        U1(1, phi=0.6),
        H(0),
        RX(1, theta=0.8),
        RY(0, theta=1.3),
        CNOT(0, 1),
        CZ(1, 0),
        Controlled(0, basic_gate=H(1)),
        Controlled(1, basic_gate=RY(0, theta=0.5)),
    ],
    ids=repr,
)
@pytest.mark.parametrize("distance", [3, 5])
def test_a_flip_before_any_gate_is_corrected(basis, gate, distance):
    circuit = Circuit(2)
    circuit.add([*PREPARE, gate, *REVEAL])
    exact = QiliSim().execute(DigitalPropagation(circuit), Readout().with_state_tomography()).get_probabilities()
    code = RepetitionCode(DigitalPropagation(circuit), distance=distance, basis=basis, every=None)
    physical = code.encode_circuit()
    prepare = Circuit(2)
    prepare.add(PREPARE)
    # Right before the encoded gate, after the final measurement is left out of the prepared part
    prepared = RepetitionCode(DigitalPropagation(prepare), distance=distance, basis=basis, every=None)
    position = len(prepared.encode_circuit().gates)
    position -= 1 + (2 * distance if basis == "phase" else 0)
    for qubit in range(2 * distance):
        flipped = Circuit(physical.nqubits)
        flipped.add(physical.gates[:position])
        flipped.add(Z(qubit) if basis == "phase" else X(qubit))
        flipped.add(physical.gates[position:-1])
        physical_probabilities = (
            QiliSim().execute(DigitalPropagation(flipped), Readout().with_state_tomography()).get_probabilities()
        )
        decoded: dict[str, float] = {}
        for bitstring, probability in physical_probabilities.items():
            key = "".join(
                str(int(bitstring[q * distance : (q + 1) * distance].count("1") > distance // 2)) for q in range(2)
            )
            decoded[key] = decoded.get(key, 0.0) + probability
        for key in ("00", "01", "10", "11"):
            assert decoded.get(key, 0.0) == pytest.approx(exact.get(key, 0.0), abs=1e-9), (qubit, key)


def test_noiseless_execution_decodes_the_logical_samples():
    code = _code(H(0), CNOT(0, 1), M(0, 1), nqubits=2)
    samples = QiliSim().execute(code, SAMPLING).get_samples()
    assert set(samples) == {"00", "11"}
    assert sum(samples.values()) == 200


def test_circuit_without_measurements_reads_every_qubit():
    result = QiliSim().execute(_code(X(1), nqubits=2), SAMPLING)
    assert result.get_samples() == {"01": 200}
    assert result.get_probabilities() == {"01": 1.0}


def test_partial_measurements_follow_expand_samples():
    code = _code(X(0), RX(1, theta=0.3), M(0, 2), nqubits=3, final_round=False)
    assert QiliSim().execute(code, SAMPLING).get_samples() == {"1_0": 200}
    unexpanded = Readout().with_sampling(nshots=200, expand_samples=False)
    assert QiliSim().execute(code, unexpanded).get_samples() == {"10": 200}


def test_final_measurements_keep_their_registers():
    out = ClassicalRegister(1, "out")
    result = QiliSim().execute(_code(X(1), M(1, onto=out), Barrier(0, 1), M(0), nqubits=2), SAMPLING)
    assert result.get_samples("out") == {"1": 200}
    assert result.get_samples("default") == {"0_": 200}


@pytest.mark.parametrize(("final_round", "nmeasurements"), [(True, 2 * 2 + 1), (False, 1)])
def test_empty_circuit_only_gets_a_final_round(final_round, nmeasurements):
    code = _code(nqubits=2, final_round=final_round)
    assert sum(isinstance(gate, M) for gate in code.encode_circuit().gates) == nmeasurements
    assert QiliSim().execute(code, SAMPLING).get_samples() == {"00": 200}


def test_bit_flips_between_rounds_are_corrected():
    # Identities are diagonal, so each one only acts on the first data qubit, whose flip the next round undoes
    noise_model = NoiseModel()
    noise_model.add(BitFlip(probability=0.4), gate=I)
    code = _code(*[I(0)] * 4, M(0))
    assert QiliSim(noise_model=noise_model).execute(code, SAMPLING).get_samples() == {"0": 200}


def test_readout_needs_sampling():
    readout = Readout().with_expectation(observables=[PauliZ(0)])
    code = _code(X(0))
    with pytest.raises(ValueError, match="with_sampling"):
        QiliSim().execute(code, readout)


def test_other_readouts_are_ignored(caplog):  # ruff: ignore[redefined-while-unused]
    readout = Readout().with_sampling(nshots=10).with_expectation(observables=[PauliZ(0)])
    result = QiliSim().execute(_code(X(0)), readout)
    assert "Only the samples can be decoded" in caplog.text
    assert result.get_samples() == {"1": 10}
    assert result.expectation is None


def test_initial_state_has_to_be_zero():
    code = RepetitionCode(DigitalPropagation(Circuit(1), initial_state=InitialState.ONE))
    with pytest.raises(ValueError, match="zero state"):
        QiliSim().execute(code, SAMPLING)


def test_phase_flip_code_is_rotated_by_hadamards():
    physical = _code(basis="phase", syndrome_repeats=1).encode_circuit()
    syndrome = ClassicalRegister(2, "syndrome")
    hadamards = [H(0), H(1), H(2)]
    assert physical.gates[:-1] == [
        *hadamards,
        H(3),
        CNOT(3, 0),
        CNOT(3, 1),
        H(3),
        H(4),
        CNOT(4, 1),
        CNOT(4, 2),
        H(4),
        M(3, 4, onto=syndrome),
        X(3).conditioned_on(syndrome[0]),
        X(4).conditioned_on(syndrome[1]),
        Z(2).conditioned_on(syndrome, 0b01),
        Z(0).conditioned_on(syndrome, 0b10),
        Z(1).conditioned_on(syndrome, 0b11),
        *hadamards,
    ]


@pytest.mark.parametrize(
    ("gate", "expected"),
    [
        (I(0), [I(0)]),
        (X(0), [Z(0), Z(1), Z(2)]),
        (Y(0), [X(0), Z(0), Z(1), Z(2)]),
        (Z(0), [X(0)]),
        (S(0), [*LADDER[:2], *WRAPPED_MAJORITY_0, RX(0, theta=np.pi / 2), *WRAPPED_MAJORITY_0, *LADDER[1::-1]]),
        (T(0), [*LADDER[:2], *WRAPPED_MAJORITY_0, RX(0, theta=np.pi / 4), *WRAPPED_MAJORITY_0, *LADDER[1::-1]]),
        (RX(0, theta=0.3), [*LADDER[:2], *WRAPPED_MAJORITY_0, RZ(0, phi=0.3), *WRAPPED_MAJORITY_0, *LADDER[1::-1]]),
        (RY(0, theta=0.3), [*LADDER[:2], *WRAPPED_MAJORITY_0, RY(0, theta=-0.3), *WRAPPED_MAJORITY_0, *LADDER[1::-1]]),
        (RZ(0, phi=0.3), [*LADDER[:2], *WRAPPED_MAJORITY_0, RX(0, theta=0.3), *WRAPPED_MAJORITY_0, *LADDER[1::-1]]),
        (U1(0, phi=0.3), [*LADDER[:2], *WRAPPED_MAJORITY_0, RX(0, theta=0.3), *WRAPPED_MAJORITY_0, *LADDER[1::-1]]),
        (H(0), [*LADDER[:2], *WRAPPED_MAJORITY_0, H(0), *WRAPPED_MAJORITY_0, *LADDER[1::-1]]),
    ],
    ids=repr,
)
def test_phase_flip_code_conjugates_single_qubit_gates(gate, expected):
    physical = _code(gate, basis="phase").encode_circuit()
    # The bit-flip code's CNOTs are reversed, so build the ladder from them rather than listing it twice
    expected = [CNOT(*reversed(g.qubits)) if isinstance(g, CNOT) else g for g in expected]
    assert physical.gates[3 : 3 + len(expected)] == expected
    assert physical.gates[3 + len(expected)] == H(3)


@pytest.mark.parametrize(
    ("gate", "expected"),
    [
        (CNOT(0, 1), [CNOT(3, 0), CNOT(4, 1), CNOT(5, 2)]),
        (SWAP(0, 1), [SWAP(0, 3), SWAP(1, 4), SWAP(2, 5)]),
        (
            CZ(0, 1),
            [
                *(CNOT(*reversed(g.qubits)) for g in LADDER),
                *WRAPPED_MAJORITY_0,
                *WRAPPED_MAJORITY_1,
                *[H(0), H(3), CZ(0, 3), H(0), H(3)],
                *WRAPPED_MAJORITY_1,
                *WRAPPED_MAJORITY_0,
                *(CNOT(*reversed(g.qubits)) for g in reversed(LADDER)),
            ],
        ),
    ],
)
def test_phase_flip_code_conjugates_two_qubit_gates(gate, expected):
    physical = _code(gate, nqubits=2, basis="phase").encode_circuit()
    assert physical.gates[6 : 6 + len(expected)] == expected
    assert physical.gates[6 + len(expected)] == H(6)


@pytest.mark.parametrize(
    "gates",
    [
        [X(0), CNOT(0, 1)],
        [X(0), SWAP(0, 1)],
        [H(0), S(0), S(0), H(0), Y(1)],
        [H(0), *[T(0)] * 4, H(0), RY(1, theta=np.pi)],
        [H(0), RZ(0, phi=np.pi), U1(0, phi=np.pi), H(0), X(1), H(0), CZ(1, 0), H(0)],
        [RX(0, theta=np.pi), Controlled(0, basic_gate=H(1)), H(1)],
    ],
    ids=str,
)
def test_phase_flip_code_runs_the_circuit(gates):
    circuit = Circuit(2)
    circuit.add(gates)
    expected = QiliSim().execute(DigitalPropagation(circuit), SAMPLING).get_samples()
    assert len(expected) == 1
    assert QiliSim().execute(_code(*gates, nqubits=2, basis="phase"), SAMPLING).get_samples() == expected


def test_phase_flip_code_corrects_every_correctable_phase_flip():
    physical = _code(X(0), M(0), distance=5, basis="phase").encode_circuit()
    for flips in [[0], [4], [1, 3]]:
        flipped = Circuit(physical.nqubits)
        flipped.append(physical)
        # Right after the data qubits are put in the X basis
        for q in flips:
            flipped.insert(Z(q), 5)
        result = QiliSim().execute(DigitalPropagation(flipped), Readout().with_sampling(nshots=10))
        assert result.get_samples("data") == {"11111": 10}


def test_only_the_phase_flip_code_corrects_phase_flips_between_rounds():
    noise_model = NoiseModel()
    noise_model.add(PhaseFlip(probability=0.4), gate=I)
    gates = [H(0), *[I(0)] * 4, H(0), M(0)]
    assert QiliSim(noise_model=noise_model).execute(_code(*gates, basis="phase"), SAMPLING).get_samples() == {"0": 200}
    assert len(QiliSim(noise_model=noise_model).execute(_code(*gates), SAMPLING).get_samples()) == 2


def test_code_lowers_the_error_rate():
    noise_model = NoiseModel()
    noise_model.add(BitFlip(probability=0.01))
    backend = QiliSim(noise_model=noise_model, execution_config=ExecutionConfig(seed=42))
    readout = Readout().with_sampling(nshots=10000)
    circuit = Circuit(1)
    circuit.add([*[X(0)] * 5, M(0)])
    code = RepetitionCode(DigitalPropagation(circuit), syndrome_repeats=2, every=3)
    plain_error = backend.execute(DigitalPropagation(circuit), readout).get_probabilities()["0"]
    encoded_error = backend.execute(code, readout).get_probabilities()["0"]
    # About 4.4% against 1.0%
    assert encoded_error < plain_error / 3


def test_final_round_helps_against_readout_errors():
    noise_model = NoiseModel()
    noise_model.add(BitFlip(probability=0.02), gate=X)
    noise_model.add(ReadoutAssignment(p01=0.03, p10=0.03), qubits=[0, 1, 2])
    backend = QiliSim(noise_model=noise_model, execution_config=ExecutionConfig(seed=7))
    readout = Readout().with_sampling(nshots=20000)
    errors = [
        backend.execute(_code(*[X(0)] * 5, M(0), every=None, final_round=final_round), readout).get_probabilities()["0"]
        for final_round in (False, True)
    ]
    # About 3.7% against 2.7%, as the round fixes data flips before the vote spends its one error on the readout
    assert errors[1] < errors[0] - 0.005


def test_monte_carlo_execution():
    backend = QiliSim(execution_config=ExecutionConfig(monte_carlo=MonteCarloConfig(trajectories=20)))
    result = backend.execute(_code(X(0), CNOT(0, 1), M(0, 1), nqubits=2, every=1), SAMPLING)
    assert result.get_samples() == {"11": 200}


def test_serialization_round_trip():
    code = _code(H(0), CNOT(0, 1), nqubits=2, distance=5, syndrome_repeats=3, basis="phase", every=None)
    restored = deserialize(serialize(code), RepetitionCode)
    assert (restored.distance, restored.syndrome_repeats, restored.basis, restored.every, restored.final_round) == (
        5,
        3,
        "phase",
        None,
        True,
    )
    assert restored.encode_circuit() == code.encode_circuit()


def test_parameterized_gates_are_encoded_with_their_current_values():
    theta = Parameter("theta", 0.3)
    code = _code(RX(0, theta=theta))
    assert code.encode_circuit().gates[3] == RX(0, theta=0.3)
    code.functional.set_parameter_values([0.7])
    assert code.encode_circuit().gates[3] == RX(0, theta=0.7)


def test_multi_qubit_permutations_act_on_every_copy():
    physical = _code(Controlled(0, 1, basic_gate=X(2)), nqubits=3).encode_circuit()
    assert physical.gates[:3] == [Controlled(k, 3 + k, basic_gate=X(6 + k)) for k in range(3)]
