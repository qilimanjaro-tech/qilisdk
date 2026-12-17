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

from __future__ import annotations

from typing import Callable

import numpy as np
import pytest
from loguru import logger

from qilisdk.algorithms import (
    ModifiedResult,
    ProbabilisticErrorCancellation,
    ReadoutMitigation,
    ZeroNoiseExtrapolation,
)
from qilisdk.algorithms.error_mitigation import _inverse_gate
from qilisdk.analog import PauliI, Schedule
from qilisdk.analog import X as PauliX
from qilisdk.analog import Z as PauliZ
from qilisdk.backends import QiliSim
from qilisdk.backends.backend import Backend
from qilisdk.core import InitialState, Parameter
from qilisdk.digital import (
    CNOT,
    CZ,
    RX,
    RY,
    RZ,
    SWAP,
    U1,
    U2,
    U3,
    Adjoint,
    Barrier,
    Circuit,
    Controlled,
    Exponential,
    H,
    I,
    M,
    S,
    T,
    X,
    Y,
    Z,
)
from qilisdk.functionals import AnalogEvolution, DigitalPropagation, FunctionalResult
from qilisdk.noise import AmplitudeDamping, BitFlip, Depolarizing, NoiseModel, PauliChannel, ReadoutAssignment
from qilisdk.readout import Readout
from qilisdk.readout.readout_result import ReadoutCompositeResults, SamplingReadoutResult


@pytest.fixture
def warnings_logged():
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
    yield messages
    logger.remove(sink_id)


def _bell_like_circuit() -> Circuit:
    circuit = Circuit(3)
    circuit.add(
        [H(0), CNOT(0, 1), RX(2, theta=0.7), CNOT(1, 2), RY(0, theta=0.3), U3(1, theta=0.4, phi=0.2, gamma=-0.5)]
    )
    return circuit


def _expectations(circuit: Circuit, noise_model: NoiseModel | None, observables: list) -> np.ndarray:
    result = QiliSim(noise_model=noise_model).execute(
        DigitalPropagation(circuit), Readout().with_expectation(observables)
    )
    return np.array(result.get_expectation_values())


class _StubSamplesBackend(Backend):
    """Backend returning chosen samples for each digital propagation, recording the circuits it was given."""

    def __init__(
        self,
        samples_for: Callable[[Circuit], dict[str, int]],
        probabilities: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.samples_for = samples_for
        self.probabilities = probabilities
        self.circuits: list[Circuit] = []

    def _execute_digital_propagation(self, functional, readout):
        self.circuits.append(functional.circuit)
        samples = self.samples_for(functional.circuit)
        sampling = (
            SamplingReadoutResult.from_samples(samples)
            if self.probabilities is None
            else SamplingReadoutResult(samples, self.probabilities)
        )
        return FunctionalResult(ReadoutCompositeResults(sampling=sampling))


# -- gate inversion -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gate",
    [
        I(0),
        X(0),
        Y(0),
        Z(0),
        H(0),
        S(0),
        T(0),
        RX(0, theta=0.3),
        RY(0, theta=-1.1),
        RZ(0, phi=0.4),
        U1(0, phi=0.9),
        U2(0, phi=0.2, gamma=0.5),
        U3(0, theta=0.4, phi=0.2, gamma=-0.5),
        CNOT(0, 1),
        CZ(1, 0),
        SWAP(0, 1),
        Controlled(0, basic_gate=RY(1, theta=0.3)),
        Controlled(0, basic_gate=S(1)),
        Adjoint(T(0)),
    ],
)
def test_inverse_gate_inverts_the_unitary(gate):
    inverse = _inverse_gate(gate)
    product = inverse.matrix.dense() @ gate.matrix.dense()
    assert np.allclose(product, np.eye(1 << gate.nqubits))
    assert inverse.qubits == gate.qubits


@pytest.mark.parametrize(
    "gate", [X(0), CNOT(0, 1), RX(0, theta=0.3), U1(0, phi=0.2), U3(0, theta=0.1, phi=0.2, gamma=0.3)]
)
def test_inverse_gate_keeps_the_gate_type(gate):
    assert type(_inverse_gate(gate)) is type(gate)


def test_inverse_gate_falls_back_to_adjoint():
    assert isinstance(_inverse_gate(S(0)), Adjoint)
    assert isinstance(_inverse_gate(Exponential(X(0))), Adjoint)
    assert isinstance(_inverse_gate(Controlled(0, basic_gate=T(1))), Adjoint)
    assert _inverse_gate(Controlled(0, basic_gate=RX(1, theta=0.2))).name == "CRX"


# -- zero-noise extrapolation -----------------------------------------------------------------------------------------


def test_zne_validates_arguments():
    functional = DigitalPropagation(_bell_like_circuit())
    single_scale = [3, 3]
    small_scale = [0.5, 1]
    with pytest.raises(ValueError, match="two distinct"):
        ZeroNoiseExtrapolation(functional, scale_factors=single_scale)
    with pytest.raises(ValueError, match="at least 1"):
        ZeroNoiseExtrapolation(functional, scale_factors=small_scale)
    with pytest.raises(ValueError, match="Unknown extrapolation"):
        ZeroNoiseExtrapolation(functional, extrapolation="cubic")  # ty: ignore[invalid-argument-type]


def test_zne_properties():
    functional = DigitalPropagation(_bell_like_circuit())
    zne = ZeroNoiseExtrapolation(functional, scale_factors=[1, 2], extrapolation="linear")
    assert zne.functional is functional
    assert zne.scale_factors == [1.0, 2.0]
    assert zne.extrapolation == "linear"


def test_zne_fold_circuit_folds_every_unitary_gate():
    circuit = Circuit(2)
    circuit.add([RX(0, theta=0.3), CNOT(0, 1), M(0, 1)])
    folded, scale = ZeroNoiseExtrapolation(DigitalPropagation(circuit)).fold_circuit(3)
    assert scale == 3
    assert [gate.name for gate in folded.gates] == ["RX", "RX", "RX", "CNOT", "CNOT", "CNOT", "M"]
    unitary_part = Circuit(2)
    unitary_part.add(folded.gates[:-1])
    assert np.allclose(
        unitary_part.to_matrix(), CNOT(0, 1).matrix.dense() @ np.kron(RX(0, theta=0.3).matrix.dense(), np.eye(2))
    )


def test_zne_fold_circuit_does_not_fold_barriers():
    circuit = Circuit(1)
    circuit.add([X(0), Barrier(), H(0)])
    folded, scale = ZeroNoiseExtrapolation(DigitalPropagation(circuit)).fold_circuit(3)
    assert scale == 3
    assert [gate.name for gate in folded.gates] == ["X", "X", "X", "Barrier", "H", "H", "H"]


def test_zne_fold_circuit_fractional_scale_factor():
    circuit = Circuit(1)
    circuit.add([X(0), Y(0), Z(0), H(0)])
    folded, scale = ZeroNoiseExtrapolation(DigitalPropagation(circuit)).fold_circuit(1.5)
    assert scale == 1.5
    assert len(folded.gates) == 6
    assert np.allclose(folded.to_matrix(), circuit.to_matrix())


def test_zne_fold_circuit_keeps_parameters():
    circuit = Circuit(1)
    circuit.add(RX(0, theta=Parameter("t", 0.4)))
    folded, _ = ZeroNoiseExtrapolation(DigitalPropagation(circuit)).fold_circuit(3)
    assert folded.get_parameters()["t"] == 0.4
    assert np.allclose(folded.to_matrix(), circuit.to_matrix())


def test_zne_fold_circuit_needs_a_unitary_gate():
    circuit = Circuit(1)
    circuit.add(M(0))
    zne = ZeroNoiseExtrapolation(DigitalPropagation(circuit))
    with pytest.raises(ValueError, match="at least one unitary gate"):
        zne.fold_circuit(3)


def test_zne_is_exact_for_depolarizing_noise_on_a_single_gate_type():
    circuit = Circuit(1)
    circuit.add([X(0), X(0), X(0)])
    noise_model = NoiseModel()
    noise_model.add(Depolarizing(probability=0.1), gate=X)
    zne = ZeroNoiseExtrapolation(DigitalPropagation(circuit), scale_factors=[1, 3, 5], extrapolation="exponential")
    result = QiliSim(noise_model=noise_model).execute(zne, Readout().with_expectation([PauliZ(0)]))
    assert isinstance(result, ModifiedResult)
    assert np.isclose(result.get_expectation_values()[0], -1)
    assert result.get_metadata() == {"scale_factors": [1, 3, 5]}
    assert len(result.get_original_results()) == 3
    assert not result.has_samples()
    assert np.allclose(
        [raw.get_expectation_values()[0] for raw in result.get_original_results()],
        [-((1 - 0.4 / 3) ** (3 * k)) for k in (1, 3, 5)],
    )


@pytest.mark.parametrize("extrapolation", ["richardson", "linear", "exponential"])
def test_zne_reduces_the_error(extrapolation):
    circuit = _bell_like_circuit()
    noise_model = NoiseModel()
    noise_model.add(Depolarizing(probability=0.03), gate=CNOT)
    noise_model.add(Depolarizing(probability=0.01))
    observables = [PauliZ(0) * PauliZ(1)]
    ideal = _expectations(circuit, None, observables)[0]
    noisy = _expectations(circuit, noise_model, observables)[0]
    zne = ZeroNoiseExtrapolation(DigitalPropagation(circuit), scale_factors=[1, 3, 5], extrapolation=extrapolation)
    mitigated = QiliSim(noise_model=noise_model).execute(zne, Readout().with_expectation(observables))
    assert abs(mitigated.get_expectation_values()[0] - ideal) < abs(noisy - ideal) / 2


def test_zne_exponential_falls_back_to_linear_for_vanishing_values(warnings_logged):
    circuit = Circuit(1)
    circuit.add(H(0))
    zne = ZeroNoiseExtrapolation(DigitalPropagation(circuit), extrapolation="exponential")
    result = QiliSim().execute(zne, Readout().with_expectation([PauliZ(0)]))
    assert np.isclose(result.get_expectation_values()[0], 0)
    assert any("cannot be fitted by an exponential" in message for message in warnings_logged)


def test_zne_warns_about_scale_factors_folding_only_some_gates(warnings_logged):
    circuit = Circuit(2)
    circuit.add([H(0), CNOT(0, 1)])
    readout = Readout().with_expectation([PauliZ(0) * PauliZ(1)])
    QiliSim().execute(ZeroNoiseExtrapolation(DigitalPropagation(circuit), scale_factors=[1, 3, 5]), readout)
    assert not any("Avoid non-odd scale factors" in message for message in warnings_logged)
    QiliSim().execute(ZeroNoiseExtrapolation(DigitalPropagation(circuit), scale_factors=[1, 2, 3, 4]), readout)
    warnings = [message for message in warnings_logged if "Avoid non-odd scale factors" in message]
    assert len(warnings) == 1
    assert "[2.0, 4.0]" in warnings[0]


def test_zne_rejects_scale_factors_folding_to_the_same_circuit():
    circuit = Circuit(1)
    circuit.add(X(0))
    zne = ZeroNoiseExtrapolation(DigitalPropagation(circuit), scale_factors=[1, 1.5, 3])
    backend = _StubSamplesBackend(lambda _: {"1": 10})
    readout = Readout().with_sampling(nshots=10)
    with pytest.raises(ValueError, match="non-distinct"):
        backend.execute(zne, readout)
    # Rejected before any circuit is executed
    assert backend.circuits == []


def test_zne_needs_an_expectation_or_sampling_readout():
    zne = ZeroNoiseExtrapolation(DigitalPropagation(_bell_like_circuit()))
    backend = QiliSim()
    readout = Readout().with_state_tomography()
    with pytest.raises(ValueError, match="with_expectation\\(\\) or with_sampling\\(\\)"):
        backend.execute(zne, readout)


def test_zne_ignores_state_tomography_with_a_warning(warnings_logged):
    zne = ZeroNoiseExtrapolation(DigitalPropagation(_bell_like_circuit()))
    result = QiliSim().execute(zne, Readout().with_expectation([PauliZ(0)]).with_state_tomography())
    assert result.get_original_results()[0].state_tomography is None
    assert not result.has_state()
    assert any("ignoring the state tomography readout" in message for message in warnings_logged)


def _linear_decay_samples(circuit: Circuit) -> dict[str, int]:
    # X(0) folded to scale s has s X gates, after which "00" is read with probability 0.1 s - 0.05
    scale = sum(isinstance(gate, X) for gate in circuit.gates)
    return {"00": 100 * scale - 50, "10": 1050 - 100 * scale}


@pytest.mark.parametrize("extrapolation", ["richardson", "linear", "exponential"])
def test_zne_extrapolates_probabilities(extrapolation, warnings_logged):
    circuit = Circuit(2)
    circuit.add([X(0), M(0, 1)])
    backend = _StubSamplesBackend(_linear_decay_samples)
    zne = ZeroNoiseExtrapolation(DigitalPropagation(circuit), scale_factors=[1, 3, 5], extrapolation=extrapolation)
    result = backend.execute(zne, Readout().with_sampling(nshots=1000))
    # "00" extrapolates to -0.05, so the nearest distribution is all "10"
    assert result.get_probabilities() == pytest.approx({"10": 1.0})
    assert result.get_samples() == {"10": 1000}
    assert not result.has_expectation_values()
    assert [original.get_samples()["00"] for original in result.get_original_results()] == [50, 250, 450]
    warned = any("extrapolated linearly instead of exponentially" in message for message in warnings_logged)
    assert warned == (extrapolation == "exponential")


def test_zne_mitigates_expectation_values_and_samples_together():
    circuit = Circuit(1)
    circuit.add([X(0), X(0), X(0), M(0)])
    noise_model = NoiseModel()
    noise_model.add(Depolarizing(probability=0.1), gate=X)
    zne = ZeroNoiseExtrapolation(DigitalPropagation(circuit), scale_factors=[1, 3, 5])
    readout = Readout().with_expectation([PauliZ(0)]).with_sampling(nshots=200_000)
    result = QiliSim(noise_model=noise_model).execute(zne, readout)
    # Both are extrapolated with the same weights, so they stay consistent up to shot noise
    assert result.get_probabilities()["1"] == pytest.approx((1 - result.get_expectation_values()[0]) / 2, abs=0.01)
    assert sum(result.get_samples().values()) == 200_000


# -- probabilistic error cancellation ---------------------------------------------------------------------------------


def test_pec_validates_arguments():
    functional = DigitalPropagation(_bell_like_circuit())
    with pytest.raises(ValueError, match="num_circuits"):
        ProbabilisticErrorCancellation(functional, num_circuits=0)


def test_pec_properties():
    functional = DigitalPropagation(_bell_like_circuit())
    noise_model = NoiseModel()
    pec = ProbabilisticErrorCancellation(functional, noise_model, num_circuits=10, seed=4)
    assert pec.functional is functional
    assert pec.noise_model is noise_model
    assert pec.num_circuits == 10
    assert pec.seed == 4
    assert ProbabilisticErrorCancellation(functional).noise_model is None


def test_pec_needs_a_noise_model():
    pec = ProbabilisticErrorCancellation(DigitalPropagation(_bell_like_circuit()))
    backend = QiliSim()
    readout = Readout().with_expectation([PauliZ(0)])
    with pytest.raises(ValueError, match="neither it nor QiliSim was given a noise model"):
        backend.execute(pec, readout)


def test_pec_warns_about_noise_it_cannot_cancel(warnings_logged):
    noise_model = NoiseModel()
    noise_model.add(AmplitudeDamping(t1=10.0), qubits=[0])
    noise_model.add(ReadoutAssignment(p01=0.1, p10=0.1))
    pec = ProbabilisticErrorCancellation(DigitalPropagation(_bell_like_circuit()), noise_model, num_circuits=3)
    result = QiliSim().execute(pec, Readout().with_expectation([PauliZ(0)]))
    warnings = [message for message in warnings_logged if "Only Pauli-channel noise" in message]
    assert len(warnings) == 1
    assert "AmplitudeDamping" in warnings[0]
    assert "ReadoutAssignment" not in warnings[0]
    # Nothing left to cancel, so the unmodified circuit is executed
    assert result.get_metadata()["sampling_overhead"] == 1


def test_pec_does_not_modify_the_noise_model():
    noise_model = NoiseModel()
    noise_model.add(Depolarizing(probability=0.05), gate=CNOT)
    pec = ProbabilisticErrorCancellation(DigitalPropagation(_bell_like_circuit()), noise_model, num_circuits=5, seed=0)
    QiliSim(noise_model=noise_model).execute(pec, Readout().with_expectation([PauliZ(0)]))
    assert set(noise_model.per_gate_noise) == {CNOT}
    assert not noise_model.per_qubit_noise
    assert not noise_model.per_gate_per_qubit_noise


def test_pec_without_noise_runs_the_circuit_once():
    circuit = _bell_like_circuit()
    observables = [PauliZ(0) * PauliZ(1), PauliX(2)]
    pec = ProbabilisticErrorCancellation(DigitalPropagation(circuit), NoiseModel(), num_circuits=1)
    result = QiliSim().execute(pec, Readout().with_expectation(observables))
    assert isinstance(result, ModifiedResult)
    assert np.allclose(result.get_expectation_values(), _expectations(circuit, None, observables))
    assert result.get_metadata()["standard_errors"] == [0.0, 0.0]
    assert result.get_metadata()["sampling_overhead"] == 1
    assert result.get_metadata()["num_circuits"] == 1
    assert len(result.get_original_results()) == 1
    assert not result.has_samples()


def _pec_noise_model() -> NoiseModel:
    noise_model = NoiseModel()
    noise_model.add(Depolarizing(probability=0.04), gate=CNOT)
    noise_model.add(PauliChannel(pX=0.01, pZ=0.02), qubits=[1])
    noise_model.add(Depolarizing(probability=0.02), gate=X)
    noise_model.add(Depolarizing(probability=0.01), gate=RY, qubits=[0])
    return noise_model


@pytest.mark.parametrize("from_backend", [False, True])
def test_pec_cancels_pauli_noise(from_backend):
    circuit = _bell_like_circuit()
    circuit.add(M(0, 1, 2))
    noise_model = _pec_noise_model()
    observables = [PauliZ(0) * PauliZ(1), PauliZ(1) * PauliZ(2)]
    ideal = _expectations(circuit, None, observables)
    noisy = _expectations(circuit, noise_model, observables)

    given = None if from_backend else noise_model
    pec = ProbabilisticErrorCancellation(DigitalPropagation(circuit), given, num_circuits=4000, seed=11)
    result = QiliSim(noise_model=noise_model).execute(pec, Readout().with_expectation(observables))

    errors = np.array(result.get_metadata()["standard_errors"])
    assert np.all(np.abs(np.array(result.get_expectation_values()) - ideal) < 4 * errors)
    assert np.all(4 * errors < np.abs(noisy - ideal))
    assert result.get_metadata()["sampling_overhead"] > 1
    assert 1 < len(result.get_original_results()) < result.get_metadata()["num_circuits"]
    assert result.get_metadata()["noise_model"] is noise_model


def test_pec_cancels_pauli_noise_in_probabilities():
    circuit = _bell_like_circuit()
    circuit.add(M(0, 1, 2))
    noise_model = _pec_noise_model()
    ideal = QiliSim().execute(DigitalPropagation(circuit), Readout().with_state_tomography()).get_probabilities()
    noisy = (
        QiliSim(noise_model=noise_model)
        .execute(DigitalPropagation(circuit), Readout().with_state_tomography())
        .get_probabilities()
    )

    pec = ProbabilisticErrorCancellation(DigitalPropagation(circuit), num_circuits=2000, seed=3)
    result = QiliSim(noise_model=noise_model).execute(pec, Readout().with_sampling(nshots=20_000))

    errors = result.get_metadata()["probability_standard_errors"]
    assert result.get_metadata()["standard_errors"] == []
    assert not result.has_expectation_values()
    assert sum(result.get_samples().values()) == 20_000
    mitigated = result.get_probabilities()
    worst_noisy = max(abs(noisy.get(b, 0) - p) for b, p in ideal.items())
    worst_mitigated = max(abs(mitigated.get(b, 0) - p) for b, p in ideal.items())
    assert worst_mitigated < worst_noisy / 2
    for bitstring, probability in mitigated.items():
        assert abs(probability - ideal.get(bitstring, 0)) < 4 * errors[bitstring] + 0.01


def test_pec_prefers_the_given_noise_model_to_the_backend_one():
    backend_noise = NoiseModel()
    backend_noise.add(Depolarizing(probability=0.05), gate=CNOT)
    pec = ProbabilisticErrorCancellation(DigitalPropagation(_bell_like_circuit()), NoiseModel(), num_circuits=5)
    result = QiliSim(noise_model=backend_noise).execute(pec, Readout().with_expectation([PauliZ(0)]))
    assert result.get_metadata()["sampling_overhead"] == 1
    assert result.get_metadata()["noise_model"] is not backend_noise


def test_pec_is_reproducible_with_a_seed():
    noise_model = NoiseModel()
    noise_model.add(Depolarizing(probability=0.05), gate=CNOT)
    pec = ProbabilisticErrorCancellation(DigitalPropagation(_bell_like_circuit()), num_circuits=50, seed=2)
    readout = Readout().with_expectation([PauliZ(0) * PauliZ(1)])
    first = QiliSim(noise_model=noise_model).execute(pec, readout)
    second = QiliSim(noise_model=noise_model).execute(pec, readout)
    assert np.allclose(first.get_expectation_values(), second.get_expectation_values())


def test_pec_cancels_noise_with_negative_pauli_fidelities():
    circuit = Circuit(1)
    circuit.add(RY(0, theta=0.5))
    noise_model = NoiseModel()
    # Its Z and Y fidelities are 1 - 2 * 0.7 = -0.4, which is invertible
    noise_model.add(BitFlip(probability=0.7), gate=RY)
    observables = [PauliX(0), PauliZ(0)]
    ideal = _expectations(circuit, None, observables)
    noisy = _expectations(circuit, noise_model, observables)

    pec = ProbabilisticErrorCancellation(DigitalPropagation(circuit), num_circuits=4000, seed=5)
    result = QiliSim(noise_model=noise_model).execute(pec, Readout().with_expectation(observables))

    errors = np.array(result.get_metadata()["standard_errors"])
    assert np.all(np.abs(np.array(result.get_expectation_values()) - ideal) < 4 * errors + 1e-9)
    assert np.abs(noisy - ideal).max() > 4 * errors.max()


@pytest.mark.parametrize("entangler", [CNOT(0, 1), Controlled(0, basic_gate=X(1))])
def test_pec_matches_noise_to_gates_like_qilisim(entangler):
    circuit = Circuit(2)
    circuit.add([H(0), entangler])
    noise_model = NoiseModel()
    # QiliSim applies noise added for CNOT to a controlled X too, so PEC must cancel it there
    noise_model.add(Depolarizing(probability=0.2), gate=CNOT)
    noise_model.add(Depolarizing(probability=0.1), gate=CNOT, qubits=[1])
    observables = [PauliZ(0) * PauliZ(1)]
    noisy = _expectations(circuit, noise_model, observables)

    pec = ProbabilisticErrorCancellation(DigitalPropagation(circuit), num_circuits=4000, seed=9)
    result = QiliSim(noise_model=noise_model).execute(pec, Readout().with_expectation(observables))

    error = result.get_metadata()["standard_errors"][0]
    assert result.get_metadata()["sampling_overhead"] > 1
    assert abs(result.get_expectation_values()[0] - 1) < 4 * error
    assert 4 * error < 1 - noisy[0]


def test_pec_uses_sample_frequencies_rather_than_exact_probabilities():
    circuit = Circuit(1)
    circuit.add(H(0))
    backend = _StubSamplesBackend(lambda _: {"0": 3, "1": 1}, probabilities={"0": 0.5, "1": 0.5})
    pec = ProbabilisticErrorCancellation(DigitalPropagation(circuit), NoiseModel(), num_circuits=1)
    result = backend.execute(pec, Readout().with_sampling(nshots=4))
    assert result.get_probabilities() == pytest.approx({"0": 0.75, "1": 0.25})
    # The shot noise of the frequencies, sqrt(p (1 - p) / nshots)
    assert result.get_metadata()["probability_standard_errors"] == pytest.approx(
        {"0": np.sqrt(3 / 64), "1": np.sqrt(3 / 64)}
    )


def test_pec_includes_the_shot_noise_of_expectation_values():
    circuit = Circuit(2)
    circuit.add([H(0), RY(1, theta=0.4)])
    nshots = 100
    observables = [
        PauliZ(0),
        0.5 + PauliZ(0) + 2 * PauliX(1),
        (PauliZ(0) * PauliZ(1)).to_qtensor(),
        3 * PauliI(0),
    ]
    pec = ProbabilisticErrorCancellation(DigitalPropagation(circuit), NoiseModel(), num_circuits=1)
    result = QiliSim().execute(pec, Readout().with_expectation(observables, nshots=nshots))
    values = result.get_original_results()[0].get_expectation_values()
    # Exact for a single Pauli string, the Cauchy-Schwarz bound for several terms, and zero for a constant
    expected = [
        np.sqrt((1 - values[0] ** 2) / nshots),
        np.sqrt((5 - (values[1] - 0.5) ** 2 / 2) / nshots),
        np.sqrt((1 - values[2] ** 2) / nshots),
        0.0,
    ]
    assert result.get_metadata()["standard_errors"] == pytest.approx(expected)


def test_pec_adds_no_corrections_for_barriers():
    noise_model = NoiseModel()
    noise_model.add(Depolarizing(probability=0.1))
    readout = Readout().with_expectation([PauliZ(0)])
    expectations = []
    for gates in ([X(0)], [X(0), Barrier(), Barrier()]):
        circuit = Circuit(1)
        circuit.add(gates)
        pec = ProbabilisticErrorCancellation(DigitalPropagation(circuit), num_circuits=100, seed=1)
        expectations.append(QiliSim(noise_model=noise_model).execute(pec, readout).get_expectation_values())
    assert np.allclose(expectations[0], expectations[1])


def test_pec_rejects_non_invertible_noise():
    noise_model = NoiseModel()
    noise_model.add(Depolarizing(probability=0.75), gate=CNOT)
    pec = ProbabilisticErrorCancellation(DigitalPropagation(_bell_like_circuit()))
    backend = QiliSim(noise_model=noise_model)
    readout = Readout().with_expectation([PauliZ(0)])
    with pytest.raises(ValueError, match="cannot be inverted"):
        backend.execute(pec, readout)


# -- readout mitigation -----------------------------------------------------------------------------------------------


def _readout_noise_model() -> NoiseModel:
    noise_model = NoiseModel()
    noise_model.add(ReadoutAssignment(p01=0.3, p10=0.3))
    noise_model.add(ReadoutAssignment(p01=0.05, p10=0.1))
    noise_model.add(ReadoutAssignment(p01=0.15, p10=0.02), qubits=[2])
    noise_model.add(Depolarizing(probability=0.01), qubits=[2])
    return noise_model


def test_readout_mitigation_properties():
    functional = DigitalPropagation(_bell_like_circuit())
    noise_model = NoiseModel()
    mitigation = ReadoutMitigation(functional, noise_model)
    assert mitigation.functional is functional
    assert mitigation.noise_model is noise_model
    assert ReadoutMitigation(functional).noise_model is None


def test_readout_mitigation_needs_a_sampling_readout():
    mitigation = ReadoutMitigation(DigitalPropagation(_bell_like_circuit()), NoiseModel())
    backend = QiliSim()
    readout = Readout().with_expectation([PauliZ(0)])
    with pytest.raises(ValueError, match="with_sampling"):
        backend.execute(mitigation, readout)


def test_readout_mitigation_needs_a_noise_model():
    mitigation = ReadoutMitigation(DigitalPropagation(_bell_like_circuit()))
    backend = QiliSim()
    readout = Readout().with_sampling(nshots=10)
    with pytest.raises(ValueError, match="neither it nor QiliSim was given a noise model"):
        backend.execute(mitigation, readout)


@pytest.mark.parametrize("from_backend", [False, True])
@pytest.mark.parametrize("expand_samples", [True, False])
def test_readout_mitigation_corrects_assignment_errors(from_backend, expand_samples):
    circuit = Circuit(3)
    circuit.add([H(0), CNOT(0, 1), X(2), M(0, 2)])
    noise_model = _readout_noise_model()
    mitigation = ReadoutMitigation(DigitalPropagation(circuit), None if from_backend else noise_model)
    readout = Readout().with_sampling(nshots=50_000, expand_samples=expand_samples)

    result = QiliSim(noise_model=noise_model).execute(mitigation, readout)

    assert isinstance(result, ModifiedResult)
    assert len(result.get_original_results()) == 1
    assert not result.has_expectation_values()
    assert result.get_metadata()["noise_model"] is noise_model
    first, second = result.get_metadata()["assignment_matrices"]
    # The larger of the global and per-qubit rates applies, the last one added of each
    assert np.allclose(first, [[0.95, 0.1], [0.05, 0.9]])
    assert np.allclose(second, [[0.85, 0.1], [0.15, 0.9]])
    expected = {"0_1": 0.5, "1_1": 0.5} if expand_samples else {"01": 0.5, "11": 0.5}
    for bitstring, probability in expected.items():
        assert abs(result.get_probabilities().get(bitstring, 0) - probability) < 0.02
    assert np.isclose(sum(result.get_probabilities().values()), 1)
    assert all(probability > 0 for probability in result.get_probabilities().values())
    # Mitigated counts are the probabilities rounded to the same number of shots
    samples = result.get_samples()
    assert sum(samples.values()) == 50_000
    for bitstring, count in samples.items():
        assert abs(count - 50_000 * result.get_probabilities()[bitstring]) < 1


def test_readout_mitigation_keeps_other_readouts():
    circuit = Circuit(2)
    circuit.add([H(0), CNOT(0, 1)])
    noise_model = NoiseModel()
    noise_model.add(ReadoutAssignment(p01=0.1, p10=0.1))
    readout = Readout().with_sampling(nshots=1000).with_expectation([PauliZ(0)]).with_state_tomography()
    result = QiliSim(noise_model=noise_model).execute(ReadoutMitigation(DigitalPropagation(circuit)), readout)
    original = result.get_original_results()[0]
    assert result.get_expectation_values() == original.get_expectation_values()
    assert result.state_tomography is original.state_tomography
    assert result.get_samples() != original.get_samples()


def test_readout_mitigation_of_an_analog_evolution():
    schedule = Schedule(hamiltonians={"h": PauliX(0) + 0.5 * PauliX(1)}, total_time=1.0, dt=0.05)
    functional = AnalogEvolution(schedule, initial_state=InitialState.ZERO)
    noise_model = NoiseModel()
    noise_model.add(ReadoutAssignment(p01=0.1, p10=0.1))
    raw = QiliSim().execute(functional, Readout().with_state_tomography()).get_probabilities()

    result = QiliSim(noise_model=noise_model).execute(
        ReadoutMitigation(functional), Readout().with_sampling(nshots=50_000)
    )

    assert len(result.get_metadata()["assignment_matrices"]) == 2
    for bitstring, probability in raw.items():
        assert abs(result.get_probabilities().get(bitstring, 0) - probability) < 0.02


def test_readout_mitigation_without_readout_noise_leaves_probabilities_unchanged():
    circuit = Circuit(2)
    circuit.add(X(1))
    backend = _StubSamplesBackend(lambda _: {"01": 90, "00": 10})
    result = backend.execute(
        ReadoutMitigation(DigitalPropagation(circuit), NoiseModel()), Readout().with_sampling(nshots=100)
    )
    assert len(backend.circuits) == 1
    assert all(np.allclose(matrix, np.eye(2)) for matrix in result.get_metadata()["assignment_matrices"])
    assert result.get_probabilities() == pytest.approx({"01": 0.9, "00": 0.1})
    assert result.get_samples() == {"01": 90, "00": 10}


def test_readout_mitigation_clips_negative_quasi_probabilities():
    circuit = Circuit(1)
    circuit.add(I(0))
    noise_model = NoiseModel()
    noise_model.add(ReadoutAssignment(p01=0.2, p10=0.1))
    backend = _StubSamplesBackend(lambda _: {"0": 5, "1": 95})
    result = backend.execute(
        ReadoutMitigation(DigitalPropagation(circuit), noise_model), Readout().with_sampling(nshots=100)
    )
    # Inverting the assignment gives the quasi-probabilities (-1/14, 15/14), whose nearest distribution is all "1"
    assert result.get_probabilities() == pytest.approx({"1": 1.0})
    assert result.get_samples() == {"1": 100}


def test_readout_mitigation_omits_samples_rounded_to_zero():
    circuit = Circuit(1)
    circuit.add(I(0))
    noise_model = NoiseModel()
    noise_model.add(ReadoutAssignment(p01=0.0, p10=0.0009))
    backend = _StubSamplesBackend(lambda _: {"0": 1, "1": 999})
    result = backend.execute(
        ReadoutMitigation(DigitalPropagation(circuit), noise_model), Readout().with_sampling(nshots=1000)
    )
    # "0" keeps a probability of about 1e-4, a tenth of a shot
    assert 0 < result.get_probabilities()["0"] < 5e-4
    assert result.get_samples() == {"1": 1000}


def test_readout_mitigation_rejects_non_invertible_readout_noise():
    circuit = Circuit(1)
    circuit.add(I(0))
    noise_model = NoiseModel()
    noise_model.add(ReadoutAssignment(p01=0.5, p10=0.5), qubits=[0])
    mitigation = ReadoutMitigation(DigitalPropagation(circuit), noise_model)
    backend = _StubSamplesBackend(lambda _: {"0": 5, "1": 5})
    readout = Readout().with_sampling(nshots=10)
    with pytest.raises(ValueError, match="cannot be inverted"):
        backend.execute(mitigation, readout)


def test_readout_mitigation_rejects_unmatched_bitstrings():
    circuit = Circuit(2)
    circuit.add(M(0, 1))
    mitigation = ReadoutMitigation(DigitalPropagation(circuit), NoiseModel())
    backend = _StubSamplesBackend(lambda _: {"0": 10})
    readout = Readout().with_sampling(nshots=10)
    with pytest.raises(ValueError, match="cannot be matched"):
        backend.execute(mitigation, readout)
