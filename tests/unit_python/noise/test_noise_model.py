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

import matplotlib.pyplot as plt
import numpy as np
import pytest

import qilisdk.utils.visualization.noise_model_renderers
from qilisdk.analog import X as PauliX
from qilisdk.analog import Z
from qilisdk.core import QTensor
from qilisdk.digital import CNOT, RX, RY, RZ, SWAP, Circuit, H, M, S
from qilisdk.digital.gates import X
from qilisdk.noise import (
    BitFlip,
    Dephasing,
    Depolarizing,
    EnvironmentNoise,
    GaussianPerturbation,
    KrausChannel,
    NoiseModel,
    OffsetPerturbation,
    PauliChannel,
    ReadoutAssignment,
)
from qilisdk.noise.parameter_perturbation import ParameterPerturbation
from qilisdk.noise.protocols import AttachmentScope
from qilisdk.utils.visualization import NoiseModelStyle, dark


class GlobalOnlyPerturbation(ParameterPerturbation):
    def perturb(self, value): ...

    @classmethod
    def allowed_scopes(cls) -> frozenset[AttachmentScope]:
        return frozenset({AttachmentScope.GLOBAL})


class NoScopePerturbation(ParameterPerturbation):
    def perturb(self, value): ...

    @classmethod
    def allowed_scopes(cls) -> frozenset[AttachmentScope]:
        return frozenset({})


class NoScopePauliChannel(PauliChannel):
    @classmethod
    def allowed_scopes(cls) -> frozenset[AttachmentScope]:
        return frozenset({})


def test_noise_model_add_global_noise():
    noise_model = NoiseModel()
    noise = Dephasing(t_phi=1.0)

    noise_model.add(noise)

    assert noise_model.global_noise == [noise]
    assert len(noise_model.per_qubit_noise) == 0
    assert len(noise_model.per_gate_noise) == 0


def test_noise_model_add_per_qubit_noise():
    noise_model = NoiseModel()
    noise = Dephasing(t_phi=1.0)

    noise_model.add(noise, qubits=[2])

    assert noise_model.global_noise == []
    assert noise_model.per_qubit_noise[2] == [noise]


def test_noise_model_add_per_gate_noise():
    noise_model = NoiseModel()
    noise = BitFlip(probability=0.1)

    noise_model.add(noise, gate=X)

    assert noise_model.per_gate_noise[X] == [noise]


def test_noise_model_add_per_gate_per_qubit_noise():
    noise_model = NoiseModel()
    noise = BitFlip(probability=0.1)

    noise_model.add(noise, gate=X, qubits=[1, 3])

    assert noise_model.per_gate_per_qubit_noise[X, 1] == [noise]
    assert noise_model.per_gate_per_qubit_noise[X, 3] == [noise]


def test_noise_model_add_global_perturbation():
    noise_model = NoiseModel()
    perturbation = OffsetPerturbation(offset=0.5)

    noise_model.add(perturbation, parameter="theta")

    assert noise_model.global_perturbations["theta"] == [perturbation]


def test_noise_model_add_per_gate_perturbation():
    noise_model = NoiseModel()
    perturbation = OffsetPerturbation(offset=0.5)

    noise_model.add(perturbation, gate=X, parameter="theta")

    assert noise_model.per_gate_perturbations[X, "theta"] == [perturbation]


def test_noise_model_rejects_invalid_arguments():
    noise_model = NoiseModel()
    noise = Dephasing(t_phi=1.0)

    with pytest.raises(ValueError, match="cannot be applied to parameters"):
        noise_model.add(noise, parameter="theta")

    with pytest.raises(ValueError, match="requires a parameter name"):
        noise_model.add(OffsetPerturbation(offset=0.1))

    with pytest.raises(ValueError, match="cannot be applied to specific qubits"):
        noise_model.add(OffsetPerturbation(offset=0.1), parameter="theta", qubits=[1])


def test_noise_model_scope_validation():
    noise_model = NoiseModel()
    dephasing = Dephasing(t_phi=1.0)
    global_only_perturbation = GlobalOnlyPerturbation()
    no_scope_perturbation = NoScopePerturbation()
    no_scope_pauli_channel = NoScopePauliChannel()

    with pytest.raises(ValueError, match="per_gate_type"):
        noise_model.add(dephasing, gate=X)

    with pytest.raises(ValueError, match="per_gate_type"):
        noise_model.add(global_only_perturbation, gate=X, parameter="theta")

    with pytest.raises(ValueError, match="global"):
        noise_model.add(no_scope_perturbation, parameter="theta")

    with pytest.raises(ValueError, match="per_gate_type"):
        noise_model.add(no_scope_perturbation, gate=X, parameter="theta")

    with pytest.raises(ValueError, match="global"):
        noise_model.add(no_scope_pauli_channel)

    with pytest.raises(ValueError, match="per_qubit"):
        noise_model.add(no_scope_pauli_channel, qubits=[0])

    with pytest.raises(ValueError, match="per_gate_type"):
        noise_model.add(no_scope_pauli_channel, gate=X)

    with pytest.raises(ValueError, match="per_gate_type_per_qubit"):
        noise_model.add(no_scope_pauli_channel, gate=X, qubits=[0])


def test_repr():
    noise_model = NoiseModel()
    noise_model.add(Dephasing(t_phi=1.0))
    noise_model.add(BitFlip(probability=0.1), gate=X)
    noise_model.add(BitFlip(probability=0.1), qubits=[1])
    noise_model.add(BitFlip(probability=0.1), qubits=[1], gate=X)
    noise_model.add(OffsetPerturbation(offset=0.5), parameter="theta")
    noise_model.add(OffsetPerturbation(offset=0.5), gate=X, parameter="theta")
    repr_str = str(noise_model)
    assert "NoiseModel" in repr_str
    assert "global_noise" in repr_str
    assert "per_qubit_noise" in repr_str
    assert "per_gate_noise" in repr_str
    assert "global_perturbations" in repr_str
    assert "per_gate_perturbations" in repr_str


def _x_circuit() -> Circuit:
    circuit = Circuit(1)
    circuit.add(X(0))
    return circuit


def test_error_budget_single_element_contributes_all_infidelity():
    model = NoiseModel()
    model.add(Depolarizing(probability=0.1))
    fidelity, contributions, circuits = model._error_budget(_x_circuit())
    assert 0.0 < fidelity < 1.0
    assert len(circuits) == 1
    assert list(contributions) == ["Depolarizing(pX=0.0333, pY=0.0333, pZ=0.0333)"]
    assert contributions["Depolarizing(pX=0.0333, pY=0.0333, pZ=0.0333)"] == pytest.approx(1.0 - fidelity)


def test_error_budget_readout_uses_larger_of_global_and_per_qubit_errors():
    model = NoiseModel()
    model.add(ReadoutAssignment(p01=0.1, p10=0.2))
    model.add(ReadoutAssignment(p01=0.3, p10=0.25), qubits=[0])
    fidelity, contributions, _ = model._error_budget(_x_circuit())
    assert fidelity == pytest.approx(0.75)
    assert contributions["ReadoutAssignment(p01=0.1, p10=0.2)"] == pytest.approx(0.0)
    assert contributions["ReadoutAssignment(p01=0.3, p10=0.25) on qubits 0"] == pytest.approx(0.05)


def test_error_budget_groups_entries_into_elements():
    model = NoiseModel()
    model.add(BitFlip(probability=0.01), qubits=[0, 2])
    model.add(BitFlip(probability=0.01), qubits=[1])
    model.add(PauliChannel(pX=0.02), gate=CNOT)
    model.add(PauliChannel(pZ=0.02), qubits=[1], gate=CNOT)
    model.add(GaussianPerturbation(std=0.1, seed=1), parameter="theta")
    model.add(OffsetPerturbation(offset=0.1), gate=RX, parameter="theta")
    budget = model._error_budget(nqubits=3, ngates=10, ncircuits=2, seed=7)
    assert [(c.nqubits, len(c.gates)) for c in budget.circuits] == [(3, 10), (3, 10)]
    contributions = budget.contributions
    assert set(contributions) == {
        "BitFlip(pX=0.01, pY=0, pZ=0) on qubits 0, 1, 2",
        "PauliChannel(pX=0.02, pY=0, pZ=0) on CNOT",
        "PauliChannel(pX=0, pY=0, pZ=0.02) on CNOT qubits 1",
        "GaussianPerturbation(mean=0, std=0.1) on theta",
        "OffsetPerturbation(offset=0.1) on RX.theta",
    }


def test_error_budget_is_reproducible_and_leaves_perturbations_untouched():
    model = NoiseModel()
    model.add(GaussianPerturbation(std=0.2, seed=3), gate=RX, parameter="theta")
    model.add(Depolarizing(probability=0.02))
    first = model._error_budget(ngates=10, ncircuits=2, seed=11)
    second = model._error_budget(ngates=10, ncircuits=2, seed=11)
    assert (first.fidelity, first.contributions) == (second.fidelity, second.contributions)


def test_error_budget_random_circuits_cover_model_qubits_and_gates(monkeypatch):
    calls = []
    original_random = Circuit.random

    def recording_random(*args, **kwargs):
        calls.append(args)
        return original_random(*args, **kwargs)

    monkeypatch.setattr(Circuit, "random", recording_random)
    gate_model = NoiseModel()
    gate_model.add(PauliChannel(pX=0.01), qubits=[1], gate=SWAP)
    gate_model.add(PauliChannel(pX=0.01), gate=S)
    gate_model.add(PauliChannel(pX=0.01), gate=M)
    gate_model._error_budget(ngates=4, ncircuits=1)
    environment_model = NoiseModel()
    environment_model.add(Dephasing(t_phi=10.0), qubits=[1])
    environment_model.add(EnvironmentNoise(n_environment_qubits=1, couplings=[(0.1, Z(2), PauliX(0))]))
    environment_model._error_budget(ngates=1, ncircuits=1)
    assert calls[0][:3] == (2, {H, RX, RY, RZ, S}, {CNOT, SWAP})
    assert calls[1][0] == 3


def test_error_budget_empty_model_raises():
    model = NoiseModel()
    with pytest.raises(ValueError, match="no elements"):
        model._error_budget()


def test_error_budget_without_circuits_raises():
    model = NoiseModel()
    model.add(BitFlip(probability=0.1))
    with pytest.raises(ValueError, match="at least 1"):
        model._error_budget(ncircuits=0)
    # The number of random circuits is ignored when a circuit is given
    assert model._error_budget(_x_circuit(), ncircuits=0).fidelity == pytest.approx(0.9)


def test_error_budget_numbers_elements_sharing_a_rounded_label():
    model = NoiseModel()
    model.add(BitFlip(probability=0.10001))
    model.add(BitFlip(probability=0.10002))
    contributions = model._error_budget(_x_circuit()).contributions
    assert contributions == {
        "BitFlip(pX=0.1, pY=0, pZ=0) #1": pytest.approx(0.10001 * (1 - 2 * 0.10002)),
        "BitFlip(pX=0.1, pY=0, pZ=0) #2": pytest.approx(0.10002 * (1 - 2 * 0.10001)),
    }


def _bit_flip_kraus(probability: float) -> KrausChannel:
    identity = np.sqrt(1 - probability) * np.eye(2)
    flip = np.sqrt(probability) * np.array([[0, 1], [1, 0]])
    return KrausChannel([QTensor(identity), QTensor(flip)])


def test_error_budget_and_draw_show_kraus_channels_by_name(tmp_path):
    first, second = _bit_flip_kraus(0.1000001), _bit_flip_kraus(0.1000002)
    # The channels differ, but by less than their repr shows
    assert repr(first) == repr(second)
    model = NoiseModel()
    model.add(first)
    model.add(second)
    model.add(_bit_flip_kraus(0.1), qubits=[0, 1])
    contributions = model._error_budget(_x_circuit()).contributions
    assert list(contributions) == ["KrausChannel #1", "KrausChannel #2", "KrausChannel on qubits 0, 1"]
    assert contributions["KrausChannel #1"] < contributions["KrausChannel #2"]
    model.draw(filepath=str(tmp_path / "kraus.png"), circuit=_x_circuit())
    legend = plt.gcf().axes[0].get_legend()
    assert all(text.get_text().startswith("KrausChannel") for text in legend.get_texts())
    plt.close("all")


def _subtitle_of(figure) -> str:
    (subtitle,) = [artist for artist in figure.artists if artist.get_alpha() is not None]
    return subtitle.get_text()


def test_draw_saves_or_shows(monkeypatch, tmp_path):
    shown = []
    monkeypatch.setattr(qilisdk.utils.visualization.noise_model_renderers.plt, "show", lambda: shown.append(True))
    model = NoiseModel()
    model.add(Depolarizing(probability=0.05))
    model.draw(circuit=_x_circuit())
    assert shown == [True]
    assert _subtitle_of(plt.gcf()) == (
        "Fidelity regained by removing each noise source\nOn a circuit of 1 qubit and 1 gate (fidelity 0.967)"
    )
    filepath = tmp_path / "budget.png"
    model.draw(NoiseModelStyle(theme=dark), filepath=str(filepath), circuit=_x_circuit())
    assert filepath.exists()
    assert shown == [True]
    plt.close("all")


@pytest.mark.parametrize(
    ("ncircuits", "expected"),
    [
        (1, "Averaged over a random circuit of 2 qubits and 6 gates"),
        (3, "Averaged over 3 random circuits of 2 qubits and 6 gates"),
    ],
)
def test_draw_subtitle_names_random_circuits(monkeypatch, ncircuits, expected):
    monkeypatch.setattr(qilisdk.utils.visualization.noise_model_renderers.plt, "show", lambda: None)
    model = NoiseModel()
    model.add(Depolarizing(probability=0.05))
    model.draw(ngates=6, ncircuits=ncircuits, seed=2)
    fidelity = model._error_budget(ngates=6, ncircuits=ncircuits, seed=2).fidelity
    assert _subtitle_of(plt.gcf()) == (
        f"Fidelity regained by removing each noise source\n{expected} (fidelity {fidelity:.3f})"
    )
    plt.close("all")


def test_draw_subtitle_from_style_takes_precedence(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.noise_model_renderers.plt, "show", lambda: None)
    model = NoiseModel()
    model.add(Depolarizing(probability=0.05))
    model.draw(NoiseModelStyle(subtitle="My own subtitle"), circuit=_x_circuit())
    assert _subtitle_of(plt.gcf()) == "My own subtitle"
    plt.close("all")
