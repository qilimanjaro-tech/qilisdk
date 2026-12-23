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

import qilisdk.utils.visualization.circuit_renderers
from qilisdk.algorithms import QuantumReservoir, ReservoirLayer
from qilisdk.backends.backend_config import DigitalMethod, ExecutionConfig, MonteCarloConfig
from qilisdk.backends.qilisim import QiliSim
from qilisdk.core import ket
from qilisdk.digital import CNOT, RX, Circuit, H, M, Reset, X
from qilisdk.digital.circuit_transpiler import CircuitTranspiler
from qilisdk.digital.circuit_transpiler_passes import (
    CancelIdentityPairsPass,
    CustomLayoutPass,
    DecomposeMultiControlledGatesPass,
    DecomposeToCanonicalBasisPass,
    FuseSingleQubitGatesPass,
    SabreLayoutPass,
    SabreSwapPass,
)
from qilisdk.digital.exceptions import GateHasNoMatrixError, QubitOutOfRangeError, UnsupportedGateError
from qilisdk.functionals import DigitalPropagation
from qilisdk.noise import BitFlip, NoiseModel
from qilisdk.readout import Readout
from qilisdk.utils.openqasm import from_qasm2, from_qasm3, to_qasm2, to_qasm3
from qilisdk.utils.serialization import deserialize, serialize
from qilisdk.utils.visualization.circuit_renderers import MatplotlibCircuitRenderer

STATEVECTOR_METHODS = [DigitalMethod.statevector(matrix_free=False), DigitalMethod.statevector(matrix_free=True)]


def circuit_of(nqubits: int, *gates) -> Circuit:
    circuit = Circuit(nqubits)
    circuit.add(list(gates))
    return circuit


def final_state(circuit: Circuit, backend: QiliSim | None = None) -> np.ndarray:
    result = (backend or QiliSim()).execute(DigitalPropagation(circuit), Readout().with_state_tomography())
    return result.get_state().to_density_matrix().dense()


# --- Gate -------------------------------------------------------------------------------------------------------------


def test_reset_gate():
    reset = Reset(2, 0)
    assert reset.name == "Reset"
    assert reset.qubits == reset.target_qubits == (2, 0)
    assert reset.control_qubits == ()
    assert not reset.is_parameterized
    assert repr(reset) == "Reset(2, 0)"
    assert reset == Reset(2, 0)
    assert reset != Reset(0)
    with pytest.raises(GateHasNoMatrixError):
        _ = reset.matrix


@pytest.mark.parametrize(("qubits", "match"), [((), "at least one qubit"), ((0, 0), "same qubit")])
def test_reset_rejects_invalid_qubits(qubits, match):
    with pytest.raises(ValueError, match=match):
        Reset(*qubits)


def test_reset_in_a_circuit():
    circuit = circuit_of(2, H(0), Reset(0, 1))
    assert deserialize(serialize(circuit), Circuit) == circuit
    out_of_range = Reset(2)
    with pytest.raises(QubitOutOfRangeError):
        circuit.add(out_of_range)
    with pytest.raises(GateHasNoMatrixError):
        circuit.to_matrix()


# --- Simulation -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", STATEVECTOR_METHODS)
@pytest.mark.parametrize("monte_carlo", [None, MonteCarloConfig(trajectories=4000)], ids=["exact", "monte_carlo"])
def test_resetting_half_of_a_bell_pair_leaves_the_other_half_mixed(method, monte_carlo):
    backend = QiliSim(
        digital_simulation_method=method, execution_config=ExecutionConfig(seed=3, monte_carlo=monte_carlo)
    )
    state = final_state(circuit_of(2, H(0), CNOT(0, 1), Reset(0)), backend)
    np.testing.assert_allclose(state, np.diag([0.5, 0.5, 0, 0]), atol=1e-9 if monte_carlo is None else 0.05)


@pytest.mark.parametrize("method", STATEVECTOR_METHODS)
def test_gates_after_a_reset_act_on_zero(method):
    backend = QiliSim(digital_simulation_method=method)
    state = final_state(circuit_of(2, X(0), RX(1, theta=0.4), Reset(0, 1), X(1)), backend)
    np.testing.assert_allclose(state, np.diag([0, 1, 0, 0]), atol=1e-9)


@pytest.mark.parametrize("method", STATEVECTOR_METHODS)
def test_reset_separates_measurements_without_recording_anything(method):
    circuit = circuit_of(1, X(0), M(0), Reset(0), M(0))
    result = QiliSim(digital_simulation_method=method).execute(
        DigitalPropagation(circuit), Readout().with_sampling(nshots=50)
    )
    assert [step.get_samples() for step in result.intermediate_results] == [{"1": 50}]
    assert result.get_samples() == {"0": 50}


@pytest.mark.parametrize("method", STATEVECTOR_METHODS)
@pytest.mark.parametrize("gate", [None, Reset], ids=["every_gate", "resets"])
def test_noise_is_applied_after_a_reset(method, gate):
    noise_model = NoiseModel()
    noise_model.add(BitFlip(probability=0.1), gate=gate)
    backend = QiliSim(noise_model=noise_model, digital_simulation_method=method)
    np.testing.assert_allclose(final_state(circuit_of(1, Reset(0)), backend), np.diag([0.9, 0.1]), atol=1e-9)


@pytest.mark.parametrize(("method", "name"), [(DigitalMethod.stabilizer(), "stabilizer"), (DigitalMethod.mps(), "MPS")])
def test_other_qilisim_methods_reject_resets(method, name):
    backend = QiliSim(digital_simulation_method=method)
    functional, readout = DigitalPropagation(circuit_of(1, Reset(0))), Readout().with_sampling(nshots=10)
    with pytest.raises(ValueError, match=f"Resets are not supported by the {name} method"):
        backend.execute(functional, readout)


def test_reset_in_a_reservoir_matches_qubits_to_reset():
    dynamics, layers = [H(0), CNOT(0, 1), RX(1, theta=0.7)], [{}, {}]
    readout = Readout().with_state_tomography()
    with_gate = ReservoirLayer(evolution_dynamics=circuit_of(2, Reset(0), *dynamics))
    with_option = ReservoirLayer(evolution_dynamics=circuit_of(2, *dynamics), qubits_to_reset=[0])
    states = [
        QiliSim().execute(QuantumReservoir(ket(0, 0), layer, layers), readout).get_state().dense()
        for layer in (with_gate, with_option)
    ]
    np.testing.assert_allclose(states[0], states[1], atol=1e-9)


@pytest.mark.parametrize(
    ("module", "backend_name"), [("qutip_backend", "QutipBackend"), ("cudaq_backend", "CudaqBackend")]
)
def test_other_backends_reject_resets(module, backend_name):
    pytest.importorskip("qutip_qip" if module == "qutip_backend" else "cudaq")
    backend = getattr(pytest.importorskip(f"qilisdk.backends.{module}"), backend_name)()
    functional, readout = DigitalPropagation(circuit_of(1, Reset(0))), Readout().with_sampling(nshots=10)
    with pytest.raises(UnsupportedGateError, match="Reset"):
        backend.execute(functional, readout)


# --- Transpilation ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "transpiler_pass",
    [
        CancelIdentityPairsPass(),
        DecomposeMultiControlledGatesPass(),
        DecomposeToCanonicalBasisPass(),
        FuseSingleQubitGatesPass(),
        CustomLayoutPass(topology=[(0, 1), (1, 2)], layout={0: 0, 1: 1, 2: 2}),
        SabreLayoutPass(topology=[(0, 1), (1, 2)]),
        SabreSwapPass(topology=[(0, 1), (1, 2)]),
    ],
    ids=lambda transpiler_pass: type(transpiler_pass).__name__,
)
def test_transpiler_passes_keep_resets(transpiler_pass):
    # Qubits 0 and 2 are not connected, but resetting both of them needs no routing
    output = transpiler_pass.run(circuit_of(3, H(0), CNOT(0, 1), Reset(0, 2), M(0, 1, 2)))
    assert [len(gate.qubits) for gate in output.gates if isinstance(gate, Reset)] == [2]
    assert not any(gate.name == "SWAP" for gate in output.gates)


@pytest.mark.parametrize("topology", [None, [(0, 1), (1, 2)]], ids=["no_topology", "topology"])
def test_transpiler_does_not_optimize_across_a_reset(topology):
    circuit = circuit_of(3, X(0), Reset(0), X(0), CNOT(0, 2), M(0, 1, 2))
    output = CircuitTranspiler.default(topology=topology).transpile(circuit).circuit
    samples = QiliSim().execute(DigitalPropagation(output), Readout().with_sampling(nshots=20)).get_samples()
    assert samples == {"101": 20}


# --- Serialization ----------------------------------------------------------------------------------------------------


def test_reset_qasm2():
    circuit = circuit_of(3, H(0), Reset(2, 0))
    qasm = to_qasm2(circuit)
    assert qasm.splitlines()[-2:] == ["reset q[2];", "reset q[0];"]
    assert from_qasm2(qasm) == circuit_of(3, H(0), Reset(2), Reset(0))
    assert from_qasm2("OPENQASM 2.0;\nqreg a[1];\nqreg b[2];\nreset b;\n").gates == [Reset(1, 2)]


@pytest.mark.parametrize(
    ("line", "error"),
    [
        ("reset;", "Invalid reset instruction"),
        ("reset q[0], q[1];", "Invalid reset instruction"),
        ("reset r;", "Undeclared quantum register 'r' in reset"),
        ("reset q[2];", "out of range"),
    ],
)
def test_from_qasm2_rejects_invalid_resets(line, error):
    with pytest.raises(ValueError, match=error):
        from_qasm2(f"OPENQASM 2.0;\nqreg q[2];\n{line}\n")


def test_reset_qasm3():
    pytest.importorskip("openqasm3")
    qasm = to_qasm3(circuit_of(3, H(0), Reset(2, 0)))
    assert qasm.splitlines()[-2:] == ["reset q[2];", "reset q[0];"]
    assert from_qasm3(qasm) == circuit_of(3, H(0), Reset(2), Reset(0))
    assert from_qasm3("OPENQASM 3.0;\nqubit[2] q;\nreset q;\n").gates == [Reset(0, 1)]


def test_reset_is_rejected_by_qir():
    pytest.importorskip("pyqir")
    from qilisdk.utils.qir import to_qir  # ruff: ignore[import-outside-top-level]

    circuit = circuit_of(1, Reset(0))
    with pytest.raises(NotImplementedError, match="Reset"):
        to_qir(circuit)


# --- Drawing ----------------------------------------------------------------------------------------------------------


def test_every_reset_qubit_is_drawn_as_its_own_box(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", lambda: None)
    renderer = MatplotlibCircuitRenderer(circuit_of(3, Reset(0, 2), H(1), Reset(1)))
    renderer.plot()
    boxes = [text for text in renderer.axes.texts if text.get_text() == r"$|0\rangle$" and text.get_zorder() > 0]
    assert len({text.get_position() for text in boxes}) == 3
    assert [sorted(layer) for layer in renderer._layer_gate_mapping.values()] == [[0, 1, 2], [1]]
