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

from enum import Enum
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest
from loguru import logger

pytest.importorskip(
    "cudaq",
    reason="CUDA backend tests require the 'cuda' optional dependency",
    exc_type=ImportError,
)

from qilisdk.algorithms.quantum_reservoirs import QuantumReservoir, ReservoirLayer
from qilisdk.algorithms.variational_program import VariationalProgram
from qilisdk.analog import I as pauli_i
from qilisdk.analog import Schedule
from qilisdk.analog import X as pauli_x
from qilisdk.analog import Y as pauli_y
from qilisdk.analog import Z as pauli_z
from qilisdk.analog.hamiltonian import Hamiltonian, PauliI, PauliX, PauliY, PauliZ
from qilisdk.backends.cudaq_backend import (
    _SWAP_OP_NAME,
    CudaqBackend,
    CudaqSamplingMethod,
    cudaq_to_standard,
    reverse_bits,
)
from qilisdk.core import Parameter
from qilisdk.core.model import Model
from qilisdk.core.qtensor import InitialState, QTensor, ket
from qilisdk.core.variables import BinaryVariable
from qilisdk.cost_functions.model_cost_function import ModelCostFunction
from qilisdk.digital.ansatz import HardwareEfficientAnsatz
from qilisdk.digital.circuit import Circuit
from qilisdk.digital.circuit_transpiler_passes import DecomposeMultiControlledGatesPass
from qilisdk.digital.classical_register import ClassicalRegister
from qilisdk.digital.exceptions import UnsupportedGateError
from qilisdk.digital.gates import (
    CNOT,
    RX,
    RY,
    RZ,
    SWAP,
    U1,
    U2,
    U3,
    Adjoint,
    Barrier,
    BasicGate,
    Controlled,
    H,
    I,
    M,
    S,
    T,
    X,
    Y,
    Z,
)
from qilisdk.functionals.analog_evolution import AnalogEvolution
from qilisdk.functionals.digital_propagation import DigitalPropagation
from qilisdk.functionals.functional_result import FunctionalResult
from qilisdk.noise import AmplitudeDamping, BitFlip, Dephasing, LindbladGenerator, NoiseModel
from qilisdk.noise.offset_perturbation import OffsetPerturbation
from qilisdk.optimizers.optimizer_result import OptimizerResult
from qilisdk.optimizers.scipy_optimizer import SciPyOptimizer
from qilisdk.readout import ExpectationReadout, Readout, SamplingReadout, StateTomographyReadout
from qilisdk.settings import Precision, get_settings

COMPLEX_DTYPE = get_settings().complex_precision.dtype

# --- Dummy classes and helper functions ---


def _get_float_precision():
    return "fp32" if get_settings().complex_precision == Precision.COMPLEX_64 else "fp64"


@pytest.fixture
def mock_cuda_dynamics(monkeypatch):
    """Patch out ``cudaq.evolve`` / ``set_target`` / ``State.from_data`` for analog-evolution tests.

    Returns a namespace exposing the ``evolve`` and ``state_from_data`` mocks and the ``result``
    object returned by ``evolve``. ``result.final_state`` defaults to a normalized single-qubit
    statevector; tests needing a different shape (e.g. a density matrix) or intermediate states can
    override the relevant attributes on ``result``.
    """
    result = MagicMock()
    result.final_state = MagicMock(return_value=np.array([1 / np.sqrt(2), -1 / np.sqrt(2)]))
    evolve = MagicMock(return_value=result)
    state_from_data = MagicMock(return_value=None)
    monkeypatch.setattr("qilisdk.backends.cudaq_backend.evolve", evolve)
    monkeypatch.setattr("qilisdk.backends.cudaq_backend.cudaq.set_target", lambda target, option=None: None)
    monkeypatch.setattr("qilisdk.backends.cudaq_backend.State.from_data", state_from_data)
    # this is just a convenient way to return all three mocks
    return SimpleNamespace(evolve=evolve, result=result, state_from_data=state_from_data)


class DummyKernel:
    """A dummy kernel that records method calls."""

    def __init__(self):
        self.calls = []
        self.qubits = []
        self.name = ""
        self.module = None

    def qalloc(self, n):
        self.qubits = [f"q{i}" for i in range(n)]
        return self.qubits

    def i(self, qubit):
        self.calls.append(("i", qubit))

    def x(self, qubit):
        self.calls.append(("x", qubit))

    def y(self, qubit):
        self.calls.append(("y", qubit))

    def z(self, qubit):
        self.calls.append(("z", qubit))

    def h(self, qubit):
        self.calls.append(("h", qubit))

    def s(self, qubit):
        self.calls.append(("s", qubit))

    def t(self, qubit):
        self.calls.append(("t", qubit))

    def rx(self, angle, qubit):
        self.calls.append(("rx", angle, qubit))

    def ry(self, angle, qubit):
        self.calls.append(("ry", angle, qubit))

    def rz(self, angle, qubit):
        self.calls.append(("rz", angle, qubit))

    def u3(self, theta, phi, delta, target):
        self.calls.append(("u3", theta, phi, delta, target))

    def swap(self, qubit_0, qubit_1):
        self.calls.append(("swap", qubit_0, qubit_1))

    def qilisdk_swap(self, qubit_0, qubit_1):
        self.calls.append((_SWAP_OP_NAME, qubit_0, qubit_1))

    def control(self, target_kernel, control_qubit, target_qubit):
        self.calls.append(("control", control_qubit, target_qubit))

    def adjoint(self, target_kernel, target_qubit):
        self.calls.append(("adjoint", target_qubit))

    def mz(self, qubit):
        self.calls.append(("mz", qubit))


# This dummy make_kernel function returns a singleton when called without arguments.
def dummy_make_kernel(*args, **kwargs):
    if not args:
        return dummy_make_kernel.main_kernel
    return DummyKernel(), "dummy_qubit"


dummy_make_kernel.main_kernel = DummyKernel()


class DummyGate(BasicGate):
    """A dummy basic gate to trigger unsupported-gate errors."""

    def __init__(self, qubit: int) -> None:
        super().__init__((qubit,))

    @property
    def name(self) -> str: ...  # type: ignore

    def _generate_matrix(self) -> QTensor:
        return QTensor(np.eye(2, dtype=COMPLEX_DTYPE))


def _build_quantum_reservoir_functional() -> QuantumReservoir:
    schedule = Schedule(
        dt=1,
        hamiltonians={"h": pauli_z(0)},
        coefficients={"h": {(0, 10): lambda t: 1 - t / 10}},
    )
    pre = Circuit(1)
    pre.add(H(0))
    post = Circuit(1)
    post.add(X(0))
    reservoir_layer = ReservoirLayer(
        evolution_dynamics=schedule,
        input_encoding=pre,
        output_encoding=post,
        qubits_to_reset=[0],
    )
    return QuantumReservoir(
        initial_state=ket(0),
        reservoir_layer=reservoir_layer,
        input_per_layer=[{}, {}],
    )


# --- Parameterized test cases for basic gate handler ---
# For each case, we create an instance and note the expected call on the dummy kernel.
basic_gate_test_cases = [
    (I(0), ("i", "q0")),
    (X(0), ("x", "q0")),
    (Y(0), ("y", "q0")),
    (Z(0), ("z", "q0")),
    (H(0), ("h", "q0")),
    (S(0), ("s", "q0")),
    (T(0), ("t", "q0")),
    (RX(0, theta=0.5), ("rx", 0.5, "q0")),
    (RY(0, theta=0.6), ("ry", 0.6, "q0")),
    (RZ(0, phi=0.7), ("rz", 0.7, "q0")),
    (U1(0, phi=0.8), ("u3", 0.0, 0.8, 0.0, "q0")),
    (U2(0, phi=0.9, gamma=1.0), ("u3", np.pi / 2, 0.9, 1.0, "q0")),
    (U3(0, theta=1.1, phi=1.2, gamma=1.3), ("u3", 1.1, 1.2, 1.3, "q0")),
]
swap_test_case: list[tuple[BasicGate, tuple]] = [(SWAP(0, 1), ("swap", "q0", "q1"))]


# --- Simulation method tests ---


@patch("cudaq.num_available_gpus", return_value=0)
@patch("cudaq.set_target")
@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"0": 1000})
def test_state_vector_no_gpu(mock_sample, mock_make_kernel, mock_set_target, mock_num_gpus):
    backend = CudaqBackend(sampling_method=CudaqSamplingMethod.STATE_VECTOR)
    circuit = Circuit(nqubits=1)
    result = backend.execute(DigitalPropagation(circuit=circuit), Readout().with_sampling(nshots=10))
    mock_set_target.assert_called_with("qpp-cpu")
    assert isinstance(result, FunctionalResult)
    assert result.get_samples() == {"0": 1000}


@patch("cudaq.num_available_gpus", return_value=1)
@patch("cudaq.set_target")
@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"0": 1000})
def test_state_vector_with_gpu(mock_sample, mock_make_kernel, mock_set_target, mock_num_gpus):
    backend = CudaqBackend(sampling_method=CudaqSamplingMethod.STATE_VECTOR)
    circuit = Circuit(nqubits=1)
    result = backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=10))
    float_precision = _get_float_precision()
    mock_set_target.assert_called_with("nvidia", option=float_precision)
    assert isinstance(result, FunctionalResult)
    assert result.get_samples() == {"0": 1000}


@patch("cudaq.set_target")
@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"0": 1000})
def test_tensornet(mock_sample, mock_make_kernel, mock_set_target):
    backend = CudaqBackend(sampling_method=CudaqSamplingMethod.TENSOR_NETWORK)
    circuit = Circuit(nqubits=1)
    result = backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=10))
    mock_set_target.assert_called_with("tensornet")
    assert isinstance(result, FunctionalResult)
    assert result.get_samples() == {"0": 1000}


@patch("cudaq.set_target")
@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"0": 1000})
def test_matrix_product_state(mock_sample, mock_make_kernel, mock_set_target):
    backend = CudaqBackend(sampling_method=CudaqSamplingMethod.MATRIX_PRODUCT_STATE)
    circuit = Circuit(nqubits=1)
    result = backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=10))
    mock_set_target.assert_called_with("tensornet-mps")
    assert isinstance(result, FunctionalResult)
    assert result.get_samples() == {"0": 1000}


# --- Parameterized tests for basic gate execution ---


@pytest.mark.parametrize(("gate_instance", "expected_call"), basic_gate_test_cases + swap_test_case)
@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"00": 1000})
@patch("cudaq.set_target")
def test_execute_basic_gate_handler(
    mock_set_target, mock_sample, mock_make_kernel, gate_instance, expected_call, monkeypatch
):
    # Reset the main dummy kernel for a clean slate.
    monkeypatch.setattr(dummy_make_kernel, "main_kernel", DummyKernel())
    backend = CudaqBackend()
    circuit = Circuit(nqubits=2)
    circuit._gates.append(gate_instance)
    backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=10))
    calls = dummy_make_kernel.main_kernel.calls
    assert expected_call in calls


@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"00": 1000})
@patch("cudaq.set_target")
def test_execute_swap_with_noise_uses_custom_operation(mock_set_target, mock_sample, mock_make_kernel, monkeypatch):
    # CUDA-Q takes no noise channel on its built-in swap, so a noisy backend emits the custom one.
    monkeypatch.setattr(dummy_make_kernel, "main_kernel", DummyKernel())
    noise_model = NoiseModel()
    noise_model.add(BitFlip(probability=0.1))
    backend = CudaqBackend(noise_model=noise_model)
    circuit = Circuit(nqubits=2)
    circuit.add(SWAP(0, 1))
    backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=10))
    calls = dummy_make_kernel.main_kernel.calls
    assert (_SWAP_OP_NAME, "q0", "q1") in calls
    assert ("swap", "q0", "q1") not in calls


# --- Parameterized tests for controlled gate execution ---
# In controlled mode the main kernel should receive a ('control', 'q0', 'q1') call.
@pytest.mark.parametrize("gate_instance", [case[0] for case in basic_gate_test_cases])
@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"00": 1000})
@patch("cudaq.set_target")
def test_execute_controlled_handler(mock_set_target, mock_sample, mock_make_kernel, gate_instance, monkeypatch):
    monkeypatch.setattr(dummy_make_kernel, "main_kernel", DummyKernel())
    backend = CudaqBackend()
    circuit = Circuit(nqubits=2)
    controlled_gate = Controlled(1, basic_gate=gate_instance)
    circuit._gates.append(controlled_gate)
    backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=10))
    calls = dummy_make_kernel.main_kernel.calls
    assert ("control", "q1", "q0") in calls


# --- Parameterized tests for adjoint gate execution ---
# In adjoint mode the main kernel should receive an ('adjoint', 'q0') call.
@pytest.mark.parametrize("gate_instance", [case[0] for case in basic_gate_test_cases])
@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"0": 1000})
@patch("cudaq.set_target")
def test_execute_adjoint_handler(mock_set_target, mock_sample, mock_make_kernel, gate_instance, monkeypatch):
    monkeypatch.setattr(dummy_make_kernel, "main_kernel", DummyKernel())
    backend = CudaqBackend()
    circuit = Circuit(nqubits=1)
    adjoint_gate = Adjoint(gate_instance)
    circuit._gates.append(adjoint_gate)
    backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=10))
    calls = dummy_make_kernel.main_kernel.calls
    assert ("adjoint", "q0") in calls


# The adjoint of a controlled gate should be applied as a controlled adjoint, keeping its control qubit.
@pytest.mark.parametrize("gate_instance", [case[0] for case in basic_gate_test_cases])
@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"00": 1000})
@patch("cudaq.set_target")
def test_execute_adjoint_of_controlled_handler(
    mock_set_target, mock_sample, mock_make_kernel, gate_instance, monkeypatch
):
    monkeypatch.setattr(dummy_make_kernel, "main_kernel", DummyKernel())
    backend = CudaqBackend()
    circuit = Circuit(nqubits=2)
    circuit._gates.append(Adjoint(Controlled(1, basic_gate=gate_instance)))
    backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=10))
    calls = dummy_make_kernel.main_kernel.calls
    assert ("control", "q1", "q0") in calls
    assert all(call[0] != "adjoint" for call in calls)


# --- Tests for measurement handling ---


@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"00": 1000})
@patch("cudaq.set_target")
def test_execute_measurement_full(mock_set_target, mock_sample, mock_make_kernel, monkeypatch):
    monkeypatch.setattr(dummy_make_kernel, "main_kernel", DummyKernel())
    backend = CudaqBackend()
    circuit = Circuit(nqubits=2)
    measurement_gate = M(0, 1)
    circuit._gates.append(measurement_gate)
    backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=10))
    calls = dummy_make_kernel.main_kernel.calls
    # Full measurement: kernel.mz is called once with the full qubit list.
    assert ("mz", dummy_make_kernel.main_kernel.qubits) in calls


@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"00": 1000})
@patch("cudaq.set_target")
def test_execute_measurement_partial(mock_set_target, mock_sample, mock_make_kernel, monkeypatch):
    monkeypatch.setattr(dummy_make_kernel, "main_kernel", DummyKernel())
    backend = CudaqBackend()
    circuit = Circuit(nqubits=3)
    measurement_gate = M(1, 2)
    circuit._gates.append(measurement_gate)
    backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=10))
    calls = dummy_make_kernel.main_kernel.calls
    assert ("mz", dummy_make_kernel.main_kernel.qubits[1]) in calls
    assert ("mz", dummy_make_kernel.main_kernel.qubits[2]) in calls


@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"0": 1000})
@patch("cudaq.set_target")
def test_execute_measurement_partial_with_bad_samples_raises(
    mock_set_target, mock_sample, mock_make_kernel, monkeypatch
):
    monkeypatch.setattr(dummy_make_kernel, "main_kernel", DummyKernel())
    backend = CudaqBackend()
    circuit = Circuit(nqubits=3)
    measurement_gate = M(1, 2)
    circuit._gates.append(measurement_gate)
    func = DigitalPropagation(circuit)
    read = Readout().with_sampling(nshots=10)
    with pytest.raises(ValueError, match="filter samples for more qubits"):
        backend.execute(func, read)


# --- Tests for unsupported gate errors ---


@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"0": 1000})
@patch("cudaq.set_target")
def test_execute_unsupported_gate(mock_set_target, mock_sample, mock_make_kernel):
    backend = CudaqBackend()
    circuit = Circuit(nqubits=1)
    circuit._gates.append(DummyGate(0))
    func = DigitalPropagation(circuit)
    read = Readout().with_sampling(nshots=10)
    with pytest.raises(UnsupportedGateError):
        backend.execute(func, read)


def test_controlled_with_unsupported_basic_gate_raises(monkeypatch):
    class BadGate(BasicGate):
        name = "Bad"

        def __init__(self, q=0):
            super().__init__((q,))

        def _generate_matrix(self):
            return QTensor(np.eye(2))

    be = CudaqBackend()
    circuit = Circuit(2)  # small helper from Backend superclass
    circuit._gates.append(Controlled(1, basic_gate=BadGate(0)))

    func = DigitalPropagation(circuit)
    read = Readout().with_sampling(nshots=10)
    with pytest.raises(UnsupportedGateError):
        be.execute(func, read)


def test_controlled_with_multi_qubit_basic_gate_raises():
    circuit = Circuit(3)
    circuit.add(Controlled(0, basic_gate=SWAP(1, 2)))
    func = DigitalPropagation(circuit)
    read = Readout().with_sampling(nshots=10)
    backend = CudaqBackend()
    with pytest.raises(UnsupportedGateError):
        backend.execute(func, read)


@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"000": 1000})
@patch("cudaq.set_target")
def test_controlled_multiple_controls_are_transpiled(mock_set_target, mock_sample, mock_make_kernel, monkeypatch):
    monkeypatch.setattr(dummy_make_kernel, "main_kernel", DummyKernel())
    backend = CudaqBackend()
    circuit = Circuit(nqubits=3)
    controlled_gate = Controlled(0, 1, basic_gate=X(2))
    circuit._gates.append(controlled_gate)

    transpiled = DecomposeMultiControlledGatesPass().run(circuit)
    expected_control_calls = [
        ("control", f"q{gate.control_qubits[0]}", f"q{gate.target_qubits[0]}")
        for gate in transpiled.gates
        if isinstance(gate, Controlled)
    ]

    backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=10))
    actual_control_calls = [call for call in dummy_make_kernel.main_kernel.calls if call[0] == "control"]

    assert actual_control_calls == expected_control_calls


@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"0": 1000})
@patch("cudaq.set_target")
def test_adjoint_unsupported_gate_error(mock_set_target, mock_sample, mock_make_kernel):
    backend = CudaqBackend()
    circuit = Circuit(nqubits=1)
    adjoint_gate = Adjoint(DummyGate(0))
    circuit._gates.append(adjoint_gate)
    func = DigitalPropagation(circuit)
    read = Readout().with_sampling(nshots=10)
    with pytest.raises(UnsupportedGateError):
        backend.execute(func, read)


def test_hamiltonian_to_cuda_computes_expected_sum(monkeypatch):
    be = CudaqBackend()

    # Replace the Pauli -> spin handler mapping with predictable numbers
    be._pauli_operator_handlers = {
        PauliX: lambda op: 2,
        PauliY: lambda op: 3,
        PauliZ: lambda op: 4,
        PauliI: lambda op: 1,
    }

    # Minimal dummy "Hamiltonian" iterable
    class DummyHam(Hamiltonian):
        def __iter__(self):
            # note: 2 * 2  +  3 * (3*4)  = 4 + 36 = 40
            yield 2, [PauliX(0)]
            yield 3, [PauliY(0), PauliZ(0)]

    assert be._hamiltonian_to_cuda(DummyHam()) == 40


###################
# Parameterized Program
###################


@pytest.fixture
def dummy_optimizer():
    """
    Create a dummy optimizer that, upon optimization, returns a tuple of
    (optimal_cost, optimal_parameters). For testing, we use (0.2, [0.9, 0.1]).
    """
    optimizer = MagicMock()
    optimizer.optimize.side_effect = lambda cost_function, init_parameters, store_intermediate_results: OptimizerResult(
        0.2, [0.9, 0.1]
    )
    return optimizer


def test_parameterized_program_properties_assignment(dummy_optimizer):
    """
    Test that the parameterized_program instance correctly stores its initial properties.

    Verifies that the ansatz, initial parameters, and cost function are assigned properly.
    """
    mock_instance = MagicMock(spec=ModelCostFunction)
    circuit = HardwareEfficientAnsatz(2)

    parameterized_program = VariationalProgram(DigitalPropagation(circuit), dummy_optimizer, mock_instance)
    assert isinstance(parameterized_program.functional, DigitalPropagation)
    assert parameterized_program.functional.circuit == circuit
    assert parameterized_program.optimizer == dummy_optimizer
    assert parameterized_program.cost_function == mock_instance


def test_real_example():
    backend = CudaqBackend()
    b = BinaryVariable("b")
    model = Model("test")
    model.set_objective(2 * b - 1)

    cr = Circuit(1)
    cr.add(U1(0, phi=0.1))

    output = backend.execute(
        VariationalProgram(DigitalPropagation(cr), SciPyOptimizer(), ModelCostFunction(model)),
        Readout().with_sampling(nshots=1000),
    )
    assert output.optimal_cost == -1
    assert output.optimal_execution_results.get_samples() == {"0": 1000}


def test_integer_gates():
    backend = CudaqBackend()
    circuit = Circuit(1)
    circuit.add(RX(0, theta=1))
    circuit.add(RY(0, theta=1))
    circuit.add(RZ(0, phi=1))
    circuit.add(U1(0, phi=1))
    circuit.add(U2(0, phi=1, gamma=1))
    circuit.add(U3(0, theta=1, phi=1, gamma=1))
    result = backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=1000))
    assert isinstance(result, FunctionalResult)


def test_multi_qubit_controls_no_decompose(monkeypatch):
    # need to patch DecomposeMultiControlledGatesPass to not decompose
    monkeypatch.setattr(
        "qilisdk.digital.circuit_transpiler_passes.DecomposeMultiControlledGatesPass.run", lambda self, circuit: circuit
    )

    backend = CudaqBackend()
    circuit = Circuit(3)
    gate = Controlled(0, 1, basic_gate=X(2))
    assert gate.control_qubits == (0, 1)
    circuit.add(gate)
    func = DigitalPropagation(circuit)
    read = Readout().with_sampling(nshots=1000)
    with pytest.raises(UnsupportedGateError):
        backend.execute(func, read)


def test_time_dependent_hamiltonian_cuda(mock_cuda_dynamics):
    o = 1.0
    dt = 1
    T = 1000
    schedule = Schedule(
        dt=dt,
        hamiltonians={"h1": o * pauli_x(0) + pauli_y(0), "h2": o * pauli_z(0) + pauli_i(0)},
        coefficients={"h1": {(0, T): lambda t: 1 - t / T}, "h2": {(0, T): lambda t: t / T}},
    )
    psi0 = (ket(0) - ket(1)).unit()
    obs = [
        pauli_z(0),
        pauli_z(0),
    ]

    backend = CudaqBackend()
    res = backend.execute(
        AnalogEvolution(schedule=schedule, initial_state=psi0),
        Readout().with_expectation(observables=obs).with_state_tomography(),
    )

    assert isinstance(res, FunctionalResult)
    assert mock_cuda_dynamics.evolve.called
    assert mock_cuda_dynamics.state_from_data.called
    assert mock_cuda_dynamics.state_from_data.call_args.args[0].shape == (2,)


def test_time_dependent_hamiltonian_cuda_qtensor_observable(mock_cuda_dynamics):
    schedule = Schedule(
        dt=1,
        hamiltonians={"h1": pauli_x(0), "h2": pauli_z(0)},
        coefficients={"h1": {(0, 100): lambda t: 1 - t / 100}, "h2": {(0, 100): lambda t: t / 100}},
    )
    psi0 = ket(0)
    obs = [QTensor(np.array([[1, 0], [0, -1]], dtype=np.complex128))]

    backend = CudaqBackend()
    res = backend.execute(
        AnalogEvolution(schedule=schedule, initial_state=psi0),
        Readout().with_expectation(observables=obs).with_state_tomography(),
    )

    assert isinstance(res, FunctionalResult)
    assert mock_cuda_dynamics.evolve.called


def test_analog_evolution_warns_when_precision_not_fp64(monkeypatch, mock_cuda_dynamics):
    """The dynamics target is fp64-only, so a non-COMPLEX_128 precision must emit a warning."""
    warnings: list[str] = []
    monkeypatch.setattr("loguru.logger.warning", lambda msg, *a, **kw: warnings.append(msg.format(*a, **kw)))

    monkeypatch.setattr(get_settings(), "complex_precision", Precision.COMPLEX_64)

    schedule = Schedule(
        dt=1,
        hamiltonians={"h1": pauli_x(0), "h2": pauli_z(0)},
        coefficients={"h1": {(0, 100): lambda t: 1 - t / 100}, "h2": {(0, 100): lambda t: t / 100}},
    )
    backend = CudaqBackend()
    backend.execute(
        AnalogEvolution(schedule=schedule, initial_state=ket(0)),
        Readout().with_expectation(observables=[pauli_z(0)]),
    )

    assert any("only supports fp64" in w and "COMPLEX_64" in w for w in warnings)


def test_qtensor_observable_non_hermitian_raises():
    backend = CudaqBackend()
    non_hermitian = QTensor(np.array([[0, 1], [0, 0]], dtype=np.complex128))

    with pytest.raises(ValueError, match="must be Hermitian"):
        backend._qtensor_observable_to_hamiltonian(non_hermitian, nqubits=1)


def test_bad_observable_raises():
    with pytest.raises(ValueError, match="Invalid Observable"):
        ExpectationReadout(observables=["bad observable"])


def test_time_dependent_hamiltonian_cuda_with_noise(mock_cuda_dynamics):
    noise_model = NoiseModel()
    noise_model.add(Dephasing(t_phi=1.0))
    noise_model.add(AmplitudeDamping(t1=1.0))

    o = 1.0
    dt = 1
    T = 1000
    schedule = Schedule(
        dt=dt,
        hamiltonians={"h1": o * pauli_x(0) + pauli_y(0), "h2": o * pauli_z(0) + pauli_i(0)},
        coefficients={"h1": {(0, T): lambda t: 1 - t / T}, "h2": {(0, T): lambda t: t / T}},
    )
    psi0 = (ket(0) - ket(1)).unit()
    obs = [
        pauli_z(0),
        pauli_z(0),
    ]

    backend = CudaqBackend(noise_model=noise_model)
    res = backend.execute(
        AnalogEvolution(schedule=schedule, initial_state=psi0),
        Readout().with_expectation(observables=obs).with_state_tomography(),
    )

    assert isinstance(res, FunctionalResult)
    assert mock_cuda_dynamics.evolve.called
    assert mock_cuda_dynamics.state_from_data.called


@patch("cudaq.make_kernel", side_effect=dummy_make_kernel)
@patch("cudaq.sample", return_value={"0": 1000})
@patch("cudaq.set_target")
def test_execute_cuda_noise(mock_set_target, mock_sample, mock_make_kernel, monkeypatch):
    monkeypatch.setattr(dummy_make_kernel, "main_kernel", DummyKernel())
    circuit = Circuit(nqubits=1)
    noise_model = NoiseModel()
    noise_model.add(BitFlip(probability=0.3))
    backend = CudaqBackend(noise_model=NoiseModel())
    backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=10))


def test_time_dependent_hamiltonian_cuda_noise(mock_cuda_dynamics):
    o = 1.0
    dt = 1
    T = 1000
    schedule = Schedule(
        dt=dt,
        hamiltonians={"h1": o * pauli_x(0) + pauli_y(0), "h2": o * pauli_z(0) + pauli_i(0)},
        coefficients={"h1": {(0, T): lambda t: 1 - t / T}, "h2": {(0, T): lambda t: t / T}},
    )
    psi0 = (ket(0) - ket(1)).unit()
    obs = [
        pauli_z(0),
        pauli_z(0),
    ]

    param = Parameter("p", 1.0)
    noise_model = NoiseModel()
    noise_model.add(Dephasing(t_phi=1.0))
    noise_model.add(AmplitudeDamping(t1=1.0))
    noise_model.add(LindbladGenerator(jump_operators=[], hamiltonian=pauli_z(0)))
    noise_model.add(OffsetPerturbation(offset=0.1), parameter=param)

    backend = CudaqBackend(noise_model=noise_model)
    res = backend.execute(
        AnalogEvolution(schedule=schedule, initial_state=psi0),
        Readout().with_expectation(observables=obs).with_state_tomography(),
    )

    assert isinstance(res, FunctionalResult)
    assert mock_cuda_dynamics.evolve.called
    assert mock_cuda_dynamics.state_from_data.called


def test_time_evolution_keeps_statevector_outputs_as_columns(mock_cuda_dynamics):
    mock_cuda_dynamics.result.intermediate_states = MagicMock(
        return_value=[
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0]),
        ]
    )
    mock_cuda_dynamics.result.final_expectation_values = MagicMock(return_value=[])
    mock_cuda_dynamics.result.expectation_values = MagicMock(return_value=[])

    schedule = Schedule(
        dt=1,
        hamiltonians={"h1": pauli_x(0)},
        coefficients={"h1": {(0, 10): lambda t: 1 - t / 10}},
    )
    functional = AnalogEvolution(
        schedule=schedule,
        initial_state=ket(0),
        store_intermediate_results=True,
    )

    backend = CudaqBackend()
    res = backend.execute(functional, Readout().with_state_tomography())

    assert res.get_state() is not None
    assert res.get_state().shape == (2, 1)
    assert len(res.get_intermediate_states()) == 2
    assert all(s.shape == (2, 1) for s in res.get_intermediate_states())


def test_time_evolution_preserves_density_matrix_shape(mock_cuda_dynamics):
    final_density = np.array([[1.0, 0.0], [0.0, 0.0]])
    intermediate_density = np.array([[0.5, 0.0], [0.0, 0.5]])

    mock_cuda_dynamics.result.final_state = MagicMock(return_value=final_density)
    mock_cuda_dynamics.result.intermediate_states = MagicMock(return_value=[intermediate_density])
    mock_cuda_dynamics.result.final_expectation_values = MagicMock(return_value=[])
    mock_cuda_dynamics.result.expectation_values = MagicMock(return_value=[])

    schedule = Schedule(
        dt=1,
        hamiltonians={"h1": pauli_z(0)},
        coefficients={"h1": {(0, 10): lambda t: t / 10}},
    )
    functional = AnalogEvolution(
        schedule=schedule,
        initial_state=ket(0).to_density_matrix(),
        store_intermediate_results=True,
    )

    backend = CudaqBackend()
    res = backend.execute(functional, Readout().with_state_tomography())

    assert res.get_state() is not None
    assert res.get_state().shape == (2, 2)
    assert not res.get_state().is_ket()
    assert len(res.get_intermediate_states()) == 1
    assert all(s.shape == (2, 2) for s in res.get_intermediate_states())


def test_get_cuda_hamiltonian_raises_with_empty_schedule():
    backend = CudaqBackend()
    schedule = Schedule(dt=1.0)

    with pytest.raises(ValueError, match="TimeEvolution requires at least one Hamiltonian in the schedule"):
        backend._get_cuda_hamiltonian(schedule)


def test_execute_quantum_reservoir_raises_if_time_evolution_returns_invalid_state(monkeypatch):
    backend = CudaqBackend()
    functional = _build_quantum_reservoir_functional()
    invalid_state = QTensor(np.diag([1.0, -5.0]))

    def _mock_execute_analog_evolution(self, f, readout):
        return FunctionalResult(readout_results=self._readout_state(invalid_state, readout))

    monkeypatch.setattr(
        "qilisdk.backends.cudaq_backend.CudaqBackend._execute_analog_evolution",
        _mock_execute_analog_evolution,
    )

    readout = Readout().with_sampling(nshots=10)
    with pytest.raises(ValueError, match="Reservoir Runtime Error: state repair failed"):
        backend.execute(functional, readout)


def test_cudaq_to_standard_reorders_statevector():
    # 2 qubits: |01> in CUDA-Q ordering → |10> in standard ordering
    psi = np.array([0, 1, 0, 0], dtype=complex)
    reordered = cudaq_to_standard(psi)
    assert reordered.shape == (4,)
    assert np.allclose(reordered, [0, 0, 1, 0])
    assert np.allclose(cudaq_to_standard(reordered), psi)


def test_cudaq_to_standard_reorders_and_transposes_density_matrix():
    # CUDA-Q exposes density matrices transposed (column-major storage)
    psi = np.array([0, 1, 1j, 0], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    reordered = cudaq_to_standard(rho.T)
    expected = cudaq_to_standard(psi)
    assert np.allclose(reordered, np.outer(expected, expected.conj()))
    assert np.allclose(cudaq_to_standard(reordered), rho.T)


def test_cudaq_to_standard_invalid_shape_raises():
    with pytest.raises(ValueError, match="1D array or a square 2D array"):
        cudaq_to_standard(np.zeros((2, 2, 2), dtype=complex))
    with pytest.raises(ValueError, match="1D array or a square 2D array"):
        cudaq_to_standard(np.zeros((4, 1), dtype=complex))


def test_cudaq_to_standard_non_power_of_two_raises():
    arr = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match="power of 2"):
        cudaq_to_standard(arr)


def test_reverse_bits():
    assert reverse_bits(0b110, 3) == 0b011
    assert reverse_bits(0b001, 3) == 0b100
    assert reverse_bits(0b00, 2) == 0b00
    assert reverse_bits(0b11, 2) == 0b11


def test_validate_digital_readout_with_noise_non_sampling_raises():
    backend = CudaqBackend(noise_model=NoiseModel())
    read = StateTomographyReadout()
    with pytest.raises(ValueError, match="only the sample readout"):
        backend._validate_digital_readout_with_noise([read])


def test_validate_digital_readout_with_noise_multiple_readouts_raises():
    backend = CudaqBackend(noise_model=NoiseModel())
    read_10 = SamplingReadout(nshots=10)
    read_20 = SamplingReadout(nshots=20)
    with pytest.raises(ValueError, match="single sampling operation"):
        backend._validate_digital_readout_with_noise([read_10, read_20])


def test_validate_digital_readout_with_noise_ok():
    backend = CudaqBackend(noise_model=NoiseModel())
    backend._validate_digital_readout_with_noise([SamplingReadout(nshots=10)])


def test_sampling_method_property():
    backend = CudaqBackend()
    assert backend.sampling_method == CudaqSamplingMethod.STATE_VECTOR


def test_qtensor_observable_to_hamiltonian_not_operator_raises():
    backend = CudaqBackend()
    # A ket is not an operator
    k = ket(0)
    with pytest.raises(ValueError, match="must be an operator"):
        backend._qtensor_observable_to_hamiltonian(k, nqubits=1)


def test_qtensor_observable_to_hamiltonian_wrong_nqubits_raises():
    backend = CudaqBackend()
    obs = QTensor(np.eye(4))  # 2-qubit operator
    with pytest.raises(ValueError, match="acts on 2 qubits but the schedule acts on 1"):
        backend._qtensor_observable_to_hamiltonian(obs, nqubits=1)


def test_time_dependent_hamiltonian_cuda_initial_state_enum(mock_cuda_dynamics):
    mock_cuda_dynamics.result.final_state = MagicMock(return_value=np.array([1 / np.sqrt(2), 1 / np.sqrt(2)]))

    schedule = Schedule(
        dt=1,
        hamiltonians={"h": pauli_z(0)},
        coefficients={"h": {(0, 10): lambda t: 1 - t / 10}},
    )
    backend = CudaqBackend()
    res = backend.execute(
        AnalogEvolution(schedule=schedule, initial_state=InitialState.UNIFORM),
        Readout().with_state_tomography(),
    )
    assert isinstance(res, FunctionalResult)
    assert mock_cuda_dynamics.evolve.called


def test_qtensor_initial_state_bra_converted_to_ket():
    # A bra should be converted to a ket (adjoint)
    bra = ket(0).adjoint()
    assert bra.is_bra()
    state_mock = MagicMock()
    with patch("qilisdk.backends.cudaq_backend.State.from_data", state_mock):
        CudaqBackend._qtensor_initial_state_to_cuda(bra)
        state_mock.assert_called_once()


def test_apply_digital_simulation_method_state_vector_no_gpu(monkeypatch):
    backend = CudaqBackend(sampling_method=CudaqSamplingMethod.STATE_VECTOR)
    mock_set_target = MagicMock()
    mock_num_gpus = MagicMock(return_value=0)
    monkeypatch.setattr("cudaq.set_target", mock_set_target)
    monkeypatch.setattr("cudaq.num_available_gpus", mock_num_gpus)
    backend._apply_digital_simulation_method()
    mock_set_target.assert_called_once_with("qpp-cpu")


def test_apply_digital_simulation_method_state_vector_with_gpu(monkeypatch):
    backend = CudaqBackend(sampling_method=CudaqSamplingMethod.STATE_VECTOR)
    mock_set_target = MagicMock()
    mock_num_gpus = MagicMock(return_value=1)
    monkeypatch.setattr("cudaq.set_target", mock_set_target)
    monkeypatch.setattr("cudaq.num_available_gpus", mock_num_gpus)
    backend._apply_digital_simulation_method()
    float_precision = _get_float_precision()
    mock_set_target.assert_called_once_with("nvidia", option=float_precision)


def test_apply_digital_simulation_method_tensor_network(monkeypatch):
    backend = CudaqBackend(sampling_method=CudaqSamplingMethod.TENSOR_NETWORK)
    mock_set_target = MagicMock()
    monkeypatch.setattr("cudaq.set_target", mock_set_target)
    backend._apply_digital_simulation_method()
    mock_set_target.assert_called_once_with("tensornet")


def test_apply_digital_simulation_method_matrix_product_state(monkeypatch):
    backend = CudaqBackend(sampling_method=CudaqSamplingMethod.MATRIX_PRODUCT_STATE)
    mock_set_target = MagicMock()
    monkeypatch.setattr("cudaq.set_target", mock_set_target)
    backend._apply_digital_simulation_method()
    mock_set_target.assert_called_once_with("tensornet-mps")


def test_apply_digital_simulation_method_state_vector_mgpu_multiple_gpus(monkeypatch):
    backend = CudaqBackend(sampling_method=CudaqSamplingMethod.STATE_VECTOR_MGPU)
    mock_set_target = MagicMock()
    mock_num_gpus = MagicMock(return_value=4)
    monkeypatch.setattr("cudaq.set_target", mock_set_target)
    monkeypatch.setattr("cudaq.num_available_gpus", mock_num_gpus)
    monkeypatch.setattr("cudaq.mpi.num_ranks", MagicMock(return_value=4))
    backend._apply_digital_simulation_method()
    float_precision = _get_float_precision()
    mock_set_target.assert_called_once_with("nvidia", option="mgpu," + float_precision)


def test_apply_digital_simulation_method_state_vector_mgpu_without_mpi(monkeypatch):
    backend = CudaqBackend(sampling_method=CudaqSamplingMethod.STATE_VECTOR_MGPU)
    mock_set_target = MagicMock()
    mock_num_gpus = MagicMock(return_value=4)
    monkeypatch.setattr("cudaq.set_target", mock_set_target)
    monkeypatch.setattr("cudaq.num_available_gpus", mock_num_gpus)
    monkeypatch.setattr("cudaq.mpi.num_ranks", MagicMock(return_value=1))
    backend._apply_digital_simulation_method()
    float_precision = _get_float_precision()
    assert mock_set_target.call_args_list[-1] == call("nvidia", option=float_precision)


def test_apply_digital_simulation_method_state_vector_mgpu_single_gpu(monkeypatch):
    backend = CudaqBackend(sampling_method=CudaqSamplingMethod.STATE_VECTOR_MGPU)
    mock_set_target = MagicMock()
    mock_num_gpus = MagicMock(return_value=1)
    monkeypatch.setattr("cudaq.set_target", mock_set_target)
    monkeypatch.setattr("cudaq.num_available_gpus", mock_num_gpus)
    backend._apply_digital_simulation_method()
    float_precision = _get_float_precision()
    mock_set_target.assert_called_once_with("nvidia", option=float_precision)


def test_apply_digital_simulation_method_cpu(monkeypatch):
    backend = CudaqBackend(sampling_method=CudaqSamplingMethod.CPU)
    mock_set_target = MagicMock()
    monkeypatch.setattr("cudaq.set_target", mock_set_target)
    backend._apply_digital_simulation_method()
    mock_set_target.assert_called_once_with("qpp-cpu")


def test_apply_digital_simulation_method_unsupported_method():
    class FakeSamplingMethod(Enum):
        UNSUPPORTED_METHOD = "unsupported_method"

    backend = CudaqBackend(sampling_method=FakeSamplingMethod.UNSUPPORTED_METHOD)
    with pytest.raises(ValueError, match="Unsupported sampling method: unsupported_method"):
        backend._apply_digital_simulation_method()


@pytest.mark.parametrize("method", [CudaqSamplingMethod.MATRIX_PRODUCT_STATE, CudaqSamplingMethod.TENSOR_NETWORK])
def test_expectation_for_methods_raises(monkeypatch, method):
    monkeypatch.setattr("cudaq.make_kernel", dummy_make_kernel)
    monkeypatch.setattr("cudaq.set_target", lambda target: None)
    c = Circuit(nqubits=1)
    f = DigitalPropagation(circuit=c)
    r = Readout().with_expectation(observables=[pauli_z(0)])
    backend = CudaqBackend(sampling_method=method)
    with pytest.raises(ValueError, match="Only Sampling"):
        backend.execute(f, r)


@pytest.mark.parametrize("method", [CudaqSamplingMethod.MATRIX_PRODUCT_STATE, CudaqSamplingMethod.TENSOR_NETWORK])
def test_tomography_for_methods_raises(monkeypatch, method):
    monkeypatch.setattr("cudaq.make_kernel", dummy_make_kernel)
    monkeypatch.setattr("cudaq.set_target", lambda target: None)
    c = Circuit(nqubits=1)
    f = DigitalPropagation(circuit=c)
    r = Readout().with_state_tomography()
    backend = CudaqBackend(sampling_method=method)
    with pytest.raises(ValueError, match="Only Sampling"):
        backend.execute(f, r)


def test_cudaq_digital_propagation_ignores_barriers():
    c = Circuit(2)
    c.add([Barrier(), H(0), Barrier(0, 1), CNOT(0, 1), M(0, 1), Barrier()])
    results = CudaqBackend().execute(DigitalPropagation(circuit=c), Readout().with_sampling(100))
    assert set(results.get_samples()) <= {"00", "11"}


def test_cudaq_digital_propagation_initial_state_one():
    c = Circuit(1)
    digital = DigitalPropagation(circuit=c, initial_state=InitialState.ONE)
    backend = CudaqBackend()
    readout = Readout().with_sampling(10)
    results = backend.execute(digital, readout)
    assert isinstance(results, FunctionalResult)
    assert "1" in results.get_samples()


def test_cudaq_digital_propagation_initial_state_zero():
    c = Circuit(1)
    digital = DigitalPropagation(circuit=c, initial_state=InitialState.ZERO)
    backend = CudaqBackend()
    readout = Readout().with_sampling(10)
    results = backend.execute(digital, readout)
    assert isinstance(results, FunctionalResult)
    assert "0" in results.get_samples()


def test_cudaq_digital_propagation_initial_state_uniform():
    c = Circuit(1)
    digital = DigitalPropagation(circuit=c, initial_state=InitialState.UNIFORM)
    backend = CudaqBackend()
    readout = Readout().with_sampling(100)
    results = backend.execute(digital, readout)
    assert isinstance(results, FunctionalResult)
    assert "0" in results.get_samples()
    assert "1" in results.get_samples()


def test_cudaq_digital_propagation_initial_state_qtensor(monkeypatch):
    dummy_loogger = MagicMock()
    monkeypatch.setattr(logger, "warning", dummy_loogger)
    c = Circuit(1)
    initial_state_qtensor = QTensor.one(1)
    digital = DigitalPropagation(circuit=c, initial_state=initial_state_qtensor)
    backend = CudaqBackend()
    readout = Readout().with_sampling(10)
    results = backend.execute(digital, readout)
    assert isinstance(results, FunctionalResult)
    assert dummy_loogger.called


def test_cudaq_backend_rejects_time_dependent_lindblad_rate(monkeypatch):
    monkeypatch.setattr("qilisdk.backends.cudaq_backend.cudaq.set_target", lambda target, option=None: None)
    monkeypatch.setattr("qilisdk.backends.cudaq_backend.evolve", MagicMock())

    noise_model = NoiseModel()
    noise_model.add(LindbladGenerator([QTensor(np.array([[0, 1], [1, 0]]))], rates=[lambda t: 0.1 * t]))
    schedule = Schedule.linear(pauli_z(0), pauli_z(0), 1.0, 0.1)
    functional = AnalogEvolution(schedule=schedule, initial_state=InitialState.ZERO)

    backend = CudaqBackend(noise_model=noise_model)
    readout = Readout().with_expectation([pauli_z(0)])
    with pytest.raises(NotImplementedError, match="time-dependent Lindblad rates"):
        backend.execute(functional, readout)


def test_cudaq_backend_rejects_per_qubit_time_dependent_lindblad_rate(monkeypatch):
    monkeypatch.setattr("qilisdk.backends.cudaq_backend.cudaq.set_target", lambda target, option=None: None)
    monkeypatch.setattr("qilisdk.backends.cudaq_backend.evolve", MagicMock())

    noise_model = NoiseModel()
    noise_model.add(
        LindbladGenerator([QTensor(np.array([[0, 1], [0, 0]], dtype=complex))], rates=[lambda t: 0.1 * t]),
        qubits=[0],
    )
    schedule = Schedule.linear(pauli_z(0), pauli_z(0), 1.0, 0.1)
    functional = AnalogEvolution(schedule=schedule, initial_state=InitialState.ZERO)

    backend = CudaqBackend(noise_model=noise_model)
    readout = Readout().with_expectation([pauli_z(0)])
    with pytest.raises(NotImplementedError, match="time-dependent Lindblad rates"):
        backend.execute(functional, readout)


@pytest.mark.parametrize("expand_samples", [True, False])
def test_samples_show_the_classical_register(expand_samples):
    data = ClassicalRegister(2, "data")
    circuit = Circuit(3)
    circuit.add(X(0))
    circuit.add(M(0, 1, onto=[data[1], data[0]]))
    readout = Readout().with_sampling(nshots=100, expand_samples=expand_samples)
    result = CudaqBackend().execute(DigitalPropagation(circuit), readout)
    assert result.get_samples() == {"01": 100}


def test_conditioned_gates_are_not_supported():
    circuit = Circuit(1)
    circuit.add([X(0).conditioned_on(ClassicalRegister(1, "flag")), M(0)])
    backend, functional, readout = CudaqBackend(), DigitalPropagation(circuit), Readout().with_sampling(nshots=10)
    with pytest.raises(NotImplementedError, match="Classically conditioned gates"):
        backend.execute(functional, readout)
