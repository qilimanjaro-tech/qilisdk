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

import math
from unittest.mock import MagicMock

import numpy as np
import pytest
from loguru_caplog import loguru_caplog as caplog  # ruff: ignore[unused-import]
from pydantic import ValidationError

import qilisdk
from qilisdk.algorithms import QuantumReservoir, ReservoirInput, ReservoirLayer
from qilisdk.analog import Schedule
from qilisdk.analog.hamiltonian import X as pauli_x
from qilisdk.analog.hamiltonian import Z as pauli_z
from qilisdk.backends.backend_config import AnalogMethod, DigitalMethod, ExecutionConfig, MonteCarloConfig
from qilisdk.backends.qilisim import QiliSim
from qilisdk.core import BinaryVariable, Model, QTensor, ket
from qilisdk.cost_functions import ModelCostFunction, ObservableCostFunction
from qilisdk.digital import CNOT, RX, RY, Barrier, Circuit, ClassicalRegister, H, M, S, X, Z
from qilisdk.digital.gates import Adjoint, Controlled, Exponential
from qilisdk.functionals import AnalogEvolution, DigitalPropagation
from qilisdk.functionals.functional_result import FunctionalResult
from qilisdk.noise import (
    AmplitudeDamping,
    Dephasing,
    EnvironmentNoise,
    LindbladGenerator,
    NoiseModel,
    ReadoutAssignment,
)
from qilisdk.readout import Readout
from qilisdk.readout.readout_result import (
    ReadoutCompositeResults,
    SamplingReadoutResult,
    StateTomographyReadoutResult,
)
from qilisdk.utils.serialization import deserialize, serialize


def test_qilisim_init():
    backend = QiliSim()
    config = backend.get_config()

    assert backend.solver_params is not None
    assert config["evolution_method"] == "integrate_rk4_matrix_free"
    assert config["monte_carlo"] is False
    assert config["num_monte_carlo_trajectories"] == 100
    assert config["max_cache_size"] == 1000
    assert config["num_threads"] >= 1
    assert isinstance(config["seed"], int)
    assert config["atol"] > 0

    copied_config = backend.get_config()
    copied_config["seed"] = -1
    assert backend.get_config()["seed"] != -1


def test_qilisim_config_builders_and_validation():
    analog = AnalogMethod.arnoldi(
        dim=16,
        num_substeps=3,
    )
    digital = DigitalMethod.statevector(max_cache_size=2048)
    execution = ExecutionConfig(
        seed=42,
        num_threads=2,
        monte_carlo=MonteCarloConfig(trajectories=250, max_expected_jumps_per_step=0.25),
    )

    backend = QiliSim(
        analog_simulation_method=analog,
        digital_simulation_method=digital,
        execution_config=execution,
    )
    config = backend.get_config()

    assert config["evolution_method"] == "arnoldi_matrix_free"
    assert config["arnoldi_dim"] == 16
    assert config["num_arnoldi_substeps"] == 3
    assert config["monte_carlo"] is True
    assert config["num_monte_carlo_trajectories"] == 250
    assert config["max_expected_jumps_per_step"] == 0.25
    assert config["max_cache_size"] == 2048
    assert config["num_threads"] == 2
    assert config["seed"] == 42

    with pytest.raises(ValidationError):
        AnalogMethod(evolution_method="invalid_method")
    with pytest.raises(ValidationError):
        AnalogMethod(arnoldi_dim=0)
    with pytest.raises(ValidationError):
        MonteCarloConfig(trajectories=0)
    with pytest.raises(ValidationError):
        MonteCarloConfig(max_expected_jumps_per_step=0.0)
    with pytest.raises(ValidationError):
        DigitalMethod(max_cache_size=-5)
    with pytest.raises(ValidationError):
        DigitalMethod(digital_method="statevector_matrix_fre")
    with pytest.raises(ValidationError):
        DigitalMethod(digital_method="")
    with pytest.raises(ValidationError):
        ExecutionConfig(seed=-1)
    with pytest.raises(TypeError, match="does not accept positional arguments"):
        ExecutionConfig(1)


def test_integer_settings_reject_values_too_wide_for_the_backend():
    # Anything above the signed 32-bit range cannot be cast to the C++ `int` config fields, so it has
    # to be rejected at construction with an error naming the field rather than at execute() time.
    too_wide = 2**31

    with pytest.raises(ValidationError, match="seed"):
        ExecutionConfig(seed=too_wide)
    with pytest.raises(ValidationError, match="num_threads"):
        ExecutionConfig(num_threads=too_wide)
    with pytest.raises(ValidationError, match="trajectories"):
        MonteCarloConfig(trajectories=too_wide)
    with pytest.raises(ValidationError, match="arnoldi_dim"):
        AnalogMethod(arnoldi_dim=too_wide)
    with pytest.raises(ValidationError, match="num_arnoldi_substeps"):
        AnalogMethod(num_arnoldi_substeps=too_wide)
    with pytest.raises(ValidationError, match="variational_order"):
        AnalogMethod(variational_order=too_wide)
    with pytest.raises(ValidationError, match="variational_shots"):
        AnalogMethod(variational_shots=too_wide)
    with pytest.raises(ValidationError, match="variational_warmups"):
        AnalogMethod(variational_warmups=too_wide)
    with pytest.raises(ValidationError, match="max_cache_size"):
        DigitalMethod(max_cache_size=too_wide)
    with pytest.raises(ValidationError, match="max_fused_qubits"):
        DigitalMethod(max_fused_qubits=too_wide)
    with pytest.raises(ValidationError, match="stabilizer_max_states"):
        DigitalMethod.stabilizer(max_states=too_wide)

    # The largest accepted value still round-trips into the backend dictionary.
    assert ExecutionConfig(seed=2**31 - 1).get_config()["seed"] == 2**31 - 1


def test_stabilizer_max_states_rejects_negatives_and_treats_zero_as_unlimited():
    with pytest.raises(ValidationError, match="stabilizer_max_states"):
        DigitalMethod(stabilizer_max_states=-5)
    with pytest.raises(ValidationError, match="stabilizer_max_states"):
        DigitalMethod.stabilizer(max_states=-1)

    assert DigitalMethod.stabilizer(max_states=0).get_config()["stabilizer_max_states"] == 0


def test_normalize_state_flag_defaults_and_propagates():
    # Defaults to True and is exported to the backend config.
    assert ExecutionConfig().normalize_state is True
    backend = QiliSim()
    assert backend.get_config()["normalize_state"] is True

    # Can be disabled and is forwarded to the backend config.
    backend_raw = QiliSim(execution_config=ExecutionConfig(normalize_state=False))
    assert backend_raw.get_config()["normalize_state"] is False


def test_stabilizer_method_creates_okay():
    method = DigitalMethod.stabilizer(max_states=50)
    assert method.digital_method == "stabilizer"
    assert method.stabilizer_max_states == 50


def test_stabilizer_measurements_are_not_applied_as_gates():
    # Applying M as a gate would branch into 16 terms and get truncated to 4 outcomes
    backend = QiliSim(
        digital_simulation_method=DigitalMethod.stabilizer(max_states=4), execution_config=ExecutionConfig(seed=1234)
    )
    circuit = Circuit(nqubits=4)
    circuit.add([H(q) for q in range(4)])
    circuit.add(M(0, 1, 2, 3))
    samples = backend.execute(DigitalPropagation(circuit=circuit), Readout().with_sampling(nshots=2000)).get_samples()
    assert len(samples) == 16


def test_stabilizer_masks_unmeasured_qubits():
    backend = QiliSim(digital_simulation_method=DigitalMethod.stabilizer(), execution_config=ExecutionConfig(seed=1234))
    circuit = Circuit(nqubits=2)
    circuit.add([X(0), X(1), M(1)])
    samples = backend.execute(DigitalPropagation(circuit=circuit), Readout().with_sampling(nshots=100)).get_samples()
    assert samples == {"_1": 100}


def test_mps_method_creates_okay():
    method = DigitalMethod.mps(max_bond_dimension=32, truncation_cutoff=1e-8)
    assert method.digital_method == "mps"
    assert method.mps_max_bond_dimension == 32
    assert np.isclose(method.mps_truncation_cutoff, 1e-8)

    # The settings reach the backend configuration the C++ layer reads
    config = QiliSim(digital_simulation_method=method).get_config()
    assert config["digital_method"] == "mps"
    assert config["mps_max_bond_dimension"] == 32
    assert np.isclose(config["mps_truncation_cutoff"], 1e-8)

    # A bond dimension has to be a positive number of states to keep
    with pytest.raises(ValidationError):
        DigitalMethod(mps_max_bond_dimension=0)
    with pytest.raises(ValidationError):
        DigitalMethod(mps_truncation_cutoff=-1e-3)

    # A cutoff of 1 or more, or NaN, would collapse every bond to dimension 1
    with pytest.raises(ValidationError):
        DigitalMethod(mps_truncation_cutoff=1.0)
    with pytest.raises(ValidationError):
        DigitalMethod(mps_truncation_cutoff=math.nan)


def test_mps_method_circuit_optimization_flags():
    """The MPS path reads both optimization flags in the C++ layer, so they have to be reachable
    from the factory and default to on, as they do for the statevector method."""
    default = DigitalMethod.mps()
    assert default.combine_single_qubit_gates is True
    assert default.fuse_gates is True

    method = DigitalMethod.mps(max_bond_dimension=16, combine_single_qubit_gates=False, fuse_gates=False)
    assert method.combine_single_qubit_gates is False
    assert method.fuse_gates is False

    config = QiliSim(digital_simulation_method=method).get_config()
    assert config["combine_single_qubit_gates"] is False
    assert config["fuse_gates"] is False


def test_mps_method_executes_a_circuit():
    """The "mps" digital method has its own dispatch arm in the C++ layer, which only a real
    execution reaches, so drive a circuit through it rather than only checking that the
    configuration is plumbed through."""
    circuit = Circuit(2)
    circuit.add(H(0))
    circuit.add(CNOT(0, 1))
    backend = QiliSim(
        digital_simulation_method=DigitalMethod.mps(),
        execution_config=ExecutionConfig(seed=42, num_threads=1),
    )

    # A Bell state, which an MPS holds exactly at bond dimension two
    result = backend.execute(
        DigitalPropagation(circuit),
        Readout().with_state_tomography().with_expectation(observables=[pauli_z(0) * pauli_z(1)]),
    )
    data = result.get_state().data
    state = np.asarray(data.todense() if hasattr(data, "todense") else data).reshape(-1)
    assert np.allclose(state, [1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)], atol=1e-12)
    assert np.isclose(complex(result.get_expectation_values()[0]), 1.0, atol=1e-12)

    # Sampling goes down the same arm but returns through the sampling readout instead
    samples = backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=200)).get_samples()
    assert set(samples) <= {"00", "11"}, f"Unexpected outcomes: {samples}"
    assert sum(samples.values()) == 200


def test_adaptive_creates_okay():
    method = AnalogMethod.adaptive_integrator(tol=1e-2)
    assert method.evolution_method == "integrate_rk45_matrix_free"
    assert np.isclose(method.adaptive_tol, 1e-2)


def test_qilisim_invalid_config_types():
    with pytest.raises(ValueError, match="not a valid analog simulation method"):
        QiliSim(analog_simulation_method=DigitalMethod())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not a valid digital simulation method"):
        QiliSim(digital_simulation_method=AnalogMethod.integrator())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not a valid execution configuration"):
        QiliSim(execution_config=AnalogMethod.integrator())  # type: ignore[arg-type]


class QiliSimMock:
    def __init__(self, *args, **kwargs): ...

    def execute_digital_propagation(self, *args, **kwargs):
        return "mocked_sampling_result"

    def execute_analog_evolution(self, *args, **kwargs):
        return "mocked_time_evolution_result"


def test_qilisim_sampling_dummy(monkeypatch):
    monkeypatch.setattr(qilisdk.backends.qilisim, "QiliSimCpp", QiliSimMock)
    circuit = MagicMock()
    digital_propagation = DigitalPropagation(circuit)
    backend = QiliSim()
    assert backend.execute(digital_propagation, Readout().with_sampling(nshots=100)) == "mocked_sampling_result"


def test_qilisim_time_evolution_dummy(monkeypatch):
    monkeypatch.setattr(qilisdk.backends.qilisim, "QiliSimCpp", QiliSimMock)
    hamiltonian = pauli_z(0)
    schedule = Schedule(hamiltonians={"h": hamiltonian}, dt=0.1, total_time=1.0)
    initial_state = ket(0)
    func = AnalogEvolution(schedule=schedule, initial_state=initial_state)
    backend = QiliSim()
    assert backend.execute(func, Readout().with_expectation(observables=[pauli_z(0)])) == "mocked_time_evolution_result"


@pytest.mark.parametrize("gate", [Adjoint(Controlled(2, basic_gate=S(0))), Exponential(CNOT(2, 0))])
def test_modified_controlled_gate_matches_circuit_matrix(gate):
    circuit = Circuit(3)
    circuit.add(X(0))
    circuit.add(H(2))
    circuit.add(gate)
    expected_state = circuit.to_matrix()[:, 0]
    expected_state /= np.linalg.norm(expected_state)

    backend = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1))
    result = backend.execute(DigitalPropagation(circuit), Readout().with_state_tomography())

    np.testing.assert_allclose(result.state_tomography.state.dense().flatten(), expected_state, atol=1e-6)


def test_qilisim_dephasing_strength_changes_dynamics():
    initial_state = (ket(0) + ket(1)).unit()
    schedule = Schedule(
        dt=0.1,
        hamiltonians={"h": pauli_z(0)},
        coefficients={"h": {(0, 20): 0}},
    )

    weak_noise = NoiseModel()
    weak_noise.add(Dephasing(t_phi=1e6), qubits=[0])
    weak_backend = QiliSim(noise_model=weak_noise, execution_config=ExecutionConfig(seed=42, num_threads=1))
    weak_result = weak_backend.execute(
        AnalogEvolution(schedule=schedule, initial_state=initial_state),
        Readout().with_expectation(observables=[pauli_x(0)]),
    )

    strong_noise = NoiseModel()
    strong_noise.add(Dephasing(t_phi=10), qubits=[0])
    strong_backend = QiliSim(noise_model=strong_noise, execution_config=ExecutionConfig(seed=42, num_threads=1))
    strong_result = strong_backend.execute(
        AnalogEvolution(schedule=schedule, initial_state=initial_state),
        Readout().with_expectation(observables=[pauli_x(0)]),
    )

    weak_exp = float(np.real(weak_result.get_expectation_values()[0]))
    strong_exp = float(np.real(strong_result.get_expectation_values()[0]))
    assert strong_exp < weak_exp


def test_qilisim_time_dependent_lindblad_rate_matches_analytic():
    # H = Z commutes with the observable <Z>, so <Z> is driven purely by the bit-flip (X) jump
    # operator. With a constant rate g, <Z>(T) = exp(-2 g T); with a ramp g(t) = c*t,
    # <Z>(T) = exp(-2 * integral_0^T c*t dt) = exp(-c T^2). This checks rate(t) is evaluated per step.
    T, steps, c = 1.0, 400, 1.3
    x_op = QTensor(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex))
    # Interpolating Z -> Z keeps H = Z constant for all t.
    schedule = Schedule.linear(pauli_z(0), pauli_z(0), T, T / steps)
    functional = AnalogEvolution(schedule=schedule, initial_state=ket(0))
    readout = Readout().with_expectation(observables=[pauli_z(0)])

    # A constant rate expressed as a (trivial) callable must match the plain-float behaviour.
    const_value = 0.7
    const_float = NoiseModel()
    const_float.add(LindbladGenerator(jump_operators=[x_op], rates=[const_value]))
    const_lambda = NoiseModel()
    const_lambda.add(LindbladGenerator(jump_operators=[x_op], rates=[lambda t: const_value]))
    method = AnalogMethod.integrator()  # default matrix-free RK4
    float_exp = float(
        np.real(
            QiliSim(noise_model=const_float, analog_simulation_method=method)
            .execute(functional, readout)
            .get_expectation_values()[0]
        )
    )
    lambda_exp = float(
        np.real(
            QiliSim(noise_model=const_lambda, analog_simulation_method=method)
            .execute(functional, readout)
            .get_expectation_values()[0]
        )
    )
    assert np.isclose(float_exp, lambda_exp, atol=1e-9)
    assert np.isclose(float_exp, np.exp(-2 * const_value * T), atol=1e-3)

    # A genuinely time-dependent ramp rate matches its analytic integral.
    ramp = NoiseModel()
    ramp.add(LindbladGenerator(jump_operators=[x_op], rates=[lambda t: c * t]))
    ramp_exp = float(
        np.real(
            QiliSim(noise_model=ramp, analog_simulation_method=method)
            .execute(functional, readout)
            .get_expectation_values()[0]
        )
    )
    assert np.isclose(ramp_exp, np.exp(-c * T**2), atol=2e-3)


def test_qilisim_time_dependent_lindblad_rate_errors():
    x_op = QTensor(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex))
    schedule = Schedule.linear(pauli_z(0), pauli_z(0), 1.0, 0.01)
    functional = AnalogEvolution(schedule=schedule, initial_state=ket(0))
    readout = Readout().with_expectation(observables=[pauli_z(0)])

    # The adaptive matrix-free method cannot apply a per-step rate series.
    adaptive = NoiseModel()
    adaptive.add(LindbladGenerator(jump_operators=[x_op], rates=[lambda t: 0.1 * t]))
    backend = QiliSim(noise_model=adaptive, analog_simulation_method=AnalogMethod.adaptive_integrator())
    with pytest.raises(ValueError, match=r"adaptive"):
        backend.execute(functional, readout)

    # Negative and non-finite rates are rejected.
    negative = NoiseModel()
    negative.add(LindbladGenerator(jump_operators=[x_op], rates=[lambda t: -1.0]))
    backend = QiliSim(noise_model=negative)
    with pytest.raises(ValueError, match=r"negative"):
        backend.execute(functional, readout)

    nan_rate = NoiseModel()
    nan_rate.add(LindbladGenerator(jump_operators=[x_op], rates=[lambda t: float("nan")]))
    backend = QiliSim(noise_model=nan_rate)
    with pytest.raises(ValueError, match=r"non-finite"):
        backend.execute(functional, readout)


def _build_quantum_reservoir_functional() -> QuantumReservoir:
    schedule = Schedule(
        dt=1,
        hamiltonians={"h": pauli_z(0)},
        coefficients={"h": {(0, 10): lambda t: 1 - t / 10}},
    )
    reservoir_layer = ReservoirLayer(
        evolution_dynamics=schedule,
        qubits_to_reset=[0],
    )
    return QuantumReservoir(
        initial_state=ket(0),
        reservoir_layer=reservoir_layer,
        input_per_layer=[{}, {}],
    )


def test_execute_quantum_reservoir_qilisim(monkeypatch):
    backend = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1))
    functional = _build_quantum_reservoir_functional()
    final_density = ket(0).to_density_matrix()

    def _mock_execute_analog_evolution(self, f, readout):
        readout_result = StateTomographyReadoutResult(state=final_density)
        return FunctionalResult(readout_results=ReadoutCompositeResults(state_tomography=readout_result))

    monkeypatch.setattr(
        "qilisdk.backends.qilisim.QiliSim._execute_analog_evolution",
        _mock_execute_analog_evolution,
    )

    result = backend.execute(functional, Readout().with_expectation(observables=[pauli_z(0)]).with_state_tomography())

    assert result.get_state() is not None
    assert len(result.get_intermediate_expectation_values()) == 1
    assert len(result.get_intermediate_states()) == 1


@pytest.mark.parametrize(("qubit_to_reset", "expected"), [(0, [1.0, -1.0]), (1, [-1.0, 1.0])])
def test_execute_quantum_reservoir_resets_requested_qubit(qubit_to_reset, expected):
    # |11> is an eigenstate of the Hamiltonian, so only the reset can change <Z>
    layer = ReservoirLayer(
        evolution_dynamics=Schedule(hamiltonians={"h": pauli_z(0) + pauli_z(1)}, total_time=0.1, dt=0.05),
        qubits_to_reset=[qubit_to_reset],
    )
    functional = QuantumReservoir(
        initial_state=ket(1, 1),
        reservoir_layer=layer,
        input_per_layer=[{}, {}],
    )
    backend = QiliSim(execution_config=ExecutionConfig(seed=1, num_threads=1))

    result = backend.execute(functional, Readout().with_expectation(observables=[pauli_z(0), pauli_z(1)]))

    assert result.get_expectation_values() == pytest.approx(expected)


@pytest.mark.parametrize("matrix_free", [True, False])
def test_execute_quantum_reservoir_with_circuit_dynamics(matrix_free):
    dynamics = Circuit(2)
    dynamics.add(RX(0, theta=ReservoirInput("x", 0.0)))
    dynamics.add(CNOT(0, 1))
    dynamics.add(RY(1, theta=0.7))
    layer = ReservoirLayer(evolution_dynamics=dynamics, qubits_to_reset=[0])
    inputs = [{"x": 0.3}, {"x": 1.1}, {"x": -0.6}]
    observables = [pauli_z(0), pauli_z(1)]

    # Reference: apply the circuit unitary to the density matrix, then reset qubit 0 (the leftmost one)
    z_matrices = [np.kron(np.diag([1, -1]), np.eye(2)), np.kron(np.eye(2), np.diag([1, -1]))]
    rho = ket(0, 0).to_density_matrix().dense()
    expected = []
    for layer_inputs in inputs:
        dynamics.set_parameters(layer_inputs)
        unitary = dynamics.to_qtensor().dense()
        rho = unitary @ rho @ unitary.conj().T
        expected.append([np.real(np.trace(z @ rho)) for z in z_matrices])
        rho = np.kron(np.diag([1.0, 0.0]), np.einsum("aiaj->ij", rho.reshape(2, 2, 2, 2)))

    functional = QuantumReservoir(initial_state=ket(0, 0), reservoir_layer=layer, input_per_layer=inputs)
    backend = QiliSim(
        digital_simulation_method=DigitalMethod.statevector(matrix_free=matrix_free),
        execution_config=ExecutionConfig(seed=1, num_threads=1),
    )
    result = backend.execute(functional, Readout().with_expectation(observables=observables))

    actual = [*result.get_intermediate_expectation_values(), result.get_expectation_values()]
    assert np.allclose(actual, expected, atol=1e-10)


def test_qilisim_repr():
    backend = QiliSim()
    repr_str = str(backend)
    assert "QiliSim" in repr_str
    assert "QiliSim" in repr_str


def test_qilisim_variational_annealing_runs(monkeypatch):
    backend = QiliSim(analog_simulation_method=AnalogMethod.variational_annealing(order=2, shots=1000, warmups=100))
    hamiltonian = pauli_z(0)
    schedule = Schedule(hamiltonians={"h": hamiltonian}, dt=0.1, total_time=1.0)
    initial_state = ket(0)
    func = AnalogEvolution(schedule=schedule, initial_state=initial_state)

    mock_execute_analog_evolution = MagicMock(return_value=FunctionalResult(readout_results={}))

    monkeypatch.setattr(
        "qilisdk.backends.qilisim.QiliSim._execute_analog_evolution",
        mock_execute_analog_evolution,
    )

    result = backend.execute(func, Readout().with_expectation(observables=[pauli_z(0)]))
    assert result is not None
    mock_execute_analog_evolution.assert_called_once()


def test_simulator_rejects_out_of_range_qubit_from_unvalidated_gate():
    """QSDK-05 (keystone): even when the Python guard is bypassed, as happens on
    deserialization (ruamel reconstructs gates without re-running ``__init__``),
    the C++ parser must reject an out-of-range target before it reaches the
    matrix-free kernels, raising instead of reading out of bounds."""
    circuit = Circuit(2)
    circuit.add(H(0))
    circuit.add(X(1))
    backend = QiliSim()
    readout = Readout().with_sampling(nshots=100)

    # Sanity: the valid circuit runs.
    backend.execute(DigitalPropagation(circuit), readout)

    # Bypass validation the way deserialization does: an out-of-range target on
    # an already-added gate, with no __init__ re-check.
    gate = circuit.gates[1]
    inner = getattr(gate, "_basic_gate", gate)
    inner._target_qubits = (5,)

    func = DigitalPropagation(circuit)
    with pytest.raises(ValueError, match="out of range"):
        backend.execute(func, readout)


_SAMPLING_METHODS = [
    DigitalMethod.statevector(),
    DigitalMethod.statevector(matrix_free=True),
    DigitalMethod.stabilizer(),
    DigitalMethod.mps(),
]


def _execute(
    circuit: Circuit,
    expand_samples: bool = True,
    method: DigitalMethod | None = None,
    noise_model: NoiseModel | None = None,
    nshots: int = 100,
    **config,
) -> FunctionalResult:
    backend = QiliSim(
        noise_model=noise_model,
        digital_simulation_method=method or DigitalMethod.statevector(),
        execution_config=ExecutionConfig(seed=1234, **config),
    )
    readout = Readout().with_sampling(nshots=nshots, expand_samples=expand_samples)
    return backend.execute(DigitalPropagation(circuit), readout)


def _sample(
    circuit: Circuit, expand_samples: bool = True, method: DigitalMethod | None = None, **kwargs
) -> dict[str, int]:
    return _execute(circuit, expand_samples, method, **kwargs).get_samples()


def test_samples_of_measurements_into_their_own_bits_are_unchanged():
    circuit = Circuit(3)
    circuit.add([X(0), X(2), M(0, 1, 2)])
    assert _sample(circuit) == {"101": 100}


def test_circuit_without_measurements_reads_every_qubit():
    circuit = Circuit(2)
    circuit.add(X(0))
    assert _sample(circuit) == {"10": 100}


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
@pytest.mark.parametrize(("expand_samples", "expected"), [(True, {"1_0": 100}), (False, {"10": 100})])
def test_unwritten_bits_are_shown_like_unmeasured_qubits(method, expand_samples, expected):
    circuit = Circuit(3)
    circuit.add([X(0), M(0, 2)])
    assert _sample(circuit, expand_samples, method) == expected


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
@pytest.mark.parametrize(("expand_samples", "expected"), [(True, {"_1 00_": 100}), (False, {"1 00": 100})])
def test_samples_are_the_classical_registers(method, expand_samples, expected):
    circuit = Circuit(3)
    circuit.add([X(2), M(2, onto=ClassicalRegister(2, "flag")[1]), M(0, 1)])
    result = _execute(circuit, expand_samples, method)
    assert result.get_samples() == expected
    (flag, default), (count,) = next(iter(expected)).split(), expected.values()
    for readout in (result, result.readout_results, result.sampling):
        assert readout.get_samples(register="flag") == {flag: count}
        assert readout.get_samples(register="default") == {default: count}
        assert [register.name for register in readout.get_classical_registers()] == ["flag", "default"]


@pytest.mark.parametrize(("expand_samples", "flag"), [(True, "_1"), (False, "1")])
def test_samples_of_a_register_or_bit(expand_samples, flag):
    register = ClassicalRegister(2, "flag")
    circuit = Circuit(2)
    circuit.add([X(1), M(0), M(1, onto=register[1])])
    result = _execute(circuit, expand_samples)
    assert result.get_samples(register) == {flag: 100}
    assert result.get_samples(register[1]) == {"1": 100}
    assert result.get_samples(circuit.get_classical_register(index=0)) == {"0": 100}
    loaded = deserialize(serialize(result))
    assert loaded.get_classical_registers() == result.get_classical_registers() == circuit.classical_registers
    assert loaded.get_samples(register[1]) == {"1": 100}


def test_samples_of_an_unwritten_bit():
    register = ClassicalRegister(2, "flag")
    circuit = Circuit(1)
    circuit.add(M(0, onto=register[1]))
    assert _execute(circuit).get_samples(register[0]) == {"_": 100}
    result = _execute(circuit, expand_samples=False)
    with pytest.raises(ValueError, match=r"do not include flag\[0\], only the bits \[flag\[1\]\]"):
        result.get_samples(register[0])


def test_classical_registers_are_those_of_each_block_of_measurements():
    middle, final = ClassicalRegister(1, "middle"), ClassicalRegister(1, "final")
    circuit = Circuit(2)
    circuit.add([M(0, onto=middle), X(1), M(1, onto=final)])
    result = _execute(circuit)
    assert result.get_classical_registers() == (final,)
    assert [step.get_classical_registers() for step in result.intermediate_results] == [(middle,)]


def test_samples_of_one_register_are_summed_over_the_others():
    circuit = Circuit(2)
    circuit.add([H(0), X(1), M(0, onto=ClassicalRegister(1, "a")), M(1, onto=ClassicalRegister(1, "b"))])
    result = _execute(circuit)
    assert set(result.get_samples()) == {"0 1", "1 1"}
    assert result.get_samples("b") == {"1": 100}


def test_samples_of_a_missing_register_raise():
    result = _execute(Circuit(1))
    with pytest.raises(ValueError, match="do not include 'flag'"):
        result.get_samples("flag")


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
def test_the_last_write_to_a_bit_wins(method):
    flag = ClassicalRegister(1, "flag")
    circuit = Circuit(2)
    circuit.add([X(1), M(0, onto=flag), M(1, onto=flag)])
    assert _sample(circuit, method=method) == {"1": 100}


def test_samples_and_probabilities_of_qubit_outcomes_sharing_a_register_value_are_summed():
    flag = ClassicalRegister(1, "flag")
    circuit = Circuit(2)
    circuit.add([H(0), X(1), M(0, onto=flag), M(1, onto=flag)])
    result = _execute(circuit)
    assert result.get_samples() == {"1": 100}
    assert result.sampling.probabilities == {"1": pytest.approx(1.0)}


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
@pytest.mark.parametrize("expand_samples", [True, False])
def test_barriers_between_final_measurements_do_not_split_them(method, expand_samples):
    circuit = Circuit(2)
    circuit.add([X(0), M(0), Barrier(), M(1)])
    assert _sample(circuit, expand_samples, method) == {"10": 100}


def test_mid_circuit_measurement_without_final_measurements_reads_every_qubit():
    # Without final measurements every qubit is read at the end, and the mid-circuit one is an intermediate result
    circuit = Circuit(1)
    circuit.add([H(0), M(0, collapse=False), H(0)])
    result = _execute(circuit, nshots=1000)
    assert result.get_samples() == {"0": 1000}
    assert len(result.intermediate_results) == 1


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
@pytest.mark.parametrize(("expand_samples", "expected"), [(True, {"_0", "_1"}), (False, {"0", "1"})])
def test_mid_circuit_measurements_are_only_intermediate_results(method, expand_samples, expected):
    circuit = Circuit(2)
    circuit.add([H(0), M(0), CNOT(0, 1), M(1)])
    result = _execute(circuit, expand_samples, method, nshots=1000)
    assert set(result.get_samples()) == expected
    assert len(result.intermediate_results) == 1
    assert set(result.intermediate_results[0].get_samples()) == ({"0_", "1_"} if expand_samples else {"0", "1"})


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
def test_registers_written_only_mid_circuit_are_intermediate_results(method):
    syndrome = ClassicalRegister(2, "syndrome")
    circuit = Circuit(2)
    circuit.add([X(0), M(0, 1, onto=[syndrome[1], syndrome[0]]), X(0), M(0)])
    result = _execute(circuit, method=method)
    assert result.get_samples() == {"0_": 100}
    assert result.get_intermediate_samples() == [{"01": 100}]
    assert result.intermediate_results[0].get_samples("syndrome") == {"01": 100}


@pytest.mark.parametrize("method", _SAMPLING_METHODS[:2])
def test_measurements_collapse_by_default(method):
    # H M H gives an even mixture when the measurement collapses, and |0> when it does not
    circuit = Circuit(1)
    circuit.add([H(0), M(0), H(0), M(0)])
    assert set(_execute(circuit, method=method, nshots=1000).get_samples()) == {"0", "1"}


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
def test_non_collapsing_measurement_leaves_the_state(method):
    circuit = Circuit(1)
    circuit.add([H(0), M(0, collapse=False), H(0), M(0)])
    result = _execute(circuit, method=method, nshots=1000)
    assert result.get_samples() == {"0": 1000}
    assert set(result.intermediate_results[0].get_samples()) == {"0", "1"}


def test_collapse_is_chosen_per_measurement():
    # Qubit 0 is collapsed and ends mixed, qubit 1 is not and returns to |0>
    circuit = Circuit(2)
    circuit.add([H(0), H(1), M(0), M(1, collapse=False), H(0), H(1), M(0, 1)])
    assert set(_execute(circuit, nshots=1000).get_samples()) == {"00", "10"}


@pytest.mark.parametrize("method", [DigitalMethod.stabilizer(), DigitalMethod.mps()])
def test_only_collapsing_mid_circuit_measurements_warn(caplog, method):  # ruff: ignore[redefined-while-unused]
    final_only, peeking, collapsing = Circuit(1), Circuit(1), Circuit(1)
    final_only.add([H(0), M(0)])
    peeking.add([H(0), M(0, collapse=False), H(0), M(0)])
    collapsing.add([H(0), M(0), H(0), M(0)])
    _sample(final_only, method=method)
    _sample(peeking, method=method)
    assert "Measurement collapse is not supported" not in caplog.text
    _sample(collapsing, method=method)
    assert "Measurement collapse is not supported" in caplog.text


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
def test_gates_around_a_mid_circuit_measurement_of_another_qubit_stay_in_place(method):
    # The gates on qubit 1 could be combined, but not across the measurement between them
    circuit = Circuit(2)
    circuit.add([X(1), M(0), X(1), M(1)])
    result = _execute(circuit, method=method)
    assert result.get_samples() == {"_0": 100}
    assert result.get_intermediate_samples() == [{"0_": 100}]

    unmeasured = Circuit(2)
    unmeasured.add([X(1), M(0, 1), X(1)])
    result = _execute(unmeasured, method=method)
    assert result.get_samples() == {"00": 100}
    assert result.get_intermediate_samples() == [{"01": 100}]


def test_intermediate_results_that_do_not_match_the_measurements_raise():
    circuit = Circuit(1)
    circuit.add([M(0), X(0), M(0)])
    backend, readout = QiliSim(), Readout().with_sampling(nshots=10)
    result = backend.execute(DigitalPropagation(circuit), readout)
    result.intermediate_results.append(result.intermediate_results[0])
    backend._handlers[DigitalPropagation] = lambda *_: result
    functional = DigitalPropagation(circuit)
    with pytest.raises(ValueError, match="zip"):
        backend.execute(functional, readout)


@pytest.mark.parametrize("method", _SAMPLING_METHODS[:2])
def test_collapse_uses_trajectories_with_monte_carlo(method):
    # The density matrix of 20 qubits would take terabytes
    circuit = Circuit(20)
    circuit.add([H(0), M(0), H(0), M(0)])
    with pytest.raises(RuntimeError, match="needs a density matrix"):
        _execute(circuit, method=method)
    result = _execute(circuit, False, method, nshots=1000, monte_carlo=MonteCarloConfig(trajectories=20))
    assert set(result.get_samples()) == {"0", "1"}


@pytest.mark.parametrize("value", [True, False])
def test_removed_measurement_collapse_setting_raises(value):
    with pytest.raises(ValidationError, match="each measurement now chooses"):
        ExecutionConfig(measurement_collapse=value)


def test_costs_from_samples_follow_the_qubits_rather_than_the_bits():
    flag, data = ClassicalRegister(1, "flag"), ClassicalRegister(2, "data")
    circuit = Circuit(3)
    circuit.add([X(0), M(2, onto=flag), M(0, 1, onto=[data[1], data[0]])])
    result = _execute(circuit)
    assert result.get_samples() == {"0 01": 100}
    assert result.sampling.qubit_samples == {"100": 100}
    assert result.sampling.qubit_probabilities == {"100": pytest.approx(1.0)}
    assert [ObservableCostFunction(pauli_z(q)).compute_cost(result) for q in range(3)] == [-1, 1, 1]

    model = Model("first")
    variables = [BinaryVariable(f"b{i}") for i in range(3)]
    model.set_objective(variables[0] + 2 * variables[1] + 4 * variables[2])
    assert ModelCostFunction(model).compute_cost(result) == pytest.approx(1)


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
def test_a_gate_on_another_qubit_makes_a_measurement_mid_circuit(method):
    circuit = Circuit(2)
    circuit.add([X(0), M(0), X(1)])
    result = _execute(circuit, method=method)
    assert result.get_samples() == {"11": 100}
    assert result.get_intermediate_samples() == [{"1_": 100}]

    # A barrier does nothing, so the measurement before it is still the final one
    circuit = Circuit(2)
    circuit.add([X(0), M(0), Barrier()])
    result = _execute(circuit, method=method)
    assert result.get_samples() == {"1_": 100}
    assert not result.intermediate_results


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
def test_every_round_of_measurements_into_one_register_is_kept(method):
    syndrome = ClassicalRegister(1, "syndrome")
    circuit = Circuit(1)
    for _ in range(3):
        circuit.add([M(0, onto=syndrome), X(0)])
    circuit.add(M(0, onto=syndrome))
    result = _execute(circuit, method=method)
    assert result.get_intermediate_samples() == [{"0": 100}, {"1": 100}, {"0": 100}]
    assert result.get_samples() == {"1": 100}


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
def test_one_qubit_can_be_stored_into_two_registers(method):
    circuit = Circuit(2)
    circuit.add([X(0), M(0, onto=ClassicalRegister(1, "a")), M(1, 0, onto=ClassicalRegister(2, "b"))])
    assert _sample(circuit, method=method) == {"1 01": 100}


@pytest.mark.parametrize("method", _SAMPLING_METHODS[:2])
@pytest.mark.parametrize(
    ("gates", "is_pure"),
    [
        ([H(0), M(0)], True),
        ([H(0), M(0, collapse=False), X(0)], True),
        ([H(0), M(0), X(0)], False),
    ],
    ids=["final", "peek", "collapse"],
)
def test_only_a_mid_circuit_collapse_gives_a_density_matrix(method, gates, is_pure):
    circuit = Circuit(1)
    circuit.add(gates)
    backend = QiliSim(digital_simulation_method=method)
    state = backend.execute(DigitalPropagation(circuit), Readout().with_state_tomography()).get_state()
    assert state.is_ket() == is_pure
    assert state.is_density_matrix() != is_pure


@pytest.mark.parametrize("method", _SAMPLING_METHODS[:2])
def test_monte_carlo_collapse_agrees_with_the_density_matrix(method):
    # Measuring one half of a Bell pair removes the coherence, but not the correlation
    circuit = Circuit(2)
    circuit.add([H(0), CNOT(0, 1), M(0), H(0), CNOT(1, 0)])
    readout = Readout().with_state_tomography()
    states = []
    for monte_carlo in (None, MonteCarloConfig(trajectories=4000)):
        config = ExecutionConfig(seed=5, monte_carlo=monte_carlo)
        backend = QiliSim(digital_simulation_method=method, execution_config=config)
        states.append(backend.execute(DigitalPropagation(circuit), readout).get_state().dense())
    np.testing.assert_allclose(states[0], states[1], atol=0.05)


def test_outcomes_that_were_overwritten_are_still_in_the_qubit_samples():
    flag = ClassicalRegister(1, "flag")
    circuit = Circuit(3)
    circuit.add([X(0), M(0, onto=flag), M(1, onto=flag)])
    result = _execute(circuit)
    assert result.get_samples() == {"0": 100}
    assert result.sampling.qubit_samples == {"10_": 100}
    assert _execute(circuit, expand_samples=False).sampling.qubit_samples == {"10": 100}


def test_qubit_samples_survive_serialization():
    register = ClassicalRegister(2, "data")
    circuit = Circuit(2)
    circuit.add([X(0), M(0, 1, onto=[register[1], register[0]])])
    sampling = deserialize(serialize(_execute(circuit))).sampling
    assert sampling.samples == {"01": 100}
    assert sampling.qubit_samples == {"10": 100}


def test_qubit_samples_of_plain_results_are_their_samples():
    sampling = SamplingReadoutResult.from_samples({"0 1": 3, "1 1": 1})
    assert sampling.qubit_samples == {"01": 3, "11": 1}
    assert sampling.qubit_probabilities == {"01": 0.75, "11": 0.25}


_CONDITIONED_CONFIGS = [
    pytest.param(DigitalMethod.statevector(), {}, id="dense"),
    pytest.param(DigitalMethod.statevector(matrix_free=True), {}, id="matrix_free"),
    pytest.param(DigitalMethod.statevector(), {"monte_carlo": MonteCarloConfig(trajectories=400)}, id="monte_carlo"),
]


@pytest.mark.parametrize(("method", "config"), _CONDITIONED_CONFIGS)
def test_conditioned_gates_teleport_a_state(method, config):
    bits = ClassicalRegister(2, "bits")
    circuit = Circuit(3)
    circuit.add([RY(0, theta=0.7), H(1), CNOT(1, 2), CNOT(0, 1), H(0), M(0, 1, onto=bits)])
    circuit.add([X(2).conditioned_on(bits[1]), Z(2).conditioned_on(bits[0]), M(2)])
    result = _execute(circuit, method=method, nshots=4000, **config)
    ones = sum(count for sample, count in result.get_samples().items() if sample[-1] == "1")
    assert ones / 4000 == pytest.approx(math.sin(0.35) ** 2, abs=0.03)


@pytest.mark.parametrize(("method", "config"), _CONDITIONED_CONFIGS)
def test_conditioned_gates_reset_a_qubit(method, config):
    flag = ClassicalRegister(1, "flag")
    circuit = Circuit(1)
    circuit.add([H(0), M(0, onto=flag), X(0).conditioned_on(flag[0]), M(0)])
    assert _sample(circuit, method=method, nshots=200, **config) == {"0": 200}


@pytest.mark.parametrize(("method", "config"), _CONDITIONED_CONFIGS)
def test_conditioned_gates_compare_the_whole_register(method, config):
    data = ClassicalRegister(2, "data")
    circuit = Circuit(3)
    circuit.add([H(0), H(1), M(0, 1, onto=data), X(2).conditioned_on(data, value=2), M(0, 1, 2)])
    samples = _sample(circuit, method=method, nshots=400, **config)
    assert set(samples) == {"000", "010", "101", "110"}


@pytest.mark.parametrize("value", [0, 1])
def test_conditions_on_unwritten_bits_read_zero(value):
    flag = ClassicalRegister(1, "flag")
    circuit = Circuit(1)
    circuit.add([X(0).conditioned_on(flag[0], value=value), M(0)])
    assert _sample(circuit) == {f"{1 - value}": 100}


@pytest.mark.parametrize(("method", "config"), _CONDITIONED_CONFIGS)
def test_conditions_read_the_bit_with_its_readout_error(method, config):
    flag = ClassicalRegister(1, "flag")
    noise_model = NoiseModel()
    noise_model.add(ReadoutAssignment(p01=0.2, p10=0.0), qubits=[0])
    circuit = Circuit(2)
    circuit.add([M(0, onto=flag), X(1).conditioned_on(flag[0]), M(1)])
    samples = _sample(circuit, method=method, noise_model=noise_model, nshots=4000, **config)
    assert samples.get("_1", 0) / 4000 == pytest.approx(0.2, abs=0.04)


def test_conditioned_gates_with_noise_on_the_branches():
    flag = ClassicalRegister(1, "flag")
    noise_model = NoiseModel()
    noise_model.add(AmplitudeDamping(t1=1.0), qubits=[1])
    circuit = Circuit(2)
    circuit.add([H(0), M(0, onto=flag), X(1).conditioned_on(flag[0]), M(0, 1)])
    assert set(_sample(circuit, noise_model=noise_model, nshots=400)) <= {"00", "10", "11"}


def test_conditions_on_bits_of_non_collapsing_measurements_raise():
    flag = ClassicalRegister(1, "flag")
    circuit = Circuit(1)
    circuit.add([H(0), M(0, onto=flag, collapse=False), X(0).conditioned_on(flag[0]), M(0)])
    with pytest.raises(ValueError, match="collapse=False"):
        _execute(circuit)


@pytest.mark.parametrize("method", [DigitalMethod.stabilizer(), DigitalMethod.mps()])
def test_conditioned_gates_raise_with_stabilizer_and_mps(method):
    flag = ClassicalRegister(1, "flag")
    circuit = Circuit(1)
    circuit.add([M(0, onto=flag), X(0).conditioned_on(flag[0]), M(0)])
    with pytest.raises(ValueError, match="not supported by the"):
        _execute(circuit, method=method)


def test_conditioned_gates_raise_with_non_markovian_noise():
    noise_model = NoiseModel()
    noise_model.add(EnvironmentNoise(n_environment_qubits=1, couplings=[(1.0, pauli_z(0), pauli_z(0))]))
    flag = ClassicalRegister(1, "flag")
    circuit = Circuit(1)
    circuit.add([M(0, onto=flag), X(0).conditioned_on(flag[0]), M(0)])
    with pytest.raises(ValueError, match="non-Markovian"):
        _execute(circuit, noise_model=noise_model)
