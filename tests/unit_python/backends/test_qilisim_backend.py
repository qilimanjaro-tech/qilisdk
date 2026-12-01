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
from qilisdk.analog import Schedule
from qilisdk.analog.hamiltonian import X as pauli_x
from qilisdk.analog.hamiltonian import Z as pauli_z
from qilisdk.backends.backend_config import AnalogMethod, DigitalMethod, ExecutionConfig, MonteCarloConfig
from qilisdk.backends.qilisim import QiliSim
from qilisdk.core import QTensor, ket
from qilisdk.digital import CNOT, RX, RY, Circuit, H, M, S, T, X
from qilisdk.digital.gates import Adjoint, Controlled, Exponential
from qilisdk.functionals import AnalogEvolution, DigitalPropagation, QuantumReservoir, ReservoirInput, ReservoirLayer
from qilisdk.functionals.functional_result import FunctionalResult
from qilisdk.noise import BitFlip, Dephasing, EnvironmentNoise, LindbladGenerator, NoiseModel, ReadoutAssignment
from qilisdk.readout import Readout
from qilisdk.readout.readout_result import ReadoutCompositeResults, StateTomographyReadoutResult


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


def test_time_dependent_hamiltonian_bad_observable():
    backend = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1))
    o = 1.0
    dt = 0.5
    T = 100

    schedule = Schedule(
        dt=dt,
        hamiltonians={"h1": o * pauli_x(0), "h2": o * pauli_z(0)},
        coefficients={"h1": {(0, T): lambda t: 1 - t / T}, "h2": {(0, T): lambda t: t / T}},
    )

    psi0 = (ket(0) - ket(1)).unit()
    obs = [
        3.5,  # invalid observable
    ]

    with pytest.raises(ValueError, match="Invalid Observable"):
        backend.execute(
            AnalogEvolution(schedule=schedule, initial_state=psi0), Readout().with_expectation(observables=obs)
        )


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


def _sample(
    circuit: Circuit,
    expand_samples: bool = True,
    method: DigitalMethod | None = None,
    noise_model: NoiseModel | None = None,
    nshots: int = 100,
    **config,
) -> dict[str, int]:
    backend = QiliSim(
        noise_model=noise_model,
        digital_simulation_method=method or DigitalMethod.statevector(),
        execution_config=ExecutionConfig(seed=1234, **config),
    )
    readout = Readout().with_sampling(nshots=nshots, expand_samples=expand_samples)
    return backend.execute(DigitalPropagation(circuit), readout).get_samples()


def test_samples_without_measurements_into_bits_are_unchanged():
    circuit = Circuit(3, nbits=1)
    circuit.add([X(0), X(2), M(0, 1, 2)])
    assert _sample(circuit) == {"101": 100}


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
def test_samples_show_the_classical_register_after_the_qubits(method):
    circuit = Circuit(3, nbits=1)
    circuit.add([X(2), M(0, 1), M(2, onto=0)])
    assert _sample(circuit, method=method) == {"001|1": 100}


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
def test_unwritten_bits_are_zero_and_the_last_write_wins(method):
    circuit = Circuit(2, nbits=3)
    circuit.add([X(1), M(0, onto=2), M(1, onto=2)])
    assert _sample(circuit, method=method) == {"01|001": 100}


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
@pytest.mark.parametrize(("expand_samples", "expected"), [(True, {"1_0|01": 100}), (False, {"10|01": 100})])
def test_classical_bits_follow_partially_measured_qubits(method, expand_samples, expected):
    circuit = Circuit(3, nbits=2)
    circuit.add([X(0), M(0, 2, onto=[1, 0])])
    assert _sample(circuit, expand_samples, method) == expected


def test_classical_bits_are_added_to_the_probabilities():
    circuit = Circuit(1, nbits=1)
    circuit.add([X(0), M(0, onto=0)])
    backend = QiliSim(execution_config=ExecutionConfig(seed=1234))
    result = backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=10))
    assert result.sampling.probabilities == {"1|1": 1.0}


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
def test_mid_circuit_bit_keeps_the_outcome_measured_at_that_point(method):
    circuit = Circuit(1, nbits=1)
    circuit.add([X(0), M(0, onto=0), X(0), M(0)])
    assert _sample(circuit, method=method) == {"0|1": 100}


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
def test_mid_circuit_bit_is_correlated_with_the_rest_of_its_shot(method):
    # The CNOT copies whatever the measurement found, so the bit always agrees with both final qubits
    circuit = Circuit(2, nbits=1)
    circuit.add([H(0), M(0, onto=0), CNOT(0, 1), M(0, 1)])
    samples = _sample(circuit, method=method, nshots=1000)
    assert set(samples) == {"00|0", "11|1"}
    assert 400 < samples["00|0"] < 600


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
def test_mid_circuit_measurements_collapse_each_shot(method):
    # The first, unstored, measurement destroys the superposition, so the second H gives either outcome
    circuit = Circuit(1, nbits=1)
    circuit.add([H(0), M(0), H(0), M(0, onto=0), M(0)])
    samples = _sample(circuit, method=method, nshots=1000)
    assert set(samples) == {"0|0", "1|1"}
    assert 400 < samples["0|0"] < 600


@pytest.mark.parametrize("method", _SAMPLING_METHODS)
def test_mid_circuit_bits_with_non_clifford_gates(method):
    # H T H leaves qubit 0 as 0 with probability cos^2(pi/8), about 0.854
    circuit = Circuit(2, nbits=1)
    circuit.add([H(0), T(0), H(0), M(0, onto=0), CNOT(0, 1), M(1)])
    samples = _sample(circuit, method=method, nshots=2000)
    assert set(samples) == {"_0|0", "_1|1"}
    assert 1610 < samples["_0|0"] < 1810


@pytest.mark.parametrize(
    ("method", "expected_flips"),
    [(DigitalMethod.statevector(), True), (DigitalMethod.mps(), True), (DigitalMethod.stabilizer(), False)],
)
def test_readout_error_flips_the_recorded_bit_but_not_the_state(method, expected_flips):
    noise_model = NoiseModel()
    noise_model.add(ReadoutAssignment(p01=0.3, p10=0.0), qubits=[0])
    circuit = Circuit(2, nbits=1)
    circuit.add([M(0, onto=0), CNOT(0, 1), M(1)])
    samples = _sample(circuit, method=method, noise_model=noise_model, nshots=1000)
    if expected_flips:
        assert set(samples) == {"_0|0", "_0|1"}
        assert 200 < samples["_0|1"] < 400
    else:
        assert samples == {"_0|0": 1000}


@pytest.mark.parametrize(
    "monte_carlo", [None, MonteCarloConfig(trajectories=100)], ids=["density-matrix", "trajectories"]
)
def test_mid_circuit_bits_with_gate_noise(monte_carlo):
    # The bit flip after X leaves qubit 0 as 0 one time in five, and the CNOT copies the measured value
    noise_model = NoiseModel()
    noise_model.add(BitFlip(probability=0.2), gate=X)
    circuit = Circuit(2, nbits=1)
    circuit.add([X(0), M(0, onto=0), CNOT(0, 1), M(0, 1)])
    samples = _sample(circuit, noise_model=noise_model, nshots=1000, monte_carlo=monte_carlo)
    assert set(samples) == {"00|0", "11|1"}
    assert 120 < samples["00|0"] < 280


def test_circuit_with_classical_bits_only_supports_sampling():
    circuit = Circuit(1, nbits=1)
    circuit.add([H(0), M(0, onto=0)])
    backend = QiliSim()
    readout = Readout().with_state_tomography()
    with pytest.raises(ValueError, match="single sampling readout"):
        backend.execute(DigitalPropagation(circuit), readout)


def test_classical_bits_are_not_supported_with_non_markovian_noise():
    noise_model = NoiseModel()
    noise_model.add(EnvironmentNoise(n_environment_qubits=1, couplings=[(1.0, pauli_z(0), pauli_z(0))]))
    circuit = Circuit(1, nbits=1)
    circuit.add(M(0, onto=0))
    backend = QiliSim(noise_model=noise_model)
    readout = Readout().with_sampling(nshots=10)
    with pytest.raises(NotImplementedError, match="non-Markovian noise"):
        backend.execute(DigitalPropagation(circuit), readout)


def test_measurement_collapse_defaults_to_true():
    assert ExecutionConfig().measurement_collapse


def test_near_certain_outcome_does_not_split_the_shots():
    # A rounding-level probability of 1 is snapped to 0, so no shot projects onto a zero-norm state
    circuit = Circuit(1, nbits=1)
    circuit.add([RX(0, theta=1e-7), M(0, onto=0), M(0)])
    assert _sample(circuit, nshots=10**6) == {"0|0": 10**6}


@pytest.mark.parametrize(
    ("measurement_collapse", "message"),
    [(True, "not reported as intermediate results."), (False, "although measurement_collapse is False")],
)
def test_unstored_mid_circuit_measurements_warn_with_classical_bits(caplog, measurement_collapse, message):  # ruff: ignore[redefined-while-unused]
    circuit = Circuit(1, nbits=1)
    circuit.add([H(0), M(0), H(0), M(0, onto=0)])
    _sample(circuit, measurement_collapse=measurement_collapse)
    assert message in caplog.text


def test_stored_mid_circuit_measurements_do_not_warn(caplog):  # ruff: ignore[redefined-while-unused]
    circuit = Circuit(1, nbits=1)
    circuit.add([H(0), M(0, onto=0), H(0), M(0)])
    _sample(circuit)
    assert "not reported as intermediate" not in caplog.text


@pytest.mark.parametrize("method", [DigitalMethod.stabilizer(), DigitalMethod.mps()])
def test_default_collapse_only_warns_with_mid_circuit_measurements(caplog, method):  # ruff: ignore[redefined-while-unused]
    circuit = Circuit(1)
    circuit.add([H(0), M(0)])
    _sample(circuit, method=method)
    assert "Measurement collapse is not supported" not in caplog.text
    circuit.add([H(0), M(0)])
    _sample(circuit, method=method)
    assert "Measurement collapse is not supported" in caplog.text


def test_circuit_with_classical_bits_only_supports_a_single_sampling_readout():
    circuit = Circuit(1, nbits=1)
    circuit.add([H(0), M(0, onto=0)])
    readout = Readout().with_sampling(nshots=10).with_expectation([pauli_z(0)])
    with pytest.raises(ValueError, match="single sampling readout"):
        QiliSim().execute(DigitalPropagation(circuit), readout)
