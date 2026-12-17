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

import numpy as np
import pytest

pytest.importorskip("qilisim_module", reason="QiliSim integration tests require the 'qilisim_module' C++ extension")

import itertools
import random

from qilisdk.algorithms.quantum_reservoirs import QuantumReservoir, ReservoirInput, ReservoirLayer
from qilisdk.analog.hamiltonian import X as pauli_x
from qilisdk.analog.hamiltonian import Y as pauli_y
from qilisdk.analog.hamiltonian import Z as pauli_z
from qilisdk.analog.schedule import Schedule
from qilisdk.backends.backend_config import AnalogMethod, DigitalMethod, ExecutionConfig, MonteCarloConfig
from qilisdk.backends.qilisim import QiliSim
from qilisdk.core.qtensor import InitialState, QTensor, expect_val, ket
from qilisdk.digital import (
    CNOT,
    RX,
    RY,
    RZ,
    SWAP,
    U1,
    U2,
    U3,
    Circuit,
    Controlled,
    H,
    M,
    S,
    T,
    TrotterizedSchedule,
    X,
    Y,
    Z,
)
from qilisdk.functionals import AnalogEvolution, DigitalPropagation, FunctionalResult
from qilisdk.noise import (
    AmplitudeDamping,
    BitFlip,
    Dephasing,
    Depolarizing,
    LindbladGenerator,
    NoiseModel,
    ReadoutAssignment,
)
from qilisdk.readout import ExpectationReadout, Readout, SamplingReadout, StateTomographyReadout

random.seed(42)

analog_methods = [
    AnalogMethod.direct(),
    AnalogMethod.arnoldi(),
    AnalogMethod.arnoldi(matrix_free=True),
    AnalogMethod.integrator(),
    AnalogMethod.integrator(matrix_free=True),
]
digital_methods = [DigitalMethod.statevector(matrix_free=False), DigitalMethod.statevector(matrix_free=True)]

# The MPS simulator rejects Kraus noise and ignores Monte Carlo, so it only joins the tests that use neither
digital_methods_with_mps = [*digital_methods, DigitalMethod.mps(max_bond_dimension=64)]

_MONTE_CARLO_CONFIG = MonteCarloConfig(trajectories=100)


@pytest.mark.parametrize("method", digital_methods_with_mps)
def test_seed_same(method):
    backend1 = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1), digital_simulation_method=method)
    backend2 = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1), digital_simulation_method=method)
    circuit = Circuit(nqubits=1)
    circuit.add(H(0))
    readout = Readout().with_sampling(nshots=100)
    result1 = backend1.execute(DigitalPropagation(circuit=circuit), readout=readout)
    result2 = backend2.execute(DigitalPropagation(circuit=circuit), readout=readout)
    assert result1.get_samples() == result2.get_samples()


@pytest.mark.parametrize("method", digital_methods)
def test_seed_same_expectation_with_shots(method):
    backend1 = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1), digital_simulation_method=method)
    backend2 = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1), digital_simulation_method=method)
    circuit = Circuit(nqubits=1)
    circuit.add(H(0))
    readout = Readout().with_expectation(observables=[pauli_z(0)], nshots=100)
    result1 = backend1.execute(DigitalPropagation(circuit=circuit), readout=readout)
    result2 = backend2.execute(DigitalPropagation(circuit=circuit), readout=readout)
    assert result1.get_expectation_values() == result2.get_expectation_values()


def test_no_seed():
    backend = QiliSim(execution_config=ExecutionConfig(seed=None, num_threads=1))
    seed = backend.get_config()["seed"]
    assert isinstance(seed, int)
    assert 0 <= seed < 2**31 - 1


@pytest.mark.parametrize("method", digital_methods)
@pytest.mark.parametrize(
    ("initial_state", "expected"),
    [
        (InitialState.ZERO, {"100"}),
        (InitialState.ONE, {"011"}),
        (InitialState.UNIFORM, {f"{i:03b}" for i in range(8)}),
    ],
)
def test_digital_symbolic_initial_state(method, initial_state, expected):
    backend = QiliSim(digital_simulation_method=method, execution_config=ExecutionConfig(seed=42, num_threads=1))
    circuit = Circuit(nqubits=3)
    circuit.add(X(0))
    readout = [SamplingReadout(nshots=1000)]
    result = backend._execute_digital_propagation(
        DigitalPropagation(circuit=circuit, initial_state=initial_state), readout=readout
    )
    samples = result.get_samples()
    assert set(samples) == expected
    p = 0.2
    initial_state_1 = ket(0).unit()
    initial_state_2 = ket(1).unit()
    initial_state = (initial_state_1.to_density_matrix() * (1 - p) + initial_state_2.to_density_matrix() * p).unit()
    backend = QiliSim(
        digital_simulation_method=method,
        execution_config=ExecutionConfig(seed=42, num_threads=1, monte_carlo=MonteCarloConfig(trajectories=100)),
    )
    circuit = Circuit(nqubits=1)
    circuit.add(H(0))
    readout = [SamplingReadout(nshots=100)]
    result = backend._execute_digital_propagation(
        DigitalPropagation(circuit=circuit, initial_state=initial_state), readout=readout
    )
    assert isinstance(result, FunctionalResult)
    samples = result.get_samples()
    assert "0" in samples
    assert "1" in samples


@pytest.mark.parametrize("method", digital_methods)
def test_monte_carlo_mid_circuit_readout(method):
    """Mid-circuit readouts under Monte Carlo are evaluated on the trajectory ensemble, so their
    expectation values must match the density matrix that ensemble averages to."""
    p = 0.3
    initial_state = (ket(0, 0).to_density_matrix() * (1 - p) + ket(1, 1).to_density_matrix() * p).unit()
    backend = QiliSim(
        digital_simulation_method=method,
        execution_config=ExecutionConfig(seed=42, num_threads=1, monte_carlo=MonteCarloConfig(trajectories=32)),
    )
    circuit = Circuit(nqubits=2)
    circuit.add(H(0))
    circuit.add(M(0))
    circuit.add(CNOT(0, 1))
    circuit.add(M(0))
    circuit.add(M(1))

    observables = [pauli_z(0), pauli_x(1), pauli_z(0) * pauli_z(1)]
    result = backend._execute_digital_propagation(
        DigitalPropagation(circuit=circuit, initial_state=initial_state),
        readout=[ExpectationReadout(observables=observables), StateTomographyReadout()],
    )

    assert len(result.intermediate_results) > 0
    for step in [*result.intermediate_results, result.readout_results]:
        np.testing.assert_allclose(
            step.expectation_values.expectation_values,
            [expect_val(observable, step.state_tomography.state).real for observable in observables],
            atol=1e-10,
        )


@pytest.mark.parametrize("method", digital_methods_with_mps)
def test_seed_different(method):
    backend1 = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1), digital_simulation_method=method)
    backend2 = QiliSim(execution_config=ExecutionConfig(seed=43, num_threads=1), digital_simulation_method=method)
    circuit = Circuit(nqubits=1)
    circuit.add(H(0))
    readout = Readout().with_sampling(nshots=100)
    result1 = backend1.execute(DigitalPropagation(circuit=circuit), readout=readout)
    result2 = backend2.execute(DigitalPropagation(circuit=circuit), readout=readout)
    assert result1.get_samples() != result2.get_samples()


@pytest.mark.parametrize("method", digital_methods)
def test_seed_different_between_calls_on_one_backend(method):
    # The seed is a root seed, not a per-call seed: repeating an execution on one backend has
    # to give fresh randomness, otherwise anything measuring statistical spread sees zero variance.
    for seed in (42, None):
        backend = QiliSim(execution_config=ExecutionConfig(seed=seed, num_threads=1), digital_simulation_method=method)
        circuit = Circuit(nqubits=2)
        circuit.add(H(0))
        circuit.add(H(1))
        readout = Readout().with_sampling(nshots=500)
        samples = [
            backend.execute(DigitalPropagation(circuit=circuit), readout=readout).get_samples() for _ in range(3)
        ]
        assert samples[0] != samples[1]
        assert samples[1] != samples[2]
        assert samples[0] != samples[2]


@pytest.mark.parametrize("method", digital_methods)
def test_seed_reproduces_whole_sequence_of_calls(method):
    # An explicit seed must reproduce the entire sequence of executions, not just the first one.
    def run_sequence():
        backend = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1), digital_simulation_method=method)
        circuit = Circuit(nqubits=2)
        circuit.add(H(0))
        circuit.add(H(1))
        readout = Readout().with_sampling(nshots=500)
        return [backend.execute(DigitalPropagation(circuit=circuit), readout=readout).get_samples() for _ in range(4)]

    first_run = run_sequence()
    second_run = run_sequence()
    assert first_run == second_run


def test_reset_seed_rewinds_the_stream():
    # reset_seed puts the backend's random stream back to where it started, so the next
    # execution repeats the first one.
    backend = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1))
    circuit = Circuit(nqubits=2)
    circuit.add(H(0))
    circuit.add(H(1))
    readout = Readout().with_sampling(nshots=500)

    first = backend.execute(DigitalPropagation(circuit=circuit), readout=readout).get_samples()
    backend.execute(DigitalPropagation(circuit=circuit), readout=readout)
    backend.qili_sim.reset_seed()
    assert backend.execute(DigitalPropagation(circuit=circuit), readout=readout).get_samples() == first


@pytest.mark.parametrize("method", digital_methods_with_mps)
def test_intermediate_and_final_draws_are_independent(method):
    # Mid-circuit and final sampling used to share the seed, making them perfectly correlated.
    backend = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1), digital_simulation_method=method)
    circuit = Circuit(nqubits=2)
    circuit.add(H(0))
    circuit.add(M(0))
    circuit.add(X(1))
    circuit.add(M(0))
    circuit.add(M(1))
    result = backend.execute(DigitalPropagation(circuit=circuit), readout=Readout().with_sampling(nshots=1000))

    intermediate = result.intermediate_results[0].get_samples()
    final = result.get_samples()
    # Same marginal distribution on qubit 0, but drawn from independent streams
    assert sorted(intermediate.values()) != sorted(final.values())


@pytest.mark.parametrize("method", analog_methods)
def test_row_vec_ordering(method):
    dt = 0.5
    T = 100

    coeff = (1 + 1j) / np.sqrt(2)
    hamiltonian = coeff * pauli_x(0) + np.conj(coeff) * pauli_y(0)

    schedule = Schedule(
        dt=dt,
        hamiltonians={"h1": hamiltonian},
        coefficients={"h1": {(0, T): 1}},
    )

    psi0 = (ket(0) - ket(1)).unit()
    psi0 = psi0.to_density_matrix()

    backend = QiliSim(
        analog_simulation_method=method,
        execution_config=ExecutionConfig(seed=42, num_threads=1, monte_carlo=_MONTE_CARLO_CONFIG),
    )
    res = backend.execute(
        AnalogEvolution(schedule=schedule, initial_state=psi0),
        readout=Readout().with_expectation(observables=[pauli_y(0)]).with_state_tomography(),
    )

    assert isinstance(res, FunctionalResult)
    assert res.get_state().shape == (2, 2)

    # check that it's hermitian
    final_rho = res.get_state().dense()
    assert np.allclose(final_rho, final_rho.conj().T, rtol=1e-6)


@pytest.mark.parametrize("method", analog_methods)
def test_monte_carlo_time_evolution(method):
    o = 1.0
    dt = 0.1
    T = 100

    schedule = Schedule(
        dt=dt,
        hamiltonians={"h1": o * pauli_x(0), "h2": o * pauli_z(0)},
        coefficients={"h1": {(0, T): lambda t: 1 - t / T}, "h2": {(0, T): lambda t: t / T}},
    )

    psi0 = ((ket(0) - ket(1)).unit()).to_density_matrix()
    psi1 = ket(1).to_density_matrix()
    mix = 0.2
    psi0 = ((1 - mix) * psi0 + mix * psi1).unit()

    # 100 trajectories give this estimator a standard deviation of ~0.05, which is most of the
    # tolerance below; use enough trajectories that the check does not depend on the draw.
    backend = QiliSim(
        analog_simulation_method=method,
        execution_config=ExecutionConfig(seed=42, num_threads=1, monte_carlo=MonteCarloConfig(trajectories=2000)),
    )
    res = backend.execute(
        AnalogEvolution(schedule=schedule, initial_state=psi0),
        readout=Readout().with_expectation(observables=[pauli_z(0)]).with_state_tomography(),
    )

    assert isinstance(res, FunctionalResult)
    expect_z = res.get_expectation_values()[0]
    assert res.get_state().shape == (2, 2)
    assert np.isclose(expect_z, -0.8, rtol=1e-1)


@pytest.mark.parametrize("method", analog_methods)
def test_monte_carlo_expectation_values_match_ensemble_density_matrix(method):
    """Monte Carlo expectation values are averaged over the trajectories rather than computed from
    the assembled density matrix, so check the two agree for the final state and the intermediates."""
    dt = 0.1
    T = 2.0
    nqubits = 2

    schedule = Schedule(
        dt=dt,
        hamiltonians={
            "h1": sum(pauli_x(q) for q in range(nqubits)),
            "h2": sum(pauli_z(q) for q in range(nqubits)),
        },
        coefficients={"h1": {(0, T): lambda t: 1 - t / T}, "h2": {(0, T): lambda t: t / T}},
    )

    noise_model = NoiseModel()
    noise_model.add(AmplitudeDamping(t1=2.0))

    observables = [pauli_z(0), pauli_x(1), pauli_z(0) * pauli_z(1)]
    backend = QiliSim(
        analog_simulation_method=method,
        noise_model=noise_model,
        execution_config=ExecutionConfig(seed=42, num_threads=1, monte_carlo=MonteCarloConfig(trajectories=32)),
    )
    res = backend.execute(
        AnalogEvolution(schedule=schedule, initial_state=InitialState.UNIFORM, store_intermediate_results=True),
        readout=Readout().with_expectation(observables=observables).with_state_tomography(),
    )

    def _reference(state):
        return [expect_val(observable, state).real for observable in observables]

    np.testing.assert_allclose(res.get_expectation_values(), _reference(res.get_state()), atol=1e-10)

    assert len(res.intermediate_results) > 0
    for step in res.intermediate_results:
        np.testing.assert_allclose(
            step.expectation_values.expectation_values,
            _reference(step.state_tomography.state),
            atol=1e-10,
        )


@pytest.mark.parametrize("method", analog_methods)
def test_monte_carlo_expectation_values_honor_nshots(method):
    """A Monte Carlo expectation readout with nshots > 0 must carry shot noise: each Pauli term is
    measured a finite number of times, so the estimate is quantised and only converges to the exact
    ensemble average as the number of shots grows."""
    dt = 0.1
    T = 2.0

    schedule = Schedule(
        dt=dt,
        hamiltonians={"h1": pauli_x(0), "h2": pauli_z(0)},
        coefficients={"h1": {(0, T): lambda t: 1 - t / T}, "h2": {(0, T): lambda t: t / T}},
    )

    noise_model = NoiseModel()
    noise_model.add(AmplitudeDamping(t1=2.0))

    def _run(nshots: int) -> float:
        backend = QiliSim(
            analog_simulation_method=method,
            noise_model=noise_model,
            execution_config=ExecutionConfig(seed=42, num_threads=1, monte_carlo=MonteCarloConfig(trajectories=64)),
        )
        result = backend.execute(
            AnalogEvolution(schedule=schedule, initial_state=InitialState.UNIFORM),
            readout=Readout().with_expectation(observables=[pauli_z(0)], nshots=nshots),
        )
        return result.get_expectation_values()[0]

    exact = _run(0)
    few_shots = _run(7)
    many_shots = _run(20000)

    # A seven shot average of +-1 outcomes can only take the values (2 k - 7) / 7
    assert few_shots != pytest.approx(exact, abs=1e-9)
    assert 7 * (few_shots + 1) / 2 == pytest.approx(round(7 * (few_shots + 1) / 2), abs=1e-9)
    assert many_shots == pytest.approx(exact, abs=5e-2)


@pytest.mark.parametrize("method", analog_methods)
def test_monte_carlo_expectation_values_honor_nshots_for_qtensor_observables(method):
    """QTensor observables cannot be measured term by term, so the Monte Carlo path falls back to the
    ensemble density matrix, which must still apply shot noise when nshots > 0."""
    T = 2.0

    schedule = Schedule(
        dt=0.1,
        hamiltonians={"h1": pauli_x(0), "h2": pauli_z(0)},
        coefficients={"h1": {(0, T): lambda t: 1 - t / T}, "h2": {(0, T): lambda t: t / T}},
    )

    noise_model = NoiseModel()
    noise_model.add(AmplitudeDamping(t1=2.0))

    observable = QTensor(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex))

    def _run(nshots: int) -> float:
        backend = QiliSim(
            analog_simulation_method=method,
            noise_model=noise_model,
            execution_config=ExecutionConfig(seed=42, num_threads=1, monte_carlo=MonteCarloConfig(trajectories=64)),
        )
        result = backend.execute(
            AnalogEvolution(schedule=schedule, initial_state=InitialState.UNIFORM),
            readout=Readout().with_expectation(observables=[observable], nshots=nshots),
        )
        return result.get_expectation_values()[0]

    exact = _run(0)
    few_shots = _run(7)

    assert few_shots != pytest.approx(exact, abs=1e-9)
    assert 7 * (few_shots + 1) / 2 == pytest.approx(round(7 * (few_shots + 1) / 2), abs=1e-9)
    assert _run(20000) == pytest.approx(exact, abs=5e-2)


@pytest.mark.parametrize(
    ("initial_state", "noise"),
    [
        (ket(0), None),  # unitary evolution on a state vector
        (ket(0).to_density_matrix(), None),  # unitary evolution on a (pure) density matrix
        ((ket(0, 0)).to_density_matrix(), None),  # unitary two-qubit density matrix
        (ket(1), "amplitude_damping"),  # non-unitary (superoperator) path
        ((ket(0) + ket(1)).unit(), "dephasing"),  # non-unitary (superoperator) path
    ],
)
def test_arnoldi_matrix_free_matches_explicit_matrix(initial_state, noise):
    """The matrix-free Arnoldi evolution must reproduce the explicit-matrix Arnoldi
    evolution to numerical precision across the unitary state-vector, unitary
    density-matrix and non-unitary (Lindblad superoperator) code paths."""
    nqubits = 2 if initial_state.data.shape[0] == 4 else 1
    hamiltonians = {"hx": sum(pauli_x(q) for q in range(nqubits))}
    hamiltonians["hz"] = sum(pauli_z(q) for q in range(nqubits))
    schedule = Schedule(
        dt=0.1,
        hamiltonians=hamiltonians,
        coefficients={"hx": {(0, 3): lambda t: 1 - t / 3}, "hz": {(0, 3): lambda t: t / 3}},
    )

    noise_model = None
    if noise == "amplitude_damping":
        noise_model = NoiseModel()
        noise_model.add(AmplitudeDamping(t1=0.5))
    elif noise == "dephasing":
        noise_model = NoiseModel()
        noise_model.add(Dephasing(t_phi=0.4))

    observables = [pauli_z(q) for q in range(nqubits)] + [pauli_x(q) for q in range(nqubits)]

    def _run(matrix_free: bool):
        backend = QiliSim(
            analog_simulation_method=AnalogMethod.arnoldi(dim=12, num_substeps=2, matrix_free=matrix_free),
            noise_model=noise_model,
            execution_config=ExecutionConfig(seed=42, num_threads=2),
        )
        res = backend.execute(
            AnalogEvolution(schedule=schedule, initial_state=initial_state),
            readout=Readout().with_state_tomography().with_expectation(observables=observables),
        )
        return res.get_state().dense(), np.asarray(res.get_expectation_values())

    explicit_state, explicit_ev = _run(matrix_free=False)
    mf_state, mf_ev = _run(matrix_free=True)

    np.testing.assert_allclose(mf_state, explicit_state, atol=1e-9)
    np.testing.assert_allclose(mf_ev, explicit_ev, atol=1e-9)


@pytest.mark.parametrize("method", digital_methods_with_mps)
def test_exponential_gates(method):
    backend = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1), digital_simulation_method=method)
    circuit = Circuit(nqubits=1)
    circuit.add(X(0).exponential())
    result = backend.execute(DigitalPropagation(circuit=circuit), readout=Readout().with_sampling(nshots=100))
    assert isinstance(result, FunctionalResult)
    samples = result.get_samples()
    assert "1" in samples
    assert "0" in samples


def _counts_similar(counts1, counts2, total_shots, tol=0.1):
    all_keys = set(counts1.keys()) | set(counts2.keys())
    for key in all_keys:
        c1 = counts1.get(key, 0)
        c2 = counts2.get(key, 0)
        if abs(c1 - c2) > tol * total_shots:
            return False
    return True


def test_matrix_free_circuit_versus_normal():
    nqubits = 3
    c = Circuit.random(
        nqubits=nqubits, ngates=1000, single_qubit_gates=[H, X, Y, Z, RX, RY, RZ, U1, U2, U3], two_qubit_gates=[CNOT]
    )
    backend_statevector = QiliSim(
        execution_config=ExecutionConfig(seed=42, num_threads=1), digital_simulation_method=DigitalMethod.statevector()
    )
    backend_matrix_free = QiliSim(
        execution_config=ExecutionConfig(seed=42, num_threads=1),
        digital_simulation_method=DigitalMethod.statevector(matrix_free=True),
    )
    readout = Readout().with_sampling(nshots=1000)
    res_statevector = backend_statevector.execute(DigitalPropagation(circuit=c), readout=readout)
    res_matrix_free = backend_matrix_free.execute(DigitalPropagation(circuit=c), readout=readout)
    assert _counts_similar(res_statevector.get_samples(), res_matrix_free.get_samples(), total_shots=1000, tol=0.1)


@pytest.mark.parametrize("matrix_free", [True, False])
def test_combine_single_qubit_gates(matrix_free):
    nqubits = 3
    c = Circuit.random(
        nqubits=nqubits, ngates=1000, single_qubit_gates=[H, X, Y, Z, RX, RY, RZ, U1, U2, U3], two_qubit_gates=[CNOT]
    )
    backend_combined = QiliSim(
        execution_config=ExecutionConfig(seed=42, num_threads=1),
        digital_simulation_method=DigitalMethod.statevector(matrix_free=matrix_free, combine_single_qubit_gates=True),
    )
    backend_uncombined = QiliSim(
        execution_config=ExecutionConfig(seed=42, num_threads=1),
        digital_simulation_method=DigitalMethod.statevector(matrix_free=matrix_free, combine_single_qubit_gates=False),
    )
    readout = Readout().with_sampling(nshots=1000)
    res_combined = backend_combined.execute(DigitalPropagation(circuit=c), readout=readout)
    res_uncombined = backend_uncombined.execute(DigitalPropagation(circuit=c), readout=readout)
    assert _counts_similar(res_combined.get_samples(), res_uncombined.get_samples(), total_shots=1000, tol=0.1)


@pytest.mark.parametrize("max_fused_qubits", [2, 3, 4, 5])
def test_fuse_gates_matches_unfused(max_fused_qubits):
    # Gate fusion only activates with enough threads (it is a memory-bandwidth vs
    # compute trade), so use num_threads=4 to exercise the fused path. The final
    # statevector must match the unfused result up to numerical noise.
    nqubits = 6
    c = Circuit.random(
        nqubits=nqubits, ngates=400, single_qubit_gates=[H, X, Y, Z, RX, RY, RZ, U1, U2, U3], two_qubit_gates=[CNOT]
    )
    backend_unfused = QiliSim(
        execution_config=ExecutionConfig(seed=42, num_threads=4),
        digital_simulation_method=DigitalMethod.statevector(matrix_free=True, fuse_gates=False),
    )
    backend_fused = QiliSim(
        execution_config=ExecutionConfig(seed=42, num_threads=4),
        digital_simulation_method=DigitalMethod.statevector(
            matrix_free=True, fuse_gates=True, max_fused_qubits=max_fused_qubits
        ),
    )
    readout = Readout().with_state_tomography()
    state_unfused = np.asarray(
        backend_unfused.execute(DigitalPropagation(circuit=c), readout=readout).get_state().dense()
    ).reshape(-1)
    state_fused = np.asarray(
        backend_fused.execute(DigitalPropagation(circuit=c), readout=readout).get_state().dense()
    ).reshape(-1)
    fidelity = np.abs(np.vdot(state_unfused, state_fused)) / (
        np.linalg.norm(state_unfused) * np.linalg.norm(state_fused)
    )
    assert fidelity == pytest.approx(1.0, abs=1e-4)
    assert np.max(np.abs(state_unfused - state_fused)) < 1e-3


def _statevectors_close_up_to_global_phase(a, b, tol=1e-3):
    # Two statevectors describing the same physical state may differ by an overall
    # phase, so compare via the (phase-insensitive) fidelity and then align the
    # global phase before the element-wise check.
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    fidelity = np.abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
    if fidelity != pytest.approx(1.0, abs=1e-4):
        return False
    # Align b onto a using the phase of their largest overlapping component.
    pivot = int(np.argmax(np.abs(a)))
    if np.abs(b[pivot]) > 0:
        phase = (a[pivot] / b[pivot]) / np.abs(a[pivot] / b[pivot])
        b = b * phase
    return bool(np.max(np.abs(a - b)) < tol)


@pytest.mark.parametrize("nqubits_max_fused_qubits", [(4, 2), (6, 3), (7, 4), (8, 5)])
def test_fused_matches_normal_statevector_large_random(nqubits_max_fused_qubits):
    nqubits, max_fused_qubits = nqubits_max_fused_qubits
    # The fused matrix-free path must produce the same statevector as the normal
    # (non-matrix-free) dense path, which applies each gate via its full matrix.
    # This is the path that builds scattered multi-qubit gate matrices, so the test
    # guards the gate-expansion logic shared by fusion and the dense simulator.
    # Fusion only activates with >= 4 threads.
    c = Circuit.random(
        nqubits=nqubits, ngates=500, single_qubit_gates=[H, X, Y, Z, RX, RY, RZ, U1, U2, U3], two_qubit_gates=[CNOT]
    )
    backend_normal = QiliSim(
        execution_config=ExecutionConfig(seed=42, num_threads=4),
        digital_simulation_method=DigitalMethod.statevector(matrix_free=False),
    )
    backend_fused = QiliSim(
        execution_config=ExecutionConfig(seed=42, num_threads=4),
        digital_simulation_method=DigitalMethod.statevector(
            matrix_free=True, fuse_gates=True, max_fused_qubits=max_fused_qubits
        ),
    )
    readout = Readout().with_state_tomography()
    state_normal = backend_normal.execute(DigitalPropagation(circuit=c), readout=readout).get_state().dense()
    state_fused = backend_fused.execute(DigitalPropagation(circuit=c), readout=readout).get_state().dense()
    assert _statevectors_close_up_to_global_phase(state_normal, state_fused)


def test_fused_matches_normal_sampling_large_random():
    # Same comparison as above but for a larger register via sampling (phase
    # insensitive and cheaper than full state tomography at high qubit counts).
    nqubits = 10
    c = Circuit.random(
        nqubits=nqubits, ngates=800, single_qubit_gates=[H, X, Y, Z, RX, RY, RZ, U1, U2, U3], two_qubit_gates=[CNOT]
    )
    backend_normal = QiliSim(
        execution_config=ExecutionConfig(seed=42, num_threads=4),
        digital_simulation_method=DigitalMethod.statevector(matrix_free=False),
    )
    backend_fused = QiliSim(
        execution_config=ExecutionConfig(seed=42, num_threads=4),
        digital_simulation_method=DigitalMethod.statevector(matrix_free=True, fuse_gates=True, max_fused_qubits=4),
    )
    readout = Readout().with_sampling(nshots=2000)
    res_normal = backend_normal.execute(DigitalPropagation(circuit=c), readout=readout)
    res_fused = backend_fused.execute(DigitalPropagation(circuit=c), readout=readout)
    assert _counts_similar(res_normal.get_samples(), res_fused.get_samples(), total_shots=2000, tol=0.1)


def test_fuse_gates_with_mid_circuit_measurement():
    # Fusion must treat measurements as barriers; verify sampling still works.
    circuit = Circuit(nqubits=3)
    circuit.add(H(0))
    circuit.add(CNOT(0, 1))
    circuit.add(M(0))
    circuit.add(H(1))
    circuit.add(CNOT(1, 2))
    circuit.add(M(1))
    circuit.add(M(2))
    backend = QiliSim(
        execution_config=ExecutionConfig(seed=42, num_threads=4),
        digital_simulation_method=DigitalMethod.statevector(matrix_free=True, fuse_gates=True),
    )
    result = backend.execute(DigitalPropagation(circuit=circuit), readout=Readout().with_sampling(nshots=500))
    assert sum(result.get_samples().values()) == 500


def test_matrix_free_time_evolution_versus_normal():
    dt = 0.1
    T = 10
    hamiltonian = pauli_x(0) + pauli_z(0)
    schedule = Schedule(
        dt=dt,
        hamiltonians={"h1": hamiltonian},
        coefficients={"h1": {(0, T): 1}},
    )
    psi0 = (ket(0) - ket(1)).unit()
    readout = Readout().with_expectation(observables=[pauli_y(0)])
    backend_normal = QiliSim(
        execution_config=ExecutionConfig(seed=42, num_threads=1), analog_simulation_method=AnalogMethod.integrator()
    )
    backend_matrix_free = QiliSim(
        execution_config=ExecutionConfig(seed=42, num_threads=1),
        analog_simulation_method=AnalogMethod.integrator(matrix_free=True),
    )
    res_normal = backend_normal.execute(AnalogEvolution(schedule=schedule, initial_state=psi0), readout=readout)
    res_matrix_free = backend_matrix_free.execute(
        AnalogEvolution(schedule=schedule, initial_state=psi0), readout=readout
    )
    assert np.isclose(res_normal.get_expectation_values()[0], res_matrix_free.get_expectation_values()[0], rtol=0.01)


def test_mid_circuit_samples():
    backend = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1))
    c = Circuit(2)
    c.add(X(0))
    c.add(M(0))
    c.add(X(0))
    c.add(M(0))
    result = backend.execute(DigitalPropagation(circuit=c), Readout().with_sampling(nshots=50))
    assert isinstance(result, FunctionalResult)
    samples = result.get_samples()
    assert "0_" in samples
    assert samples["0_"] == 50
    inter = result.get_intermediate_samples()
    assert len(inter) == 1


def test_mid_circuit_measurement_collapse():
    backend = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1, measurement_collapse=True))
    c = Circuit(2)
    c.add(H(0))
    c.add(M(0))
    c.add(H(0))
    c.add(M(0, 1))
    result = backend.execute(DigitalPropagation(circuit=c), Readout().with_sampling(nshots=50))
    assert isinstance(result, FunctionalResult)
    samples = result.get_samples()
    assert "00" in samples
    assert "10" in samples
    assert samples["00"] + samples["10"] == 50


# --- Variational annealing (variational_exponential method) ---


def _make_annealing_schedule():
    """Simple 1-qubit X→Z annealing schedule."""
    T = 10
    steps = 100
    return Schedule(
        dt=T / steps,
        hamiltonians={"h_x": -pauli_x(0), "h_z": pauli_z(0)},
        coefficients={
            "h_x": {(0, T): lambda t: 1 - t / T},
            "h_z": {(0, T): lambda t: t / T},
        },
    )


def _make_many_qubit_annealing_schedule(nqubits):
    """n-qubit X→ZZ annealing schedule."""
    hamiltonians = {"h_x": -sum(pauli_x(i) for i in range(nqubits)), "h_z": sum(pauli_z(i) for i in range(nqubits))}
    T = 10
    steps = 100
    coefficients = {
        "h_x": {(0, T): lambda t: 1 - t / T},
        "h_z": {(0, T): lambda t: t / T},
    }
    return Schedule(dt=T / steps, hamiltonians=hamiltonians, coefficients=coefficients)


@pytest.mark.parametrize(
    "readout",
    [
        Readout().with_expectation(observables=[pauli_z(0)]),
        Readout().with_sampling(nshots=50),
    ],
)
def test_variational_annealing_runs(readout):
    backend = QiliSim(
        analog_simulation_method=AnalogMethod.variational_annealing(order=1, shots=100, warmups=5),
        execution_config=ExecutionConfig(seed=42, num_threads=1),
    )
    result = backend.execute(
        AnalogEvolution(schedule=_make_annealing_schedule(), initial_state=InitialState.UNIFORM),
        readout=readout,
    )
    assert isinstance(result, FunctionalResult)


def test_variational_annealing_expectation_value_bounded():
    backend = QiliSim(
        analog_simulation_method=AnalogMethod.variational_annealing(order=1, shots=200, warmups=10),
        execution_config=ExecutionConfig(seed=42, num_threads=1),
    )
    result = backend.execute(
        AnalogEvolution(schedule=_make_annealing_schedule(), initial_state=InitialState.UNIFORM),
        readout=Readout().with_expectation(observables=[pauli_z(0)]),
    )
    assert isinstance(result, FunctionalResult)
    ev = result.get_expectation_values()[0]
    assert isinstance(ev, float)
    assert -1.00001 <= ev <= 1.00001


def test_variational_annealing_intermediate_results():
    backend = QiliSim(
        analog_simulation_method=AnalogMethod.variational_annealing(order=1, shots=100, warmups=5),
        execution_config=ExecutionConfig(seed=42, num_threads=1),
    )
    schedule = _make_annealing_schedule()
    result = backend.execute(
        AnalogEvolution(schedule=schedule, initial_state=InitialState.UNIFORM, store_intermediate_results=True),
        readout=Readout().with_expectation(observables=[pauli_z(0)]).with_sampling(nshots=50),
    )
    assert isinstance(result, FunctionalResult)
    evs = result.get_intermediate_expectation_values()
    assert len(evs) == len(schedule.tlist)
    assert all(-1.00001 <= step[0].real <= 1.00001 for step in evs)
    # The uniform initial state has <Z> = 0, while the final state is the ground state of Z
    assert abs(evs[0][0].real) < 0.3
    assert evs[-1][0].real < -0.8
    samples = result.get_intermediate_samples()
    assert len(samples) == len(schedule.tlist)
    # The variational method samples its ansatz, so each step uses the configured variational shots
    nshots_per_step = sum(result.get_samples().values())
    assert all(sum(counts.values()) == nshots_per_step for counts in samples)


def test_variational_annealing_wrong_initial_state_raises():
    backend = QiliSim(
        analog_simulation_method=AnalogMethod.variational_annealing(order=1, shots=50, warmups=0),
        execution_config=ExecutionConfig(seed=42, num_threads=1),
    )
    evolution = AnalogEvolution(schedule=_make_annealing_schedule(), initial_state=ket(0))
    readout = Readout().with_expectation(observables=[pauli_z(0)])
    with pytest.raises(ValueError, match="Initial state must be"):
        backend.execute(evolution, readout=readout)


def test_variational_annealing_non_x_first_hamiltonian_raises():
    bad_schedule = Schedule(
        dt=1,
        hamiltonians={"h_z1": pauli_z(0), "h_z2": pauli_z(0)},
        coefficients={"h_z1": {(0, 4): lambda t: 1 - t / 4}, "h_z2": {(0, 4): lambda t: t / 4}},
    )
    backend = QiliSim(
        analog_simulation_method=AnalogMethod.variational_annealing(order=1, shots=50, warmups=0),
        execution_config=ExecutionConfig(seed=42, num_threads=1),
    )
    evolution = AnalogEvolution(schedule=bad_schedule, initial_state=InitialState.UNIFORM)
    readout = Readout().with_expectation(observables=[pauli_z(0)])
    with pytest.raises(ValueError, match="The first Hamiltonian"):
        backend.execute(evolution, readout=readout)


def test_variational_annealing_non_z_final_hamiltonian_raises():
    bad_schedule = Schedule(
        dt=1,
        hamiltonians={"h_x": pauli_x(0), "h_y": pauli_y(0)},
        coefficients={"h_x": {(0, 4): lambda t: 1 - t / 4}, "h_y": {(0, 4): lambda t: t / 4}},
    )
    backend = QiliSim(
        analog_simulation_method=AnalogMethod.variational_annealing(order=1, shots=50, warmups=0),
        execution_config=ExecutionConfig(seed=42, num_threads=1),
    )
    evolution = AnalogEvolution(schedule=bad_schedule, initial_state=InitialState.UNIFORM)
    readout = Readout().with_expectation(observables=[pauli_z(0)])
    with pytest.raises(ValueError, match="The last Hamiltonian"):
        backend.execute(evolution, readout=readout)


def test_variational_annealing_config_validation_raises():
    """Negative warmups should raise a validation error."""

    backend = QiliSim(
        analog_simulation_method=AnalogMethod.variational_annealing(order=1, shots=50, warmups=0),
        execution_config=ExecutionConfig(seed=42, num_threads=1),
    )
    # Override internal solver config to trigger validation failure
    backend._solver_config["variational_warmups"] = -1
    evolution = AnalogEvolution(schedule=_make_annealing_schedule(), initial_state=InitialState.UNIFORM)
    readout = Readout().with_expectation(observables=[pauli_z(0)])
    with pytest.raises(ValueError, match="Warmups cannot be negative"):
        backend.execute(evolution, readout=readout)


def test_variational_annealing_single_qubit_correct():
    backend = QiliSim(
        analog_simulation_method=AnalogMethod.variational_annealing(),
        execution_config=ExecutionConfig(seed=42, num_threads=1),
    )
    result = backend.execute(
        AnalogEvolution(schedule=_make_annealing_schedule(), initial_state=InitialState.UNIFORM),
        readout=Readout().with_expectation(observables=[pauli_z(0)]),
    )
    assert isinstance(result, FunctionalResult)
    ev = result.get_expectation_values()[0]
    assert np.isclose(ev, -1.0, atol=0.2)


def test_variational_annealing_many_qubit_correct():
    nqubits = 5
    backend = QiliSim(
        analog_simulation_method=AnalogMethod.variational_annealing(),
        execution_config=ExecutionConfig(seed=42, num_threads=1),
    )
    observable = sum(pauli_z(i) for i in range(nqubits))
    result = backend.execute(
        AnalogEvolution(schedule=_make_many_qubit_annealing_schedule(nqubits), initial_state=InitialState.UNIFORM),
        readout=Readout().with_expectation(observables=[observable]),
    )
    assert isinstance(result, FunctionalResult)
    ev = result.get_expectation_values()[0]
    assert np.isclose(ev, -nqubits, atol=0.2)


def test_variational_annealing_is_reproducible_with_seed():
    nqubits = 4
    observable = sum(pauli_z(i) for i in range(nqubits))
    functional = AnalogEvolution(
        schedule=_make_many_qubit_annealing_schedule(nqubits), initial_state=InitialState.UNIFORM
    )
    readout = Readout().with_expectation(observables=[observable])

    def run(seed):
        backend = QiliSim(
            analog_simulation_method=AnalogMethod.variational_annealing(shots=20, warmups=1),
            execution_config=ExecutionConfig(seed=seed, num_threads=1),
        )
        return backend.execute(functional, readout).get_expectation_values()[0]

    first = run(7)
    second = run(7)
    assert first == second


def test_matrix_free_complex_gate_on_mixed_state_stays_hermitian():
    """Regression: ``rho -> U rho U†`` on the matrix-free path must use ``U†`` (conjugate
    transpose), not ``U*`` (conjugate).

    A qubit reset turns the state into a *mixed* density matrix, so gate application takes
    the density-matrix (``LeftAndRight``) path. With a complex, non-symmetric single-qubit
    gate (``U2``), the buggy right-multiplication computed ``U rho U*`` instead of ``U rho U†``,
    producing a non-Hermitian state and raising "imaginary expectation value". Real-symmetric
    (X/Z/H) and diagonal (S/T) gates are unaffected, which is why this slipped through.

    This guards the regression three ways: the run must succeed with real expectation values,
    the matrix-free path must agree with the explicit-matrix path, and the tomographed state
    must remain a valid (Hermitian) density matrix.
    """

    def _build() -> QuantumReservoir:
        pre = Circuit(2)
        pre.add(U2(1, phi=ReservoirInput("phi", 0.1), gamma=ReservoirInput("gamma", 0.1)))
        layer = ReservoirLayer(
            evolution_dynamics=Schedule(
                hamiltonians={"h": pauli_z(0) + pauli_z(1) + pauli_z(0) * pauli_z(1) + 0.5 * (pauli_x(0) + pauli_x(1))},
                total_time=1.0,
                dt=0.1,
            ),
            input_encoding=pre,
            qubits_to_reset=[0],
        )
        return QuantumReservoir(
            initial_state=QTensor.uniform(2).to_density_matrix(),
            reservoir_layer=layer,
            input_per_layer=[
                {"U2(1)_phi_0": 0.2, "U2(1)_gamma_1": 0.1},
                {"U2(1)_phi_0": 0.3, "U2(1)_gamma_1": 0.2},
            ],
        )

    readout = (
        Readout()
        .with_expectation(observables=[pauli_z(0), pauli_z(1), pauli_z(0) * pauli_z(1)])
        .with_state_tomography()
    )

    # The buggy matrix-free path raised "imaginary expectation value" here.
    matrix_free = QiliSim(digital_simulation_method=DigitalMethod(matrix_free=True)).execute(_build(), readout)
    explicit = QiliSim(digital_simulation_method=DigitalMethod(matrix_free=False)).execute(_build(), readout)

    mf_values = np.asarray(matrix_free.get_expectation_values())
    explicit_values = np.asarray(explicit.get_expectation_values())

    # Matrix-free must match the explicit-matrix ground truth.
    np.testing.assert_allclose(mf_values, explicit_values, atol=1e-9)

    def _dense(qtensor) -> np.ndarray:
        data = qtensor.data
        return np.asarray(data.todense() if hasattr(data, "todense") else data)

    # The state after reset + complex gate must stay Hermitian and trace-1. The bug produced
    # states off by ~17 from their adjoint; here we require agreement to numerical precision.
    mf_state = _dense(matrix_free.get_state())
    np.testing.assert_allclose(mf_state, mf_state.conj().T, atol=1e-9)
    assert abs(np.trace(mf_state) - 1.0) < 1e-9

    # And it must match the explicit-matrix path's state.
    np.testing.assert_allclose(mf_state, _dense(explicit.get_state()), atol=1e-9)


def test_reservoir_normalize_state_flag():
    """`normalize_state` controls whether the reservoir state is renormalized.

    With the default (`True`) the state is normalized to trace 1 through the digital input
    encoding, the analog evolution, and between passes. With `normalize_state=False` no
    normalization happens anywhere, so a deliberately non-normalized initial state keeps its
    (unitary-preserved) trace throughout.
    """

    def _build() -> QuantumReservoir:
        pre = Circuit(1)
        pre.add(RX(0, theta=ReservoirInput("u", 0.1)))
        layer = ReservoirLayer(
            evolution_dynamics=Schedule(
                hamiltonians={"h": pauli_z(0)},
                total_time=1.0,
                dt=0.1,
            ),
            input_encoding=pre,
        )
        # Raw, deliberately NON-normalized initial density matrix: 3 * |0><0| (trace = 3).
        rho = np.zeros((2, 2), dtype=complex)
        rho[0, 0] = 3.0
        return QuantumReservoir(
            initial_state=QTensor(rho),
            reservoir_layer=layer,
            input_per_layer=[{"u": 0.2}, {"u": 0.3}],
        )

    readout = Readout().with_state_tomography()

    normalized = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1)).execute(_build(), readout)
    raw = QiliSim(execution_config=ExecutionConfig(seed=42, num_threads=1, normalize_state=False)).execute(
        _build(), readout
    )

    assert np.isclose(np.trace(normalized.get_state().dense()), 1.0, atol=1e-6)
    assert np.isclose(np.trace(raw.get_state().dense()), 3.0, atol=1e-6)


@pytest.mark.parametrize("method", [AnalogMethod.direct(), AnalogMethod.arnoldi(), AnalogMethod.integrator()])
def test_reservoir_schedule_hamiltonians_of_differing_qubit_support(method):
    """Regression: a schedule whose Hamiltonian terms touch different qubits produces
    ``to_matrix()`` matrices of *different* dimensions (e.g. ``Z0*Z1`` -> 4x4 while
    ``Z0*Z5`` -> 64x64). The explicit-matrix analog path took its dimension from only the
    first Hamiltonian and then summed the terms, reading out of bounds and segfaulting.

    Each term must be expanded to the full ``nqubits`` space (identity on untouched qubits),
    so the run must succeed and agree with the matrix-free ground truth.
    """
    nqubits = 6

    def _build() -> QuantumReservoir:
        pre = Circuit(nqubits)
        pre.add(RX(0, theta=ReservoirInput("phi", 0.1)))
        layer = ReservoirLayer(
            evolution_dynamics=Schedule(
                hamiltonians={"h1": pauli_z(0) * pauli_z(1), "h2": pauli_z(0) * pauli_z(5) + pauli_x(3)},
                coefficients={"h1": {(0.0, 1.0): 1.0}, "h2": {(0.0, 1.0): 0.5}},
                total_time=2.0,
                dt=0.1,
            ),
            input_encoding=pre,
            qubits_to_reset=[0],
        )
        return QuantumReservoir(
            initial_state=QTensor.uniform(nqubits).to_density_matrix(),
            reservoir_layer=layer,
            input_per_layer=[{"phi": 0.2}, {"phi": 0.3}],
        )

    readout = Readout().with_expectation(observables=[pauli_z(0), pauli_z(3), pauli_z(5)])
    explicit = QiliSim(analog_simulation_method=method).execute(_build(), readout)
    reference = QiliSim(analog_simulation_method=AnalogMethod.integrator(matrix_free=True)).execute(_build(), readout)

    np.testing.assert_allclose(
        np.asarray(explicit.get_expectation_values()),
        np.asarray(reference.get_expectation_values()),
        atol=1e-6,
    )


def _dense_state(qtensor) -> np.ndarray:
    data = qtensor.data
    return np.asarray(data.todense() if hasattr(data, "todense") else data)


@pytest.mark.parametrize("matrix_free", [False, True])
def test_diverging_integrator_raises_instead_of_silent_zeros(matrix_free):
    """Regression (SDK-359): a fixed-step RK4 integrator whose ``||H||*dt`` exceeds the
    stability limit overflows to inf and, when normalizing by the (overflowed) trace, used to
    silently collapse the state to an all-zero (trace-0) matrix — no warning, no error, so the
    user got ``<Z> = 0`` and an invalid state that looked valid.

    The integrator must now surface the divergence by raising ``ValueError`` (see
    ``check_state_diverged``/``check_valid_divisor`` in ``eigen.h``) rather than handing back a
    state that looks valid, and the message must name the tolerance knobs that can fix it.
    """
    # Large coefficients + dt=0.01 put ||H||*dt well above the RK4 stability threshold.
    hamiltonian = 500 * pauli_x(0) + 500 * pauli_z(0)
    schedule = Schedule.constant(hamiltonian, total_time=10, dt=0.01)
    noise_model = NoiseModel()
    noise_model.add(AmplitudeDamping(t1=50), qubits=[0])

    backend = QiliSim(
        execution_config=ExecutionConfig(num_threads=1),
        noise_model=noise_model,
        analog_simulation_method=AnalogMethod.integrator(matrix_free=matrix_free),
    )
    evolution = AnalogEvolution(schedule=schedule, initial_state=ket(0))
    readout = Readout().with_state_tomography().with_expectation(observables=[pauli_z(0)])
    with pytest.raises(ValueError, match="State became invalid during evolution"):
        backend.execute(evolution, readout)


def test_adaptive_integrator_supported_in_reservoir():
    """Regression (SDK-359): ``AnalogMethod.adaptive_integrator()`` (RK45) worked for plain
    analog evolution but the reservoir C++ dispatch omitted ``integrate_rk45_matrix_free``,
    raising ``ValueError: Unknown time evolution method``. It must now run on the reservoir
    path and, being adaptive, produce a stable (finite, trace-1) result.
    """
    nqubits = 2

    def _build() -> QuantumReservoir:
        pre = Circuit(nqubits)
        pre.add(RY(1, theta=ReservoirInput("theta", 0.0)))
        layer = ReservoirLayer(
            evolution_dynamics=Schedule.constant(
                50 * pauli_x(0) + 50 * pauli_z(0) + 50 * pauli_z(0) * pauli_z(1),
                total_time=10,
                dt=0.01,
            ),
            input_encoding=pre,
        )
        return QuantumReservoir(
            initial_state=QTensor.zero(nqubits).unit(),
            reservoir_layer=layer,
            input_per_layer=[{"RY(1)_theta_0": 0.5}, {"RY(1)_theta_0": 0.5}],
        )

    readout = Readout().with_state_tomography().with_expectation(observables=[pauli_z(0), pauli_z(1)])
    # Must not raise "Unknown time evolution method".
    result = QiliSim(analog_simulation_method=AnalogMethod.adaptive_integrator(tol=1e-4)).execute(_build(), readout)

    state = _dense_state(result.get_state())
    assert np.all(np.isfinite(state))
    assert abs(np.trace(state) - 1.0) < 1e-6


# ──────────────────────────────────────────────────────────────────────────────
# MPS backend integration tests
# ──────────────────────────────────────────────────────────────────────────────


def _mps_backend(max_bond_dimension: int = 64, seed: int = 42, **method_kwargs) -> QiliSim:
    return QiliSim(
        digital_simulation_method=DigitalMethod.mps(max_bond_dimension=max_bond_dimension, **method_kwargs),
        execution_config=ExecutionConfig(seed=seed, num_threads=1),
    )


def _entangling_circuit(nqubits: int = 5) -> Circuit:
    """A circuit with enough entanglement that the bond dimension actually grows."""
    rng = random.Random(7)
    circuit = Circuit(nqubits=nqubits)
    for _ in range(3):
        for q in range(nqubits):
            circuit.add(RY(q, theta=rng.uniform(0, 2 * np.pi)))
            circuit.add(RZ(q, phi=rng.uniform(0, 2 * np.pi)))
        for q in range(nqubits - 1):
            circuit.add(CNOT(q, q + 1))
    return circuit


def test_mps_matches_statevector_state_and_expectations():
    """With no bond-dimension pressure the MPS is exact, so it must agree with the statevector."""
    circuit = _entangling_circuit()
    # A long-range CNOT, which the MPS has to route with swaps, and a non-Clifford gate
    circuit.add(CNOT(0, 4))
    circuit.add(T(2))
    observables = [pauli_z(0), pauli_z(0) * pauli_z(3), pauli_x(1) * pauli_z(4)]
    readout = Readout().with_state_tomography().with_expectation(observables=observables)

    mps = _mps_backend().execute(DigitalPropagation(circuit=circuit), readout=readout)
    statevector = QiliSim(
        digital_simulation_method=DigitalMethod.statevector(),
        execution_config=ExecutionConfig(seed=42, num_threads=1),
    ).execute(DigitalPropagation(circuit=circuit), readout=readout)

    assert np.allclose(_dense_state(mps.get_state()), _dense_state(statevector.get_state()), atol=1e-9)
    for got, want in zip(mps.get_expectation_values(), statevector.get_expectation_values(), strict=True):
        assert np.isclose(complex(got), complex(want), atol=1e-9)


def test_mps_ghz_sampling():
    """H + CNOTs give a GHZ state, which an MPS holds at bond dimension two."""
    circuit = Circuit(nqubits=4)
    circuit.add(H(0))
    for q in range(3):
        circuit.add(CNOT(q, q + 1))
    result = _mps_backend().execute(DigitalPropagation(circuit=circuit), readout=Readout().with_sampling(nshots=500))
    samples = result.get_samples()
    assert set(samples.keys()) <= {"0000", "1111"}, f"Unexpected outcomes: {samples}"
    assert samples.get("0000", 0) > 0
    assert samples.get("1111", 0) > 0


def test_mps_sampling_matches_statevector_distribution():
    """Sampling an MPS is exact, so the shot distribution must track the statevector's."""
    circuit = _entangling_circuit(nqubits=4)
    readout = Readout().with_sampling(nshots=8000)
    mps = _mps_backend().execute(DigitalPropagation(circuit=circuit), readout=readout).get_samples()
    statevector = (
        QiliSim(
            digital_simulation_method=DigitalMethod.statevector(),
            execution_config=ExecutionConfig(seed=7, num_threads=1),
        )
        .execute(DigitalPropagation(circuit=circuit), readout=readout)
        .get_samples()
    )
    for outcome in set(mps) | set(statevector):
        assert abs(mps.get(outcome, 0) - statevector.get(outcome, 0)) / 8000 < 0.03, f"outcome {outcome}"


def test_mps_deterministic_circuit_with_measurements():
    """X gates plus measurements give a deterministic outcome on the measured qubits."""
    circuit = Circuit(nqubits=3)
    circuit.add(X(0))
    circuit.add(X(2))
    circuit.add(M(0))
    circuit.add(M(2))
    result = _mps_backend().execute(DigitalPropagation(circuit=circuit), readout=Readout().with_sampling(nshots=50))
    samples = result.get_samples()
    assert list(samples.keys()) == ["1_1"]
    assert samples["1_1"] == 50


def test_mps_initial_states():
    """The MPS backend starts from any of the product InitialStates."""
    backend = _mps_backend()
    readout = Readout().with_state_tomography().to_list()
    for initial_state, expected in (
        (InitialState.ZERO, [1, 0, 0, 0]),
        (InitialState.ONE, [0, 0, 0, 1]),
        (InitialState.UNIFORM, [0.5, 0.5, 0.5, 0.5]),
    ):
        result = backend._execute_digital_propagation(
            DigitalPropagation(circuit=Circuit(nqubits=2), initial_state=initial_state), readout
        )
        assert np.allclose(_dense_state(result.get_state()).ravel(), expected, atol=1e-12)


def test_mps_truncation_degrades_gracefully():
    """A bond dimension of one cannot hold a Bell state, but the run still completes."""
    circuit = Circuit(nqubits=2)
    circuit.add(H(0))
    circuit.add(CNOT(0, 1))
    result = _mps_backend(max_bond_dimension=1).execute(
        DigitalPropagation(circuit=circuit), readout=Readout().with_state_tomography()
    )
    state = _dense_state(result.get_state()).ravel()
    assert np.all(np.isfinite(state))
    # Forced to stay a product state, the best it can do is one of the two branches, and
    # the state is renormalized so it is still a physical state to read out from
    assert np.isclose(np.linalg.norm(state), 1.0, atol=1e-9)
    assert max(abs(state)) > 0.99


def test_mps_rejects_gates_on_more_than_two_qubits():
    """Three-qubit gates need decomposing first, and say so rather than silently misbehaving."""
    circuit = Circuit(nqubits=3)
    circuit.add(Controlled(0, 1, basic_gate=X(2)))
    backend = _mps_backend()
    propagation = DigitalPropagation(circuit=circuit)
    readout = Readout().with_sampling(nshots=10)
    with pytest.raises(ValueError, match="one- and two-qubit gates"):
        backend.execute(propagation, readout=readout)


# ──────────────────────────────────────────────────────────────────────────────
# MPS accuracy against the statevector
# ──────────────────────────────────────────────────────────────────────────────


def _statevector_backend(seed=42):
    """The reference every MPS test is measured against.

    This deliberately pins matrix_free=False rather than taking the default. The matrix-free
    statevector kernel mishandles a SWAP gate whose lower qubit is not 0, so it cannot be trusted
    as a reference here. See test_matrix_free_statevector_swap_gate_is_wrong below.
    """
    return QiliSim(
        execution_config=ExecutionConfig(seed=seed, num_threads=1),
        digital_simulation_method=DigitalMethod.statevector(matrix_free=False),
    )


def _final_state(backend, circuit):
    result = backend.execute(DigitalPropagation(circuit=circuit), Readout().with_state_tomography())
    return result.get_state().dense().flatten()


def _fidelity(left, right):
    return abs(np.vdot(left, right)) ** 2


def _chain_circuit(nqubits, layers, seed):
    """Entangles along the chain, which is the structure an MPS is built to hold."""
    rng = random.Random(seed)
    circuit = Circuit(nqubits=nqubits)
    for qubit in range(nqubits):
        circuit.add(H(qubit))
    for _ in range(layers):
        for qubit in range(nqubits - 1):
            circuit.add(CNOT(qubit, qubit + 1))
            circuit.add(RY(qubit + 1, theta=rng.uniform(0.2, 2.8)))
            circuit.add(RZ(qubit, phi=rng.uniform(0.2, 2.8)))
    return circuit


@pytest.mark.parametrize("nqubits", [1, 2, 3, 5, 8])
def test_mps_matches_statevector_for_chain_circuits(nqubits):
    circuit = _chain_circuit(nqubits, layers=2, seed=nqubits)
    np.testing.assert_allclose(
        _final_state(_mps_backend(), circuit), _final_state(_statevector_backend(), circuit), atol=1e-10
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_mps_matches_statevector_expectation_values(seed):
    circuit = _chain_circuit(nqubits=6, layers=2, seed=seed)
    observables = [
        pauli_z(0),
        pauli_x(3),
        pauli_y(5),
        pauli_z(0) * pauli_z(1),
        pauli_x(2) * pauli_x(4),
        sum(pauli_z(i) * pauli_z(i + 1) for i in range(5)),
    ]
    readout = Readout().with_expectation(observables)
    mps = _mps_backend().execute(DigitalPropagation(circuit=circuit), readout).get_expectation_values()
    exact = _statevector_backend().execute(DigitalPropagation(circuit=circuit), readout).get_expectation_values()
    np.testing.assert_allclose(mps, exact, atol=1e-10)


@pytest.mark.parametrize(
    "gate",
    [
        X(0),
        Y(0),
        Z(0),
        H(0),
        S(0),
        T(0),
        RX(0, theta=0.7),
        RY(0, theta=1.3),
        RZ(0, phi=2.1),
        U1(0, phi=0.5),
        U2(0, phi=0.4, gamma=1.1),
        U3(0, theta=0.9, phi=0.3, gamma=1.7),
    ],
)
def test_mps_single_qubit_gates_match_statevector(gate):
    """A one-qubit gate is applied without moving the orthogonality center when it is unitary, so
    every gate in the basis set has to leave the same state the statevector does."""
    circuit = Circuit(nqubits=3)
    circuit.add(H(0))
    circuit.add(CNOT(0, 1))
    circuit.add(CNOT(1, 2))
    circuit.add(gate)
    np.testing.assert_allclose(
        _final_state(_mps_backend(), circuit), _final_state(_statevector_backend(), circuit), atol=1e-10
    )


@pytest.mark.parametrize(("control", "target"), [(0, 1), (1, 0), (0, 5), (5, 0), (2, 4), (4, 2), (0, 3), (3, 1)])
def test_mps_two_qubit_gates_at_any_distance_and_order(control, target):
    """Non-adjacent pairs are routed with swaps and a reversed pair has to reorder the gate matrix,
    so both directions and several spans need to agree with the statevector."""
    circuit = Circuit(nqubits=6)
    for qubit in range(6):
        circuit.add(H(qubit))
    circuit.add(RZ(target, phi=0.8))
    circuit.add(CNOT(control, target))
    circuit.add(RY(control, theta=1.1))
    circuit.add(CNOT(control, target))
    np.testing.assert_allclose(
        _final_state(_mps_backend(), circuit), _final_state(_statevector_backend(), circuit), atol=1e-10
    )


@pytest.mark.parametrize(("qubit_a", "qubit_b"), [(0, 1), (0, 4), (4, 0), (1, 3)])
def test_mps_swap_gates_match_statevector(qubit_a, qubit_b):
    circuit = _chain_circuit(nqubits=5, layers=1, seed=4)
    circuit.add(SWAP(qubit_a, qubit_b))
    np.testing.assert_allclose(
        _final_state(_mps_backend(), circuit), _final_state(_statevector_backend(), circuit), atol=1e-10
    )


@pytest.mark.parametrize("nqubits", [2, 4, 7])
def test_mps_ghz_state_is_exact(nqubits):
    """A GHZ state needs only a bond of 2, so the MPS holds it exactly whatever the cap."""
    circuit = Circuit(nqubits=nqubits)
    circuit.add(H(0))
    for qubit in range(nqubits - 1):
        circuit.add(CNOT(qubit, qubit + 1))
    state = _final_state(_mps_backend(max_bond_dimension=2), circuit)
    expected = np.zeros(2**nqubits, dtype=complex)
    expected[0] = expected[-1] = 1 / np.sqrt(2)
    np.testing.assert_allclose(state, expected, atol=1e-12)


def test_mps_product_circuit_is_exact_at_bond_dimension_one():
    """A circuit that never entangles stays a product state, so a bond of 1 loses nothing."""
    circuit = Circuit(nqubits=6)
    for qubit in range(6):
        circuit.add(H(qubit))
        circuit.add(RZ(qubit, phi=0.3 * (qubit + 1)))
        circuit.add(RX(qubit, theta=0.2 * (qubit + 1)))
    np.testing.assert_allclose(
        _final_state(_mps_backend(max_bond_dimension=1), circuit),
        _final_state(_statevector_backend(), circuit),
        atol=1e-10,
    )


def test_mps_fidelity_improves_with_bond_dimension():
    """Truncation is the only approximation in the method, so raising the cap must never make the
    state worse, and a large enough cap has to reproduce the statevector exactly."""
    circuit = _chain_circuit(nqubits=8, layers=3, seed=7)
    exact = _final_state(_statevector_backend(), circuit)
    fidelities = [
        _fidelity(exact, _final_state(_mps_backend(max_bond_dimension=chi), circuit)) for chi in [1, 2, 4, 8, 16]
    ]
    for lower, higher in itertools.pairwise(fidelities):
        assert higher >= lower - 1e-12
    assert fidelities[0] < 0.9
    np.testing.assert_allclose(fidelities[-1], 1.0, atol=1e-10)


@pytest.mark.parametrize("max_bond_dimension", [1, 2, 3, 5])
def test_mps_state_stays_normalized_under_truncation(max_bond_dimension):
    """Truncation throws weight away, so the state has to be renormalized or every expectation
    value drifts towards zero as the cap is tightened."""
    circuit = _chain_circuit(nqubits=7, layers=3, seed=13)
    state = _final_state(_mps_backend(max_bond_dimension=max_bond_dimension), circuit)
    np.testing.assert_allclose(np.linalg.norm(state), 1.0, atol=1e-10)


def test_mps_truncation_cutoff_alone_keeps_the_state_exact():
    """A cutoff far below the weight actually present must not discard anything."""
    circuit = _chain_circuit(nqubits=6, layers=2, seed=5)
    np.testing.assert_allclose(
        _final_state(_mps_backend(max_bond_dimension=64, truncation_cutoff=1e-14), circuit),
        _final_state(_statevector_backend(), circuit),
        atol=1e-10,
    )


@pytest.mark.parametrize("fuse_gates", [True, False])
@pytest.mark.parametrize("combine_single_qubit_gates", [True, False])
def test_mps_circuit_optimizations_do_not_change_the_result(fuse_gates, combine_single_qubit_gates):
    """Fusing pairs and combining single-qubit runs rewrite the gate list before it reaches the MPS,
    so every combination has to land on the same state."""
    circuit = _chain_circuit(nqubits=6, layers=2, seed=17)
    circuit.add(CNOT(0, 5))
    circuit.add(RZ(5, phi=0.9))
    circuit.add(CNOT(0, 5))
    state = _final_state(
        _mps_backend(fuse_gates=fuse_gates, combine_single_qubit_gates=combine_single_qubit_gates), circuit
    )
    np.testing.assert_allclose(state, _final_state(_statevector_backend(), circuit), atol=1e-10)


def test_mps_trotterized_schedule_matches_statevector():
    """The workload the MPS method exists for: a Trotterized anneal, whose wrap-around coupling
    forces the longest swap route in the chain."""
    nqubits, total_time, steps = 6, 4.0, 20
    h_x = -sum(pauli_x(i) for i in range(nqubits))
    h_z = sum(pauli_z(i) * pauli_z((i + 1) % nqubits) for i in range(nqubits))
    circuit = TrotterizedSchedule(Schedule.linear(h_x, h_z, total_time, total_time / steps))
    initial = Circuit(circuit.nqubits)
    for qubit in range(circuit.nqubits):
        initial.add(H(qubit))
    circuit.prepend(initial)
    readout = Readout().with_expectation([h_z])
    mps = _mps_backend().execute(DigitalPropagation(circuit=circuit), readout).get_expectation_values()
    exact = _statevector_backend().execute(DigitalPropagation(circuit=circuit), readout).get_expectation_values()
    np.testing.assert_allclose(mps, exact, atol=1e-8)


def test_mps_state_tomography_matches_statevector():
    circuit = _chain_circuit(nqubits=4, layers=2, seed=21)
    mps = _mps_backend().execute(DigitalPropagation(circuit=circuit), Readout().with_state_tomography()).get_state()
    exact = (
        _statevector_backend()
        .execute(DigitalPropagation(circuit=circuit), Readout().with_state_tomography())
        .get_state()
    )
    assert mps.shape == exact.shape
    np.testing.assert_allclose(mps.dense(), exact.dense(), atol=1e-10)


def test_mps_rejects_a_density_matrix_initial_state():
    """An MPS holds a pure state, so a mixed one has to be turned away rather than silently
    collapsed to something else."""
    circuit = Circuit(nqubits=2)
    circuit.add(H(0))
    backend = _mps_backend()
    propagation = DigitalPropagation(circuit=circuit, initial_state=ket(0, 0).to_density_matrix())
    readout = [SamplingReadout(nshots=8)]
    with pytest.raises(ValueError, match="MPS backend"):
        backend._execute_digital_propagation(propagation, readout=readout)


@pytest.mark.parametrize(("qubit_a", "qubit_b"), [(1, 2), (2, 3), (1, 3)])
def test_matrix_free_statevector_swap_gate(qubit_a, qubit_b):
    """Found by cross-checking the MPS method against the statevector one.

    SWAP(a, b) with a > 0 used to be silently skipped by the matrix-free kernel, so check it agrees
    with the explicit-matrix statevector.
    """
    circuit = Circuit(nqubits=4)
    circuit.add(X(qubit_a))
    circuit.add(SWAP(qubit_a, qubit_b))
    matrix_free = QiliSim(
        execution_config=ExecutionConfig(seed=42, num_threads=1),
        digital_simulation_method=DigitalMethod.statevector(matrix_free=True),
    )
    np.testing.assert_allclose(
        _final_state(matrix_free, circuit), _final_state(_statevector_backend(), circuit), atol=1e-10
    )


def test_mps_reports_mid_circuit_measurements():
    """A mid-circuit measurement is read out without collapsing the state, as the statevector does by default."""
    circuit = Circuit(nqubits=2)
    circuit.add(H(0))
    circuit.add(M(0))
    circuit.add(CNOT(0, 1))
    circuit.add(M(0, 1))
    readout = Readout().with_sampling(nshots=2000).with_expectation([pauli_z(0), pauli_x(0)])
    mps = _mps_backend().execute(DigitalPropagation(circuit=circuit), readout)
    exact = _statevector_backend().execute(DigitalPropagation(circuit=circuit), readout)
    assert len(mps.intermediate_results) == len(exact.intermediate_results) == 1
    np.testing.assert_allclose(
        mps.intermediate_results[0].get_expectation_values(),
        exact.intermediate_results[0].get_expectation_values(),
        atol=1e-10,
    )
    assert set(mps.intermediate_results[0].get_samples()) == set(exact.intermediate_results[0].get_samples())
    assert set(mps.get_samples()) == {"00", "11"}


def test_mps_ignores_measurement_collapse():
    """Collapsing after a mid-circuit measurement leaves a mixed state, which an MPS cannot hold, so it is
    ignored and the run matches the uncollapsed one."""
    circuit = Circuit(nqubits=1)
    circuit.add(H(0))
    circuit.add(M(0))
    circuit.add(H(0))
    circuit.add(M(0))
    readout = Readout().with_sampling(nshots=10)
    collapsing = QiliSim(
        digital_simulation_method=DigitalMethod.mps(),
        execution_config=ExecutionConfig(seed=42, num_threads=1, measurement_collapse=True),
    )
    result = collapsing.execute(DigitalPropagation(circuit=circuit), readout)
    assert len(result.intermediate_results) == 1
    assert result.get_samples() == {"0": 10}


def test_mps_ghz_beyond_statevector_size():
    """A 50 qubit GHZ state needs a 2^50 statevector but only bond dimension 2 as an MPS."""
    nqubits = 50
    circuit = Circuit(nqubits=nqubits)
    circuit.add(H(0))
    for qubit in range(nqubits - 1):
        circuit.add(CNOT(qubit, qubit + 1))
    readout = Readout().with_sampling(nshots=200).with_expectation([pauli_z(0) * pauli_z(nqubits - 1), pauli_z(0)])
    result = QiliSim(digital_simulation_method=DigitalMethod.mps()).execute(
        DigitalPropagation(circuit=circuit), readout
    )
    samples = result.get_samples()
    assert set(samples) == {"0" * nqubits, "1" * nqubits}
    np.testing.assert_allclose(result.get_expectation_values(), [1.0, 0.0], atol=1e-10)


def test_mps_rejects_kraus_noise_but_applies_readout_error():
    """Kraus noise would make the state mixed, so it is refused, while readout error happens after sampling."""
    circuit = Circuit(nqubits=1)
    circuit.add(X(0))
    readout = Readout().with_sampling(nshots=50)
    bit_flip = NoiseModel()
    bit_flip.add(BitFlip(probability=0.1), qubits=[0])
    damped = QiliSim(digital_simulation_method=DigitalMethod.mps(), noise_model=bit_flip)
    propagation = DigitalPropagation(circuit=circuit)
    with pytest.raises(ValueError, match="Kraus or Lindblad"):
        damped.execute(propagation, readout)

    flip = NoiseModel()
    flip.add(ReadoutAssignment(p01=0.0, p10=1.0), qubits=[0])
    flipped = QiliSim(digital_simulation_method=DigitalMethod.mps(), noise_model=flip)
    assert flipped.execute(propagation, readout).get_samples() == {"0": 50}


def test_mps_reservoir_is_rejected_before_any_layer_runs():
    """A reservoir carries a density matrix between layers, which an MPS cannot hold."""
    encoding = Circuit(1)
    encoding.add(RX(0, theta=ReservoirInput("u", 0.1)))
    layer = ReservoirLayer(
        evolution_dynamics=Schedule(hamiltonians={"h": pauli_z(0)}, total_time=1.0, dt=0.1),
        input_encoding=encoding,
    )
    reservoir = QuantumReservoir(initial_state=ket(0), reservoir_layer=layer, input_per_layer=[{"u": 0.2}])
    backend = QiliSim(digital_simulation_method=DigitalMethod.mps())
    readout = Readout().with_state_tomography()
    with pytest.raises(ValueError, match="reservoirs"):
        backend.execute(reservoir, readout)


# ──────────────────────────────────────────────────────────────────────────────
# Belief propagation backend integration tests
# ──────────────────────────────────────────────────────────────────────────────


def _bp_backend(max_bond_dimension: int = 64, seed: int = 42, **method_kwargs) -> QiliSim:
    return QiliSim(
        digital_simulation_method=DigitalMethod.bp(max_bond_dimension=max_bond_dimension, **method_kwargs),
        execution_config=ExecutionConfig(seed=seed, num_threads=1),
    )


def _graph_circuit(nqubits, edges, layers, seed):
    """Random rotations on every qubit, then a CNOT and a ZZ-type rotation across every edge, repeated."""
    rng = random.Random(seed)
    circuit = Circuit(nqubits=nqubits)
    for _ in range(layers):
        for qubit in range(nqubits):
            circuit.add(RY(qubit, theta=rng.uniform(0.2, 2.8)))
            circuit.add(RZ(qubit, phi=rng.uniform(0.2, 2.8)))
        for a, b in edges:
            circuit.add(CNOT(a, b))
            circuit.add(RZ(b, phi=rng.uniform(0.2, 2.8)))
    return circuit


def _expectations(backend, circuit, observables):
    readout = Readout().with_expectation(observables)
    return np.real(backend.execute(DigitalPropagation(circuit=circuit), readout).get_expectation_values())


_TREES = {
    "chain": (5, [(0, 1), (1, 2), (2, 3), (3, 4)]),
    "star": (5, [(0, 1), (0, 2), (0, 3), (0, 4)]),
    "branched": (7, [(0, 1), (1, 2), (1, 3), (3, 4), (3, 5), (5, 6)]),
    "reversed_pairs": (5, [(1, 0), (2, 1), (4, 2), (3, 4)]),
}

_LOOPY_GRAPHS = {
    "triangle": (3, [(0, 1), (1, 2), (2, 0)]),
    "ring": (6, [(i, (i + 1) % 6) for i in range(6)]),
    "complete": (4, [(a, b) for a in range(4) for b in range(a + 1, 4)]),
    "lattice": (6, [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]),
}


@pytest.mark.parametrize("name", sorted(_TREES))
def test_bp_matches_statevector_state_on_trees(name):
    nqubits, edges = _TREES[name]
    circuit = _graph_circuit(nqubits, edges, layers=2, seed=len(name))
    np.testing.assert_allclose(
        _fidelity(_final_state(_bp_backend(), circuit), _final_state(_statevector_backend(), circuit)), 1.0, atol=1e-10
    )


@pytest.mark.parametrize("name", sorted(_LOOPY_GRAPHS))
def test_bp_state_is_exact_on_loopy_graphs_without_truncation(name):
    """Gauging only changes the basis of each bond, so without truncation the state is exact even on loops."""
    nqubits, edges = _LOOPY_GRAPHS[name]
    circuit = _graph_circuit(nqubits, edges, layers=2, seed=len(name))
    np.testing.assert_allclose(
        _fidelity(_final_state(_bp_backend(), circuit), _final_state(_statevector_backend(), circuit)), 1.0, atol=1e-9
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("name", sorted(_TREES))
def test_bp_expectation_values_are_exact_on_trees(name, seed):
    """Belief propagation is exact on a tree, for terms on one qubit, on an edge, and on qubits only joined by a path."""
    nqubits, edges = _TREES[name]
    circuit = _graph_circuit(nqubits, edges, layers=2, seed=seed)
    observables = [
        pauli_z(0),
        pauli_x(nqubits - 1),
        pauli_y(1),
        pauli_z(edges[0][0]) * pauli_z(edges[0][1]),
        pauli_x(0) * pauli_y(nqubits - 1),
        pauli_z(1) * pauli_x(2) * pauli_z(nqubits - 1),
        sum(pauli_z(a) * pauli_z(b) for a, b in edges) + 0.5 * sum(pauli_x(q) for q in range(nqubits)),
    ]
    np.testing.assert_allclose(
        _expectations(_bp_backend(), circuit, observables),
        _expectations(_statevector_backend(), circuit, observables),
        atol=1e-10,
    )


@pytest.mark.parametrize(("nqubits", "layers"), [(6, 1), (8, 1), (8, 2), (10, 2)])
def test_bp_qaoa_on_a_ring_is_exact_when_the_ring_is_longer_than_the_light_cone(nqubits, layers):
    """Each term of a depth-p QAOA only sees the qubits within distance p, so on a ring longer than that the
    correlations around the loop vanish and belief propagation is exact despite the loop."""
    edges = [(q, (q + 1) % nqubits) for q in range(nqubits)]
    rng = random.Random(nqubits * layers)
    circuit = Circuit(nqubits=nqubits)
    for qubit in range(nqubits):
        circuit.add(H(qubit))
    for _ in range(layers):
        gamma, beta = rng.uniform(0.2, 0.6), rng.uniform(0.2, 0.6)
        for a, b in edges:
            circuit.add(CNOT(a, b))
            circuit.add(RZ(b, phi=2 * gamma))
            circuit.add(CNOT(a, b))
        for qubit in range(nqubits):
            circuit.add(RX(qubit, theta=2 * beta))
    observables = [pauli_z(a) * pauli_z(b) for a, b in edges] + [pauli_x(0), pauli_y(1)]
    np.testing.assert_allclose(
        _expectations(_bp_backend(max_bond_dimension=16), circuit, observables),
        _expectations(_statevector_backend(), circuit, observables),
        atol=1e-10,
    )


def test_bp_is_close_on_a_weakly_entangled_lattice():
    """On a lattice with short loops belief propagation is an approximation, but a short quench stays close."""
    nqubits, edges = _LOOPY_GRAPHS["lattice"]
    circuit = Circuit(nqubits=nqubits)
    for _ in range(5):
        for a, b in edges:
            circuit.add(CNOT(a, b))
            circuit.add(RZ(b, phi=0.2))
            circuit.add(CNOT(a, b))
        for qubit in range(nqubits):
            circuit.add(RX(qubit, theta=0.2))
    observables = [pauli_z(q) for q in range(nqubits)] + [pauli_z(a) * pauli_z(b) for a, b in edges]
    np.testing.assert_allclose(
        _expectations(_bp_backend(max_bond_dimension=8), circuit, observables),
        _expectations(_statevector_backend(), circuit, observables),
        atol=1e-4,
    )


@pytest.mark.parametrize(
    "gate",
    [
        X(1),
        Y(1),
        Z(1),
        H(1),
        S(1),
        T(1),
        RX(1, theta=0.7),
        RY(1, theta=1.3),
        RZ(1, phi=2.1),
        U1(1, phi=0.5),
        U2(1, phi=0.4, gamma=1.1),
        U3(1, theta=0.9, phi=0.3, gamma=1.7),
    ],
)
def test_bp_single_qubit_gates_match_statevector(gate):
    circuit = _graph_circuit(3, [(0, 1), (1, 2)], layers=1, seed=3)
    circuit.add(gate)
    np.testing.assert_allclose(
        _fidelity(_final_state(_bp_backend(), circuit), _final_state(_statevector_backend(), circuit)), 1.0, atol=1e-10
    )


@pytest.mark.parametrize(("qubit_a", "qubit_b"), [(0, 1), (1, 0), (0, 4), (4, 0), (2, 4), (4, 2)])
@pytest.mark.parametrize("kind", ["cnot", "swap", "controlled_ry"])
def test_bp_two_qubit_gates_on_any_pair_and_order(qubit_a, qubit_b, kind):
    """Any pair gets its own bond, and the gate matrix has to be oriented whichever qubit comes first."""
    circuit = Circuit(nqubits=5)
    for qubit in range(5):
        circuit.add(H(qubit))
        circuit.add(RZ(qubit, phi=0.3 * (qubit + 1)))
    gate = {
        "cnot": CNOT(qubit_a, qubit_b),
        "swap": SWAP(qubit_a, qubit_b),
        "controlled_ry": Controlled(qubit_a, basic_gate=RY(qubit_b, theta=0.9)),
    }[kind]
    circuit.add(gate)
    circuit.add(RY(qubit_a, theta=1.1))
    circuit.add(gate)
    np.testing.assert_allclose(
        _fidelity(_final_state(_bp_backend(), circuit), _final_state(_statevector_backend(), circuit)), 1.0, atol=1e-10
    )


@pytest.mark.parametrize("nqubits", [2, 4, 7])
def test_bp_ghz_state_from_a_star_is_exact_at_bond_dimension_two(nqubits):
    circuit = Circuit(nqubits=nqubits)
    circuit.add(H(0))
    for qubit in range(1, nqubits):
        circuit.add(CNOT(0, qubit))
    state = _final_state(_bp_backend(max_bond_dimension=2), circuit)
    expected = np.zeros(2**nqubits, dtype=complex)
    expected[0] = expected[-1] = 1 / np.sqrt(2)
    np.testing.assert_allclose(state, expected, atol=1e-12)


def test_bp_ghz_beyond_statevector_size():
    """A 60 qubit GHZ state is a tree of bond dimension two, far beyond what a statevector could hold."""
    nqubits = 60
    circuit = Circuit(nqubits=nqubits)
    circuit.add(H(0))
    for qubit in range(nqubits - 1):
        circuit.add(CNOT(qubit, qubit + 1))
    observables = [pauli_z(0) * pauli_z(nqubits - 1), pauli_z(0), pauli_x(0)]
    np.testing.assert_allclose(
        _expectations(_bp_backend(max_bond_dimension=2), circuit, observables), [1.0, 0.0, 0.0], atol=1e-10
    )


def test_bp_product_circuit_is_exact_at_bond_dimension_one():
    circuit = Circuit(nqubits=5)
    for qubit in range(5):
        circuit.add(H(qubit))
        circuit.add(RZ(qubit, phi=0.3 * (qubit + 1)))
        circuit.add(RX(qubit, theta=0.2 * (qubit + 1)))
    np.testing.assert_allclose(
        _final_state(_bp_backend(max_bond_dimension=1), circuit),
        _final_state(_statevector_backend(), circuit),
        atol=1e-10,
    )


def test_bp_fidelity_improves_with_bond_dimension_on_a_tree():
    """On a tree truncation is the only approximation, so raising the cap never hurts and eventually is exact."""
    nqubits, edges = _TREES["branched"]
    circuit = _graph_circuit(nqubits, edges, layers=3, seed=7)
    exact = _final_state(_statevector_backend(), circuit)
    fidelities = [
        _fidelity(exact, _final_state(_bp_backend(max_bond_dimension=chi), circuit)) for chi in [1, 2, 4, 8, 16]
    ]
    for lower, higher in itertools.pairwise(fidelities):
        assert higher >= lower - 1e-10
    assert fidelities[0] < 0.9
    np.testing.assert_allclose(fidelities[-1], 1.0, atol=1e-10)


@pytest.mark.parametrize("max_bond_dimension", [1, 2, 3])
def test_bp_state_stays_normalized_under_truncation(max_bond_dimension):
    nqubits, edges = _LOOPY_GRAPHS["ring"]
    circuit = _graph_circuit(nqubits, edges, layers=3, seed=13)
    state = _final_state(_bp_backend(max_bond_dimension=max_bond_dimension), circuit)
    np.testing.assert_allclose(np.linalg.norm(state), 1.0, atol=1e-10)


@pytest.mark.parametrize("fuse_gates", [True, False])
@pytest.mark.parametrize("combine_single_qubit_gates", [True, False])
def test_bp_circuit_optimizations_do_not_change_the_result(fuse_gates, combine_single_qubit_gates):
    nqubits, edges = _TREES["branched"]
    circuit = _graph_circuit(nqubits, edges, layers=2, seed=17)
    backend = _bp_backend(fuse_gates=fuse_gates, combine_single_qubit_gates=combine_single_qubit_gates)
    np.testing.assert_allclose(
        _fidelity(_final_state(backend, circuit), _final_state(_statevector_backend(), circuit)), 1.0, atol=1e-10
    )


@pytest.mark.parametrize("tolerance", [1e-4, 1e-12])
@pytest.mark.parametrize("max_iterations", [1, 100])
def test_bp_message_settings_leave_tree_results_exact(tolerance, max_iterations):
    """The messages on a tree are refreshed after every layer, so even a loose or short run stays exact."""
    nqubits, edges = _TREES["chain"]
    circuit = _graph_circuit(nqubits, edges, layers=2, seed=19)
    observables = [pauli_z(0) * pauli_z(4), pauli_x(2)]
    backend = _bp_backend(tolerance=tolerance, max_iterations=max_iterations)
    np.testing.assert_allclose(
        _expectations(backend, circuit, observables),
        _expectations(_statevector_backend(), circuit, observables),
        atol=1e-10,
    )


def test_bp_trotterized_schedule_matches_statevector_on_a_chain():
    nqubits, total_time, steps = 6, 2.0, 10
    h_x = -sum(pauli_x(i) for i in range(nqubits))
    h_z = sum(pauli_z(i) * pauli_z(i + 1) for i in range(nqubits - 1))
    circuit = TrotterizedSchedule(Schedule.linear(h_x, h_z, total_time, total_time / steps))
    initial = Circuit(circuit.nqubits)
    for qubit in range(circuit.nqubits):
        initial.add(H(qubit))
    circuit.prepend(initial)
    np.testing.assert_allclose(
        _expectations(_bp_backend(), circuit, [h_z, h_x]),
        _expectations(_statevector_backend(), circuit, [h_z, h_x]),
        atol=1e-8,
    )


@pytest.mark.parametrize(
    ("initial_state", "expected"),
    [(InitialState.ZERO, [1.0, 0.0]), (InitialState.ONE, [-1.0, 0.0]), (InitialState.UNIFORM, [0.0, 1.0])],
)
def test_bp_initial_states(initial_state, expected):
    circuit = Circuit(nqubits=3)
    circuit.add(CNOT(0, 1))
    circuit.add(CNOT(0, 1))
    readout = Readout().with_expectation([pauli_z(2), pauli_x(2)])
    result = _bp_backend().execute(DigitalPropagation(circuit=circuit, initial_state=initial_state), readout)
    np.testing.assert_allclose(np.real(result.get_expectation_values()), expected, atol=1e-12)


def test_bp_reports_mid_circuit_measurements():
    circuit = Circuit(nqubits=2)
    circuit.add(X(0))
    circuit.add(M(0))
    circuit.add(CNOT(0, 1))
    circuit.add(M(1))
    readout = Readout().with_expectation([pauli_z(0), pauli_z(1)])
    result = _bp_backend().execute(DigitalPropagation(circuit=circuit), readout)
    assert len(result.intermediate_results) == 1
    np.testing.assert_allclose(
        np.real(result.intermediate_results[0].get_expectation_values()), [-1.0, 1.0], atol=1e-12
    )
    np.testing.assert_allclose(np.real(result.get_expectation_values()), [-1.0, -1.0], atol=1e-12)


def test_bp_state_tomography_matches_statevector():
    nqubits, edges = _LOOPY_GRAPHS["complete"]
    circuit = _graph_circuit(nqubits, edges, layers=1, seed=21)
    bp = _bp_backend().execute(DigitalPropagation(circuit=circuit), Readout().with_state_tomography()).get_state()
    exact = (
        _statevector_backend()
        .execute(DigitalPropagation(circuit=circuit), Readout().with_state_tomography())
        .get_state()
    )
    assert bp.shape == exact.shape
    np.testing.assert_allclose(_fidelity(bp.dense().flatten(), exact.dense().flatten()), 1.0, atol=1e-10)


def test_bp_sampling_matches_statevector():
    """Sampling draws from the exactly contracted statevector, so a loopy circuit samples the same distribution."""
    nqubits, edges = _LOOPY_GRAPHS["complete"]
    circuit = _graph_circuit(nqubits, edges, layers=1, seed=21)
    propagation = DigitalPropagation(circuit=circuit)
    readout = Readout().with_sampling(nshots=20000)
    exact = _statevector_backend().execute(propagation, Readout().with_state_tomography()).get_state()
    samples = _bp_backend().execute(propagation, readout).get_samples()
    assert sum(samples.values()) == 20000
    probabilities = np.abs(exact.dense().flatten()) ** 2
    for index, probability in enumerate(probabilities):
        assert samples.get(format(index, f"0{nqubits}b"), 0) / 20000 == pytest.approx(probability, abs=0.02)


def test_bp_sampling_applies_readout_error():
    circuit = Circuit(nqubits=2)
    circuit.add(X(0))
    noise_model = NoiseModel()
    noise_model.add(ReadoutAssignment(p01=1.0, p10=0.0), qubits=[1])
    backend = QiliSim(
        digital_simulation_method=DigitalMethod.bp(),
        noise_model=noise_model,
        execution_config=ExecutionConfig(seed=42, num_threads=1),
    )
    samples = backend.execute(DigitalPropagation(circuit=circuit), Readout().with_sampling(nshots=10)).get_samples()
    assert samples == {"11": 10}


def test_bp_rejects_sampling_too_many_qubits_before_simulating():
    """Sampling materializes the statevector, so it shares the state tomography qubit limit, and the readout is checked before the gate BP cannot apply is reached."""
    circuit = Circuit(nqubits=25)
    circuit.add(Controlled(0, 1, basic_gate=X(2)))
    backend = _bp_backend()
    propagation = DigitalPropagation(circuit=circuit)
    readout = Readout().with_sampling(nshots=10)
    with pytest.raises(ValueError, match="Sampling would materialize"):
        backend.execute(propagation, readout)


@pytest.mark.parametrize("method", [DigitalMethod.mps(), DigitalMethod.bp()])
def test_tensor_network_expectation_with_shots_is_sampled_and_seeded(method):
    """A finite nshots draws shot noise around the exact value, reproducibly for a given seed. An odd nshots can never average <X> to its exact zero."""
    circuit = Circuit(nqubits=2)
    circuit.add(H(0))
    circuit.add(CNOT(0, 1))
    readout = Readout().with_expectation(observables=[pauli_x(0), pauli_z(0) * pauli_z(1)], nshots=51)
    propagation = DigitalPropagation(circuit=circuit)
    results = [
        QiliSim(digital_simulation_method=method, execution_config=ExecutionConfig(seed=seed, num_threads=1))
        .execute(propagation, readout)
        .get_expectation_values()
        for seed in (3, 3, 4)
    ]
    assert results[0] == results[1]
    assert results[0] != results[2]
    assert results[0][0] != 0.0
    assert round(51 * (results[0][0] + 1) / 2) == pytest.approx(51 * (results[0][0] + 1) / 2)
    assert results[0][1] == pytest.approx(1.0)


def test_bp_rejects_gates_on_more_than_two_qubits():
    circuit = Circuit(nqubits=3)
    circuit.add(Controlled(0, 1, basic_gate=X(2)))
    backend = _bp_backend()
    propagation = DigitalPropagation(circuit=circuit)
    readout = Readout().with_expectation([pauli_z(2)])
    with pytest.raises(ValueError, match="one- and two-qubit"):
        backend.execute(propagation, readout)


def test_bp_rejects_a_density_matrix_initial_state():
    circuit = Circuit(nqubits=2)
    circuit.add(H(0))
    backend = _bp_backend()
    propagation = DigitalPropagation(circuit=circuit, initial_state=ket(0, 0).to_density_matrix())
    readout = Readout().with_expectation([pauli_z(0)])
    with pytest.raises(ValueError, match="BP backend"):
        backend.execute(propagation, readout)


def test_bp_rejects_kraus_noise():
    circuit = Circuit(nqubits=1)
    circuit.add(X(0))
    bit_flip = NoiseModel()
    bit_flip.add(BitFlip(probability=0.1), qubits=[0])
    backend = QiliSim(digital_simulation_method=DigitalMethod.bp(), noise_model=bit_flip)
    propagation = DigitalPropagation(circuit=circuit)
    readout = Readout().with_expectation([pauli_z(0)])
    with pytest.raises(ValueError, match="Kraus or Lindblad"):
        backend.execute(propagation, readout)


def test_bp_reservoir_is_rejected():
    encoding = Circuit(1)
    encoding.add(RX(0, theta=ReservoirInput("u", 0.1)))
    layer = ReservoirLayer(
        evolution_dynamics=Schedule(hamiltonians={"h": pauli_z(0)}, total_time=1.0, dt=0.1),
        input_encoding=encoding,
    )
    reservoir = QuantumReservoir(initial_state=ket(0), reservoir_layer=layer, input_per_layer=[{"u": 0.2}])
    backend = QiliSim(digital_simulation_method=DigitalMethod.bp())
    readout = Readout().with_state_tomography()
    with pytest.raises(ValueError, match="reservoirs"):
        backend.execute(reservoir, readout)


# ──────────────────────────────────────────────────────────────────────────────
# Stabilizer backend integration tests
# ──────────────────────────────────────────────────────────────────────────────


def _stabilizer_backend(max_states: int = 1000, seed: int = 42) -> QiliSim:
    return QiliSim(
        digital_simulation_method=DigitalMethod.stabilizer(max_states=max_states),
        execution_config=ExecutionConfig(seed=seed, num_threads=1),
    )


def test_stabilizer_clifford_only_bell_state():
    """H + CNOT (both Clifford) produces a Bell state: only 00 and 11 outcomes."""
    backend = _stabilizer_backend()
    circuit = Circuit(nqubits=2)
    circuit.add(H(0))
    circuit.add(CNOT(0, 1))
    readout = Readout().with_sampling(nshots=200)
    result = backend.execute(DigitalPropagation(circuit=circuit), readout=readout)
    samples = result.get_samples()
    assert set(samples.keys()) <= {"00", "11"}, f"Unexpected outcomes: {samples}"
    assert samples.get("00", 0) > 0
    assert samples.get("11", 0) > 0


def test_stabilizer_deterministic_circuit():
    """Pure computational-basis circuit (X gates) gives a deterministic outcome."""
    backend = _stabilizer_backend()
    circuit = Circuit(nqubits=3)
    circuit.add(X(0))
    circuit.add(X(2))
    readout = Readout().with_sampling(nshots=50)
    result = backend.execute(DigitalPropagation(circuit=circuit), readout=readout)
    samples = result.get_samples()
    assert list(samples.keys()) == ["101"]
    assert samples["101"] == 50


def test_stabilizer_expectation_values_are_floats():
    """Stabilizer expectation values come back as real floats with the correct values."""
    backend = _stabilizer_backend()
    circuit = Circuit(nqubits=2)
    circuit.add(H(1))
    readout = Readout().with_expectation(observables=[pauli_z(0), pauli_x(1), pauli_z(1)])
    result = backend.execute(DigitalPropagation(circuit=circuit), readout=readout)
    evs = result.get_expectation_values()
    assert all(isinstance(ev, float) for ev in evs)
    assert evs == pytest.approx([1.0, 1.0, 0.0], abs=1e-8)


def test_stabilizer_t_gate_expands_sum():
    """T gate is non-Clifford: T|0⟩ is deterministic (no branching), T on |+⟩ branches the sum."""
    backend = _stabilizer_backend()

    # T|0⟩ = |0⟩ (T only adds a global phase on the |0⟩ branch, no branching)
    circuit_det = Circuit(nqubits=1)
    circuit_det.add(T(0))
    result_det = backend.execute(DigitalPropagation(circuit=circuit_det), readout=Readout().with_sampling(nshots=200))
    samples_det = result_det.get_samples()
    assert list(samples_det.keys()) == ["0"], "T|0⟩ should always measure 0"

    # H then T on |0⟩: T branches the |+⟩ superposition into |0⟩ and |1⟩ stabilizer terms.
    # Both branches have equal weight, so P(0) = P(1) = 0.5 for a Z-basis measurement.
    circuit_rand = Circuit(nqubits=1)
    circuit_rand.add(H(0))
    circuit_rand.add(T(0))
    result_rand = backend.execute(DigitalPropagation(circuit=circuit_rand), readout=Readout().with_sampling(nshots=500))
    samples_rand = result_rand.get_samples()
    total = sum(samples_rand.values())
    p0 = samples_rand.get("0", 0) / total
    assert 0.4 < p0 < 0.6, f"P(0) = {p0:.3f} outside expected range for H-T circuit"


def test_stabilizer_matches_statevector_ghz():
    """Stabilizer and statevector backends agree on GHZ-state sampling statistics."""
    circuit = Circuit(nqubits=3)
    circuit.add(H(0))
    circuit.add(CNOT(0, 1))
    circuit.add(CNOT(1, 2))
    readout = Readout().with_sampling(nshots=1000)

    stab = _stabilizer_backend(seed=42).execute(DigitalPropagation(circuit=circuit), readout=readout).get_samples()
    sv = (
        QiliSim(
            digital_simulation_method=DigitalMethod.statevector(),
            execution_config=ExecutionConfig(seed=42, num_threads=1),
        )
        .execute(DigitalPropagation(circuit=circuit), readout=readout)
        .get_samples()
    )

    # Both should only see 000 and 111
    assert set(stab.keys()) <= {"000", "111"}, f"Stabilizer unexpected outcomes: {stab}"
    assert set(sv.keys()) <= {"000", "111"}, f"Statevector unexpected outcomes: {sv}"


def test_stabilizer_max_states_truncation_runs():
    """A tight max_states limit should not crash; the circuit still completes."""
    backend = QiliSim(
        digital_simulation_method=DigitalMethod.stabilizer(max_states=2),
        execution_config=ExecutionConfig(seed=42, num_threads=1),
    )
    circuit = Circuit(nqubits=3)
    circuit.add(H(0))
    circuit.add(H(1))
    circuit.add(H(2))
    circuit.add(T(0))
    circuit.add(T(1))
    circuit.add(T(2))
    readout = Readout().with_sampling(nshots=100)
    result = backend.execute(DigitalPropagation(circuit=circuit), readout=readout)
    samples = result.get_samples()
    total = sum(samples.values())
    assert total == 100


def test_stabilizer_expectation_values_honor_nshots():
    """A stabilizer expectation readout with nshots > 0 must carry shot noise, while a deterministic
    observable stays exact because its outcome distribution has no spread to sample from."""
    circuit = Circuit(nqubits=1)
    circuit.add(H(0))

    def _run(nshots: int) -> float:
        readout = Readout().with_expectation(observables=[pauli_z(0)], nshots=nshots)
        result = _stabilizer_backend().execute(DigitalPropagation(circuit=circuit), readout=readout)
        return complex(result.get_expectation_values()[0]).real

    # <Z> is exactly zero on |+>, so any finite odd number of shots has to disagree with it
    assert _run(0) == pytest.approx(0.0, abs=1e-12)
    few_shots = _run(7)
    assert few_shots != pytest.approx(0.0, abs=1e-9)
    assert 7 * (few_shots + 1) / 2 == pytest.approx(round(7 * (few_shots + 1) / 2), abs=1e-9)
    assert _run(20000) == pytest.approx(0.0, abs=5e-2)

    # An eigenstate of the observable gives the same value however few shots are used
    deterministic = Circuit(nqubits=1)
    deterministic.add(X(0))
    readout = Readout().with_expectation(observables=[pauli_z(0)], nshots=3)
    result = _stabilizer_backend().execute(DigitalPropagation(circuit=deterministic), readout=readout)
    assert complex(result.get_expectation_values()[0]).real == pytest.approx(-1.0, abs=1e-12)


def test_stabilizer_expectation_values_are_reproducible_with_shots():
    """Sampled stabilizer expectation values are drawn from the configured seed, so the same seed
    reproduces them and a different seed generally does not."""
    circuit = Circuit(nqubits=1)
    circuit.add(H(0))
    readout = Readout().with_expectation(observables=[pauli_z(0)], nshots=11)

    def _run(seed: int) -> float:
        result = _stabilizer_backend(seed=seed).execute(DigitalPropagation(circuit=circuit), readout=readout)
        return complex(result.get_expectation_values()[0]).real

    sampled = _run(7)
    repeated = _run(7)
    assert repeated == sampled
    assert any(_run(seed) != sampled for seed in range(8, 20))


def test_stabilizer_seed_reproducibility():
    """Same seed produces identical samples; different seeds do not."""
    circuit = Circuit(nqubits=2)
    circuit.add(H(0))
    circuit.add(T(0))
    circuit.add(CNOT(0, 1))
    readout = Readout().with_sampling(nshots=100)

    r1 = _stabilizer_backend(seed=7).execute(DigitalPropagation(circuit=circuit), readout=readout).get_samples()
    r2 = _stabilizer_backend(seed=7).execute(DigitalPropagation(circuit=circuit), readout=readout).get_samples()
    r3 = _stabilizer_backend(seed=8).execute(DigitalPropagation(circuit=circuit), readout=readout).get_samples()
    assert r1 == r2
    assert r1 != r3


def test_same_result_as_statevector_big_circuit():
    """Stabilizer and statevector backends should give similar results on a larger random circuit."""
    nqubits = 5
    ngates = 1000
    circuit = Circuit(nqubits=nqubits)
    circuit.add(H(0))  # Ensure some superposition to make it non-trivial for the stabilizer backend
    circuit += Circuit.random(
        nqubits=nqubits,
        ngates=ngates,
        single_qubit_gates=[X, Y, Z, S, T],
        two_qubit_gates=[CNOT],
    )
    circuit.add(H(0))  # Ensure some superposition to make it non-trivial for the stabilizer backend
    readout = Readout().with_sampling(nshots=1000)

    stab_result = (
        _stabilizer_backend(seed=42).execute(DigitalPropagation(circuit=circuit), readout=readout).get_samples()
    )
    sv_result = (
        QiliSim(
            digital_simulation_method=DigitalMethod.statevector(),
            execution_config=ExecutionConfig(seed=42, num_threads=1),
        )
        .execute(DigitalPropagation(circuit=circuit), readout=readout)
        .get_samples()
    )

    # Check to make sure the keys are the same (i.e. no unexpected outcomes)
    assert set(stab_result.keys()) == set(sv_result.keys()), f"Different outcome keys: {stab_result} vs {sv_result}"


def test_qtensor_sample_is_unaffected_by_backend_thread_count():
    """QTensor.sample has no thread knob of its own, and ``omp_set_num_threads`` is process
    global, so a QiliSim run which sets the thread count used to change the counts every later
    sample produced from the same seed. The seed alone must fix the outcome."""
    qtensor = QTensor.uniform(3)
    before = qtensor.sample(nshots=1000, seed=42)

    circuit = Circuit(nqubits=1)
    circuit.add(H(0))
    QiliSim(execution_config=ExecutionConfig(num_threads=1, seed=1)).execute(
        DigitalPropagation(circuit=circuit), readout=Readout().with_sampling(nshots=1)
    )

    assert qtensor.sample(nshots=1000, seed=42) == before


def test_stabilizer_state_tomography_rejects_too_many_qubits():
    """A stabilizer state of 32 qubits used to overflow ``1 << nqubits`` and hand back a 1x1
    QTensor with nqubits == 0. Converting to a dense object must fail loudly instead."""
    circuit = Circuit(nqubits=32)
    circuit.add(H(0))
    readout = Readout().with_state_tomography()
    backend = _stabilizer_backend()
    propagation = DigitalPropagation(circuit=circuit)

    with pytest.raises(ValueError, match="too big to convert to a dense object"):
        backend.execute(propagation, readout=readout)


# --------------------------------------------------------------------------------------------------
# Monte Carlo with a noise model
# --------------------------------------------------------------------------------------------------
def _relaxation_schedule(dt: float = 0.02, total_time: float = 1.0) -> Schedule:
    """A resonant drive on qubits that also relax, i.e. dynamics no unitary can reproduce."""
    return Schedule(
        dt=dt,
        hamiltonians={"hx": 0.5 * pauli_x(0)},
        coefficients={"hx": {(0, total_time): 1.0}},
    )


def _relaxation_noise() -> NoiseModel:
    noise_model = NoiseModel()
    noise_model.add(AmplitudeDamping(t1=1.0))
    noise_model.add(Dephasing(t_phi=1.5))
    return noise_model


@pytest.mark.parametrize("method", [*analog_methods, AnalogMethod.adaptive_integrator()])
def test_monte_carlo_reproduces_the_lindblad_evolution(method):
    """Trajectories carrying quantum jumps must average back to the deterministic Lindblad result.

    With 4000 trajectories the sampling error of a bounded observable is a few times 1e-2, so a
    tolerance of 0.05 catches an unravelling that is biased (or noise that is being dropped) while
    staying above the statistical noise.
    """
    readout = Readout().with_expectation(observables=[pauli_z(0)]).with_state_tomography()

    def _run(trajectories):
        monte_carlo = MonteCarloConfig(trajectories=trajectories) if trajectories else None
        backend = QiliSim(
            analog_simulation_method=method,
            noise_model=_relaxation_noise(),
            execution_config=ExecutionConfig(seed=1234, num_threads=1, monte_carlo=monte_carlo),
        )
        result = backend.execute(
            AnalogEvolution(schedule=_relaxation_schedule(), initial_state=ket(1).to_density_matrix()),
            readout=readout,
        )
        return result.get_expectation_values()[0], result.get_state().dense()

    deterministic_ev, deterministic_rho = _run(None)
    sampled_ev, sampled_rho = _run(4000)

    assert np.isclose(sampled_ev, deterministic_ev, atol=0.05)
    assert np.allclose(sampled_rho, deterministic_rho, atol=0.05)
    assert np.isclose(np.trace(sampled_rho), 1.0, atol=1e-6)
    # The relaxation has to be visible, otherwise the comparison above proves nothing
    assert deterministic_ev > -0.5


@pytest.mark.parametrize("method", analog_methods)
def test_monte_carlo_from_a_state_vector_needs_no_density_matrix(method):
    """A pure initial state is replicated into trajectories directly, and must give the same answer
    as passing the equivalent density matrix."""
    readout = Readout().with_expectation(observables=[pauli_z(0)]).with_state_tomography()

    def _run(initial_state):
        backend = QiliSim(
            analog_simulation_method=method,
            noise_model=_relaxation_noise(),
            execution_config=ExecutionConfig(seed=1234, num_threads=1, monte_carlo=MonteCarloConfig(trajectories=2000)),
        )
        return backend.execute(
            AnalogEvolution(schedule=_relaxation_schedule(), initial_state=initial_state), readout=readout
        )

    from_vector = _run(ket(1))
    from_density_matrix = _run(ket(1).to_density_matrix())

    assert from_vector.get_state().shape == (2, 2)
    assert np.allclose(from_vector.get_state().dense(), from_density_matrix.get_state().dense(), atol=0.05)


@pytest.mark.parametrize("method", analog_methods)
def test_monte_carlo_noise_is_not_ignored(method):
    """The noise model must actually reach the trajectories: relaxation has to move population into
    the ground state compared with the same run without noise."""

    def _run(noise_model):
        backend = QiliSim(
            analog_simulation_method=method,
            noise_model=noise_model,
            execution_config=ExecutionConfig(seed=99, num_threads=1, monte_carlo=MonteCarloConfig(trajectories=1000)),
        )
        result = backend.execute(
            AnalogEvolution(schedule=_relaxation_schedule(), initial_state=ket(1).to_density_matrix()),
            readout=Readout().with_state_tomography(),
        )
        return result.get_state().dense()

    noisy = _run(_relaxation_noise())
    noiseless = _run(None)
    assert noisy[0, 0].real - noiseless[0, 0].real > 0.1


@pytest.mark.parametrize("method", digital_methods)
def test_monte_carlo_unravels_digital_noise_channels(method):
    """Each trajectory picks one Kraus operator per channel, which has to average back to the
    deterministic density-matrix evolution."""
    circuit = Circuit(nqubits=2)
    circuit.add(H(0))
    circuit.add(CNOT(0, 1))
    noise_model = NoiseModel()
    noise_model.add(Depolarizing(probability=0.15))

    def _run(trajectories):
        monte_carlo = MonteCarloConfig(trajectories=trajectories) if trajectories else None
        backend = QiliSim(
            digital_simulation_method=method,
            noise_model=noise_model,
            execution_config=ExecutionConfig(seed=5, num_threads=1, monte_carlo=monte_carlo),
        )
        result = backend.execute(DigitalPropagation(circuit=circuit), readout=Readout().with_state_tomography())
        return result.get_state().dense()

    deterministic = _run(None)
    sampled = _run(6000)
    assert np.allclose(sampled, deterministic, atol=0.05)
    assert np.isclose(np.trace(sampled), 1.0, atol=1e-6)


def test_monte_carlo_reservoir_layers_stay_unbiased():
    """The reservoir carries one trajectory ensemble through every layer, so each layer has to draw
    fresh noise outcomes rather than replaying the previous layer's."""
    layer = ReservoirLayer(
        evolution_dynamics=Schedule(
            hamiltonians={"h": 0.5 * (pauli_x(0) + pauli_x(1)) + pauli_z(0) * pauli_z(1)},
            total_time=0.5,
            dt=0.02,
        ),
    )
    readout = Readout().with_expectation(observables=[pauli_z(0), pauli_z(1)]).with_state_tomography()

    def _run(trajectories):
        monte_carlo = MonteCarloConfig(trajectories=trajectories) if trajectories else None
        backend = QiliSim(
            noise_model=_relaxation_noise(),
            execution_config=ExecutionConfig(seed=11, num_threads=1, monte_carlo=monte_carlo),
        )
        functional = QuantumReservoir(
            initial_state=ket(0, 1),
            reservoir_layer=layer,
            input_per_layer=[{}, {}, {}],
        )
        return backend.execute(functional, readout=readout)

    deterministic = _run(None)
    sampled = _run(4000)
    assert np.allclose(sampled.get_expectation_values(), deterministic.get_expectation_values(), atol=0.05)
    assert np.isclose(np.trace(sampled.get_state().dense()), 1.0, atol=1e-6)


@pytest.mark.parametrize("method", [AnalogMethod.arnoldi(matrix_free=True), AnalogMethod.integrator(matrix_free=True)])
@pytest.mark.parametrize("trajectories", [None, 4000])
def test_matrix_free_time_dependent_rate_matches_direct(method, trajectories):
    """A rate gamma(t) = 3t must be applied step by step by the matrix-free methods, both
    deterministically and when unravelled into quantum jumps, matching the direct evolution."""
    noise_model = NoiseModel()
    decay = QTensor(np.array([[0, 1], [0, 0]], dtype=complex))
    noise_model.add(LindbladGenerator(jump_operators=[decay], rates=[lambda t: 3.0 * t]), qubits=[0])
    schedule = Schedule(dt=0.01, hamiltonians={"h": pauli_z(0) + 0.3 * pauli_x(0)}, coefficients={"h": {(0, 1.0): 1.0}})
    readout = Readout().with_expectation(observables=[pauli_z(0)])

    def _run(analog_method, monte_carlo):
        backend = QiliSim(
            analog_simulation_method=analog_method,
            noise_model=noise_model,
            execution_config=ExecutionConfig(seed=7, num_threads=1, monte_carlo=monte_carlo),
        )
        result = backend.execute(AnalogEvolution(schedule=schedule, initial_state=ket(1)), readout=readout)
        return np.real(result.get_expectation_values()[0])

    reference = _run(AnalogMethod.direct(), None)
    sampled = _run(method, MonteCarloConfig(trajectories=trajectories) if trajectories else None)
    assert np.isclose(sampled, reference, atol=0.05 if trajectories else 1e-3)
    # The decay has to be visible, otherwise the comparison above proves nothing
    assert reference > 0.5


@pytest.mark.parametrize("matrix_free", [False, True])
def test_arnoldi_lindblad_keeps_basis_when_krylov_space_closes_early(matrix_free):
    """Decay under a commuting Hamiltonian closes the Krylov space after two vectors, which must all be
    kept: <Z>(T) = 1 - 2 exp(-gamma T)."""
    noise_model = NoiseModel()
    noise_model.add(AmplitudeDamping(t1=1.0))
    schedule = Schedule(dt=0.01, hamiltonians={"hz": pauli_z(0)}, coefficients={"hz": {(0, 1.0): 1.0}})
    backend = QiliSim(analog_simulation_method=AnalogMethod.arnoldi(matrix_free=matrix_free), noise_model=noise_model)
    result = backend.execute(
        AnalogEvolution(schedule=schedule, initial_state=ket(1)),
        readout=Readout().with_expectation(observables=[pauli_z(0)]),
    )
    assert np.isclose(np.real(result.get_expectation_values()[0]), 1.0 - 2.0 * np.exp(-1.0), atol=1e-3)


@pytest.mark.parametrize("num_threads", [1, 4])
def test_monte_carlo_is_reproducible_across_thread_counts(num_threads):
    """Every trajectory owns its random stream, so the ensemble must not depend on how the columns
    are spread over threads."""
    backend = QiliSim(
        noise_model=_relaxation_noise(),
        execution_config=ExecutionConfig(
            seed=321, num_threads=num_threads, monte_carlo=MonteCarloConfig(trajectories=500)
        ),
    )
    result = backend.execute(
        AnalogEvolution(schedule=_relaxation_schedule(), initial_state=ket(1).to_density_matrix()),
        readout=Readout().with_state_tomography(),
    )
    single_threaded = QiliSim(
        noise_model=_relaxation_noise(),
        execution_config=ExecutionConfig(seed=321, num_threads=1, monte_carlo=MonteCarloConfig(trajectories=500)),
    ).execute(
        AnalogEvolution(schedule=_relaxation_schedule(), initial_state=ket(1).to_density_matrix()),
        readout=Readout().with_state_tomography(),
    )
    assert np.allclose(result.get_state().dense(), single_threaded.get_state().dense(), atol=1e-12)
