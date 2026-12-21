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

"""The repetition code run end to end by QiliSim, checked against exact references rather than against itself."""

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

pytest.importorskip("qilisim_module", reason="QiliSim integration tests require the 'qilisim_module' C++ extension")

from qilisdk.algorithms import RepetitionCode
from qilisdk.backends import ExecutionConfig, MonteCarloConfig, QiliSim
from qilisdk.digital import CNOT, CZ, RX, RY, RZ, SWAP, U1, Circuit, Controlled, H, M, S, T, X, Y, Z
from qilisdk.functionals import DigitalPropagation
from qilisdk.noise import BitFlip, NoiseModel, PhaseFlip
from qilisdk.readout import Readout

if TYPE_CHECKING:
    from qilisdk.digital.gates import Gate

NSHOTS = 100_000
NSWAPS = 4
FLIP_PROBABILITY = 0.05


def _logical_error(flip_probability: float, distance: int = 3) -> float:
    """Probability that a majority of ``distance`` independently flipped data qubits are flipped."""
    return sum(
        math.comb(distance, k) * flip_probability**k * (1 - flip_probability) ** (distance - k)
        for k in range(distance // 2 + 1, distance + 1)
    )


def _odd_flips(flip_probability: float, nflips: int) -> float:
    """Probability of an odd number of flips out of ``nflips`` independent chances."""
    return (1 - (1 - 2 * flip_probability) ** nflips) / 2


@pytest.mark.parametrize(("basis", "noise"), [("bit", BitFlip), ("phase", PhaseFlip)])
@pytest.mark.parametrize("every", [1, None])
def test_logical_error_rate_matches_the_analytic_one(basis, noise, every):
    # Only the SWAPs are noisy, and the code applies them to every copy, so each flips every data qubit independently
    noise_model = NoiseModel()
    noise_model.add(noise(probability=FLIP_PROBABILITY), gate=SWAP)
    circuit = Circuit(2)
    circuit.add([X(0), *[SWAP(0, 1)] * NSWAPS, M(0, 1)])
    code = RepetitionCode(DigitalPropagation(circuit), basis=basis, every=every)
    backend = QiliSim(noise_model=noise_model, execution_config=ExecutionConfig(seed=3))
    probabilities = backend.execute(code, Readout().with_sampling(nshots=NSHOTS)).get_probabilities()

    if every is None:
        # Flips build up on each data qubit until the final majority vote
        logical_flip = _logical_error(_odd_flips(FLIP_PROBABILITY, NSWAPS))
    else:
        # Every round, or the final vote, undoes any single flip since the previous one
        logical_flip = _odd_flips(_logical_error(FLIP_PROBABILITY), NSWAPS)
    expected = (1 - logical_flip) ** 2
    assert probabilities["10" if NSWAPS % 2 == 0 else "01"] == pytest.approx(expected, abs=0.004)


def _random_circuit(seed: int) -> Circuit:
    rng = np.random.default_rng(seed)
    gates: list[Gate] = []
    for _ in range(8):
        q, other = rng.permutation(2).tolist()
        angle = float(rng.uniform(0, 2 * np.pi))
        gates.append(
            [
                H(q),
                X(q),
                Y(q),
                Z(q),
                S(q),
                T(q),
                RX(q, theta=angle),
                RY(q, theta=angle),
                RZ(q, phi=angle),
                U1(q, phi=angle),
                CNOT(q, other),
                CZ(q, other),
                SWAP(q, other),
                Controlled(q, basic_gate=H(other)),
            ][int(rng.integers(14))]
        )
    circuit = Circuit(2)
    circuit.add(gates)
    return circuit


@pytest.mark.parametrize("basis", ["bit", "phase"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_noiseless_code_samples_the_exact_distribution(basis, seed):
    circuit = _random_circuit(seed)
    exact = QiliSim().execute(DigitalPropagation(circuit), Readout().with_state_tomography()).get_probabilities()
    code = RepetitionCode(DigitalPropagation(circuit), basis=basis, every=2, final_round=True)
    backend = QiliSim(execution_config=ExecutionConfig(seed=seed))
    sampled = backend.execute(code, Readout().with_sampling(nshots=20_000)).get_probabilities()
    for bitstring in ("00", "01", "10", "11"):
        probability = exact.get(bitstring, 0.0)
        tolerance = 5 * np.sqrt(probability * (1 - probability) / 20_000) + 1e-3
        assert sampled.get(bitstring, 0.0) == pytest.approx(probability, abs=tolerance)


def test_monte_carlo_matches_the_density_matrix():
    noise_model = NoiseModel()
    noise_model.add(BitFlip(probability=0.01))
    circuit = Circuit(1)
    circuit.add([*[X(0)] * 6, M(0)])
    code = RepetitionCode(DigitalPropagation(circuit), every=2)
    readout = Readout().with_sampling(nshots=NSHOTS)
    exact = QiliSim(noise_model=noise_model, execution_config=ExecutionConfig(seed=5)).execute(code, readout)
    monte_carlo = QiliSim(
        noise_model=noise_model,
        execution_config=ExecutionConfig(seed=5, monte_carlo=MonteCarloConfig(trajectories=5000)),
    ).execute(code, readout)
    assert monte_carlo.get_probabilities()["0"] == pytest.approx(exact.get_probabilities()["0"], abs=0.01)


def test_backends_without_conditioned_gates_reject_the_code():
    pytest.importorskip(
        "qutip", reason="The QuTiP backend requires the 'qutip' optional dependency", exc_type=ImportError
    )
    from qilisdk.backends.qutip_backend import QutipBackend  # ruff: ignore[import-outside-top-level]

    circuit = Circuit(1)
    circuit.add([X(0), M(0)])
    code = RepetitionCode(DigitalPropagation(circuit), final_round=True)
    backend = QutipBackend()
    readout = Readout().with_sampling(nshots=10)
    with pytest.raises(NotImplementedError, match="Classically conditioned gates"):
        backend.execute(code, readout)
