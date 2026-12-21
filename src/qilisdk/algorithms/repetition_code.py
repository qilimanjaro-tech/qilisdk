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
"""Error correction with the bit-flip or phase-flip repetition code, using mid-circuit syndrome measurements."""

from __future__ import annotations

from collections import defaultdict
from itertools import accumulate, product
from operator import xor
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from loguru import logger

from qilisdk.algorithms.algorithm import Algorithm
from qilisdk.core.qtensor import InitialState
from qilisdk.digital import CNOT, RX, RY, RZ, SWAP, U1, Barrier, Circuit, ClassicalRegister, H, I, M, S, T, X, Y, Z
from qilisdk.digital.circuit_transpiler_passes.circuit_transpiler_pass import CircuitTranspilerPass
from qilisdk.digital.gates import ClassicallyConditioned, Gate
from qilisdk.functionals.digital_propagation import DigitalPropagation
from qilisdk.functionals.functional_result import FunctionalResult
from qilisdk.readout import Readout
from qilisdk.readout.readout_result import ReadoutCompositeResults, SamplingReadoutResult
from qilisdk.yaml import yaml

if TYPE_CHECKING:
    from collections.abc import Callable

    from qilisdk.backends.backend import Backend

# Smallest distance that can correct an error
_MIN_DISTANCE = 3

# Gates whose conjugate by Hadamards on all their qubits is the given gate on the same qubits, up to a global phase
_HADAMARD_CONJUGATES: dict[type[Gate], Callable[[Gate], Gate]] = {
    I: lambda gate: I(*gate.qubits),
    X: lambda gate: Z(*gate.qubits),
    Y: lambda gate: Y(*gate.qubits),
    Z: lambda gate: X(*gate.qubits),
    H: lambda gate: H(*gate.qubits),
    S: lambda gate: RX(*gate.qubits, theta=np.pi / 2),
    T: lambda gate: RX(*gate.qubits, theta=np.pi / 4),
    RX: lambda gate: RZ(*gate.qubits, phi=cast("RX", gate).theta),
    RY: lambda gate: RY(*gate.qubits, theta=-cast("RY", gate).theta),
    RZ: lambda gate: RX(*gate.qubits, theta=cast("RZ", gate).phi),
    U1: lambda gate: RX(*gate.qubits, theta=cast("U1", gate).phi),
    CNOT: lambda gate: CNOT(*reversed(gate.qubits)),
    SWAP: lambda gate: SWAP(*gate.qubits),
}


@yaml.register_class
class RepetitionCode(Algorithm):
    """Protect a circuit against bit flips, or phase flips, by encoding each of its qubits into several physical qubits.

    Each logical qubit is stored in ``distance`` data qubits, as ``|0...0>`` or ``|1...1>``. After every ``every``
    layers of the circuit, a syndrome round measures the parity of each pair of neighbouring data qubits onto ``distance - 1``
    ancillas, and resets them, ``syndrome_repeats`` times. If every measurement agrees, gates conditioned on them flip
    back whichever data qubits are most likely to have flipped. Otherwise an error happened during the round, which is
    left for the next one. With a single measurement per round, a bit flip between the two parity checks of a data
    qubit is mistaken for a flip of its neighbour, and correcting that neighbour turns one error into two, so measuring
    at least twice is what lets the code beat an unprotected circuit. At the end every data qubit is
    measured, and each logical qubit reads as the majority of its data qubits, which already corrects the flips since
    the last round without adding any gates, so by default there is no round after the last layer. Up to
    ``(distance - 1) // 2`` bit flips per logical qubit between two syndrome rounds are corrected. Phase flips are not.

    Each syndrome round adds noisy gates of its own, touching every data qubit with two to four CNOTs, so a round only
    lowers the error rate once enough errors have built up since the last one. With a bit flip after every gate, a round
    every 3 to 7 layers works best, while a round after every layer can be worse than none. With ``every=None`` there
    are no rounds between layers, only the final round if ``final_round`` is set.

    With ``basis="phase"`` the same code is rotated by Hadamards, so that it corrects phase flips instead of bit flips:
    each logical qubit is stored as ``|+...+>`` or ``|-...->``, every parity check measures ``X X`` rather than
    ``Z Z``, the corrections are ``Z`` gates, and the data qubits are measured in the ``X`` basis. Every physical gate
    of the bit-flip code is replaced by its conjugate by Hadamards, such as ``Z`` for ``X``, ``RX`` for ``RZ`` and a
    ``CNOT`` with its control and target swapped, or else by the gate wrapped in Hadamards, which leaves its qubits
    unprotected against phase flips while it runs.

    Gates that keep the code's states as code states are applied to the encoded qubits: permutations of the
    computational basis (``X``, ``CNOT``, ``SWAP``, Toffoli, ...) on every copy of the data qubits, ``Y`` as a ``Z`` and
    an ``X``, and diagonal gates that a bit flip only changes by a global phase (``Z``, ``Z Z``, ...) on the first data
    qubit of each logical qubit. Any other gate, such as ``S``, ``RZ``, ``CZ``, ``H`` or ``RX``, is applied by decoding
    the logical qubits it acts on into their first data qubit, applying the gate there and encoding them again. The
    decoding writes the majority of the data qubits into the first one, so the gate still acts on the right logical
    value after up to ``(distance - 1) // 2`` flips, but it is not protected against flips while it runs.

    The physical circuit has ``nqubits * distance`` data qubits followed by ``distance - 1`` ancillas, which every
    logical qubit shares, so it can only be executed on backends that support classically conditioned gates. The wrapped
    circuit can only measure at its end, and can't contain classically conditioned gates itself.

    Example:
        .. code-block:: python

            from qilisdk.algorithms import RepetitionCode
            from qilisdk.backends import QiliSim
            from qilisdk.digital import CNOT, Circuit, M, X
            from qilisdk.functionals import DigitalPropagation
            from qilisdk.noise import BitFlip, NoiseModel
            from qilisdk.readout import Readout

            circuit = Circuit(2)
            circuit.add([X(0), CNOT(0, 1), M(0, 1)])
            noise_model = NoiseModel()
            noise_model.add(BitFlip(probability=0.005))

            code = RepetitionCode(DigitalPropagation(circuit), distance=3)
            result = QiliSim(noise_model=noise_model).execute(code, Readout().with_sampling(nshots=1000))
            result.get_samples()  # about 99.6% '11', against 98.5% without the code
    """

    def __init__(
        self,
        functional: DigitalPropagation,
        distance: int = 3,
        syndrome_repeats: int = 2,
        basis: Literal["bit", "phase"] = "bit",
        every: int | None = 1,
        final_round: bool = False,
    ) -> None:
        """
        Args:
            functional (DigitalPropagation): The circuit to protect, which has to start from the zero state.
            distance (int): The number of data qubits encoding each logical qubit, an odd number of at least 3.
                Defaults to 3.
            syndrome_repeats (int): How many times each syndrome round measures the parities, correcting only when
                they all agree. Each extra repeat makes QiliSim track ``2 ** (distance - 1)`` times as many density
                matrices. Defaults to 2.
            basis (Literal["bit", "phase"]): Whether the code corrects bit flips, storing each logical qubit as
                ``|0...0>`` or ``|1...1>``, or phase flips, storing it as ``|+...+>`` or ``|-...->``. Defaults to
                ``"bit"``.
            every (int | None): How many layers of the circuit run between two syndrome rounds, or None for no rounds
                between layers. Defaults to 1.
            final_round (bool): Whether to run a syndrome round after the last layer too, right before the final
                measurement. Defaults to False.

        Raises:
            TypeError: If the functional is not a :class:`~qilisdk.functionals.digital_propagation.DigitalPropagation`.
            ValueError: If the distance is not an odd number of at least 3, the syndrome is measured less than once,
                the basis is unknown, or ``every`` is less than 1.
        """
        if not isinstance(functional, DigitalPropagation):
            raise TypeError(
                f"RepetitionCode encodes the circuit of a DigitalPropagation, got a {type(functional).__name__}. To "
                "combine it with an algorithm that post-processes results, such as error mitigation, wrap the "
                "RepetitionCode in that algorithm instead."
            )
        if distance < _MIN_DISTANCE or distance % 2 == 0:
            raise ValueError(
                f"The distance of a repetition code has to be an odd number of at least 3, got {distance}."
            )
        self._functional = functional
        if syndrome_repeats < 1:
            raise ValueError(f"Each syndrome round has to measure the syndrome at least once, got {syndrome_repeats}.")
        if basis not in {"bit", "phase"}:
            raise ValueError(f"The basis of a repetition code is either 'bit' or 'phase', got {basis!r}.")
        if every is not None and every < 1:
            raise ValueError(f"Syndrome rounds have to run at least one layer apart, got every={every}.")
        self._distance = distance
        self._syndrome_repeats = syndrome_repeats
        self._basis: Literal["bit", "phase"] = basis
        self._every = every
        self._final_round = final_round
        logger.debug(
            "[RepetitionCode] Created a {}-flip code with distance {} and {} syndrome repeats",
            basis,
            distance,
            syndrome_repeats,
        )

    @property
    def functional(self) -> DigitalPropagation:
        """The circuit that is protected."""
        return self._functional

    @property
    def distance(self) -> int:
        """The number of data qubits encoding each logical qubit."""
        return self._distance

    @property
    def syndrome_repeats(self) -> int:
        """How many times each syndrome round measures the parities."""
        return self._syndrome_repeats

    @property
    def basis(self) -> Literal["bit", "phase"]:
        """Whether the code corrects bit flips or phase flips."""
        return self._basis

    @property
    def every(self) -> int | None:
        """How many layers of the circuit run between two syndrome rounds, or None for no rounds between layers."""
        return self._every

    @property
    def final_round(self) -> bool:
        """Whether a syndrome round runs right before the final measurement."""
        return self._final_round

    def encode_circuit(self) -> Circuit:
        """Build the physical circuit that runs the wrapped circuit on encoded qubits.

        Logical qubit ``q`` is stored in data qubits ``q * distance`` to ``q * distance + distance - 1``, which end up
        measured onto the bits of the same index of a ``"data"`` register. The syndrome rounds measure onto a
        ``"syndrome"`` register of ``syndrome_repeats * (distance - 1)`` bits.

        Returns:
            Circuit: The physical circuit.

        Raises:
            ValueError: If the wrapped circuit has a classically conditioned gate, or a measurement before its end.
        """
        circuit, distance, repeats = self._functional.circuit, self._distance, self._syndrome_repeats
        nchecks = distance - 1
        ndata = circuit.nqubits * distance
        ancillas = list(range(ndata, ndata + nchecks))
        phase = self._basis == "phase"
        # Each round measures the parities several times, the first time onto the most significant bits
        syndrome = ClassicalRegister(repeats * nchecks, "syndrome")

        # Most likely data qubits to have flipped, keyed by the syndrome value for which every measurement agrees
        corrections: dict[int, list[int]] = {}
        for value in range(1, 1 << nchecks):
            flips = list(accumulate(((value >> (nchecks - 1 - k)) & 1 for k in range(nchecks)), xor, initial=0))
            repeated = sum(value << (repeat * nchecks) for repeat in range(repeats))
            corrections[repeated] = [j for j, flip in enumerate(min(flips, [1 - f for f in flips], key=sum)) if flip]

        # Split the gates into layers, as early as each fits, leaving out the final measurements
        gates = list(circuit.gates)
        while gates and isinstance(gates[-1], (M, Barrier)):
            gates.pop()
        unsupported = next((gate for gate in gates if isinstance(gate, (M, ClassicallyConditioned))), None)
        if unsupported is not None:
            raise ValueError(
                f"RepetitionCode only supports measurements at the end of the circuit and no classically "
                f"conditioned gates, but the circuit has {unsupported!r} before its end."
            )
        depth = dict.fromkeys(range(circuit.nqubits), 0)
        layers: defaultdict[int, list[Gate]] = defaultdict(list)
        for gate in gates:
            layer = max(depth[q] for q in gate.qubits)
            # A barrier only lines its qubits up, so the gates after it start a new layer
            depth.update(dict.fromkeys(gate.qubits, layer + (not isinstance(gate, Barrier))))
            if not isinstance(gate, Barrier):
                layers[layer].append(gate)
        # A circuit with no gates is a single empty layer, so it can still get a final round
        nlayers = max(len(layers), 1)
        rounds_after = set() if self._every is None else set(range(self._every - 1, nlayers - 1, self._every))
        if self._final_round:
            rounds_after.add(nlayers - 1)

        # A syndrome round is the same after every layer
        round_gates: list[Gate] = []
        correction = Z if phase else X
        for first in range(0, ndata, distance):
            checks = [CNOT(first + k + side, ancilla) for k, ancilla in enumerate(ancillas) for side in (0, 1)]
            if phase:
                # Measuring X X instead of Z Z flips both CNOTs, with the ancilla in the X basis
                checks = [
                    gate
                    for k, ancilla in enumerate(ancillas)
                    for gate in (H(ancilla), CNOT(ancilla, first + k), CNOT(ancilla, first + k + 1), H(ancilla))
                ]
            for repeat in range(repeats):
                bits = syndrome[repeat * nchecks : (repeat + 1) * nchecks]
                resets = [X(ancilla).conditioned_on(bit) for ancilla, bit in zip(ancillas, bits)]
                round_gates += [*checks, M(*ancillas, onto=bits), *resets]
            # A flip during the round reads as different syndromes, so it is left for the next round
            round_gates += [
                correction(first + j).conditioned_on(syndrome, value)
                for value, flipped in corrections.items()
                for j in flipped
            ]

        hadamards = [H(q) for q in range(ndata)] if phase else []
        physical = Circuit(ndata + len(ancillas))
        physical.add(hadamards)
        for index in range(nlayers):
            for gate in layers[index]:
                physical.add(self._encode_gate(gate))
            if index in rounds_after:
                physical.add(round_gates)
        physical.add(hadamards)
        physical.add(M(*range(ndata), onto=ClassicalRegister(ndata, "data")))
        logger.debug(
            "[RepetitionCode] Encoded {} layers into {} gates on {} qubits",
            len(layers),
            len(physical.gates),
            physical.nqubits,
        )
        return physical

    def _encode_gate(self, gate: Gate) -> list[Gate]:
        """Build the physical gates that apply a logical gate to the encoded qubits.

        Diagonal gates that a bit flip only changes by a global phase act on the first data qubit of each logical
        qubit, ``Y`` as a ``Z`` and an ``X`` on every copy, permutations of the computational basis on every copy, and
        any other gate between decoding the logical qubits into their first data qubit and encoding them again. The
        decoding is a CNOT from the first data qubit onto each other one, which leaves those holding whether they
        disagree with it, followed by flipping the first data qubit whenever most of them do, so that it holds the
        majority. For the phase-flip code each of those gates is replaced by its conjugate by Hadamards, or else
        wrapped in Hadamards.

        Args:
            gate (Gate): The logical gate, on the qubits of the wrapped circuit.

        Returns:
            list[Gate]: The physical gates.
        """
        distance = self._distance
        matrix = gate.matrix.dense()
        diagonal = np.diag(matrix)
        firsts = tuple(q * distance for q in gate.qubits)
        # A flip of one qubit before a diagonal gate swaps its diagonal entries, which only matters beyond a global phase
        flip_invariant = all(
            np.allclose(diagonal[np.arange(len(diagonal)) ^ (1 << j)] * diagonal[0], diagonal * diagonal[1 << j])
            for j in range(len(gate.qubits))
        )
        emitted: list[Gate]
        if np.allclose(matrix, np.diag(diagonal)) and flip_invariant:
            emitted = [CircuitTranspilerPass._retarget_gate(gate, firsts)]  # ruff: ignore[private-member-access]
        elif type(gate) is Y:
            emitted = [Z(firsts[0]), *(X(firsts[0] + k) for k in range(distance))]
        elif np.allclose(matrix.imag, 0) and np.all(np.isclose(matrix, 0) | np.isclose(matrix, 1)):
            emitted = [
                CircuitTranspilerPass._retarget_gate(gate, tuple(first + k for first in firsts))  # ruff: ignore[private-member-access]
                for k in range(distance)
            ]
        else:
            others = range(1, distance)
            decode: list[Gate] = [CNOT(first, first + k) for first in firsts for k in others]
            # The first data qubit is in the minority when more than half of the others disagree with it
            for first, disagreements in product(firsts, product((0, 1), repeat=distance - 1)):
                if sum(disagreements) > distance // 2:
                    agreeing = [X(first + k) for k, disagrees in zip(others, disagreements) if not disagrees]
                    majority = X(first).controlled(*(first + k for k in others))
                    decode += [*agreeing, majority, *agreeing]
            retargeted = CircuitTranspilerPass._retarget_gate(gate, firsts)  # ruff: ignore[private-member-access]
            # Every decoding gate is its own inverse, so encoding again is decoding backwards
            emitted = [*decode, retargeted, *reversed(decode)]
        if self._basis == "bit":
            return emitted
        rotated: list[Gate] = []
        for bit_gate in emitted:
            conjugate = _HADAMARD_CONJUGATES.get(type(bit_gate))
            if conjugate is None:
                wrapping = [H(q) for q in bit_gate.qubits]
                rotated += [*wrapping, bit_gate, *wrapping]
            else:
                rotated.append(conjugate(bit_gate))
        return rotated

    def _execute(
        self, backend: Backend, readout: Readout[Any, Any, Any]
    ) -> FunctionalResult[SamplingReadoutResult, None, None]:
        """Execute the encoded circuit on ``backend`` and decode its samples by majority vote.

        Args:
            backend (Backend): The backend the encoded circuit is executed on.
            readout (Readout): The readout, of which only the sampling is honoured.

        Returns:
            FunctionalResult: The decoded samples of the wrapped circuit.

        Raises:
            ValueError: If the readout has no sampling, or the wrapped circuit does not start from the zero state.
        """
        if readout.sampling is None:
            raise ValueError("RepetitionCode decodes measured samples, so the readout must include with_sampling().")
        if readout.expectation is not None or readout.state_tomography is not None:
            logger.warning("[RepetitionCode] Only the samples can be decoded; ignoring the other readouts.")
        if self._functional.initial_state is not InitialState.ZERO:
            raise ValueError("RepetitionCode can only encode a circuit that starts from the zero state.")
        circuit, distance = self._functional.circuit, self._distance
        logger.info("[RepetitionCode] Executing {} logical qubits at distance {}", circuit.nqubits, distance)

        physical = self.encode_circuit()
        nshots, expand_samples = readout.sampling.nshots, readout.sampling.expand_samples
        physical_result = backend.execute(DigitalPropagation(physical), Readout().with_sampling(nshots=nshots))

        # Measurements at the end of the circuit, without which every qubit is read
        gates = [gate for gate in circuit.gates if not isinstance(gate, Barrier)]
        final_block: list[M] = []
        while gates and isinstance(gates[-1], M):
            final_block.insert(0, cast("M", gates.pop()))
        measured = {q for gate in final_block for q in gate.qubits} or set(range(circuit.nqubits))
        shown = [q for q in range(circuit.nqubits) if expand_samples or q in measured]

        samples: dict[str, int] = {}
        for bitstring, count in physical_result.get_samples("data").items():
            votes = [bitstring[q * distance : (q + 1) * distance].count("1") > distance // 2 for q in shown]
            key = "".join(("1" if vote else "0") if q in measured else "_" for q, vote in zip(shown, votes))
            samples[key] = samples.get(key, 0) + count
        sampling = SamplingReadoutResult(samples, {key: count / nshots for key, count in samples.items()})
        backend._label_samples(sampling, circuit, final_block, expand_samples=expand_samples)  # ruff: ignore[private-member-access]
        return FunctionalResult(ReadoutCompositeResults.from_list([sampling]))
