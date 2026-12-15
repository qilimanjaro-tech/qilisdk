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
"""Error mitigation algorithms that wrap a primitive functional and post-process its executions."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from loguru import logger

from qilisdk.algorithms.algorithm import Algorithm
from qilisdk.algorithms.modified_result import ModifiedResult
from qilisdk.analog import Hamiltonian, PauliI
from qilisdk.digital import (
    CNOT,
    CZ,
    RX,
    RY,
    RZ,
    SWAP,
    U1,
    U3,
    Adjoint,
    Barrier,
    BasicGate,
    Circuit,
    Controlled,
    Gate,
    H,
    I,
    M,
    X,
    Y,
    Z,
)
from qilisdk.functionals.digital_propagation import DigitalPropagation
from qilisdk.noise import NoiseModel, PauliChannel, ReadoutAssignment
from qilisdk.readout import Readout
from qilisdk.readout.readout_result import ExpectationReadoutResult, ReadoutCompositeResults, SamplingReadoutResult
from qilisdk.yaml import yaml

if TYPE_CHECKING:
    from collections.abc import Sequence

    from qilisdk.backends.backend import Backend
    from qilisdk.functionals.analog_evolution import AnalogEvolution
    from qilisdk.functionals.functional_result import FunctionalResult

# Gates that are their own inverse, so folding them keeps the gate type the noise model is keyed on
_SELF_INVERSE_GATES: tuple[type[Gate], ...] = (I, X, Y, Z, H, SWAP, CNOT, CZ)

# Commutation sign of Pauli P (row) with Pauli sigma (column), both ordered I, X, Y, Z
_PAULI_SIGNS = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])

_PAULI_GATES = (I, X, Y, Z)

# Gates QiliSim names by their base gate prefixed with one "C" per control, and the aliases it reads as controlled X
_BASIC_GATE_NAMES = frozenset({"I", "X", "Y", "Z", "H", "S", "T", "RX", "RY", "RZ", "U1", "U2", "U3", "SWAP"})
_CONTROLLED_X_ALIASES = {"CNOT": 1, "Toffoli": 2}

# Fewest points a line can be fitted through
_MIN_FIT_POINTS = 2


def _mitigable_readout(readout: Readout[Any, Any, Any], algorithm: str) -> Readout[Any, Any, Any]:
    """Keep the expectation and sampling parts of ``readout``, the ones an error-cancelling mitigation can correct.

    Args:
        readout (Readout): The readout requested by the user.
        algorithm (str): Name of the calling algorithm, for messages.

    Returns:
        Readout: A readout containing only the requested expectation values and sampling.

    Raises:
        ValueError: If ``readout`` requests neither expectation values nor sampling.
    """
    if readout.expectation is None and readout.sampling is None:
        raise ValueError(
            f"{algorithm} mitigates expectation values and sampled probabilities, so the readout must include "
            "with_expectation() or with_sampling()."
        )
    if readout.state_tomography is not None:
        logger.warning("[{}] A state cannot be mitigated; ignoring the state tomography readout.", algorithm)
    mitigable: Readout[Any, Any, Any] = Readout()
    if readout.expectation is not None:
        mitigable = mitigable.with_expectation(
            observables=readout.expectation.observables, nshots=readout.expectation.nshots
        )
    if readout.sampling is not None:
        mitigable = mitigable.with_sampling(
            nshots=readout.sampling.nshots, expand_samples=readout.sampling.expand_samples
        )
    return mitigable


def _readout_values(
    results: list[FunctionalResult[Any, Any, Any]], readout: Readout[Any, Any, Any]
) -> tuple[np.ndarray, list[str]]:
    """Stack the expectation values, then the frequency of every bitstring sampled by any result, of each result.

    Frequencies of the samples are used rather than ``get_probabilities()``, which some backends compute exactly from
    the state, so that the values always carry the shot noise the mitigations account for.

    Args:
        results (list[FunctionalResult]): Results of executing ``readout``.
        readout (Readout): The readout the results were executed with.

    Returns:
        tuple[np.ndarray, list[str]]: One row of values per result, and the bitstring of each probability column.
    """
    probabilities: list[dict[str, float]] = []
    for result in results:
        samples = result.get_samples() if readout.sampling is not None else {}
        nshots = sum(samples.values())
        probabilities.append({bitstring: count / nshots for bitstring, count in samples.items()})
    bitstrings = sorted({bitstring for distribution in probabilities for bitstring in distribution})
    rows = []
    for result, distribution in zip(results, probabilities, strict=True):
        expectations = result.get_expectation_values() if readout.expectation is not None else []
        rows.append([*expectations, *(distribution.get(bitstring, 0.0) for bitstring in bitstrings)])
    return np.array(rows, dtype=float), bitstrings


def _nearest_sampling(quasi_probabilities: dict[str, float], nshots: int) -> SamplingReadoutResult:
    """Build the sampling result of the probability distribution nearest to some quasi-probabilities.

    The distribution is the nearest in Euclidean norm over the given bitstrings (Smolin, Gambetta and Smith, PRL 108,
    070502), and its counts are its probabilities scaled to ``nshots`` and rounded by largest remainder, so they still
    total ``nshots``.

    Args:
        quasi_probabilities (dict[str, float]): Quasi-probability of each bitstring, possibly negative; bitstrings
            left out are zero.
        nshots (int): Number of shots the counts total.

    Returns:
        SamplingReadoutResult: The counts and probabilities of the nearest distribution, omitting zeros.
    """
    bitstrings = list(quasi_probabilities)
    quasi = np.array([quasi_probabilities[bitstring] for bitstring in bitstrings], dtype=float)
    # Shifting onto unit total first keeps the projection the nearest, as the distributions all lie in that plane
    quasi += (1 - quasi.sum()) / quasi.size
    order = np.argsort(quasi)
    sorted_quasi = quasi[order]
    deficit = 0.0
    cut = 0
    while cut < sorted_quasi.size and sorted_quasi[cut] + deficit / (sorted_quasi.size - cut) < 0:
        deficit += sorted_quasi[cut]
        sorted_quasi[cut] = 0.0
        cut += 1
    sorted_quasi[cut:] += deficit / (sorted_quasi.size - cut)
    probabilities = np.empty_like(quasi)
    probabilities[order] = sorted_quasi

    counts = np.floor(probabilities * nshots).astype(int)
    counts[np.argsort(counts - probabilities * nshots)[: nshots - int(counts.sum())]] += 1
    return SamplingReadoutResult(
        samples={bitstring: int(count) for bitstring, count in zip(bitstrings, counts, strict=True) if count},
        probabilities={
            bitstring: float(probability)
            for bitstring, probability in zip(bitstrings, probabilities, strict=True)
            if probability > 0
        },
    )


def _mitigated_readout(
    values: np.ndarray, bitstrings: list[str], readout: Readout[Any, Any, Any]
) -> ReadoutCompositeResults[Any, Any, Any]:
    """Split mitigated values stacked as by :func:`_readout_values` back into readout results.

    Args:
        values (np.ndarray): The mitigated expectation values, then the mitigated probability of each bitstring.
        bitstrings (list[str]): The bitstring of each probability.
        readout (Readout): The readout the values were mitigated for.

    Returns:
        ReadoutCompositeResults: The mitigated expectation values and the sampling of the nearest distribution to
            the mitigated probabilities.
    """
    nexpectations = values.size - len(bitstrings)
    parts: list[SamplingReadoutResult | ExpectationReadoutResult] = []
    if readout.expectation is not None:
        parts.append(ExpectationReadoutResult.from_expectations([float(value) for value in values[:nexpectations]]))
    if readout.sampling is not None:
        quasi_probabilities = dict(zip(bitstrings, values[nexpectations:], strict=True))
        parts.append(_nearest_sampling(quasi_probabilities, readout.sampling.nshots))
    return ReadoutCompositeResults.from_list(parts)


def _inverse_gate(gate: Gate) -> Gate:
    """Build the inverse of a unitary gate, keeping its gate type whenever possible.

    Per-gate noise is keyed on the gate type, so an inverse of the same type (such as ``RX(-theta)``) receives the same
    noise as the original gate, which is what gate folding relies on. Gates without such an inverse fall back to
    :class:`~qilisdk.digital.gates.Adjoint`.

    Args:
        gate (Gate): The gate to invert.

    Returns:
        Gate: A gate implementing the inverse unitary.
    """
    if isinstance(gate, _SELF_INVERSE_GATES):
        return gate
    if isinstance(gate, (RX, RY)):
        return type(gate)(gate.qubits[0], theta=-gate.theta)
    if isinstance(gate, (RZ, U1)):
        return type(gate)(gate.qubits[0], phi=-gate.phi)
    if isinstance(gate, U3):
        return U3(gate.qubits[0], theta=-gate.theta, phi=-gate.gamma, gamma=-gate.phi)
    if isinstance(gate, Controlled):
        inverse = _inverse_gate(gate.basic_gate)
        if isinstance(inverse, BasicGate):
            return Controlled(*gate.control_qubits, basic_gate=inverse)
    elif isinstance(gate, Adjoint):
        return gate.basic_gate
    # Adjoint only uses the wrapped gate's matrix and qubits, so it can invert modified gates too
    return Adjoint(cast("BasicGate", gate))


def _gate_key(name: str) -> tuple[str, int]:
    """Base gate and number of controls of a gate name, as QiliSim matches per-gate noise to the gates of a circuit.

    A name is read as a controlled gate when it is a basic gate name prefixed with one "C" per control, such as
    ``CCZ`` or ``CX``, or one of the aliases ``CNOT`` and ``Toffoli``, so that noise added for ``CNOT`` also applies to
    ``Controlled(0, basic_gate=X(1))``. Any other name is its own base gate, with no controls.

    Args:
        name (str): The name of a gate, or of a gate type.

    Returns:
        tuple[str, int]: The base gate name and the number of controls.
    """
    if name in _CONTROLLED_X_ALIASES:
        return "X", _CONTROLLED_X_ALIASES[name]
    base = name.lstrip("C")
    if base != name and base in _BASIC_GATE_NAMES:
        return base, len(name) - len(base)
    return name, 0


def _pauli_fidelities(noise_model: NoiseModel, gate_key: tuple[str, int], qubit: int) -> np.ndarray:
    """Pauli transfer eigenvalues of the Pauli-channel noise a gate leaves on ``qubit``.

    Args:
        noise_model (NoiseModel): The noise model to read.
        gate_key (tuple[str, int]): The base gate name and number of controls of the noisy gate, as ``_gate_key``
            gives them.
        qubit (int): One of the qubits the gate acts on.

    Returns:
        np.ndarray: The eigenvalues for the Paulis I, X, Y and Z, all ones for a noiseless gate.
    """
    fidelities = np.ones(4)
    # Iterate rather than index, since indexing these defaultdicts would add keys to the user's noise model
    for noise in (
        *noise_model.global_noise,
        *(
            noise
            for gate_type, noises in noise_model.per_gate_noise.items()
            if _gate_key(gate_type.__name__) == gate_key
            for noise in noises
        ),
        *noise_model.per_qubit_noise.get(qubit, []),
        *(
            noise
            for (gate_type, noise_qubit), noises in noise_model.per_gate_per_qubit_noise.items()
            if noise_qubit == qubit and _gate_key(gate_type.__name__) == gate_key
            for noise in noises
        ),
    ):
        if isinstance(noise, PauliChannel):
            probabilities = np.array([1 - noise.pX - noise.pY - noise.pZ, noise.pX, noise.pY, noise.pZ])
            fidelities *= _PAULI_SIGNS @ probabilities
    return fidelities


def _resolve_noise_model(noise_model: NoiseModel | None, backend: Backend, algorithm: str) -> NoiseModel:
    """Return the noise model given to an algorithm, or else the one of the backend it is executed on.

    Args:
        noise_model (NoiseModel | None): The noise model given to the algorithm, if any.
        backend (Backend): The backend the algorithm is executed on.
        algorithm (str): Name of the calling algorithm, for messages.

    Returns:
        NoiseModel: The noise model to mitigate.

    Raises:
        ValueError: If neither the algorithm nor the backend has a noise model.
    """
    if noise_model is not None:
        return noise_model
    if backend.noise_model is not None:
        return backend.noise_model
    raise ValueError(
        f"{algorithm} needs to know the noise it mitigates, but neither it nor {type(backend).__name__} was given a "
        "noise model. Pass one to the algorithm, or execute it on a backend constructed with one."
    )


@yaml.register_class
class ZeroNoiseExtrapolation(Algorithm):
    """Estimate noiseless expectation values and probabilities by amplifying the noise of a circuit and extrapolating.

    Each unitary gate ``G`` is folded into ``G (G^-1 G)^k``, which leaves the ideal circuit unchanged while
    multiplying the noise it accumulates by ``2k + 1``. The circuit is executed at several such noise scale factors,
    and the measured expectation values and bitstring probabilities are extrapolated to a scale factor of zero, the
    probabilities then being replaced by the nearest probability distribution. Measurements are never folded.
    Probabilities decay towards a uniform distribution rather than zero, so exponential extrapolation fits them
    linearly instead.

    Fractional scale factors are reached by folding an evenly spread subset of the gates one extra time. This only
    amplifies the noise by the requested factor if every gate is about as noisy as the others, so prefer odd integer
    scale factors when some gates (typically two-qubit ones) are much noisier.

    Where possible a gate is inverted with a gate of the same type (for example ``RX(-theta)`` for ``RX(theta)``), so
    noise attached to that gate type in a :class:`~qilisdk.noise.NoiseModel` is amplified as well. Gates with no such
    inverse (``S``, ``T``, ``U2``, ...) are inverted with an :class:`~qilisdk.digital.gates.Adjoint`, which only
    receives global and per-qubit noise.

    Example:
        .. code-block:: python

            from qilisdk.algorithms import ZeroNoiseExtrapolation
            from qilisdk.analog import Z
            from qilisdk.backends import QiliSim
            from qilisdk.digital import CNOT, Circuit, H
            from qilisdk.functionals import DigitalPropagation
            from qilisdk.noise import Depolarizing, NoiseModel
            from qilisdk.readout import Readout

            circuit = Circuit(2)
            circuit.add([H(0), CNOT(0, 1)])
            noise_model = NoiseModel()
            noise_model.add(Depolarizing(probability=0.02), gate=CNOT)

            zne = ZeroNoiseExtrapolation(DigitalPropagation(circuit), scale_factors=[1, 3, 5])
            result = QiliSim(noise_model=noise_model).execute(zne, Readout().with_expectation([Z(0) * Z(1)]))
            result.get_expectation_values()
    """

    def __init__(
        self,
        functional: DigitalPropagation,
        scale_factors: Sequence[float] = (1, 3, 5),
        extrapolation: Literal["richardson", "linear", "exponential"] = "richardson",
    ) -> None:
        """
        Args:
            functional (DigitalPropagation): The circuit whose expectation values and probabilities are mitigated.
            scale_factors (Sequence[float]): Noise scale factors to execute at, each at least 1. Odd integers fold
                every gate uniformly. Defaults to ``(1, 3, 5)``.
            extrapolation (Literal["richardson", "linear", "exponential"]): How expectation values are extrapolated
                to zero noise. ``"richardson"`` fits a polynomial through every point, ``"linear"`` a least-squares
                line, and ``"exponential"`` a decay ``a * exp(-b * scale)`` towards zero, which suits depolarizing
                noise. Defaults to ``"richardson"``.

        Raises:
            ValueError: If fewer than two distinct scale factors are given, any is below 1, or the extrapolation
                method is unknown.
        """
        if len(set(scale_factors)) < _MIN_FIT_POINTS:
            raise ValueError("At least two distinct scale factors are needed to extrapolate.")
        if any(scale_factor < 1 for scale_factor in scale_factors):
            raise ValueError("Scale factors must be at least 1, since noise can only be amplified.")
        if extrapolation not in {"richardson", "linear", "exponential"}:
            raise ValueError(f"Unknown extrapolation method '{extrapolation}'.")
        self._functional = functional
        self._scale_factors = [float(scale_factor) for scale_factor in scale_factors]
        self._extrapolation = extrapolation
        logger.debug(
            "[ZeroNoiseExtrapolation] Created with scale factors {} and {} extrapolation",
            self._scale_factors,
            extrapolation,
        )

    @property
    def functional(self) -> DigitalPropagation:
        """The circuit whose expectation values and probabilities are mitigated."""
        return self._functional

    @property
    def scale_factors(self) -> list[float]:
        """Requested noise scale factors."""
        return self._scale_factors

    @property
    def extrapolation(self) -> Literal["richardson", "linear", "exponential"]:
        """Method used to extrapolate to zero noise."""
        return self._extrapolation

    def fold_circuit(self, scale_factor: float) -> tuple[Circuit, float]:
        """Fold the wrapped circuit so that its noise is amplified by about ``scale_factor``.

        Args:
            scale_factor (float): Target noise scale factor, at least 1.

        Returns:
            tuple[Circuit, float]: The folded circuit and the scale factor it actually realises, which is the ratio
                of its unitary gate count to that of the original circuit.

        Raises:
            ValueError: If the circuit has no unitary gates to fold.
        """
        gates = self._functional.circuit.gates
        unitary_indices = [index for index, gate in enumerate(gates) if not isinstance(gate, (M, Barrier))]
        if not unitary_indices:
            raise ValueError("Zero-noise extrapolation needs a circuit with at least one unitary gate to fold.")
        ngates = len(unitary_indices)
        total_folds = round((scale_factor - 1) * ngates / 2)
        folds_per_gate, extra_folds = divmod(total_folds, ngates)
        extra_folded = {unitary_indices[(2 * i + 1) * ngates // (2 * extra_folds)] for i in range(extra_folds)}

        folded = Circuit(self._functional.circuit.nqubits)
        for index, gate in enumerate(gates):
            folded.add(gate)
            if isinstance(gate, (M, Barrier)):
                continue
            nfolds = folds_per_gate + (index in extra_folded)
            if nfolds:
                inverse = _inverse_gate(gate)
                for _ in range(nfolds):
                    folded.add([inverse, gate])
        return folded, (ngates + 2 * total_folds) / ngates

    def _execute(self, backend: Backend, readout: Readout[Any, Any, Any]) -> ModifiedResult:
        """Execute the folded circuits on ``backend`` and extrapolate their results to zero noise.

        Args:
            backend (Backend): The backend the folded circuits are executed on.
            readout (Readout): The readout, whose expectation values and sampling are mitigated.

        Returns:
            ModifiedResult: The extrapolated expectation values and samples, with the execution at each scale
                factor as the original results and the scale factor each realised as ``scale_factors`` in the metadata.

        Raises:
            ValueError: If the readout has neither expectation values nor sampling, or two scale factors fold to the
                same circuit.
        """
        logger.info("[ZeroNoiseExtrapolation] Executing at {} scale factors", len(self._scale_factors))
        mitigable = _mitigable_readout(readout, "ZeroNoiseExtrapolation")

        folds = [self.fold_circuit(scale_factor) for scale_factor in self._scale_factors]
        realised = [realised_scale for _, realised_scale in folds]
        if len(set(realised)) < len(realised):
            raise ValueError(
                f"Scale factors {self._scale_factors} fold to the non-distinct factors {realised} on a circuit this "
                "short; choose scale factors further apart."
            )
        partial = [scale for scale in realised if scale % 2 != 1]
        if partial:
            logger.warning(
                "[ZeroNoiseExtrapolation] Avoid non-odd scale factors {} when gates have very different noise levels.",
                partial,
            )

        noisy_results: list[FunctionalResult[Any, Any, Any]] = []
        for scale_factor, (folded, realised_scale) in zip(self._scale_factors, folds, strict=True):
            logger.debug(
                "[ZeroNoiseExtrapolation] Scale factor {} realised as {:.6g} ({} gates)",
                scale_factor,
                realised_scale,
                len(folded.gates),
            )
            noisy_results.append(backend.execute(DigitalPropagation(folded, self._functional.initial_state), mitigable))

        scales = np.array(realised)
        values, bitstrings = _readout_values(noisy_results, mitigable)
        if self._extrapolation == "richardson":
            # Lagrange weights of the interpolating polynomial evaluated at zero
            weights = np.array(
                [np.prod([s_j / (s_j - s_i) for j, s_j in enumerate(scales) if j != i]) for i, s_i in enumerate(scales)]
            )
            mitigated = weights @ values
        elif self._extrapolation == "linear":
            mitigated = np.polyfit(scales, values, 1)[-1]
        else:
            mitigated = np.polyfit(scales, values, 1)[-1]
            if bitstrings:
                logger.warning(
                    "[ZeroNoiseExtrapolation] Probabilities decay towards a uniform distribution rather than zero, so "
                    "they are extrapolated linearly instead of exponentially."
                )
            for k, column in enumerate(values.T[: values.shape[1] - len(bitstrings)]):
                signs = np.sign(column)
                if np.all(signs == signs[0]) and signs[0] != 0:
                    mitigated[k] = signs[0] * np.exp(np.polyfit(scales, np.log(np.abs(column)), 1)[-1])
                else:
                    logger.warning(
                        "[ZeroNoiseExtrapolation] Expectation value {} changes sign or vanishes across scale "
                        "factors, so it cannot be fitted by an exponential; extrapolating it linearly instead.",
                        k,
                    )

        logger.info("[ZeroNoiseExtrapolation] Finished")
        return ModifiedResult(
            _mitigated_readout(mitigated, bitstrings, mitigable),
            original_results=noisy_results,
            metadata={"scale_factors": realised},
        )


@yaml.register_class
class ProbabilisticErrorCancellation(Algorithm):
    """Cancel known Pauli noise by sampling circuits from a quasi-probability decomposition of its inverse.

    After every noisy gate, the noise on each of its qubits is a Pauli channel ``N``, built from the
    :class:`~qilisdk.noise.PauliChannel` noise (including :class:`~qilisdk.noise.Depolarizing`,
    :class:`~qilisdk.noise.BitFlip` and :class:`~qilisdk.noise.PhaseFlip`) that the noise model attaches to it, whether
    globally, per gate type, per qubit or per gate type and qubit. Its inverse is written as a quasi-probability
    combination ``sum_P c_P P`` of Pauli corrections inserted after the gate. Circuits are sampled with probability
    ``|c_P| / gamma``, and their expectation values and bitstring probabilities are recombined with the signs of
    ``c_P`` and the overhead ``gamma = prod sum_P |c_P|``, the probabilities then being replaced by the nearest
    probability distribution.

    The correction gates are themselves noisy gates of the noise model, so the decomposition is solved for corrections
    that include their own noise. Other noise types cannot be cancelled and are ignored with a warning, while
    readout noise is ignored silently; correct it with :class:`ReadoutMitigation`.

    The noise model is the one given here or, if none is, the noise model of the backend the algorithm is executed on.
    The mitigation is exact only if it matches the actual noise of the backend.

    Example:
        .. code-block:: python

            from qilisdk.algorithms import ProbabilisticErrorCancellation
            from qilisdk.analog import Z
            from qilisdk.backends import QiliSim
            from qilisdk.digital import CNOT, Circuit, H
            from qilisdk.functionals import DigitalPropagation
            from qilisdk.noise import Depolarizing, NoiseModel
            from qilisdk.readout import Readout

            circuit = Circuit(2)
            circuit.add([H(0), CNOT(0, 1)])
            noise_model = NoiseModel()
            noise_model.add(Depolarizing(probability=0.02), gate=CNOT)

            # Cancel the noise model of the backend, or pass one as the second argument
            pec = ProbabilisticErrorCancellation(DigitalPropagation(circuit), num_circuits=1000, seed=7)
            result = QiliSim(noise_model=noise_model).execute(pec, Readout().with_expectation([Z(0) * Z(1)]))
            result.get_expectation_values(), result.get_metadata()["standard_errors"]
    """

    def __init__(
        self,
        functional: DigitalPropagation,
        noise_model: NoiseModel | None = None,
        num_circuits: int = 1000,
        seed: int | None = None,
    ) -> None:
        """
        Args:
            functional (DigitalPropagation): The circuit whose expectation values and probabilities are mitigated.
            noise_model (NoiseModel | None): The noise to cancel, assumed to be the noise of the backend. If ``None``,
                the noise model of the backend is used. Defaults to ``None``.
            num_circuits (int): Number of circuits sampled from the quasi-probability distribution. Defaults to 1000.
            seed (int | None): Seed for sampling the circuits, so that each execution samples the same ones. If
                ``None``, the circuits differ between executions. Defaults to ``None``.

        Raises:
            ValueError: If ``num_circuits`` is not positive.
        """
        if num_circuits < 1:
            raise ValueError("num_circuits must be at least 1.")
        self._functional = functional
        self._noise_model = noise_model
        self._num_circuits = num_circuits
        self._seed = seed
        logger.debug("[ProbabilisticErrorCancellation] Created with {} circuits", num_circuits)

    @property
    def functional(self) -> DigitalPropagation:
        """The circuit whose expectation values and probabilities are mitigated."""
        return self._functional

    @property
    def noise_model(self) -> NoiseModel | None:
        """The noise to cancel, or ``None`` to cancel the noise model of the backend."""
        return self._noise_model

    @property
    def num_circuits(self) -> int:
        """Number of circuits sampled from the quasi-probability distribution."""
        return self._num_circuits

    @property
    def seed(self) -> int | None:
        """Seed used to sample the circuits."""
        return self._seed

    def _execute(self, backend: Backend, readout: Readout[Any, Any, Any]) -> ModifiedResult:
        """Sample circuits from the quasi-probability decomposition, execute them and recombine their results.

        Args:
            backend (Backend): The backend the sampled circuits are executed on.
            readout (Readout): The readout, whose expectation values and sampling are mitigated.

        Returns:
            ModifiedResult: The mitigated expectation values and samples, with the execution of each distinct
                sampled circuit as the original results and the ``standard_errors`` of the expectation values and
                ``probability_standard_errors`` of each bitstring, both including shot noise, the
                ``sampling_overhead``, ``num_circuits`` and ``noise_model`` in the metadata. The shot noise of an
                observable ``c_I + sum_k c_k P_k`` assumes each Pauli term is measured ``nshots`` times, giving the
                variance ``sum_k c_k^2 (1 - <P_k>^2) / nshots``; as only the observable's value is known, this is
                bounded by Cauchy-Schwarz, which is exact for a single Pauli string and conservative otherwise.

        Raises:
            ValueError: If the readout has neither expectation values nor sampling, there is no noise model, or the
                noise after a gate is not invertible.
        """
        logger.info("[ProbabilisticErrorCancellation] Executing with {} sampled circuits", self._num_circuits)
        mitigable = _mitigable_readout(readout, "ProbabilisticErrorCancellation")
        noise_model = _resolve_noise_model(self._noise_model, backend, "ProbabilisticErrorCancellation")
        noises: list[object] = [
            *noise_model.global_noise,
            *noise_model.non_markovian_noise,
            *(
                noise
                for noise_lists in (
                    noise_model.per_qubit_noise,
                    noise_model.per_gate_noise,
                    noise_model.per_gate_per_qubit_noise,
                    noise_model.global_perturbations,
                    noise_model.per_gate_perturbations,
                )
                for noise_list in noise_lists.values()
                for noise in noise_list
            ),
        ]
        unsupported = sorted(
            {type(noise).__name__ for noise in noises if not isinstance(noise, (PauliChannel, ReadoutAssignment))}
        )
        if unsupported:
            logger.warning(
                "[ProbabilisticErrorCancellation] Only Pauli-channel noise can be cancelled; ignoring {}.",
                ", ".join(unsupported),
            )
        circuit = self._functional.circuit

        # One location per noisy (gate, qubit) pair, with the quasi-probabilities of its I, X, Y, Z corrections
        locations: list[tuple[int, int]] = []
        quasi_probabilities: list[np.ndarray] = []
        unitary_gates = (
            (index, gate) for index, gate in enumerate(circuit.gates) if not isinstance(gate, (M, Barrier))
        )
        for index, gate, qubit in ((index, gate, qubit) for index, gate in unitary_gates for qubit in gate.qubits):
            gate_fidelities = _pauli_fidelities(noise_model, (_gate_key(gate.name)[0], len(gate.control_qubits)), qubit)
            if np.allclose(gate_fidelities, 1):
                continue
            if np.any(np.isclose(gate_fidelities, 0)):
                raise ValueError(
                    f"The noise after {gate.name} on qubit {qubit} erases a Pauli component, so it cannot be inverted."
                )
            # Column P holds the transfer eigenvalues of correction P followed by its own noise (none for I)
            correction_channels = np.column_stack(
                [
                    np.ones(4),
                    *(
                        _PAULI_SIGNS[p] * _pauli_fidelities(noise_model, (_PAULI_GATES[p].__name__, 0), qubit)
                        for p in range(1, 4)
                    ),
                ]
            )
            locations.append((index, qubit))
            quasi_probabilities.append(np.linalg.solve(correction_channels, 1 / gate_fidelities))

        rng = np.random.default_rng(self._seed)
        norms = np.array([np.abs(q).sum() for q in quasi_probabilities])
        sampling_overhead = float(np.prod(norms))
        choices = np.zeros((self._num_circuits, len(locations)), dtype=int)
        signs = np.ones(self._num_circuits)
        for k, (q, norm) in enumerate(zip(quasi_probabilities, norms, strict=True)):
            choices[:, k] = rng.choice(4, size=self._num_circuits, p=np.abs(q) / norm)
            signs *= np.sign(q[choices[:, k]])
        logger.debug(
            "[ProbabilisticErrorCancellation] {} noisy locations, sampling overhead {:.6g}",
            len(locations),
            sampling_overhead,
        )

        # Each distinct sampled circuit is executed once and reused for every sample that drew it
        corrections_after: dict[int, list[tuple[int, int]]] = {}
        for k, (index, qubit) in enumerate(locations):
            corrections_after.setdefault(index, []).append((k, qubit))
        distinct_rows = {key: row for row, key in enumerate(dict.fromkeys(map(tuple, choices.tolist())))}
        raw_results: list[FunctionalResult[Any, Any, Any]] = []
        for key in distinct_rows:
            sampled = Circuit(circuit.nqubits)
            for index, gate in enumerate(circuit.gates):
                sampled.add(gate)
                sampled.add([_PAULI_GATES[key[k]](qubit) for k, qubit in corrections_after.get(index, []) if key[k]])
            raw_results.append(backend.execute(DigitalPropagation(sampled, self._functional.initial_state), mitigable))

        values, bitstrings = _readout_values(raw_results, mitigable)
        sample_rows = [distinct_rows[tuple(row)] for row in choices.tolist()]
        estimates = sampling_overhead * signs[:, None] * values[sample_rows]
        means = estimates.mean(axis=0)
        errors = (
            estimates.std(axis=0, ddof=1) / np.sqrt(self._num_circuits)
            if self._num_circuits > 1
            else np.zeros_like(means)
        )
        nexpectations = values.shape[1] - len(bitstrings)
        # Samples drawing the same circuit share its shots, so their shot noise does not average out
        weights = np.bincount(sample_rows, weights=signs) * sampling_overhead / self._num_circuits
        if mitigable.expectation is not None and mitigable.expectation.nshots > 0:
            # Shot variance sum_k c_k^2 (1 - <P_k>^2) / nshots of each observable, bounded via Cauchy-Schwarz
            shot_variances = np.zeros(nexpectations)
            for k, observable in enumerate(mitigable.expectation.observables):
                hamiltonian = (
                    observable if isinstance(observable, Hamiltonian) else Hamiltonian.from_qtensor(observable)
                )
                identity = sum(
                    coefficient.real
                    for coefficient, operators in hamiltonian
                    if all(isinstance(op, PauliI) for op in operators)
                )
                squared = [
                    abs(coefficient) ** 2
                    for coefficient, operators in hamiltonian
                    if not all(isinstance(op, PauliI) for op in operators)
                ]
                if squared:
                    term_variances = (sum(squared) - (values[:, k] - identity) ** 2 / len(squared)) / (
                        mitigable.expectation.nshots
                    )
                    shot_variances[k] = weights**2 @ np.maximum(term_variances, 0.0)
            errors[:nexpectations] = np.sqrt(errors[:nexpectations] ** 2 + shot_variances)
        if mitigable.sampling is not None:
            probabilities = values[:, nexpectations:]
            shot_variances = weights**2 @ (probabilities * (1 - probabilities)) / mitigable.sampling.nshots
            errors[nexpectations:] = np.sqrt(errors[nexpectations:] ** 2 + shot_variances)

        logger.info("[ProbabilisticErrorCancellation] Finished, {} distinct circuits executed", len(distinct_rows))
        return ModifiedResult(
            _mitigated_readout(means, bitstrings, mitigable),
            original_results=raw_results,
            metadata={
                "standard_errors": [float(value) for value in errors[:nexpectations]],
                "probability_standard_errors": dict(
                    zip(bitstrings, (float(value) for value in errors[nexpectations:]), strict=True)
                ),
                "sampling_overhead": sampling_overhead,
                "num_circuits": self._num_circuits,
                "noise_model": noise_model,
            },
        )


@yaml.register_class
class ReadoutMitigation(Algorithm):
    """Correct sampled probabilities for known readout assignment errors.

    The assignment matrix ``A[measured, prepared]`` of each measured qubit is built from the
    :class:`~qilisdk.noise.ReadoutAssignment` noise of the noise model, global or per qubit, and the sampled
    probabilities ``p`` of the wrapped functional are corrected to the probability distribution nearest to
    ``A^-1 p``, with ``A`` the tensor product of the per-qubit matrices.

    The noise model is the one given here or, if none is, the noise model of the backend the algorithm is executed on.
    Only the sampling readout is corrected; any other readout is returned unchanged. The corrected counts are the
    corrected probabilities scaled to the number of shots and rounded.

    Example:
        .. code-block:: python

            from qilisdk.algorithms import ReadoutMitigation
            from qilisdk.backends import QiliSim
            from qilisdk.digital import CNOT, Circuit, H
            from qilisdk.functionals import DigitalPropagation
            from qilisdk.noise import NoiseModel, ReadoutAssignment
            from qilisdk.readout import Readout

            circuit = Circuit(2)
            circuit.add([H(0), CNOT(0, 1)])
            noise_model = NoiseModel()
            noise_model.add(ReadoutAssignment(p01=0.05, p10=0.1))

            # Correct the readout noise of the backend, or pass a noise model as the second argument
            mitigation = ReadoutMitigation(DigitalPropagation(circuit))
            result = QiliSim(noise_model=noise_model).execute(mitigation, Readout().with_sampling(nshots=10_000))
            result.get_probabilities()
    """

    def __init__(
        self,
        functional: DigitalPropagation | AnalogEvolution,
        noise_model: NoiseModel | None = None,
    ) -> None:
        """
        Args:
            functional (DigitalPropagation | AnalogEvolution): The functional whose sampled probabilities are
                corrected.
            noise_model (NoiseModel | None): Model whose readout noise is corrected, assumed to be the readout noise of
                the backend. If ``None``, the noise model of the backend is used. Defaults to ``None``.
        """
        self._functional = functional
        self._noise_model = noise_model
        logger.debug("[ReadoutMitigation] Created")

    @property
    def functional(self) -> DigitalPropagation | AnalogEvolution:
        """The functional whose sampled probabilities are corrected."""
        return self._functional

    @property
    def noise_model(self) -> NoiseModel | None:
        """The readout noise to correct, or ``None`` to correct the noise model of the backend."""
        return self._noise_model

    def _execute(self, backend: Backend, readout: Readout[Any, Any, Any]) -> ModifiedResult:
        """Execute the functional on ``backend`` and correct its sampled probabilities.

        Args:
            backend (Backend): The backend the functional is executed on.
            readout (Readout): The readout, whose sampling is corrected.

        Returns:
            ModifiedResult: The corrected samples and probabilities, with any other readout unchanged, the
                uncorrected execution as the original result and the ``assignment_matrices`` and ``noise_model`` in
                the metadata.

        Raises:
            ValueError: If the readout has no sampling, there is no noise model, the readout errors of a measured
                qubit cannot be inverted, or the sampled bitstrings do not match the measured qubits.
        """
        if readout.sampling is None:
            raise ValueError(
                "ReadoutMitigation corrects sampled probabilities, so the readout must include with_sampling()."
            )
        noise_model = _resolve_noise_model(self._noise_model, backend, "ReadoutMitigation")
        logger.info("[ReadoutMitigation] Executing")

        if isinstance(self._functional, DigitalPropagation):
            measured = sorted(
                {q for gate in self._functional.circuit.gates if isinstance(gate, M) for q in gate.qubits}
            ) or list(range(self._functional.circuit.nqubits))
        else:
            measured = list(range(self._functional.schedule.nqubits))

        raw_result = backend.execute(self._functional, readout)
        samples = raw_result.get_samples()
        template = next(iter(samples))
        positions = [i for i, char in enumerate(template) if char in "01"]
        nmeasured = len(positions)
        if nmeasured != len(measured):
            raise ValueError(
                f"Sampled bitstrings have {nmeasured} measured bits but {len(measured)} qubits are measured, so they "
                "cannot be matched to the readout noise of each qubit."
            )

        # As on every backend, the larger of the global and per-qubit error rates applies, the last one added of each
        global_assignment = next(
            (noise for noise in reversed(noise_model.global_noise) if isinstance(noise, ReadoutAssignment)), None
        )
        assignment_matrices = []
        for qubit in measured:
            qubit_assignment = next(
                (
                    noise
                    for noise in reversed(noise_model.per_qubit_noise.get(qubit, []))
                    if isinstance(noise, ReadoutAssignment)
                ),
                None,
            )
            assignments = [a for a in (global_assignment, qubit_assignment) if a is not None]
            p01 = max((assignment.p01 for assignment in assignments), default=0.0)
            p10 = max((assignment.p10 for assignment in assignments), default=0.0)
            if np.isclose(p01 + p10, 1):
                raise ValueError(
                    f"The readout of qubit {qubit} has p01 + p10 = 1, so its outcome does not depend on the state and "
                    "its readout errors cannot be inverted."
                )
            assignment_matrices.append(np.array([[1 - p01, p10], [p01, 1 - p10]]))

        quasi = np.zeros(1 << nmeasured)
        for bitstring, count in samples.items():
            quasi[int("".join(bitstring[i] for i in positions), 2)] += count
        quasi = (quasi / quasi.sum()).reshape((2,) * nmeasured)
        for j, matrix in enumerate(assignment_matrices):
            quasi = np.moveaxis(np.tensordot(np.linalg.inv(matrix), quasi, axes=([1], [j])), 0, j)
        quasi = quasi.reshape(-1)

        quasi_probabilities: dict[str, float] = {}
        for state in np.flatnonzero(quasi):
            chars = list(template)
            for i, bit in zip(positions, format(state, f"0{nmeasured}b"), strict=True):
                chars[i] = bit
            quasi_probabilities["".join(chars)] = float(quasi[state])

        logger.info("[ReadoutMitigation] Finished")
        return ModifiedResult(
            replace(
                raw_result.readout_results,
                sampling=_nearest_sampling(quasi_probabilities, sum(samples.values())),
            ),
            original_results=[raw_result],
            metadata={"assignment_matrices": assignment_matrices, "noise_model": noise_model},
        )
