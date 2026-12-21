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

import inspect
import re
from collections import defaultdict
from copy import deepcopy
from typing import NamedTuple, TypeAlias, TypeVar, cast, overload

import numpy as np
from loguru import logger

from qilisdk.digital import CNOT, RX, RY, RZ, BasicGate, Circuit, Gate, H
from qilisdk.utils.visualization import NoiseModelStyle

from .environment_noise import EnvironmentNoise, _qubits
from .noise import Noise
from .noise_config import NoiseConfig
from .parameter_perturbation import ParameterPerturbation
from .protocols import AttachmentScope
from .readout_assignment import ReadoutAssignment

Qubit: TypeAlias = int
GateType: TypeAlias = type[Gate]
ParameterName: TypeAlias = str

TNoise = TypeVar("TNoise", bound=Noise)
TParameterPerturbation = TypeVar("TParameterPerturbation", bound=ParameterPerturbation)


class ErrorBudget(NamedTuple):
    """How much each element of a noise model lowers the fidelity of some circuits, from :meth:`NoiseModel.error_budget`."""

    fidelity: float
    """Average fidelity of the circuits under the full noise model."""
    contributions: dict[str, float]
    """Fidelity gained by removing each element of the model, keyed by a label naming the element."""
    circuits: list[Circuit]
    """The circuits the fidelities were averaged over."""


def _gate_qubit_count(gate: GateType) -> int | None:
    """Return the number of qubits a gate type acts on, read from the qubits its constructor takes.

    Args:
        gate (type[Gate]): The gate type.

    Returns:
        int | None: The number of qubits, or ``None`` if the constructor takes a variable number of them.
    """
    parameters = list(inspect.signature(gate.__init__).parameters.values())[1:]
    if any(parameter.kind is inspect.Parameter.VAR_POSITIONAL for parameter in parameters):
        return None
    return sum(parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for parameter in parameters)


class NoiseModel:
    """Container for noise sources and parameter perturbations.

    Stores global, per-qubit, and per-gate noise along with parameter-level
    perturbations for later application in backends.
    """

    def __init__(self, noise_config: NoiseConfig | None = None) -> None:
        # configuration
        if noise_config is not None:
            self._noise_config = noise_config
        else:
            self._noise_config = NoiseConfig()

        # noises
        self._global_noise: list[Noise] = []
        self._per_qubit_noise: dict[Qubit, list[Noise]] = defaultdict(list)
        self._per_gate_noise: dict[GateType, list[Noise]] = defaultdict(list)
        self._per_gate_per_qubit_noise: dict[tuple[GateType, Qubit], list[Noise]] = defaultdict(list)

        # parameter perturbations
        self._global_perturbations: dict[ParameterName, list[ParameterPerturbation]] = defaultdict(list)
        self._per_gate_perturbations: dict[tuple[GateType, ParameterName], list[ParameterPerturbation]] = defaultdict(
            list
        )

    @property
    def noise_config(self) -> NoiseConfig:
        """Return the noise configuration.

        Returns:
            NoiseConfig: The noise configuration instance.
        """
        return self._noise_config

    @property
    def global_noise(self) -> list[Noise]:
        """Return the list of globally applied noise sources.

        Returns:
            list[Noise]: Noise sources applied to all operations.
        """
        return self._global_noise

    @property
    def non_markovian_noise(self) -> list[EnvironmentNoise]:
        """Return the non-Markovian noise sources, which cannot be applied as independent per-gate channels.

        Returns:
            list[EnvironmentNoise]: The non-Markovian noise sources in the global noise.
        """
        return [noise for noise in self._global_noise if isinstance(noise, EnvironmentNoise)]

    @property
    def per_qubit_noise(self) -> dict[Qubit, list[Noise]]:
        """Return the per-qubit noise mapping.

        Returns:
            dict[int, list[Noise]]: Noise sources keyed by qubit index.
        """
        return self._per_qubit_noise

    @property
    def per_gate_noise(self) -> dict[GateType, list[Noise]]:
        """Return the per-gate-type noise mapping.

        Returns:
            dict[type[Gate], list[Noise]]: Noise sources keyed by gate type.
        """
        return self._per_gate_noise

    @property
    def per_gate_per_qubit_noise(self) -> dict[tuple[GateType, Qubit], list[Noise]]:
        """Return the per-gate-type and per-qubit noise mapping.

        Returns:
            dict[tuple[type[Gate], int], list[Noise]]: Noise sources keyed by gate type and qubit index.
        """
        return self._per_gate_per_qubit_noise

    @property
    def global_perturbations(self) -> dict[ParameterName, list[ParameterPerturbation]]:
        """Return the global parameter perturbation mapping.

        Returns:
            dict[str, list[ParameterPerturbation]]: Perturbations keyed by parameter name.
        """
        return self._global_perturbations

    @property
    def per_gate_perturbations(self) -> dict[tuple[GateType, ParameterName], list[ParameterPerturbation]]:
        """Return the per-gate-type parameter perturbation mapping.

        Returns:
            dict[tuple[type[Gate], str], list[ParameterPerturbation]]: Perturbations keyed by gate type and parameter.
        """
        return self._per_gate_perturbations

    # Overloads (typing)
    # -----------------------

    # Noise: global/per_qubit/per_gate_type
    @overload
    def add(self, noise: TNoise) -> None: ...
    @overload
    def add(self, noise: TNoise, *, qubits: list[Qubit]) -> None: ...
    @overload
    def add(self, noise: TNoise, *, gate: GateType) -> None: ...

    # ParameterPerturbation: global/per_gate_type
    @overload
    def add(self, noise: TParameterPerturbation, *, parameter: ParameterName) -> None: ...
    @overload
    def add(self, noise: TParameterPerturbation, *, gate: GateType, parameter: ParameterName) -> None: ...

    # -----------------------
    # Implementation
    # -----------------------

    def add(
        self,
        noise: Noise | ParameterPerturbation,
        *,
        qubits: list[Qubit] | None = None,
        gate: GateType | None = None,
        parameter: ParameterName | None = None,
    ) -> None:
        """Attach a noise source or parameter perturbation to the model.

        Args:
            noise (Noise | ParameterPerturbation): The noise or parameter perturbation instance to attach.
            qubits (list[int] | None): Target qubit index or indices for per-qubit noise attachments.
            gate (type[Gate] | None): Target gate type for per-gate noise or perturbation attachments.
            parameter (str | None): Target parameter name for perturbation attachments.

        Raises:
            ValueError: If the noise/perturbation does not allow the inferred scope.
        """
        if isinstance(noise, ParameterPerturbation):
            if qubits is not None:
                raise ValueError(f"{noise.__class__.__name__} cannot be applied to specific qubits.")
            self._add_parameter_perturbation(
                noise=noise,
                gate=gate,
                parameter=parameter,
            )
        else:
            self._add_noise(
                noise=noise,
                qubits=qubits,
                gate=gate,
                parameter=parameter,
            )

    @staticmethod
    def _check_scope_allowed(
        noise: Noise | ParameterPerturbation,
        scope: AttachmentScope,
    ) -> None:
        """Check if the noise/perturbation allows the given scope.

        Args:
            noise (Noise | ParameterPerturbation): The noise or parameter perturbation instance to check.
            scope (AttachmentScope): The scope to check.
        Raises:
            ValueError: If the noise/perturbation does not allow the given scope.
        """
        if scope not in noise.allowed_scopes():
            raise ValueError(f"{noise.__class__.__name__} cannot be added with scope '{scope.value}'.")

    def _add_noise(
        self,
        noise: Noise,
        *,
        qubits: list[Qubit] | None = None,
        gate: GateType | None = None,
        parameter: ParameterName | None = None,
    ) -> None:
        """Attach a noise source to the model.

        Args:
            noise (Noise): The noise instance to attach.
            qubits (list[int] | None): Target qubit index or indices for per-qubit noise attachments.
            gate (type[Gate] | None): Target gate type for per-gate noise attachments.
            parameter (str | None): Target parameter name for perturbation attachments.

        Raises:
            ValueError: If the noise does not allow the inferred scope.
        """
        if parameter is not None:
            raise ValueError(f"{noise.__class__.__name__} cannot be applied to parameters.")
        if qubits is None and gate is None:
            self._check_scope_allowed(noise, AttachmentScope.GLOBAL)
            self.global_noise.append(noise)
            logger.debug("[NoiseModel] Added global noise {}", noise.__class__.__name__)
            return
        if qubits is not None and gate is None:
            self._check_scope_allowed(noise, AttachmentScope.PER_QUBIT)
            for q in qubits:
                self.per_qubit_noise[q].append(noise)
            logger.debug("[NoiseModel] Added per-qubit noise {} on qubits {}", noise.__class__.__name__, qubits)
            return
        if qubits is None and gate is not None:
            self._check_scope_allowed(noise, AttachmentScope.PER_GATE_TYPE)
            self.per_gate_noise[gate].append(noise)
            logger.debug("[NoiseModel] Added per-gate noise {} on gate {}", noise.__class__.__name__, gate.__name__)
            return
        if qubits is not None and gate is not None:
            self._check_scope_allowed(noise, AttachmentScope.PER_GATE_TYPE_PER_QUBIT)
            for q in qubits:
                self.per_gate_per_qubit_noise[gate, q].append(noise)
            logger.debug(
                "[NoiseModel] Added per-gate per-qubit noise {} on gate {} qubits {}",
                noise.__class__.__name__,
                gate.__name__,
                qubits,
            )

    def _add_parameter_perturbation(
        self,
        noise: ParameterPerturbation,
        *,
        gate: GateType | None = None,
        parameter: ParameterName | None = None,
    ) -> None:
        """Attach a parameter perturbation to the model.

        Args:
            noise (ParameterPerturbation): The parameter perturbation instance to attach.
            gate (type[Gate] | None): Target gate type for per-gate perturbation attachments.
            parameter (str | None): Target parameter name for perturbation attachments.

        Raises:
            ValueError: If the perturbation does not allow the inferred scope.
        """
        if parameter is None:
            raise ValueError(f"{noise.__class__.__name__} requires a parameter name.")
        if gate is None:
            self._check_scope_allowed(noise, AttachmentScope.GLOBAL)
            self.global_perturbations[parameter].append(noise)
            logger.debug(
                "[NoiseModel] Added global perturbation {} on parameter {}", noise.__class__.__name__, parameter
            )
            return
        self._check_scope_allowed(noise, AttachmentScope.PER_GATE_TYPE)
        self.per_gate_perturbations[gate, parameter].append(noise)
        logger.debug(
            "[NoiseModel] Added per-gate perturbation {} on gate {} parameter {}",
            noise.__class__.__name__,
            gate.__name__,
            parameter,
        )

    def error_budget(
        self,
        circuit: Circuit | None = None,
        *,
        nqubits: int | None = None,
        ngates: int = 20,
        ncircuits: int = 5,
        seed: int | None = None,
    ) -> ErrorBudget:
        """Estimate how much each element of the noise model lowers the fidelity of a circuit, simulated with QiliSim.

        An element is a noise source or parameter perturbation together with where it is attached, so that the entries
        made by one call to :meth:`add` (such as a noise added on several qubits at once) form a single element. Equal
        noises (same ``repr``) attached to the same gate or parameter are merged into one element too.

        Each circuit is simulated exactly with the full model, with the model missing each element in turn, and
        without noise. The fidelity of a noisy run is the product of two factors:

        - the state fidelity ``<psi|rho|psi>`` of the noisy final state ``rho`` with the ideal final state ``psi``, which
          captures every noise acting on the state, and
        - the probability that every qubit is read out as measured, given the outcome probabilities of ``rho`` and the
          :class:`~qilisdk.noise.ReadoutAssignment` errors, which captures readout noise.

        The contribution of an element is the fidelity gained by removing it, averaged over the circuits. Noise sources
        interact, so the contributions need not sum to the total infidelity. Every model draws the same parameter
        perturbations, so the randomness of the perturbations cancels out of the differences between them, and the
        random state of the model's perturbations is left untouched.

        Args:
            circuit (Circuit | None): Circuit to evaluate the model on. If ``None``, ``ncircuits`` random circuits
                are generated instead, from the gates ``H``, ``RX``, ``RY``, ``RZ`` and ``CNOT`` plus every gate type the
                model attaches noise or perturbations to.
            nqubits (int | None): Number of qubits of the random circuits. Defaults to one more than the highest
                qubit the model refers to, and at least 2. Ignored when ``circuit`` is given.
            ngates (int): Number of gates of each random circuit. Ignored when ``circuit`` is given.
            ncircuits (int): Number of random circuits to average over. Ignored when ``circuit`` is given.
            seed (int | None): Seed for the random circuits and the simulator, for reproducible results.

        Returns:
            ErrorBudget: The average fidelity under the full model, the fidelity gained by removing each element
            (keyed by a label naming the element), and the circuits they were computed on.

        Raises:
            ValueError: If the noise model has no elements.
        """
        from qilisdk.backends import QiliSim  # ruff:ignore[import-outside-top-level]
        from qilisdk.backends.backend_config import ExecutionConfig  # ruff:ignore[import-outside-top-level]
        from qilisdk.functionals import DigitalPropagation  # ruff:ignore[import-outside-top-level]
        from qilisdk.readout import Readout  # ruff:ignore[import-outside-top-level]

        # Group the entries of every container into elements, each entry being (container, key, noise)
        elements: dict[str, list[tuple[str, object, Noise | ParameterPerturbation]]] = defaultdict(list)
        element_qubits: dict[str, list[Qubit]] = defaultdict(list)
        for noise in self._global_noise:
            elements[repr(noise)].append(("_global_noise", None, noise))
        for qubit, noises in self._per_qubit_noise.items():
            for noise in noises:
                elements[f"{noise!r} on qubits"].append(("_per_qubit_noise", qubit, noise))
                element_qubits[f"{noise!r} on qubits"].append(qubit)
        for gate, noises in self._per_gate_noise.items():
            for noise in noises:
                elements[f"{noise!r} on {gate.__name__}"].append(("_per_gate_noise", gate, noise))
        for (gate, qubit), noises in self._per_gate_per_qubit_noise.items():
            for noise in noises:
                elements[f"{noise!r} on {gate.__name__} qubits"].append(
                    ("_per_gate_per_qubit_noise", (gate, qubit), noise)
                )
                element_qubits[f"{noise!r} on {gate.__name__} qubits"].append(qubit)
        for parameter, perturbations in self._global_perturbations.items():
            for perturbation in perturbations:
                elements[f"{perturbation!r} on {parameter}"].append(("_global_perturbations", parameter, perturbation))
        for (gate, parameter), perturbations in self._per_gate_perturbations.items():
            for perturbation in perturbations:
                elements[f"{perturbation!r} on {gate.__name__}.{parameter}"].append(
                    ("_per_gate_perturbations", (gate, parameter), perturbation)
                )
        if not elements:
            raise ValueError("The noise model has no elements to evaluate.")
        # Numbers are shortened to 3 significant figures, so that labels stay readable in a legend
        labels = {
            label: re.sub(
                r"\d+\.\d+(?:e[-+]?\d+)?",
                lambda number: f"{float(number.group()):.3g}",
                f"{label} {', '.join(str(q) for q in sorted(set(element_qubits[label])))}"
                if label in element_qubits
                else label,
            )
            for label in elements
        }

        # Build the circuits, by default random ones over the model's qubits and gate types
        if circuit is not None:
            circuits = [circuit]
        else:
            referenced_qubits = {*self._per_qubit_noise, *(qubit for _, qubit in self._per_gate_per_qubit_noise)}
            for environment in self.non_markovian_noise:
                referenced_qubits.update(*(_qubits(system_operator) for _, system_operator, _ in environment.couplings))
            nqubits = nqubits or max(2, max(referenced_qubits, default=0) + 1)
            # Circuit.random builds any gate class from its qubits and parameters, not only basic gates
            gate_types = cast(
                "set[type[BasicGate]]",
                {
                    H,
                    RX,
                    RY,
                    RZ,
                    CNOT,
                    *(
                        gate
                        for gate in (
                            *self._per_gate_noise,
                            *(gate for gate, _ in self._per_gate_per_qubit_noise),
                            *(gate for gate, _ in self._per_gate_perturbations),
                        )
                        if _gate_qubit_count(gate) in {1, 2}
                    ),
                },
            )
            single_qubit_gates = {gate for gate in gate_types if _gate_qubit_count(gate) == 1}
            two_qubit_gates = gate_types - single_qubit_gates
            circuits = [
                Circuit.random(
                    nqubits,
                    single_qubit_gates,
                    two_qubit_gates,
                    ngates,
                    seed=None if seed is None else seed + i,
                )
                for i in range(ncircuits)
            ]
        logger.info(
            "[NoiseModel] Evaluating the error budget of {} elements over {} circuits", len(elements), len(circuits)
        )

        readout = Readout().with_state_tomography()
        ideal_states = [
            QiliSim(execution_config=ExecutionConfig(seed=seed))
            .execute(DigitalPropagation(c), readout)
            .get_state()
            .as_density_matrix()
            .dense()
            for c in circuits
        ]

        def average_fidelity(model: NoiseModel) -> float:
            # A fresh copy draws the same parameter perturbations for every model, so that their randomness cancels out
            model = deepcopy(model)
            # Readout errors are only applied when sampling, so their effect is added from the exact probabilities
            global_readout = next(
                (noise for noise in reversed(model.global_noise) if isinstance(noise, ReadoutAssignment)), None
            )
            backend = QiliSim(noise_model=model, execution_config=ExecutionConfig(seed=seed))
            total = 0.0
            for c, ideal in zip(circuits, ideal_states):
                rho = backend.execute(DigitalPropagation(c), readout).get_state().as_density_matrix().dense()
                state_fidelity = float(np.real(np.trace(ideal @ rho)))
                correct_readout = np.clip(np.real(np.diag(rho)), 0.0, None).reshape((2,) * c.nqubits)
                for q in range(c.nqubits):
                    qubit_readout = next(
                        (
                            noise
                            for noise in reversed(model.per_qubit_noise.get(q, []))
                            if isinstance(noise, ReadoutAssignment)
                        ),
                        None,
                    )
                    # As in QiliSim, the larger of the global and per-qubit error probabilities applies
                    readouts = [r for r in (global_readout, qubit_readout) if r is not None]
                    p01 = max((r.p01 for r in readouts), default=0.0)
                    p10 = max((r.p10 for r in readouts), default=0.0)
                    correct_readout = np.moveaxis(np.moveaxis(correct_readout, q, -1) * [1 - p01, 1 - p10], -1, q)
                total += state_fidelity * float(np.sum(correct_readout))
            return total / len(circuits)

        full_fidelity = average_fidelity(self)
        contributions: dict[str, float] = {}
        for label, entries in elements.items():
            removed = {(container, key, id(noise)) for container, key, noise in entries}
            reduced = NoiseModel(self._noise_config)
            reduced._global_noise = [n for n in self._global_noise if ("_global_noise", None, id(n)) not in removed]
            for container in (
                "_per_qubit_noise",
                "_per_gate_noise",
                "_per_gate_per_qubit_noise",
                "_global_perturbations",
                "_per_gate_perturbations",
            ):
                for key, noises in getattr(self, container).items():
                    kept = [n for n in noises if (container, key, id(n)) not in removed]
                    if kept:
                        getattr(reduced, container)[key] = kept
            contributions[labels[label]] = average_fidelity(reduced) - full_fidelity
            logger.debug(
                "[NoiseModel] Removing {} raises the fidelity by {}", labels[label], contributions[labels[label]]
            )
        return ErrorBudget(full_fidelity, contributions, circuits)

    def draw(
        self,
        style: NoiseModelStyle | None = None,
        filepath: str | None = None,
        *,
        circuit: Circuit | None = None,
        nqubits: int | None = None,
        ngates: int = 20,
        ncircuits: int = 5,
        seed: int | None = None,
    ) -> None:
        """Draw a pie chart of how much each element of the noise model lowers the fidelity of a circuit.

        The contributions are computed with :meth:`error_budget`, which simulates the circuits with QiliSim once
        with the full model and once without each element, and each slice is an element's share of their sum. A
        subtitle names the circuits, unless the style sets its own. An
        element whose removal does not raise the fidelity has no slice. If ``filepath`` is given, the figure is saved
        to disk (the output format is inferred from the file extension, e.g. ``.png``, ``.pdf``, ``.svg``), otherwise
        it is shown.

        Args:
            style (NoiseModelStyle | None): Visual style configuration applied to the plot. If not provided, the
                default :class:`NoiseModelStyle` is used.
            filepath (str | None): Destination file path for the rendered figure. If ``None``, the figure is shown.
            circuit (Circuit | None): Circuit to evaluate the model on. If ``None``, random circuits are used.
            nqubits (int | None): Number of qubits of the random circuits. See :meth:`error_budget`.
            ngates (int): Number of gates of each random circuit.
            ncircuits (int): Number of random circuits to average over.
            seed (int | None): Seed for the random circuits and the simulator, for reproducible results.
        """
        from qilisdk.utils.visualization.noise_model_renderers import (  # ruff:ignore[import-outside-top-level]
            MatplotlibNoiseModelRenderer,
        )

        budget = self.error_budget(circuit, nqubits=nqubits, ngates=ngates, ncircuits=ncircuits, seed=seed)
        first = budget.circuits[0]
        ngates_used = len(first.gates) if circuit is not None else ngates
        size_text = (
            f"{first.nqubits} qubit{'s' * (first.nqubits != 1)} and {ngates_used} gate{'s' * (ngates_used != 1)}"
        )
        if circuit is not None:
            circuits_text = f"On a circuit of {size_text}"
        else:
            circuits_text = f"Averaged over {'a random circuit' if ncircuits == 1 else f'{ncircuits} random circuits'} of {size_text}"
        renderer = MatplotlibNoiseModelRenderer(
            budget.fidelity,
            budget.contributions,
            subtitle=f"Fidelity regained by removing each noise source\n{circuits_text}",
            style=style or NoiseModelStyle(),
        )
        renderer.plot()
        if filepath:
            renderer.save(filepath)
        else:
            renderer.show()

    def __repr__(self) -> str:
        SO_SONARQUBE_DOESNT_COMPLAIN = "  },"
        lines = [
            "NoiseModel(",
            f"  noise_config={self.noise_config!r},",
            f"  global_noise={self.global_noise!r},",
            "  per_qubit_noise={",
            *(f"    {qubit}: {noises!r}," for qubit, noises in self.per_qubit_noise.items()),
            SO_SONARQUBE_DOESNT_COMPLAIN,
            "  per_gate_noise={",
            *(f"    {gate.__name__}: {noises!r}," for gate, noises in self.per_gate_noise.items()),
            SO_SONARQUBE_DOESNT_COMPLAIN,
            "  per_gate_per_qubit_noise={",
            *(
                f"    ({gate.__name__}, {qubit}): {noises!r},"
                for (gate, qubit), noises in self.per_gate_per_qubit_noise.items()
            ),
            SO_SONARQUBE_DOESNT_COMPLAIN,
            "  global_perturbations={",
            *(f"    {param}: {perturbations!r}," for param, perturbations in self.global_perturbations.items()),
            SO_SONARQUBE_DOESNT_COMPLAIN,
            "  per_gate_perturbations={",
            *(
                f"    ({gate.__name__}, {param}): {perturbations!r},"
                for (gate, param), perturbations in self.per_gate_perturbations.items()
            ),
            SO_SONARQUBE_DOESNT_COMPLAIN,
            ")",
        ]
        return "\n".join(lines)
