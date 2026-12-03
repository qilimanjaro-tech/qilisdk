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
from __future__ import annotations

import math
import random
from copy import deepcopy
from typing import TYPE_CHECKING, Callable, Iterable

import numpy as np
from loguru import logger
from typing_extensions import Self

from qilisdk.core import Domain, Parameter, QTensor
from qilisdk.core.parameterizable import Parameterizable
from qilisdk.settings import get_settings
from qilisdk.utils.hashing import hash as qili_hash
from qilisdk.utils.visualization import CircuitStyle
from qilisdk.yaml import yaml

from .exceptions import QubitOutOfRangeError
from .gates import SWAP, U1, BasicGate, Gate, H, Modified, X, _reject_analog_object

if TYPE_CHECKING:
    from qilisdk.core.types import RealNumber

# Name used for this class in the error messages raised for analog objects.
_REJECT_TARGET = "a Circuit"


def _complex_dtype() -> np.dtype:
    return get_settings().complex_precision.dtype


def _apply_gate_left(operator: np.ndarray, gate: Gate, nqubits: int) -> np.ndarray:
    gate_matrix = gate.matrix.dense()
    k = gate.nqubits
    if k == 0:
        return operator
    if k == nqubits and gate.qubits == tuple(range(nqubits)):
        return gate_matrix @ operator

    op_tensor = operator.reshape([2] * nqubits + [2] * nqubits)
    gate_tensor = gate_matrix.reshape([2] * k + [2] * k)

    output_axes = list(gate.qubits)
    contracted = np.tensordot(gate_tensor, op_tensor, axes=(list(range(k, 2 * k)), output_axes))

    output_set = set(output_axes)
    out_current = output_axes + [q for q in range(nqubits) if q not in output_set]
    out_positions = {q: i for i, q in enumerate(out_current)}
    perm_output = [out_positions[q] for q in range(nqubits)]
    perm = perm_output + list(range(nqubits, 2 * nqubits))

    return np.transpose(contracted, axes=perm).reshape(operator.shape)


def _basis_transposition(state_a: int, state_b: int, control: int, qubits: tuple[int, ...]) -> list[Gate]:
    """Gates swapping two basis states of ``qubits`` (``qubits[0]`` most significant), when ``control`` is |1>.

    Every other basis state is left unchanged. Adjacent states along a Gray-code path from ``state_a`` to
    ``state_b`` are swapped by fully controlled X gates, using ``(a c) = (a b)(b c)(a b)``.

    Args:
        state_a (int): The first basis state, as an integer.
        state_b (int): The second basis state, as an integer. Must differ from ``state_a``.
        control (int): The qubit controlling the swap.
        qubits (tuple[int, ...]): The qubits holding the basis states.

    Returns:
        list[Gate]: The gates implementing the controlled swap.
    """
    nbits = len(qubits)
    differing = [i for i in range(nbits) if (state_a ^ state_b) >> (nbits - 1 - i) & 1]
    path = [state_a]
    for i in differing:
        path.append(path[-1] ^ (1 << (nbits - 1 - i)))

    def adjacent_swap(state: int, bit: int) -> list[Gate]:
        # X on qubits[bit], controlled on every other qubit matching ``state`` and on ``control``.
        others = [i for i in range(nbits) if i != bit]
        zeros = [X(qubits[i]) for i in others if not (state >> (nbits - 1 - i)) & 1]
        flip = X(qubits[bit]).controlled(control, *(qubits[i] for i in others))
        return [*zeros, flip, *zeros]

    steps = [adjacent_swap(path[k], differing[k]) for k in range(len(differing))]
    gates: list[Gate] = []
    for step in [*steps, *reversed(steps[:-1])]:
        gates.extend(step)
    return gates


def _controlled_modular_multiplication(
    multiplier: int, modulus: int, control: int, qubits: tuple[int, ...]
) -> list[Gate]:
    """Gates mapping |x> to |multiplier * x mod modulus> on ``qubits`` for ``x < modulus``, when ``control`` is |1>.

    Basis states with ``x >= modulus`` are left unchanged. ``multiplier`` must be coprime with ``modulus`` so the
    map is a permutation, which is decomposed into basis-state transpositions.

    Args:
        multiplier (int): The number to multiply by, coprime with ``modulus``.
        modulus (int): The modulus, at most ``2 ** len(qubits)``.
        control (int): The qubit controlling the multiplication.
        qubits (tuple[int, ...]): The qubits holding ``x``.

    Returns:
        list[Gate]: The gates implementing the controlled modular multiplication.
    """
    # label[x] is the basis state currently holding the amplitude that started in |x>.
    label = list(range(modulus))
    position = list(range(modulus))
    gates: list[Gate] = []
    for x in range(modulus):
        current, target = label[x], (multiplier * x) % modulus
        if current == target:
            continue
        gates.extend(_basis_transposition(current, target, control, qubits))
        other = position[target]
        label[x], label[other] = target, current
        position[target], position[current] = x, other
    return gates


def _inverse_qft(qubits: tuple[int, ...]) -> list[Gate]:
    """Gates for the inverse quantum Fourier transform on ``qubits`` (``qubits[0]`` most significant).

    Inverts :math:`|j\\rangle \\mapsto 2^{-t/2} \\sum_k e^{2\\pi i jk/2^t}|k\\rangle`.

    Args:
        qubits (tuple[int, ...]): The qubits to transform.

    Returns:
        list[Gate]: The gates implementing the inverse quantum Fourier transform.
    """
    nbits = len(qubits)
    gates: list[Gate] = [SWAP(qubits[i], qubits[nbits - 1 - i]) for i in range(nbits // 2)]
    for i in reversed(range(nbits)):
        for j in reversed(range(i + 1, nbits)):
            gates.append(U1(qubits[i], phi=-2 * np.pi / 2 ** (j - i + 1)).controlled(qubits[j]))
        gates.append(H(qubits[i]))
    return gates


@yaml.register_class
class Circuit(Parameterizable):
    def __init__(self, nqubits: int) -> None:
        """
        Initialize a Circuit instance with a specified number of qubits.

        Args:
            nqubits (int): The number of qubits in the circuit.
        """
        super(Circuit, self).__init__()
        self._nqubits: int = nqubits
        self._gates: list[Gate] = []
        self._init_state: np.ndarray = np.zeros(nqubits)
        self._parameters_link: dict[str, list[tuple[str, Gate]]] = {}
        logger.debug("[Circuit] Initialized Circuit with {} qubits", nqubits)

    @property
    def nqubits(self) -> int:
        """
        Retrieve the number of qubits in the circuit.

        Returns:
            int: The total number of qubits.
        """
        return self._nqubits

    @property
    def nparameters(self) -> int:
        """
        Retrieve the total number of parameters required by all parameterized gates in the circuit.

        Returns:
            int: The total count of parameters from all parameterized gates.
        """
        return len(self._parameters)

    @property
    def gates(self) -> list[Gate]:
        """
        Retrieve the list of gates in the circuit.

        Returns:
            list[Gate]: A list of gates that have been added to the circuit.
        """
        return self._gates

    def set_parameters(self, parameters: dict[str, RealNumber]) -> None:
        """Set the parameter values by their label. No need to provide the full list of parameters.

        Args:
            parameters (dict[str, float]): A dictionary with the labels of the parameters to be modified and their new value.

        Raises:
            ValueError: if the label provided doesn't correspond to a parameter defined in this circuit.
        """
        logger.trace("[Circuit] Setting parameters: {}", parameters)
        if not self.check_constraints(parameters):
            raise ValueError(
                f"New assignation of the parameters breaks the parameter constraints: \n{self.get_constraints()}"
            )
        for label, param in parameters.items():
            if label not in self._parameters:
                raise ValueError(f"Parameter {label} is not defined in this circuit.")
            for link in self._parameters_link[label]:
                link[1].set_parameters({link[0]: param})

    def set_parameter_bounds(self, ranges: dict[str, tuple[float, float]]) -> None:
        logger.trace("[Circuit] Setting parameter bounds: {}", ranges)
        for label, bound in ranges.items():
            if label not in self._parameters:
                raise ValueError(
                    f"The provided parameter label {label} is not defined in the list of parameters in this object."
                )
            for link in self._parameters_link[label]:
                link[1].set_parameter_bounds({link[0]: bound})

    def set_prefix(
        self,
        prefix: str,
        where: Callable[[Parameter], bool] | None = None,
    ) -> None:
        """Set a prefix on parameter labels.

        Args:
            prefix (str): Prefix to prepend to selected parameter labels.
            where (Callable[[Parameter], bool] | None): Optional predicate selecting local parameters.

        Notes:
            The ``where`` predicate is applied to local parameters only. Child parameterizable
            objects always receive the same prefix operation recursively.
        """
        logger.trace("[Circuit] Setting prefix '{}' for parameters with condition: {}", prefix, where)
        old_keys = list(self._filtered_parameter_map(where=where))
        for name in old_keys:
            if not name.startswith(prefix):
                _name = name.removeprefix(self._prefix) if self._prefix and name.startswith(self._prefix) else name
                self._parameters_link[prefix + _name] = self._parameters_link.pop(name)
        super().set_prefix(prefix=prefix, where=where)

    def _parse_params(self, gate: Gate) -> None:
        """Parse The parameters in the gate

        Args:
            gate (Gate): The gate to be parsed.
        """
        logger.trace("[Circuit] Parsing parameters for gate: {}", gate)
        if gate.is_parameterized:
            param_base_label = self.get_prefix() + f"{gate.name}({','.join(map(str, gate.qubits))})"
            # Modified gates (Adjoint, Controlled, Exponential) inherit the empty Gate.PARAMETER_NAMES,
            # so look through them to the wrapped gate to recognise its default parameter names.
            inner_gate: Gate = gate
            while isinstance(inner_gate, Modified):
                inner_gate = inner_gate.basic_gate
            for label in gate.get_parameter_names():
                _parameter_name = self._query_parameter_original_name(gate, label)
                if label == _parameter_name and label in inner_gate.PARAMETER_NAMES:
                    parameter_label = param_base_label + f"_{label}_{len(self._parameters)}"
                else:
                    parameter_label = _parameter_name
                self._add_parameter_from(label, gate, new_label=parameter_label)
                if parameter_label not in self._parameters_link:
                    self._parameters_link[parameter_label] = [(label, gate)]
                else:
                    self._parameters_link[parameter_label].append((label, gate))

    def _add(self, gate: Gate) -> None:
        """
        Add a quantum gate to the circuit.

        Args:
            gate (Gate): The quantum gate or a list of quantum gates to be added to the circuit.

        Raises:
            NotAGateError: If the object to be added is an analog object rather than a gate.
            QubitOutOfRangeError: If any qubit index used by the gate is not within the circuit's qubit range.
        """
        logger.trace("[Circuit] Adding gate: {}", gate)
        _reject_analog_object(gate, _REJECT_TARGET)
        if any(qubit < 0 or qubit >= self.nqubits for qubit in gate.qubits):
            raise QubitOutOfRangeError

        self._parse_params(gate)
        self._gates.append(gate)

    def add(self, gates: Gate | Iterable[Gate]) -> None:
        """
        Add a quantum gate to the circuit.

        Args:
            gates (Gate | list[Gate]): The quantum gate or a list of quantum gates to be added to the circuit.

        Raises:
            NotAGateError: If any of the objects to be added is an analog object rather than a gate.
        """
        logger.trace("[Circuit] Adding gates: {}", gates)
        _reject_analog_object(gates, _REJECT_TARGET)
        if isinstance(gates, Gate):
            self._add(gates)
            return
        for g in gates:
            self._add(g)

    def _insert(self, gate: Gate, index: int) -> None:
        """Insert a quantum gate to the circuit at a given index.

        Args:
            gate (Gate): The gate to be inserted.
            index (int): The index at which the gate is inserted.

        Raises:
            NotAGateError: If the object to be inserted is an analog object rather than a gate.
            QubitOutOfRangeError: If any qubit index used by the gate is not within the circuit's qubit range.
        """
        _reject_analog_object(gate, _REJECT_TARGET)
        if any(qubit < 0 or qubit >= self.nqubits for qubit in gate.qubits):
            raise QubitOutOfRangeError

        logger.trace("[Circuit] Inserting gate: {} at index: {}", gate, index)
        self._parse_params(gate)
        self._gates.insert(index, gate)

    def insert(self, gates: Gate | Iterable[Gate], index: int | None = None) -> None:
        """Insert one or more quantum gates into the circuit at a given index.

        The gates are inserted consecutively, so their relative order is preserved.

        Args:
            gates (Gate | Iterable[Gate]): The gate or gates to be inserted.
            index (int | None, optional): The index at which the first gate is inserted, following the
                usual list indexing rules, so a negative value counts from the end of the circuit.
                Defaults to None, which appends the gates at the end of the circuit.

        Raises:
            QubitOutOfRangeError: If any qubit index used by a gate is not within the circuit's qubit range.
        """
        logger.trace("[Circuit] Inserting gates: {} at index: {}", gates, index)
        _reject_analog_object(gates, _REJECT_TARGET)
        if index is None:
            start = len(self._gates)
        elif index < 0:
            start = max(len(self._gates) + index, 0)
        else:
            start = index
        if isinstance(gates, Gate):
            self._insert(gates, start)
            return
        for offset, gate in enumerate(gates):
            self._insert(gate, start + offset)

    def append(self, circuit: Circuit) -> None:
        """Append circuit elements at the end of the current circuit.

        Args:
            circuit (Circuit): The circuit to be appended.

        Raises:
            QubitOutOfRangeError: If the appended circuit acts on more qubits than the current circuit.
        """
        logger.trace("[Circuit] Appending circuit: {}", circuit)
        if circuit.nqubits != self.nqubits:
            raise QubitOutOfRangeError(
                "the appended circuit contains different number of qubits than the current circuit."
            )

        for g in circuit.gates:
            self.add(g)

    def prepend(self, circuit: Circuit) -> None:
        """Prepend circuit elements to the beginning of the current circuit.

        Args:
            circuit (Circuit): The circuit to be prepended.

        Raises:
            QubitOutOfRangeError: If the circuit to be prepended acts on more qubits than the current circuit.
        """
        logger.trace("[Circuit] Prepending circuit: {}", circuit)
        if circuit.nqubits != self.nqubits:
            raise QubitOutOfRangeError(
                "the prepended circuit contains different number of qubits than the current circuit."
            )

        for i, g in enumerate(circuit.gates):
            self.insert(g, i)

    def copy(self) -> Self:
        """Return an independent deep copy of this circuit.

        Every gate and parameter is duplicated, so setting parameters, adding gates or otherwise
        modifying the returned circuit never affects this one. Parameters shared between several gates
        of this circuit stay shared between the corresponding gates of the copy.

        Returns:
            Circuit: A new circuit equal to this one but sharing no state with it.
        """
        logger.trace("[Circuit] Copying circuit with {} gates.", len(self._gates))
        return deepcopy(self)

    def to_matrix(self) -> np.ndarray:
        """Return the full unitary matrix representation of the circuit.

        Raises:
            GateHasNoMatrixError: if any gate does not define a matrix (e.g., measurement).
        """
        dim = 1 << self.nqubits
        logger.trace("[Circuit] Converting circuit to matrix with dimension: {}", dim)
        operator = np.eye(dim, dtype=_complex_dtype())
        for gate in self.gates:
            operator = _apply_gate_left(operator, gate, self.nqubits)
        return operator

    def to_qtensor(self) -> QTensor:
        logger.trace("[Circuit] Converting circuit to QTensor.")
        return QTensor(self.to_matrix())

    def __add__(self, other: Circuit | Gate) -> Circuit:
        """Return a new circuit with ``other`` composed at the end of this one.

        Args:
            other (Circuit | Gate): The circuit or gate to compose at the end of this circuit.

        Returns:
            Circuit: A new circuit holding this circuit's gates followed by ``other``'s.
        """
        logger.trace("[Circuit] Adding {} to circuit.", other)
        _reject_analog_object(other, _REJECT_TARGET)
        if not isinstance(other, (Circuit, Gate)):
            return NotImplemented
        new_circuit = Circuit(self.nqubits)
        new_circuit.append(self)
        if isinstance(other, Gate):
            new_circuit.add(other)
        else:
            new_circuit.append(other)
        return new_circuit

    def __radd__(self, other: Circuit | Gate) -> Circuit:
        """Return a new circuit with ``other`` composed at the beginning of this one.

        Args:
            other (Circuit | Gate): The circuit or gate to compose at the beginning of this circuit.

        Returns:
            Circuit: A new circuit holding ``other``'s gates followed by this circuit's.
        """
        logger.trace("[Circuit] Right-adding {} to circuit.", other)
        _reject_analog_object(other, _REJECT_TARGET)
        if not isinstance(other, (Circuit, Gate)):
            return NotImplemented
        new_circuit = Circuit(self.nqubits)
        if isinstance(other, Gate):
            new_circuit.add(other)
        else:
            new_circuit.append(other)
        new_circuit.append(self)
        return new_circuit

    def __eq__(self, other: object) -> bool:
        logger.trace("[Circuit] Checking equality of circuit with {}.", other)
        if not isinstance(other, Circuit):
            return NotImplemented
        if self.nqubits != other.nqubits:
            return False
        if len(self.gates) != len(other.gates):
            return False
        return all(g1 == g2 for g1, g2 in zip(self.gates, other.gates))

    def __hash__(self) -> int:
        h = qili_hash((self.nqubits, tuple(self.gates)))
        logger.trace("[Circuit] Hashing circuit: {}", h)
        return h

    def draw(self, style: CircuitStyle = CircuitStyle(), filepath: str | None = None) -> None:
        """
        Render this circuit with Matplotlib and optionally save it to a file.

        The circuit is rendered using the provided style configuration. If ``filepath`` is
        given, the resulting figure is saved to disk (the output format is inferred
        from the file extension, e.g. ``.png``, ``.pdf``, ``.svg``).

        Args:
            style (CircuitStyle): Visual style configuration applied to the plot.
                If not provided, the default :class:`CircuitStyle` is used.
            filepath (str | None): Destination file path for the rendered figure.
                If ``None``, the figure is not saved.
        """
        logger.debug("[Circuit] Drawing circuit with style: {} and filepath: {}", style, filepath)
        from qilisdk.utils.visualization.circuit_renderers import (  # ruff:ignore[import-outside-top-level]
            MatplotlibCircuitRenderer,
        )

        renderer = MatplotlibCircuitRenderer(self, style=style)
        renderer.plot()
        if filepath:
            renderer.save(filepath)

    @classmethod
    def random(
        cls,
        nqubits: int,
        single_qubit_gates: set[type[BasicGate]],
        two_qubit_gates: set[type[BasicGate]],
        ngates: int,
        seed: int | None = None,
    ) -> Self:
        """
        Generate a random quantum circuit from a given set of gates.

        Args:
            nqubits (int): The number of qubits in the circuit.
            single_qubit_gates (set[Gate]): A set of single-qubit gate classes to choose from.
            two_qubit_gates (set[Gate]): A set of two-qubit gate classes to choose from.
            ngates (int): The number of gates to include in the circuit.
            seed (int | None): Optional seed for the local random number generator, for reproducible circuits.
                The global :mod:`random` state is never used or modified.

        Returns:
            Circuit: A randomly generated quantum circuit.

        Raises:
            ValueError: If it is not possible to generate a full random circuit with the provided parameters

        """
        logger.debug(
            "[Circuit] Generating random circuit with {} qubits, {} gates, single_qubit_gates={}, two_qubit_gates={}",
            nqubits,
            ngates,
            single_qubit_gates,
            two_qubit_gates,
        )

        # If we only have one gate and one qubit, throw an error
        if nqubits == 1 and len(single_qubit_gates) == 1:
            raise ValueError("Cannot generate a full random circuit with only one qubit and one gate.")

        # Make sure we have given gates
        if len(single_qubit_gates) == 0 and len(two_qubit_gates) == 0:
            raise ValueError("At least one gate must be provided to generate a random circuit.")

        # Create a new rng with the seed
        rng = random.Random(seed)

        # Sort the gate lists for reproducibility
        gate_list: list[type[BasicGate]] = sorted(single_qubit_gates, key=lambda g: g.__name__)
        if nqubits > 1:
            gate_list.extend(sorted(two_qubit_gates, key=lambda g: g.__name__))

        # Start adding gates to the circuit
        new_circuit = cls(nqubits)
        prev_gate_type = None
        prev_qubits = None
        for gate_index in range(ngates):
            gate_class = rng.choice(gate_list)
            gate_nqubits = 1 if gate_class in single_qubit_gates else 2
            qubits = tuple(rng.sample(range(nqubits), gate_nqubits))
            logger.trace("[Circuit] Randomly selected gate {} on qubits {}", gate_class.__name__, qubits)

            # Avoid adding the same gate on the same qubits consecutively
            if gate_class == prev_gate_type and qubits == prev_qubits:
                # If we only have one qubit, pick a different gate
                if nqubits == 1:
                    possible_new_gates = sorted(
                        (g for g in single_qubit_gates if g != gate_class), key=lambda g: g.__name__
                    )
                    gate_class = rng.choice(possible_new_gates)

                # If the gate list does not include all qubits, change the first to be a different qubit
                if len(qubits) < nqubits:
                    possible_new_qubits: list[int] = [q for q in range(nqubits) if q not in qubits]
                    new_qubit = rng.choice(possible_new_qubits)
                    qubits = (new_qubit, *qubits[1:])

                # Otherwise, flip the order of the qubits
                else:
                    qubits = tuple(reversed(qubits))

            # Update previous gate info
            prev_gate_type = gate_class
            prev_qubits = qubits

            # Generate random parameters if needed
            params = {}
            if gate_class.PARAMETER_NAMES:
                for param_name in gate_class.PARAMETER_NAMES:
                    val = rng.uniform(-np.pi, np.pi)
                    params[param_name] = Parameter(label=f"{param_name}_{gate_index}", value=val, domain=Domain.REAL)

            # Add the gate to the circuit
            new_circuit.add(gate_class(*qubits, **params))  # ty:ignore[invalid-argument-type]

        return new_circuit

    @classmethod
    def period_finding(cls, base: int, modulus: int, nprecision: int | None = None) -> Self:
        r"""
        Build the quantum order-finding circuit at the heart of Shor's factoring algorithm.

        The circuit estimates the period :math:`r`, the smallest positive integer with
        :math:`\text{base}^r \equiv 1 \pmod{\text{modulus}}`, using quantum phase estimation of the unitary
        :math:`U|x\rangle = |\text{base} \cdot x \bmod \text{modulus}\rangle`.

        Qubits ``0`` to ``nprecision - 1`` form the counting register, and the remaining
        :math:`n = \lceil \log_2 \text{modulus} \rceil` qubits form the work register, prepared in :math:`|1\rangle`.
        Measuring the counting register, read as an integer :math:`m` with qubit 0 as the most significant bit, gives
        :math:`m / 2^{\text{nprecision}} \approx s / r` for a uniformly random :math:`s`. The period is then the
        denominator of the continued fraction expansion of that ratio, for example:

        .. code-block:: python

            from fractions import Fraction

            from qilisdk.backends import QiliSim
            from qilisdk.digital import Circuit
            from qilisdk.functionals import DigitalPropagation
            from qilisdk.readout import Readout

            base, modulus = 7, 15
            circuit = Circuit.period_finding(base, modulus)
            nprecision = circuit.nqubits - (modulus - 1).bit_length()

            result = QiliSim().execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=100))
            for bitstring in result.get_samples():
                m = int(bitstring[:nprecision], 2)
                print(Fraction(m, 2**nprecision).limit_denominator(modulus).denominator)

        Some outcomes only give a divisor of :math:`r` (when :math:`s` shares a factor with :math:`r`), so in
        practice a few samples are combined. For Shor's algorithm, an even period with
        :math:`\text{base}^{r/2} \not\equiv -1` gives the factors :math:`\gcd(\text{base}^{r/2} \pm 1,
        \text{modulus})`.

        The modular multiplications are built exactly from multi-controlled X gates without ancilla qubits, which
        is meant for small textbook examples rather than for large moduli.

        Args:
            base (int): The number whose period is found. Must satisfy ``1 <= base < modulus`` and be coprime with
                ``modulus``.
            modulus (int): The modulus, at least 2.
            nprecision (int | None): The number of qubits in the counting register. Defaults to :math:`2n`, the usual
                textbook choice. More qubits sharpen the peaks of the measured distribution.

        Returns:
            Circuit: A circuit on ``nprecision + n`` qubits, without measurements.

        Raises:
            ValueError: If ``modulus`` is smaller than 2, ``base`` is not in ``[1, modulus)`` or shares a factor
                with ``modulus``, or ``nprecision`` is smaller than 1.
        """
        logger.debug(
            "[Circuit] Building period finding for base {} modulo {} with {} counting qubits",
            base,
            modulus,
            nprecision,
        )
        if modulus < 2:  # ruff: ignore[magic-value-comparison]
            raise ValueError(f"The modulus must be at least 2, got {modulus}.")
        if not 1 <= base < modulus:
            raise ValueError(f"The base must satisfy 1 <= base < modulus ({modulus}), got {base}.")
        if math.gcd(base, modulus) != 1:
            raise ValueError(
                f"The base {base} shares the factor {math.gcd(base, modulus)} with the modulus {modulus}, "
                "so it has no period."
            )
        nwork = (modulus - 1).bit_length()
        if nprecision is None:
            nprecision = 2 * nwork
        elif nprecision < 1:
            raise ValueError(f"The number of counting qubits must be at least 1, got {nprecision}.")

        counting = tuple(range(nprecision))
        work = tuple(range(nprecision, nprecision + nwork))
        circuit = cls(nprecision + nwork)
        circuit.add(X(work[-1]))
        circuit.add([H(qubit) for qubit in counting])
        for i, control in enumerate(counting):
            # Counting qubit i is worth 2^(nprecision - 1 - i), so it controls U^(2^(nprecision - 1 - i)).
            multiplier = pow(base, 2 ** (nprecision - 1 - i), modulus)
            circuit.add(_controlled_modular_multiplication(multiplier, modulus, control, work))
        circuit.add(_inverse_qft(counting))
        return circuit

    def __repr__(self) -> str:
        logger.trace(
            "[Circuit] Generating string representation of circuit with {} qubits and {} gates",
            self.nqubits,
            len(self.gates),
        )
        return f"Circuit(nqubits={self.nqubits}, gates={self.gates})"
