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

import random
from copy import deepcopy
from typing import TYPE_CHECKING, Callable, Iterable, cast

import numpy as np
from loguru import logger
from typing_extensions import Self

from qilisdk.analog.hamiltonian import Hamiltonian
from qilisdk.core import Domain, Parameter, QTensor
from qilisdk.core.expression import Expression
from qilisdk.core.parameterizable import Parameterizable
from qilisdk.settings import get_settings
from qilisdk.utils.hashing import hash as qili_hash
from qilisdk.utils.visualization import CircuitStyle
from qilisdk.yaml import yaml

from .exceptions import QubitOutOfRangeError
from .gates import CNOT, RY, RZ, Adjoint, Barrier, BasicGate, Gate, M, Modified, _reject_analog_object

if TYPE_CHECKING:
    from collections.abc import Sequence

    from typing_extensions import TypeAlias

    from qilisdk.analog.hamiltonian import PauliOperator
    from qilisdk.core.types import RealNumber

    # A Pauli rotation (term, angle), meaning exp(-i * angle * term), or a gate of a reference circuit.
    _DoubleBracketOperation: TypeAlias = tuple[tuple[PauliOperator, ...], Expression] | Gate

# Name used for this class in the error messages raised for analog objects.
_REJECT_TARGET = "a Circuit"

# Operation count above which double_bracket_iteration warns about circuit size.
_DOUBLE_BRACKET_OPERATION_WARNING = 100_000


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


def _fixed_parameter(value: float) -> Parameter:
    # Labelled by value, so equal angles share a label and setting it can never change a gate's angle.
    return Parameter(f"fixed_{value}", value, Domain.REAL, (value, value), trainable=False)


def _frozen_gate_and_inverse(gate: Gate) -> tuple[Gate, Gate]:
    """
    Copy a gate at its current parameter values and build its exact inverse.

    A parameterized basic gate is rebuilt with fixed, non-trainable angles, so the copy no longer follows the
    original's parameters. A gate that is its own inverse is reused, a basic gate is inverted with
    :class:`~qilisdk.digital.gates.Adjoint`, and an adjoint is inverted by unwrapping it.

    Args:
        gate (Gate): The gate to copy and invert.

    Returns:
        tuple[Gate, Gate]: The copied gate and its inverse.

    Raises:
        ValueError: If the gate is a measurement, a parameterized gate that is not a basic gate, or a gate with no
            inverse gate.
    """
    if isinstance(gate, M) or (gate.is_parameterized and not isinstance(gate, BasicGate)):
        raise ValueError(f"The reference gate {gate.name} on qubits {gate.qubits} cannot be inverted.")
    if isinstance(gate, Barrier):
        # A barrier has no matrix, and does nothing to the state, so it is its own inverse.
        return gate, gate
    frozen = gate
    if isinstance(gate, BasicGate) and gate.is_parameterized:
        # Gate constructors take the qubit and then each angle by name, unlike BasicGate itself.
        gate_type = cast("Callable[..., BasicGate]", type(gate))
        frozen = gate_type(
            *gate.target_qubits,
            **{name: _fixed_parameter(getattr(gate, name)) for name in gate.PARAMETER_NAMES},
        )
    if np.allclose(frozen.matrix.dense(), frozen.matrix.dense().conj().T):
        return frozen, frozen
    if isinstance(frozen, BasicGate):
        return frozen, frozen.adjoint()
    if isinstance(frozen, Adjoint):
        return frozen, frozen.basic_gate
    raise ValueError(f"The reference gate {gate.name} on qubits {gate.qubits} cannot be inverted.")


def _uniformly_controlled_rotation(
    gate_class: type[RY | RZ], target: int, angles: np.ndarray, relevant: np.ndarray, atol: float
) -> list[Gate]:
    """Decompose a rotation on ``target`` uniformly controlled by qubits ``0..target-1`` into rotations and CNOTs.

    Uses the Gray-code construction of Möttönen et al. (quant-ph/0407010): the ``2**k`` rotation angles
    ``angles[j]``, one per computational basis state ``j`` of the ``k = target`` control qubits (qubit 0 being the
    most significant bit of ``j``), become ``2**k`` single-qubit rotations interleaved with ``2**k`` CNOTs. Rotations
    whose angle is below ``atol`` are omitted, together with any CNOTs that then cancel out. Angles that are not
    ``relevant`` (because they act on a zero-amplitude branch) are free, so they are set equal to a relevant one, which
    turns a rotation that only depends on the controls through irrelevant branches into a single uncontrolled one.

    Args:
        gate_class (type[RY | RZ]): The rotation gate, which must anticommute with X so a CNOT flips its angle.
        target (int): The target qubit, controlled by every qubit with a smaller index.
        angles (np.ndarray): The ``2**target`` rotation angles, indexed by the state of the control qubits.
        relevant (np.ndarray): Boolean mask of the angles that affect the result; the others may take any value.
        atol (float): Angles with an absolute value below this are treated as zero.

    Returns:
        list[Gate]: The gates implementing the uniformly controlled rotation.
    """
    if not relevant.any():
        return []
    angles = np.where(relevant, angles, angles[relevant][0])
    if np.all(np.abs(angles) < atol):
        return []
    if target == 0:
        return [gate_class(0, **{gate_class.PARAMETER_NAMES[0]: float(angles[0])})]
    size = len(angles)
    gray = np.arange(size) ^ (np.arange(size) >> 1)
    # thetas[i] = sum_j (-1)^popcount(gray[i] & j) angles[j] / size, i.e. a Gray-ordered fast Walsh-Hadamard transform.
    coeffs = angles.astype(float)
    for bit in range(target):
        pairs = coeffs.reshape(-1, 2, 1 << bit)
        coeffs = np.stack((pairs[:, 0] + pairs[:, 1], pairs[:, 0] - pairs[:, 1]), axis=1).ravel()
    thetas = coeffs[gray] / size
    # CNOTs sharing a target commute and cancel in pairs, so only the net parity between rotations is emitted.
    gates: list[Gate] = []
    pending = 0
    for i, theta in enumerate(thetas):
        if abs(theta) >= atol:
            gates.extend(CNOT(target - 1 - bit, target) for bit in range(target) if pending >> bit & 1)
            gates.append(gate_class(target, **{gate_class.PARAMETER_NAMES[0]: float(theta)}))
            pending = 0
        pending ^= int(gray[i] ^ gray[(i + 1) % size])
    gates.extend(CNOT(target - 1 - bit, target) for bit in range(target) if pending >> bit & 1)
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
        # A barrier created without any qubits spans every qubit of the circuit
        if isinstance(gate, Barrier) and not gate.qubits:
            gate = Barrier(*range(self.nqubits))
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
        # A barrier created without any qubits spans every qubit of the circuit
        if isinstance(gate, Barrier) and not gate.qubits:
            gate = Barrier(*range(self.nqubits))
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

        Barriers have no effect on the state, so they are skipped.

        Raises:
            GateHasNoMatrixError: if any gate does not define a matrix (e.g., measurement).
        """
        dim = 1 << self.nqubits
        logger.trace("[Circuit] Converting circuit to matrix with dimension: {}", dim)
        operator = np.eye(dim, dtype=_complex_dtype())
        for gate in self.gates:
            if isinstance(gate, Barrier):
                continue
            operator = _apply_gate_left(operator, gate, self.nqubits)
        return operator

    def to_qtensor(self) -> QTensor:
        logger.trace("[Circuit] Converting circuit to QTensor.")
        return QTensor(self.to_matrix())

    def otoc(self, w: QTensor | Hamiltonian, v: QTensor | Hamiltonian, state: QTensor | None = None) -> complex:
        """
        Compute the out-of-time-ordered correlator (OTOC) for the evolution implemented by this circuit.

        With :math:`U` the circuit unitary and :math:`W(t) = U^\\dagger W U`, the OTOC is
        :math:`F = \\langle W(t)^\\dagger V^\\dagger W(t) V \\rangle`, evaluated in ``state`` or at infinite
        temperature when ``state`` is None. See :meth:`QTensor.otoc <qilisdk.core.qtensor.QTensor.otoc>` for the
        definition and interpretation. To follow :math:`F` in time, call this on circuits of increasing depth.

        The calculation is exact and builds the dense circuit unitary, so it is intended for small circuits. Parameterized
        gates use their current parameter values.

        Example:
            .. code-block:: python

                from qilisdk.analog import Z
                from qilisdk.digital import CNOT, H, Circuit

                circuit = Circuit(2)
                circuit.add(H(0))
                circuit.add(CNOT(0, 1))
                # W(t) = U† Z(1) U = X(0) Z(1) anticommutes with V = Z(0), so F = -1
                F = circuit.otoc(w=Z(1), v=Z(0))

        Args:
            w (QTensor | Hamiltonian): The operator :math:`W` evolved in time. A Hamiltonian is expanded to the circuit's qubits.
            v (QTensor | Hamiltonian): The static probe operator :math:`V`. A Hamiltonian is expanded to the circuit's qubits.
            state (QTensor | None): A ket or density matrix to evaluate the OTOC in. If None, the infinite-temperature
                OTOC is returned.

        Returns:
            complex: The OTOC value.
        """
        logger.trace("[Circuit] Computing OTOC on {} qubits.", self.nqubits)
        return self.to_qtensor().otoc(w, v, state)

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

    def draw(self, style: CircuitStyle | None = None, filepath: str | None = None) -> None:
        """
        Render this circuit with Matplotlib and optionally save it to a file.

        The circuit is rendered using the provided style configuration. If ``filepath`` is
        given, the resulting figure is saved to disk (the output format is inferred
        from the file extension, e.g. ``.png``, ``.pdf``, ``.svg``).

        Args:
            style (CircuitStyle | None): Visual style configuration applied to the plot.
                If not provided, the default :class:`CircuitStyle` is used.
            filepath (str | None): Destination file path for the rendered figure.
                If ``None``, the figure is not saved.
        """
        logger.debug("[Circuit] Drawing circuit with style: {} and filepath: {}", style, filepath)
        from qilisdk.utils.visualization.circuit_renderers import (  # ruff:ignore[import-outside-top-level]
            MatplotlibCircuitRenderer,
        )

        renderer = MatplotlibCircuitRenderer(self, style=style or CircuitStyle())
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
    def double_bracket_iteration(
        cls,
        hamiltonian: Hamiltonian | QTensor,
        step_sizes: Sequence[RealNumber | Parameter],
        diagonal: Hamiltonian | None = None,
        trotter_steps: int = 1,
        reference: Circuit | None = None,
    ) -> Self:
        r"""
        Build a circuit that approximately diagonalizes a Hamiltonian using double-bracket iterations.

        A double-bracket iteration (Gluza, "Double-bracket quantum algorithms for diagonalization",
        `arXiv:2206.11772 <https://arxiv.org/abs/2206.11772>`_) rotates :math:`H_0` towards a diagonal matrix by
        repeating

        .. math::

            H_{k+1} = e^{s_k [D, H_k]} \, H_k \, e^{-s_k [D, H_k]},

        where :math:`D` is a fixed diagonal operator and :math:`s_k` is the size of step :math:`k`. Writing
        :math:`H_k = U_k H_0 U_k^\dagger`, each step is built from evolutions under :math:`H_0` and :math:`D` with
        the group commutator

        .. math::

            U_{k+1} = e^{-i\sqrt{s_k}D} \, U_k \, e^{i\sqrt{s_k}H_0} \, U_k^\dagger \, e^{i\sqrt{s_k}D} \, U_k \,
            e^{-i\sqrt{s_k}H_0}, \qquad U_0 = I,

        which equals :math:`e^{s_k [D, H_k]} U_k` up to an error of order :math:`s_k^{3/2}`. Evolutions under
        :math:`D` are exact, while evolutions under :math:`H_0` are Trotterized. Each step uses the previous circuit
        three times, so the number of gates grows like :math:`3^k`, and only a few steps are practical.

        The returned circuit is :math:`U_k^\dagger`, which maps computational basis states to approximate
        eigenstates of :math:`H_0`. For small enough step sizes the flow pairs low eigenvalues of :math:`H_0` with
        low diagonal entries of :math:`D`, so applying the circuit to the basis state that minimizes :math:`D`
        approximates the ground state:

        .. code-block:: python

            from qilisdk.analog import X, Z
            from qilisdk.digital import Circuit

            # The diagonal part -Z(0) - Z(1) is lowest on |00>, so the circuit acts on the default initial state.
            hamiltonian = -Z(0) - Z(1) + 0.5 * X(0) * X(1)
            circuit = Circuit.double_bracket_iteration(hamiltonian, step_sizes=[0.1, 0.1])

        A ``reference`` circuit :math:`V`, such as an optimized VQE ansatz, makes the iteration improve the state
        :math:`V|0\ldots0\rangle` instead. The flow then runs on :math:`H_0' = V^\dagger H_0 V`, whose corner entry
        :math:`\langle 0\ldots0|H_0'|0\ldots0\rangle` is the energy of the reference state, and the returned circuit
        is :math:`V U_k^\dagger`. Evolutions under :math:`H_0'` use the exact identity
        :math:`e^{-itV^\dagger H_0 V} = V^\dagger e^{-itH_0} V`, so they cost two copies of :math:`V` and a Trotter
        step of :math:`H_0`, and :math:`H_0'` is never computed. Its diagonal part is not known either, so
        ``diagonal`` must be given, and :math:`|0\ldots0\rangle` should minimize it, for example
        :math:`D = -\sum_i Z_i`:

        .. code-block:: python

            from qilisdk.analog import Z
            from qilisdk.digital import Circuit

            # ansatz is a circuit whose parameters were optimized by a VQE for hamiltonian.
            diagonal = -sum(Z(qubit) for qubit in range(ansatz.nqubits))
            circuit = Circuit.double_bracket_iteration(hamiltonian, [0.01, 0.01], diagonal=diagonal, reference=ansatz)

        Step sizes can be :class:`~qilisdk.core.variables.Parameter` objects, so they can be optimized with a
        :class:`~qilisdk.functionals.variational_program.VariationalProgram`. Every other angle in the circuit is a
        fixed, non-trainable parameter, so the step sizes are the only parameters an optimizer changes.

        Args:
            hamiltonian (Hamiltonian | QTensor): The Hamiltonian :math:`H_0` to diagonalize. A
                :class:`~qilisdk.core.qtensor.QTensor` is converted with
                :meth:`~qilisdk.analog.hamiltonian.Hamiltonian.from_qtensor`.
            step_sizes (Sequence[RealNumber | Parameter]): The non-negative step size :math:`s_k` of each iteration.
                The number of iterations is ``len(step_sizes)``.
            diagonal (Hamiltonian | None): The diagonal operator :math:`D`, made only of ``Z`` and identity terms.
                Defaults to the diagonal part of ``hamiltonian``, its terms made only of ``Z`` and identities, and
                is required when ``reference`` is given.
            trotter_steps (int): The number of Trotter steps used for each evolution under :math:`H_0`.
                Defaults to 1.
            reference (Circuit | None): A circuit :math:`V` preparing the state to improve from
                :math:`|0\ldots0\rangle`. It is copied at its current parameter values, so later changes to it do not
                affect the returned circuit. Every gate must be a basic gate, or a gate without parameters that is its
                own inverse or the adjoint of a basic gate, such as ``CNOT``. Defaults to None, which runs the flow on
                :math:`H_0` itself.

        Returns:
            Circuit: The circuit :math:`U_k^\dagger`, or :math:`V U_k^\dagger` with a ``reference``, on enough qubits
            for ``hamiltonian``, ``diagonal`` and ``reference``.

        Raises:
            ValueError: If a numeric step size is negative, if ``trotter_steps`` is less than 1, if ``diagonal``
                contains ``X`` or ``Y`` operators or is missing when ``reference`` is given, if :math:`D` has no
                terms other than the identity, or if ``reference`` contains a gate that cannot be inverted.
        """
        # Local import to avoid a circular import, as qilisdk.utils.trotterization imports qilisdk.digital.gates.
        from qilisdk.utils.trotterization.trotterization import (  # ruff:ignore[import-outside-top-level]
            _pauli_evolution,
        )

        logger.debug(
            "[Circuit] Building double-bracket iteration with {} steps and {} Trotter steps",
            len(step_sizes),
            trotter_steps,
        )
        if isinstance(hamiltonian, QTensor):
            hamiltonian = Hamiltonian.from_qtensor(hamiltonian)
        if trotter_steps < 1:
            raise ValueError(f"The number of Trotter steps must be at least 1, got {trotter_steps}.")
        if any(step < 0 for step in step_sizes if not isinstance(step, Expression)):
            raise ValueError(f"Step sizes must be non-negative, got {list(step_sizes)}.")
        if diagonal is None and reference is not None:
            raise ValueError("A diagonal operator is required with a reference circuit, as H' is never computed.")
        if diagonal is None:
            diagonal = Hamiltonian(
                {
                    term: coeff
                    for term, coeff in hamiltonian.elements.items()
                    if all(op.name in {"I", "Z"} for op in term)
                }
            )
        if any(op.name not in {"I", "Z"} for term in diagonal.elements for op in term):
            raise ValueError(f"The diagonal operator must contain only Z and identity terms, got {diagonal}.")
        if reference is None:
            reference = cls(0)

        # Each rotation (term, angle) is exp(-i * angle * term); the identity terms only add a global phase.
        hamiltonian_terms = [
            (
                term,
                float(np.real(coeff if isinstance(coeff, (int, float, complex)) else coeff.evaluate({})))
                / trotter_steps,
            )
            for part in hamiltonian.get_commuting_partitions()
            for term, coeff in part.items()
            if any(op.name != "I" for op in term)
        ] * trotter_steps
        diagonal_terms = [
            (term, float(np.real(coeff)))
            for term, coeff in diagonal.elements.items()
            if any(op.name != "I" for op in term)
        ]
        if not diagonal_terms:
            raise ValueError("The diagonal operator has no terms other than the identity, so the flow does nothing.")

        # Copies of the reference gates at their current values, and their inverses keyed by id in both directions.
        reference_gates: list[Gate] = []
        gate_inverses: dict[int, Gate] = {}
        for original_gate in reference.gates:
            gate, inverse_gate = _frozen_gate_and_inverse(original_gate)
            reference_gates.append(gate)
            gate_inverses[id(gate)] = inverse_gate
            gate_inverses[id(inverse_gate)] = gate
        reference_inverse = [gate_inverses[id(gate)] for gate in reversed(reference_gates)]

        def inverse(operations: list[_DoubleBracketOperation]) -> list[_DoubleBracketOperation]:
            return [
                gate_inverses[id(operation)] if isinstance(operation, Gate) else (operation[0], -operation[1])
                for operation in reversed(operations)
            ]

        # The operations of U_k in time order, so the first one acts first.
        operations: list[_DoubleBracketOperation] = []
        # Numeric step sizes become fixed parameters, so every rotation angle is an expression.
        for step in [step if isinstance(step, Expression) else _fixed_parameter(step) for step in step_sizes]:
            root = step**0.5
            hamiltonian_forward: list[_DoubleBracketOperation] = [
                *reference_gates,
                *((term, coeff * root) for term, coeff in hamiltonian_terms),
                *reference_inverse,
            ]
            diagonal_forward: list[_DoubleBracketOperation] = [(term, coeff * root) for term, coeff in diagonal_terms]
            operations_inverse = inverse(operations)
            operations = (
                hamiltonian_forward
                + operations
                + inverse(diagonal_forward)
                + operations_inverse
                + inverse(hamiltonian_forward)
                + operations
                + diagonal_forward
            )

        # Cancel each gate that directly follows its own inverse, such as the V V^dagger pairs between evolutions.
        simplified: list[_DoubleBracketOperation] = []
        for operation in [*inverse(operations), *reference_gates]:
            # Rotations are not in gate_inverses, so get returns None for them and they are always kept.
            if simplified and simplified[-1] is gate_inverses.get(id(operation)):
                simplified.pop()
                continue
            simplified.append(operation)
        if len(simplified) > _DOUBLE_BRACKET_OPERATION_WARNING:
            logger.warning(
                "[Circuit] The double-bracket iteration has {} operations, as the size grows like 3^steps",
                len(simplified),
            )

        circuit = cls(max(hamiltonian.nqubits, diagonal.nqubits, reference.nqubits))
        for operation in simplified:
            circuit.add(operation if isinstance(operation, Gate) else list(_pauli_evolution(*operation, 1.0)))
        return circuit

    @classmethod
    def from_state(cls, state: QTensor) -> Self:
        """Build a circuit that prepares ``state`` from the all-zero state ``|0...0>``.

        The circuit uses only :class:`RY`, :class:`RZ` and :class:`CNOT` gates, following the uniformly controlled
        rotation construction of Möttönen et al., "Transformation of quantum states using uniformly controlled
        rotations" (quant-ph/0407010). First a cascade of ``RY`` rotations sets the amplitude magnitudes, qubit by
        qubit from qubit 0, then a cascade of ``RZ`` rotations sets their relative phases. Preparing a generic
        ``n``-qubit state takes at most ``2**(n+1) - 4`` CNOTs; rotations with a zero angle are left out, along with
        the CNOTs they make redundant, so product states need fewer gates. A state whose amplitudes are real up to a
        global phase needs no ``RZ`` cascade at all, as the signs are set by the last qubit's ``RY`` rotations, which
        halves the CNOT count to at most ``2**n - 2``.

        The phase cascade runs from the last qubit to the first: ``diag(e^{i w0}, e^{i w1})`` on qubit ``k`` equals
        ``RZ(w1 - w0)`` times a phase ``(w0 + w1) / 2`` that is left on qubits ``0..k-1``. Phases of zero amplitudes are
        free, so a pair with a single nonzero amplitude of phase ``w`` can take any ``RZ`` angle ``d``, provided the
        phase left behind is ``w + d / 2`` (or ``w - d / 2``); ``d`` is chosen to match another pair, which lets
        rotations that would otherwise be controlled collapse into fewer gates.

        Example:
            .. code-block:: python

                from qilisdk.core import QTensor
                from qilisdk.digital import Circuit

                state = QTensor.random(3, seed=42)
                circuit = Circuit.from_state(state)

        Args:
            state (QTensor): The ket to prepare. An unnormalized ket is normalized, with a warning.

        Returns:
            Circuit: A circuit whose action on ``|0...0>`` is ``state`` up to a global phase.

        Raises:
            ValueError: If ``state`` is not a ket, or is the zero vector.
        """
        if not state.is_ket():
            raise ValueError(f"Circuit.from_state expects a ket, but got a QTensor of shape {state.shape}.")
        amplitudes = state.dense().ravel()
        norm = float(np.linalg.norm(amplitudes))
        atol = get_settings().atol
        if norm < atol:
            raise ValueError("Cannot prepare the zero vector, as it is not a valid quantum state.")
        if abs(norm - 1.0) > atol:
            logger.warning("[Circuit] The state given to Circuit.from_state has norm {}, normalizing it.", norm)
            amplitudes /= norm
        nqubits = state.nqubits
        logger.debug("[Circuit] Building a state preparation circuit for {} qubits", nqubits)

        circuit = cls(nqubits)
        # Removing the global phase of the largest amplitude lets states that are real up to a phase skip the RZ cascade.
        magnitudes = np.abs(amplitudes)
        amplitudes *= np.exp(-1j * np.angle(amplitudes[np.argmax(magnitudes)]))
        is_real = bool(np.all(np.abs(amplitudes.imag) < atol))
        # Qubit k is rotated by RY(2 atan2(|b=1|, |b=0|)), controlled by the state of qubits 0..k-1.
        for target in range(nqubits):
            branches = magnitudes.reshape(1 << target, 2, -1)
            branch_norms = np.linalg.norm(branches, axis=2)
            # A real state keeps its signs in the last qubit's rotation, so it needs no phase cascade.
            if is_real and target == nqubits - 1:
                branch_norms = amplitudes.real.reshape(-1, 2)
            angles = 2 * np.arctan2(branch_norms[:, 1], branch_norms[:, 0])
            relevant = np.abs(branch_norms).sum(axis=1) >= atol
            circuit.add(_uniformly_controlled_rotation(RY, target, angles, relevant, atol))
        if is_real:
            return circuit

        # Each qubit, last to first, absorbs the relative phase of its pairs and passes their mean phase upwards.
        phases = np.angle(amplitudes)
        weights = magnitudes >= atol
        phase_gates: list[Gate] = []
        for target in reversed(range(nqubits)):
            pair_phases = phases.reshape(-1, 2)
            pair_weights = weights.reshape(-1, 2)
            both = pair_weights.all(axis=1)
            # Wrapping into (-pi, pi] keeps differences that agree modulo 2 pi equal, so the RZ stays uncontrolled.
            diffs = np.angle(np.exp(1j * (pair_phases[:, 1] - pair_phases[:, 0])))
            diffs = np.where(both, diffs, diffs[both][0] if both.any() else 0.0)
            phase_gates = _uniformly_controlled_rotation(RZ, target, diffs, both, atol) + phase_gates
            phases = np.where(pair_weights[:, 0], pair_phases[:, 0] + diffs / 2, pair_phases[:, 1] - diffs / 2)
            weights = pair_weights.any(axis=1)
        circuit.add(phase_gates)
        return circuit

    def __repr__(self) -> str:
        logger.trace(
            "[Circuit] Generating string representation of circuit with {} qubits and {} gates",
            self.nqubits,
            len(self.gates),
        )
        return f"Circuit(nqubits={self.nqubits}, gates={self.gates})"
