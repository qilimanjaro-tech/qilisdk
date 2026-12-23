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

import operator
from abc import ABC, abstractmethod
from collections.abc import Iterable
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar, Generic, TypeVar

import numpy as np
from loguru import logger
from scipy.linalg import expm
from typing_extensions import Self, override

from qilisdk.core.expression import Expression
from qilisdk.core.parameterizable import Parameterizable
from qilisdk.core.qtensor import QTensor
from qilisdk.core.variables import Parameter
from qilisdk.settings import get_settings
from qilisdk.utils.hashing import hash as qili_hash
from qilisdk.yaml import yaml

from .classical_register import DEFAULT_REGISTER, Bit, ClassicalRegister
from .exceptions import (
    GateHasNoMatrixError,
    GateNotParameterizedError,
    InvalidParameterNameError,
    NotAGateError,
    ParametersNotEqualError,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from qilisdk.core.interpolator import ParameterizedNumber

TBasicGate = TypeVar("TBasicGate", bound="BasicGate")
TGate = TypeVar("TGate", bound="Gate")
TOtherGate = TypeVar("TOtherGate", bound="Gate")

# Name used for this class in the error messages raised for analog objects.
_REJECT_TARGET = "a Gate"


def _complex_dtype() -> np.dtype:
    return get_settings().complex_precision.dtype


def _reject_analog_object(obj: object, target: str) -> None:
    """Raise a descriptive error if an analog object is used where a gate is expected.

    Importing the analog Paulis (``qilisdk.analog.X`` and friends) instead of the digital gates of
    the same name is a common mistake, and a :class:`~qilisdk.analog.Hamiltonian` is iterable, so
    without this check the failure surfaces as an obscure error about tuples.

    Args:
        obj (object): The object that is being combined with the digital object.
        target (str): The digital object being combined with, used in the error message.

    Raises:
        NotAGateError: If the object is an analog Hamiltonian or Pauli operator.
    """
    # Imported here to avoid a circular import between the analog and digital subpackages.
    from qilisdk.analog.hamiltonian import Hamiltonian, PauliOperator  # ruff: ignore[import-outside-top-level]

    if isinstance(obj, (Hamiltonian, PauliOperator)):
        raise NotAGateError(
            f"Cannot use the analog {type(obj).__name__} with {target}, only Gate objects are supported. "
            "This usually means the analog Paulis were imported instead of the digital gates: "
            "did you mean to import X, Y, Z or I from qilisdk.digital rather than from qilisdk.analog?"
        )


class Gate(Parameterizable, ABC):
    """
    Represents a quantum gate that can be used in quantum circuits.
    """

    PARAMETER_NAMES: ClassVar[list[str]] = []

    def __init__(self) -> None:
        super().__init__()
        logger.trace("[Gates] Initializing gate {}", type(self).__name__)

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Retrieve the name of the gate.

        Returns:
            str: The name of the gate.
        """

    @property
    @abstractmethod
    def matrix(self) -> QTensor:
        """
        Retrieve the matrix of the gate.

        Raises:
            GateHasNoMatrixError: If gate has no matrix.

        Returns:
            QTensor: The matrix of the gate.
        """

    @property
    def control_qubits(self) -> tuple[int, ...]:
        """
        Retrieve the indices of the control qubits.

        Returns:
            tuple[int, ...]: A tuple containing the indices of the control qubits.
        """
        return ()

    @property
    def target_qubits(self) -> tuple[int, ...]:
        """
        Retrieve the indices of the target qubits.

        Returns:
            tuple[int, ...]: A tuple containing the indices of the target qubits.
        """
        return ()

    @property
    def qubits(self) -> tuple[int, ...]:
        """
        Retrieve all qubits associated with the gate, including both control and target qubits.

        Returns:
            tuple[int, ...]: A tuple of all qubit indices on which the gate operates.
        """
        return self.control_qubits + self.target_qubits

    @property
    def nqubits(self) -> int:
        """
        Retrieve the number of qubits the gate acts upon.

        Returns:
            int: The number of qubits for this gate.
        """
        return len(self.qubits)

    @property
    def nparameters(self) -> int:
        """
        Retrieve the number of parameters for the gate.

        Returns:
            int: The count of parameters needed by the gate.
        """
        return len(self.get_parameters())

    @property
    def is_parameterized(self) -> bool:
        """
        Determine whether the gate requires parameters.

        Returns:
            bool: True if the gate is parameterized; otherwise, False.
        """
        return self.nparameters != 0

    def get_parameters(
        self,
        where: Callable[[Parameter], bool] | None = None,
    ) -> dict[str, float]:
        """
        Retrieve a mapping of parameter names to their corresponding values.

        Args:
            where (Callable[[Parameter], bool] | None): Optional predicate used to filter parameters.

        Returns:
            dict[str, float]: A dictionary mapping each parameter name to its numeric value.
        """
        return super().get_parameters(where=where)

    def get_parameter_names(
        self,
        where: Callable[[Parameter], bool] | None = None,
    ) -> list[str]:
        """
        Retrieve the symbolic names of the gate's parameters.

        Args:
            where (Callable[[Parameter], bool] | None): Optional predicate used to filter parameters.

        Returns:
            list[str]: A list containing the names of the parameters.
        """
        return super().get_parameter_names(where=where)

    def get_parameter_values(
        self,
        where: Callable[[Parameter], bool] | None = None,
    ) -> list[float]:
        """
        Retrieve the numerical values assigned to the gate's parameters.

        Args:
            where (Callable[[Parameter], bool] | None): Optional predicate used to filter parameters.

        Returns:
            list[float]: A list containing the parameter values.
        """
        return super().get_parameter_values(where=where)

    def set_parameters(self, parameters: dict[str, float]) -> None:
        """
        Set the parameters for the gate using a dictionary mapping names to values.

        Args:
            parameters (dict[str, float]): A dictionary where keys are parameter names and values are the new parameter values.

        Raises:
            GateNotParameterizedError: If gate is not parameterized.
            InvalidParameterNameError: If any provided parameter name is not valid for this gate.
        """
        if not self.is_parameterized:
            raise GateNotParameterizedError

        if any(name not in self.get_parameters() for name in parameters):
            raise InvalidParameterNameError
        super().set_parameters(parameters=parameters)

    def set_parameter_values(
        self,
        values: list[float],
        where: Callable[[Parameter], bool] | None = None,
    ) -> None:
        """
        Set the numerical values for the gate's parameters.

        Args:
            values (list[float]): A list containing new parameter values.
            where (Callable[[Parameter], bool] | None): Optional predicate selecting parameters to update.

        Raises:
            GateNotParameterizedError: If gate is not parameterized.
            ParametersNotEqualError: If ``values`` length does not match the selected parameter count.
        """
        if not self.is_parameterized:
            raise GateNotParameterizedError

        if len(values) != len(self.get_parameters(where=where)):
            raise ParametersNotEqualError
        super().set_parameter_values(values=values, where=where)

    def get_parameter_bounds(
        self,
        where: Callable[[Parameter], bool] | None = None,
    ) -> dict[str, tuple[float, float]]:
        """Return parameter bounds, optionally filtered by predicate."""
        return super().get_parameter_bounds(where=where)

    def set_parameter_bounds(self, ranges: dict[str, tuple[float, float]]) -> None:
        if not self.is_parameterized:
            raise GateNotParameterizedError
        super().set_parameter_bounds(ranges=ranges)

    def __add__(self, other: object) -> object:
        """Reject analog operands, leaving every other operand to handle the operation itself.

        Args:
            other (object): The object the gate is being added to.

        Returns:
            object: ``NotImplemented``, so that the other operand gets a chance to handle the
                operation (a :class:`~qilisdk.digital.Circuit` prepends the gate, for instance).
        """
        _reject_analog_object(other, _REJECT_TARGET)
        return NotImplemented

    __radd__ = __add__

    def __sub__(self, other: object) -> object:
        """Reject analog operands, leaving every other operand to handle the operation itself.

        Args:
            other (object): The object being subtracted from the gate.

        Returns:
            object: ``NotImplemented``, so that the other operand gets a chance to handle the
                operation.
        """
        _reject_analog_object(other, _REJECT_TARGET)
        return NotImplemented

    __rsub__ = __sub__

    def conditioned_on(self: Self, condition: ClassicalRegister | Bit, value: int = 1) -> ClassicallyConditioned[Self]:
        """
        Return this gate, but only applied when a classical bit or register holds a given value.

        The register's bits are read as a binary number whose most significant bit is bit 0, which is how they are
        written in the samples. A bit that no measurement has stored into yet holds 0.

        Example:
            .. code-block:: python

                from qilisdk.digital import Circuit, ClassicalRegister, M, X

                flag = ClassicalRegister(nbits=1, name="flag")
                circuit = Circuit(nqubits=1)
                circuit.add(M(0, onto=flag))
                circuit.add(X(0).conditioned_on(flag[0]))

        Args:
            condition (ClassicalRegister | Bit): The register or bit that is compared with ``value``.
            value (int): The value for which the gate is applied. Defaults to 1.

        Returns:
            ClassicallyConditioned: The conditioned gate.
        """
        return ClassicallyConditioned(self, condition, value)

    def __repr__(self) -> str:
        qubits_str = f"{self.qubits[0]}" if self.nqubits == 1 else str(self.qubits).replace("(", "").replace(")", "")
        if self.is_parameterized:
            param_str = ", ".join(f"{value}" for value in self.get_parameter_values())
            return f"{self.name}({qubits_str}, {param_str})"
        return f"{self.name}({qubits_str})"

    def __eq__(self, other: object) -> bool:
        # A conditioned gate has the name and qubits of the gate it wraps, so let it compare itself
        if not isinstance(other, Gate) or isinstance(other, ClassicallyConditioned):
            return NotImplemented
        return (
            self.name == other.name
            and self.qubits == other.qubits
            and np.allclose(self.get_parameter_values(), other.get_parameter_values(), atol=get_settings().atol)
        )

    def __hash__(self) -> int:
        atol = get_settings().atol
        ndecimals = int(-np.log10(atol))
        rounded_values = tuple(round(value, ndecimals) for value in self.get_parameter_values())
        return qili_hash((self.name, self.qubits, rounded_values))


@yaml.register_class
class BasicGate(Gate):
    """
    Represents a quantum gate that can be used in quantum circuits.
    """

    def __init__(
        self,
        target_qubits: tuple[int, ...],
        parameters: dict[str, Parameter] | None = None,
        parameter_transforms: dict[str, Expression] | None = None,
    ) -> None:
        """Build a basic gate.

        Args:
            target_qubits (tuple[int, ...]): Qubit indices the gate acts on. Duplicate indices are rejected.
            parameters (dict[str, Parameter] | None): Optional parameter objects keyed by label for parameterized gates.
            parameter_transforms (dict[str, Expression] | None): Optional symbolic transforms keyed by parameter name.

        Raises:
            ValueError: if duplicate target qubits are found.
            ValueError: if any parameter transform is not a parameterized term.
            InvalidParameterNameError: if any parameter mentioned in parameter_transforms is not in parameters.
        """
        logger.trace("[Gates] Building basic gate {} on target qubits {}", type(self).__name__, target_qubits)
        # Check for duplicate integers in target_qubits.
        super().__init__()
        if len(target_qubits) != len(set(target_qubits)):
            raise ValueError("Duplicate target qubits found.")

        self._target_qubits: tuple[int, ...] = target_qubits
        self._parameters: dict[str, Parameter] = parameters or {}
        self._parameter_transforms: dict[str, Expression] = parameter_transforms or {}

        # Check the transforms
        for term in self._parameter_transforms:
            # Ensure it's a parameterized term (i.e. no variables)
            if not self._parameter_transforms[term].is_parameterized():
                raise ValueError(
                    f"Parameter transform '{term}' must be a parameterized term containing only Parameters."
                )

            # Check that anything mentioned in parameter_transforms is also in parameters
            for param in self._parameter_transforms[term].variables():
                if param.label not in self._parameters:
                    raise InvalidParameterNameError

    @cached_property
    def matrix(self) -> QTensor:
        return self._generate_matrix()

    @property
    def target_qubits(self) -> tuple[int, ...]:
        return self._target_qubits

    def _invalidate_matrix(self) -> None:
        self.__dict__.pop("matrix", None)

    def set_parameters(self, parameters: dict[str, float]) -> None:
        super().set_parameters(parameters=parameters)
        self._invalidate_matrix()

    def set_parameter_values(
        self,
        values: list[float],
        where: Callable[[Parameter], bool] | None = None,
    ) -> None:
        super().set_parameter_values(values=values, where=where)
        self._invalidate_matrix()

    def set_parameter_bounds(self, ranges: dict[str, tuple[float, float]]) -> None:
        super().set_parameter_bounds(ranges=ranges)
        self._invalidate_matrix()

    def controlled(self: Self, *control_qubits: int) -> Controlled[Self]:
        """
        Creates a controlled version of this unitary gate.

        This method returns a new instance of a Controlled gate where the provided qubits serve as the
        control qubits and the current unitary gate is used as the target. The resulting gate operates
        on both the control and target qubits.

        Args:
            *control_qubits (int): One or more integer indices specifying the control qubits.

        Returns:
            Controlled: A new Controlled gate instance that wraps this unitary gate with the specified control qubits.
        """
        logger.trace(
            "[Gates] Creating controlled version of {} with control qubits {}", type(self).__name__, control_qubits
        )
        return Controlled(*control_qubits, basic_gate=self)

    def adjoint(self: Self) -> Adjoint[Self]:
        """
        Returns the adjoint (conjugate transpose) of this unitary gate.

        This method constructs and returns a new gate whose matrix is the conjugate transpose of the current
        gate's matrix. The adjoint (or Hermitian conjugate) is commonly used to reverse the effect of a unitary operation.

        Returns:
            Adjoint: A new Adjoint gate instance representing the adjoint of this gate.
        """
        logger.trace("[Gates] Creating adjoint of {}", type(self).__name__)
        return Adjoint(basic_gate=self)

    def exponential(self: Self) -> Exponential[Self]:
        """
        Returns the exponential of this unitary gate.

        This method computes the matrix exponential of the current gate's matrix, resulting in a new gate.
        The matrix exponential is useful for representing continuous time evolution in quantum systems and
        appears in various quantum mechanics and quantum computing applications.

        Returns:
            Exponential: A new Exponential gate instance whose matrix is the matrix exponential of the current gate's matrix.
        """
        logger.trace("[Gates] Creating exponential of {}", type(self).__name__)
        return Exponential(basic_gate=self)

    @abstractmethod
    def _generate_matrix(self) -> QTensor: ...


@yaml.register_class
class Modified(Gate, Generic[TBasicGate]):
    def __init__(self, basic_gate: TBasicGate) -> None:
        super().__init__()
        logger.trace("[Gates] Wrapping gate {} in {}", type(basic_gate).__name__, type(self).__name__)
        self._basic_gate: TBasicGate = basic_gate
        self._link_parameters(self._basic_gate)

    @property
    def basic_gate(self) -> TBasicGate:
        return self._basic_gate

    @cached_property
    def matrix(self) -> QTensor:
        return self._generate_matrix()

    @property
    def target_qubits(self) -> tuple[int, ...]:
        return self._basic_gate.target_qubits

    @property
    def nparameters(self) -> int:
        return self._basic_gate.nparameters

    @property
    def is_parameterized(self) -> bool:
        return self._basic_gate.is_parameterized

    def get_parameters(
        self,
        where: Callable[[Parameter], bool] | None = None,
    ) -> dict[str, float]:
        return self._basic_gate.get_parameters(where=where)

    def get_parameter_names(
        self,
        where: Callable[[Parameter], bool] | None = None,
    ) -> list[str]:
        return self._basic_gate.get_parameter_names(where=where)

    def get_parameter_values(
        self,
        where: Callable[[Parameter], bool] | None = None,
    ) -> list[float]:
        return self._basic_gate.get_parameter_values(where=where)

    def _invalidate_matrix(self) -> None:
        self.__dict__.pop("matrix", None)

    def set_parameters(self, parameters: dict[str, float]) -> None:
        self._basic_gate.set_parameters(parameters=parameters)
        self._invalidate_matrix()

    def set_parameter_values(
        self,
        values: list[float],
        where: Callable[[Parameter], bool] | None = None,
    ) -> None:
        self._basic_gate.set_parameter_values(values=values, where=where)
        self._invalidate_matrix()

    def get_parameter_bounds(
        self,
        where: Callable[[Parameter], bool] | None = None,
    ) -> dict[str, tuple[float, float]]:
        return self._basic_gate.get_parameter_bounds(where=where)

    def set_parameter_bounds(self, ranges: dict[str, tuple[float, float]]) -> None:
        self._basic_gate.set_parameter_bounds(ranges)

    @abstractmethod
    def _generate_matrix(self) -> QTensor: ...

    def is_modified_from(self, gate_type: type[TBasicGate]) -> bool:
        return isinstance(self.basic_gate, gate_type)


@yaml.register_class
class Controlled(Modified[TBasicGate]):
    def __init__(self, *control_qubits: int, basic_gate: TBasicGate | Controlled[TBasicGate]) -> None:
        logger.trace("[Gates] Constructing Controlled gate with control qubits {}", control_qubits)
        # If doing Controlled of another Controlled, combine into one with all control qubits.
        if isinstance(basic_gate, Controlled):
            control_qubits += basic_gate.control_qubits
            inner_gate = basic_gate.basic_gate
        else:
            inner_gate = basic_gate

        super().__init__(basic_gate=inner_gate)

        # Check for duplicate integers in control_qubits.
        if len(control_qubits) != len(set(control_qubits)):
            raise ValueError("Duplicate control qubits found.")

        # Check if any integer in control_qubits is also in unitary_gate.target_qubits.
        if set(control_qubits) & set(inner_gate.target_qubits):
            raise ValueError("Some control qubits are the same as unitary gate's target qubits.")

        # Make sure we have some control qubits
        if len(control_qubits) == 0:
            raise ValueError("At least one control qubit must be specified.")

        self._control_qubits = control_qubits + inner_gate.control_qubits

    def _generate_matrix(self) -> QTensor:
        logger.trace("[Gates] Generating Controlled matrix for {} on {} qubits", self.name, self.nqubits)
        i_full = np.eye(1 << self.nqubits, dtype=_complex_dtype())
        # Construct projector P_control = |1...1><1...1| on the n control qubits.
        P = np.array([[0, 0], [0, 1]], dtype=_complex_dtype())
        for _ in range(len(self.control_qubits) - len(self.basic_gate.control_qubits) - 1):
            P = np.kron(P, np.array([[0, 0], [0, 1]], dtype=_complex_dtype()))
        # Extend the projector to the full space (control qubits ⊗ target qubit). It acts as P_control ⊗ I_target.
        i_target = np.eye(1 << self.basic_gate.nqubits, dtype=_complex_dtype())
        # The controlled gate is then:
        controlled = i_full + np.kron(P, self.basic_gate.matrix.dense() - i_target)
        return QTensor(controlled)

    @property
    def control_qubits(self) -> tuple[int, ...]:
        return self._control_qubits

    @property
    def name(self) -> str:
        return "C" * len(self.control_qubits) + self.basic_gate.name


@yaml.register_class
class Adjoint(Modified[TBasicGate]):
    """
    Represents the adjoint (conjugate transpose) of a unitary gate.
    """

    def __init__(self, basic_gate: TBasicGate) -> None:
        super().__init__(basic_gate=basic_gate)
        logger.trace("[Gates] Constructing Adjoint of {}", type(basic_gate).__name__)

    def _generate_matrix(self) -> QTensor:
        logger.trace("[Gates] Generating Adjoint matrix for {}", self.name)
        return self.basic_gate.matrix.dagger()

    @property
    def control_qubits(self) -> tuple[int, ...]:
        return self.basic_gate.control_qubits

    @property
    def name(self) -> str:
        """
        Get the name of the adjoint gate.

        The name is constructed by appending an adjoint symbol (†) to the name of the underlying gate.
        For example, if the underlying gate's name is "X", this property returns "X†".

        Returns:
            str: The name of the adjoint gate.
        """
        return self.basic_gate.name + "†"


@yaml.register_class
class Exponential(Modified[TBasicGate]):
    """
    Represents the exponential of a unitary gate.
    The matrix of this gate is computed as the matrix exponential (e^(gate.matrix))
    of the underlying gate's matrix.
    """

    def __init__(self, basic_gate: TBasicGate) -> None:
        super().__init__(basic_gate=basic_gate)
        logger.trace("[Gates] Constructing Exponential of {}", type(basic_gate).__name__)

    def _generate_matrix(self) -> QTensor:
        logger.trace("[Gates] Generating Exponential matrix for {}", self.name)
        return QTensor(expm(self.basic_gate.matrix.dense()))

    @property
    def target_qubits(self) -> tuple[int, ...]:
        # The exponential of a controlled gate is not itself controlled, so every qubit is a target
        return self.basic_gate.qubits

    @property
    def name(self) -> str:
        """
        Get the name of the exponential gate.

        The name is constructed by prepending the underlying gate's name within "e^".
        For example, if the underlying gate's name is "X", the exponential gate's name is "e^X".

        Returns:
            str: The generated name of the exponential gate.
        """
        return f"e^{self.basic_gate.name}"


@yaml.register_class
class ClassicallyConditioned(Gate, Generic[TGate]):
    """
    A gate that is only applied when a classical bit, or a whole classical register, holds a given value.

    The bits are those that measurements store their outcomes in, so the rest of a circuit can depend on what was
    measured. A register's bits are read as a binary number whose most significant bit is bit 0, which is how they are
    written in the samples, so ``value=1`` on a register of two bits applies the gate when bit 0 holds 0 and bit 1
    holds 1. A bit that no measurement has stored into yet holds 0. A condition can't read a bit that was last written
    by a measurement with ``collapse=False``, since the state then does not match any single outcome.

    Only the statevector methods of QiliSim can simulate classically conditioned gates. Create them with
    :meth:`Gate.conditioned_on`.

    Example:
        .. code-block:: python

            from qilisdk.digital import CNOT, Circuit, ClassicalRegister, H, M, X, Z

            # Teleport the state of qubit 0 onto qubit 2
            bits = ClassicalRegister(nbits=2, name="bits")
            circuit = Circuit(nqubits=3)
            circuit.add([H(1), CNOT(1, 2), CNOT(0, 1), H(0)])
            circuit.add(M(0, 1, onto=bits))
            circuit.add(X(2).conditioned_on(bits[1]))
            circuit.add(Z(2).conditioned_on(bits[0]))
    """

    def __init__(self, gate: TGate, condition: ClassicalRegister | Bit, value: int = 1) -> None:
        """
        Initialize a classically conditioned gate.

        Args:
            gate (Gate): The gate to apply when the condition holds.
            condition (ClassicalRegister | Bit): The register or bit that is compared with ``value``.
            value (int): The value for which the gate is applied. Defaults to 1.

        Raises:
            TypeError: If ``gate`` is a measurement, a barrier, a reset or already conditioned, or ``condition`` is not a
                classical register or bit.
            ValueError: If ``value`` can't be held by the bits of ``condition``.
        """
        if isinstance(gate, (M, Barrier, Reset)):
            raise TypeError(f"Only unitary gates can be classically conditioned, got {gate!r}.")
        if isinstance(gate, ClassicallyConditioned):
            raise TypeError(f"The gate {gate!r} is already classically conditioned, and can't take another condition.")
        if isinstance(condition, ClassicalRegister):
            bits = tuple(condition)
        elif isinstance(condition, Bit):
            bits = (condition,)
        else:
            raise TypeError(f"A gate is conditioned on a ClassicalRegister or one of its bits, got {condition!r}.")
        value = operator.index(value)
        if not 0 <= value < 1 << len(bits):
            raise ValueError(f"The value {value} can't be held by {len(bits)} classical bit{'s' * (len(bits) > 1)}.")
        super().__init__()
        self._gate: TGate = gate
        self._bits = bits
        self._value = value
        self._link_parameters(gate)

    @property
    def gate(self) -> TGate:
        """
        Retrieve the gate that is applied when the condition holds.

        Returns:
            Gate: The conditioned gate.
        """
        return self._gate

    @property
    def bits(self) -> tuple[Bit, ...]:
        """
        Retrieve the classical bits that the condition reads, most significant first.

        Returns:
            tuple[Bit, ...]: The bits compared with :attr:`value`.
        """
        return self._bits

    @property
    def value(self) -> int:
        """
        Retrieve the value that the bits must hold for the gate to be applied.

        Returns:
            int: The value, read with the first of :attr:`bits` as the most significant bit.
        """
        return self._value

    @property
    def name(self) -> str:
        return self._gate.name

    @property
    def matrix(self) -> QTensor:
        raise GateHasNoMatrixError

    @property
    def control_qubits(self) -> tuple[int, ...]:
        return self._gate.control_qubits

    @property
    def target_qubits(self) -> tuple[int, ...]:
        return self._gate.target_qubits

    @property
    def nparameters(self) -> int:
        return self._gate.nparameters

    @property
    def is_parameterized(self) -> bool:
        return self._gate.is_parameterized

    def get_parameters(
        self,
        where: Callable[[Parameter], bool] | None = None,
    ) -> dict[str, float]:
        return self._gate.get_parameters(where=where)

    def get_parameter_names(
        self,
        where: Callable[[Parameter], bool] | None = None,
    ) -> list[str]:
        return self._gate.get_parameter_names(where=where)

    def get_parameter_values(
        self,
        where: Callable[[Parameter], bool] | None = None,
    ) -> list[float]:
        return self._gate.get_parameter_values(where=where)

    def set_parameters(self, parameters: dict[str, float]) -> None:
        self._gate.set_parameters(parameters=parameters)

    def set_parameter_values(
        self,
        values: list[float],
        where: Callable[[Parameter], bool] | None = None,
    ) -> None:
        self._gate.set_parameter_values(values=values, where=where)

    def get_parameter_bounds(
        self,
        where: Callable[[Parameter], bool] | None = None,
    ) -> dict[str, tuple[float, float]]:
        return self._gate.get_parameter_bounds(where=where)

    def set_parameter_bounds(self, ranges: dict[str, tuple[float, float]]) -> None:
        self._gate.set_parameter_bounds(ranges)

    def with_gate(self, gate: TOtherGate) -> ClassicallyConditioned[TOtherGate]:
        """
        Return another gate conditioned on the same bits and value as this one.

        Args:
            gate (Gate): The gate to condition.

        Returns:
            ClassicallyConditioned: The conditioned gate.
        """
        conditioned = ClassicallyConditioned(gate, self._bits[0], 0)
        conditioned._bits = self._bits
        conditioned._value = self._value
        return conditioned

    def _condition_key(self) -> tuple:
        """
        Everything that identifies the condition.

        The size of the ``"default"`` register is left out, as it can grow once the gate is in a circuit.

        Returns:
            tuple: The register name, size and index of every bit, and the value.
        """
        bits = tuple(
            (bit.register.name, 0 if bit.register.name == DEFAULT_REGISTER else bit.register.nbits, bit.index)
            for bit in self._bits
        )
        return bits, self._value

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gate):
            return NotImplemented
        if not isinstance(other, ClassicallyConditioned):
            return False
        return self._gate == other._gate and self._condition_key() == other._condition_key()

    @override
    def __hash__(self) -> int:
        return qili_hash((hash(self._gate), *self._condition_key()))

    @override
    def __repr__(self) -> str:
        register = self._bits[0].register
        if len(self._bits) == 1:
            condition = repr(self._bits[0])
        elif self._bits == tuple(register):
            condition = register.name
        else:
            condition = repr(list(self._bits))
        value = f", value={self._value}" if self._value != 1 else ""
        return f"{self._gate!r}.conditioned_on({condition}{value})"


@yaml.register_class
class M(Gate):
    """
    Measurement operation on a qubit. The measurement is performed in the computational basis.

    The outcome of each measured qubit is stored in a classical bit, by default the bit with the same index as the qubit
    in the circuit's ``"default"`` register. ``onto`` stores it in the bits of any other
    :class:`~qilisdk.digital.classical_register.ClassicalRegister` instead. The samples of a circuit are the registers
    written by its final block of measurements, while measurements in the middle of the circuit are reported as
    intermediate results.

    By default a measurement collapses the state of the qubits it measures, so later gates act on the post-measurement
    (mixed) state. With ``collapse=False`` the outcome is still recorded, but the state is left untouched, which is
    cheaper to simulate and useful for peeking at a state mid-circuit. Only simulators can honour this.

    Simulating a mid-circuit collapse exactly needs a density matrix, whose memory grows with ``4**nqubits``. Set a
    :class:`~qilisdk.backends.backend_config.MonteCarloConfig` to sample it with state vectors instead.

    Example:
        .. code-block:: python

            from qilisdk.digital import Circuit, ClassicalRegister, M

            flag = ClassicalRegister(nbits=1, name="flag")
            circuit = Circuit(nqubits=3)
            circuit.add(M(0, 1))
            circuit.add(M(2, onto=flag))
            circuit.add(M(0, collapse=False))
    """

    # Default for measurements serialized before they stored their bits
    _bits: tuple[Bit, ...] = ()
    # Default for measurements serialized before they chose whether to collapse
    _collapse: bool = True

    def __init__(
        self,
        *qubits: int,
        onto: ClassicalRegister | Bit | Sequence[Bit] | None = None,
        collapse: bool = True,
    ) -> None:
        """
        Initialize a measurement operation.

        Args:
            qubits (int): One or more qubit indices to measure.
            onto (ClassicalRegister | Bit | Sequence[Bit] | None): The register, bit or bits in which
                to store the outcome of each measured qubit, one bit per qubit and in the same order. Defaults to None,
                which stores each outcome in the bit of the ``"default"`` register with the same index as its qubit.
            collapse (bool): Whether the measurement collapses the state of the measured qubits. Defaults to True.

        Raises:
            TypeError: If ``onto`` contains anything other than classical bits.
            ValueError: If ``onto`` is given and does not contain exactly one bit per measured qubit.
        """
        self._target_qubits = qubits
        self._collapse = collapse
        if onto is not None:
            self._bits = tuple(onto) if isinstance(onto, Iterable) else (onto,)
            if not all(isinstance(bit, Bit) for bit in self._bits):
                raise TypeError(
                    f"Measurements are stored onto a ClassicalRegister or its bits, such as register[0], got {onto!r}."
                )
        if onto is not None and len(self._bits) != len(qubits):
            raise ValueError(
                f"A measurement needs exactly one classical bit per measured qubit, got {len(self._bits)} bits "
                f"for {len(qubits)} qubits."
            )
        super().__init__()

    @property
    def name(self) -> str:
        return "M"

    @property
    def matrix(self) -> QTensor:
        raise GateHasNoMatrixError

    @property
    def target_qubits(self) -> tuple[int, ...]:
        return self._target_qubits

    @property
    def bits(self) -> tuple[Bit, ...]:
        """
        Retrieve the classical bits in which the measurement outcomes are stored.

        Returns:
            tuple[Bit, ...]: One bit per target qubit. Empty for a measurement that was not given any bits,
                as it only gets those of the ``"default"`` register once it is added to a circuit.
        """
        return self._bits

    @property
    def uses_default_bits(self) -> bool:
        """
        Whether every outcome is stored in the bit of the ``"default"`` register with the same index as its qubit.

        Returns:
            bool: True for a measurement that was not given any other bits.
        """
        return all(
            bit.register.name == DEFAULT_REGISTER and bit.index == qubit for qubit, bit in zip(self.qubits, self.bits)
        )

    @property
    def collapse(self) -> bool:
        """
        Whether the measurement collapses the state of the measured qubits.

        Returns:
            bool: True if the state collapses, False if the outcome is only recorded.
        """
        return self._collapse

    def _key(self) -> tuple:
        """
        Everything that identifies the measurement.

        The size of the ``"default"`` register is left out, as it is only known once the measurement is in a circuit.

        Returns:
            tuple: The measured qubits, the bits they are stored in, and whether they collapse.
        """
        if self.uses_default_bits:
            return self.qubits, None, self.collapse
        bits = tuple(
            (bit.register.name, 0 if bit.register.name == DEFAULT_REGISTER else bit.register.nbits, bit.index)
            for bit in self.bits
        )
        return self.qubits, bits, self.collapse

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, M):
            return super().__eq__(other)
        return self._key() == other._key()

    @override
    def __hash__(self) -> int:
        return qili_hash((self.name, *self._key()))

    @override
    def __repr__(self) -> str:
        extras = ""
        if not self.uses_default_bits:
            register = self.bits[0].register
            onto = list(self.bits) if len(self.bits) > 1 else self.bits[0]
            extras += f", onto={register.name if self.bits == tuple(register) else onto}"
        if not self.collapse:
            extras += ", collapse=False"
        return f"{super().__repr__()[:-1]}{extras})"


@yaml.register_class
class Barrier(Gate):
    """
    A separator between sections of a circuit, drawn as a vertical line across its qubits.

    A barrier has no effect on the state, so simulators skip it. The
    :class:`~qilisdk.digital.circuit_transpiler.CircuitTranspiler` keeps it in place (remapped to physical
    qubits when routing) and does not optimize across it, so ``X(0), Barrier(), X(0)`` is not cancelled
    and single-qubit gates on either side of it are not fused together.

    When created without any qubits, adding it to a circuit stores a new barrier spanning every qubit of
    that circuit, rather than the object passed in, so the same ``Barrier()`` can be added to circuits of
    different sizes.

    Example:
        .. code-block:: python

            from qilisdk.digital import CNOT, Barrier, Circuit, H

            circuit = Circuit(2)
            circuit.add([H(0), Barrier(), CNOT(0, 1)])
    """

    def __init__(self, *qubits: int) -> None:
        """
        Initialize a barrier.

        Args:
            qubits (int): The qubit indices the barrier spans. Leave empty to span every qubit of
                the circuit the barrier is added to.

        Raises:
            ValueError: If the same qubit is given more than once.
        """
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"A barrier cannot act on the same qubit more than once, got {qubits}.")
        self._target_qubits = tuple(qubits)
        super().__init__()

    @property
    def name(self) -> str:
        return "Barrier"

    @property
    def matrix(self) -> QTensor:
        raise GateHasNoMatrixError

    @property
    def target_qubits(self) -> tuple[int, ...]:
        return self._target_qubits


@yaml.register_class
class Reset(Gate):
    """
    Return qubits to :math:`|0\\rangle`, whatever state they are in.

    The qubits can then be used again within the same circuit. Unlike a measurement nothing is recorded, so a reset adds
    no classical bits or intermediate results. It is not unitary: resetting a qubit that is entangled with others leaves
    those in a mixed state, as if the qubit had been measured and the outcome thrown away.

    Simulating this exactly needs a density matrix, whose memory grows with ``4**nqubits``. Set a
    :class:`~qilisdk.backends.backend_config.MonteCarloConfig` to sample it with state vectors instead.

    Only the statevector methods of QiliSim can simulate resets. Noise attached to every gate, or to ``Reset``, is
    applied right after the reset, which can be used to model an imperfect one.

    Example:
        .. code-block:: python

            from qilisdk.digital import CNOT, Circuit, H, M, Reset

            circuit = Circuit(nqubits=2)
            circuit.add([H(0), CNOT(0, 1)])
            circuit.add(Reset(0))
            circuit.add(M(0, 1))
    """

    def __init__(self, *qubits: int) -> None:
        """
        Initialize a reset.

        Args:
            qubits (int): One or more qubit indices to reset.

        Raises:
            ValueError: If no qubits are given, or the same qubit is given more than once.
        """
        if not qubits:
            raise ValueError("A reset needs at least one qubit.")
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"A reset cannot act on the same qubit more than once, got {qubits}.")
        self._target_qubits = tuple(qubits)
        super().__init__()

    @property
    def name(self) -> str:
        return "Reset"

    @property
    def matrix(self) -> QTensor:
        raise GateHasNoMatrixError

    @property
    def target_qubits(self) -> tuple[int, ...]:
        return self._target_qubits


@yaml.register_class
class I(BasicGate):
    """
    The Identity gate.

    The associated matrix is:

    .. code-block:: text

       [[1, 0],
       [0, 1]]

    """

    def __init__(self, qubit: int) -> None:
        """
        Initialize an identity gate.

        Args:
            qubit (int): The target qubit index for the identity gate.
        """
        super().__init__(target_qubits=(qubit,))

    @property
    def name(self) -> str:
        return "I"

    def _generate_matrix(self) -> QTensor:  # ruff: ignore[no-self-use]
        return QTensor(np.array([[1, 0], [0, 1]], dtype=_complex_dtype()))


@yaml.register_class
class X(BasicGate):
    """
    The Pauli-X gate.

    The associated matrix is:

    .. code-block:: text

       [[0, 1],
       [1, 0]]

    This is a pi radians rotation around the X-axis in the Bloch sphere.
    """

    def __init__(self, qubit: int) -> None:
        """
        Initialize a Pauli-X gate.

        Args:
            qubit (int): The target qubit index for the X gate.
        """
        super().__init__(target_qubits=(qubit,))

    @property
    def name(self) -> str:
        return "X"

    def _generate_matrix(self) -> QTensor:  # ruff: ignore[no-self-use]
        return QTensor(np.array([[0, 1], [1, 0]], dtype=_complex_dtype()))


@yaml.register_class
class Y(BasicGate):
    """
    The Pauli-Y gate.

    The associated matrix is:

    .. code-block:: text

       [[ 0, -i ],
        [ i,  0 ]]

    This is a pi radians rotation around the Y-axis in the Bloch sphere.
    """

    def __init__(self, qubit: int) -> None:
        """
        Initialize a Pauli-Y gate.

        Args:
            qubit (int): The target qubit index for the Y gate.
        """
        super().__init__(target_qubits=(qubit,))

    @property
    def name(self) -> str:
        return "Y"

    def _generate_matrix(self) -> QTensor:  # ruff: ignore[no-self-use]
        return QTensor(np.array([[0, -1j], [1j, 0]], dtype=_complex_dtype()))


@yaml.register_class
class Z(BasicGate):
    """
    The Pauli-Z gate.

    The associated matrix is:

    .. code-block:: text

        [[1, 0],
        [0, -1]]

    This is a pi radians rotation around the Z-axis in the Bloch sphere.
    """

    def __init__(self, qubit: int) -> None:
        """
        Initialize a Pauli-Z gate.

        Args:
            qubit (int): The target qubit index for the Z gate.
        """
        super().__init__(target_qubits=(qubit,))

    @property
    def name(self) -> str:
        return "Z"

    def _generate_matrix(self) -> QTensor:  # ruff: ignore[no-self-use]
        return QTensor(np.array([[1, 0], [0, -1]], dtype=_complex_dtype()))


@yaml.register_class
class H(BasicGate):
    """
    The Hadamard gate.

    The associated matrix is:

    .. code-block:: text

        [[1/sqrt(2),  1/sqrt(2)],
         [1/sqrt(2), -1/sqrt(2)]]

    This is a pi radians rotation around the (X+Z)-axis in the Bloch sphere.
    """

    def __init__(self, qubit: int) -> None:
        """
        Initialize a Hadamard gate.

        Args:
            qubit (int): The target qubit index for the Hadamard gate.
        """
        super().__init__(target_qubits=(qubit,))

    @property
    def name(self) -> str:
        return "H"

    def _generate_matrix(self) -> QTensor:  # ruff: ignore[no-self-use]
        return QTensor((1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=_complex_dtype()))


@yaml.register_class
class S(BasicGate):
    """
    Represents the S gate, which induces a pi/2 phase.

    The associated matrix is:

    .. code-block:: text

        [[1, 0],
         [0, i]]

    This gate is also known as the square root of Z gate: ``S**2=Z``, or equivalently it is a pi/2 radians rotation around the Z-axis in the Bloch sphere.
    """

    def __init__(self, qubit: int) -> None:
        """
        Initialize an S gate.

        Args:
            qubit (int): The target qubit index for the S gate.
        """
        super().__init__(target_qubits=(qubit,))

    @property
    def name(self) -> str:
        return "S"

    def _generate_matrix(self) -> QTensor:  # ruff: ignore[no-self-use]
        return QTensor(np.array([[1, 0], [0, 1j]], dtype=_complex_dtype()))


@yaml.register_class
class T(BasicGate):
    """
    Represents the T gate, which induces a pi/4 phase.

    The associated matrix is:

    .. code-block:: text

        [[1,           0],
         [0, exp(i*pi/4)]]

    This gate is also known as the fourth-root of Z gate: ``T**4=Z``, or equivalently it is a pi/4 radians rotation around the Z-axis in the Bloch sphere.
    """

    def __init__(self, qubit: int) -> None:
        """
        Initialize a T gate.

        Args:
            qubit (int): The target qubit index for the T gate.
        """
        super().__init__(target_qubits=(qubit,))

    @property
    def name(self) -> str:
        return "T"

    def _generate_matrix(self) -> QTensor:  # ruff: ignore[no-self-use]
        return QTensor(np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=_complex_dtype()))


def _process_param(
    name: str,
    value: ParameterizedNumber,
    params_to_init: dict[str, Parameter],
    terms_to_init: dict[str, Expression],
) -> None:
    """
    Process a parameter value and update the params_to_init and terms_to_init dictionaries.
    Args:
        name (str): The name of the parameter.
        value (ParameterizedNumber): The value of the parameter — a float or an Expression whose
            free leaves are all Parameters (the parameter-only invariant of ParameterizedNumber).
        params_to_init (dict[str, Parameter]): The dictionary to initialize parameters.
        terms_to_init (dict[str, Expression]): The dictionary to initialize terms.
    Raises:
        ValueError: If an Expression is provided that references decision Variables instead of
            Parameters. This is the runtime check for the parameter-only invariant that
            ParameterizedNumber documents but the type system cannot enforce.
    """
    logger.trace("[Gates] Processing parameter {}", name)
    if isinstance(value, Parameter):
        params_to_init[name] = value
    elif isinstance(value, Expression):
        if not value.is_parameterized() and len(value.variables()) > 0:
            raise ValueError(f"Gate Expression '{name}' must contain only Parameters, not Variables.")
        for param in value.variables():
            if isinstance(param, Parameter):
                params_to_init[param.label] = param
        terms_to_init[name] = value
    else:
        params_to_init[name] = Parameter(name, value)


@yaml.register_class
class RX(BasicGate):
    """
    Represents a `theta` angle rotation around the X-axis (polar) in the Bloch sphere.

    The associated matrix is:

    .. code-block:: text

        [[cos(theta/2),     -i*sin(theta/2)],
         [-i*sin(theta/2),     cos(theta/2)]]

    This is an exponential of the Pauli-X operator:
        ``RX(theta) = exp(-i*theta*X/2)``
    """

    PARAMETER_NAMES: ClassVar[list[str]] = ["theta"]

    def __init__(self, qubit: int, *, theta: ParameterizedNumber) -> None:
        """
        Initialize an RX gate.

        Args:
            qubit (int): The target qubit index for the rotation.
            theta (ParameterizedNumber): The rotation angle (polar) in radians.

        """

        # Initialize parameter terms dictionary
        params_to_init: dict[str, Parameter] = {}
        terms_to_init: dict[str, Expression] = {}

        # Process the parameters
        _process_param("theta", theta, params_to_init, terms_to_init)

        # Initialize the base class
        super().__init__(
            target_qubits=(qubit,),
            parameters=params_to_init,
            parameter_transforms=terms_to_init,
        )

    @property
    def name(self) -> str:
        return "RX"

    @property
    def theta(self) -> float:
        if "theta" in self._parameter_transforms:
            val = self._parameter_transforms["theta"].evaluate({})
            if isinstance(val, complex):
                return val.real
            return val
        return self.get_parameters()["theta"]

    def _generate_matrix(self) -> QTensor:
        theta = self.theta
        cos_half = np.cos(theta / 2)
        sin_half = np.sin(theta / 2)
        return QTensor(np.array([[cos_half, -1j * sin_half], [-1j * sin_half, cos_half]], dtype=_complex_dtype()))


@yaml.register_class
class RY(BasicGate):
    """
    Represents a `theta` angle rotation around the Y-axis (polar) in the Bloch sphere.

    The associated matrix is:

    .. code-block:: text

        [[cos(theta/2), -sin(theta/2)],
         [sin(theta/2),  cos(theta/2)]]

    This is an exponential of the Pauli-Y operator:
        ``RY(theta) = exp(-i*theta*Y/2)``
    """

    PARAMETER_NAMES: ClassVar[list[str]] = ["theta"]

    def __init__(self, qubit: int, *, theta: ParameterizedNumber) -> None:
        """
        Initialize an RY gate.

        Args:
            qubit (int): The target qubit index for the rotation.
            theta (ParameterizedNumber): The rotation angle (polar) in radians.

        """

        # Initialize parameter terms dictionary
        params_to_init: dict[str, Parameter] = {}
        terms_to_init: dict[str, Expression] = {}

        # Process the parameters
        _process_param("theta", theta, params_to_init, terms_to_init)

        # Initialize the base class
        super().__init__(
            target_qubits=(qubit,),
            parameters=params_to_init,
            parameter_transforms=terms_to_init,
        )

    @property
    def name(self) -> str:
        return "RY"

    @property
    def theta(self) -> float:
        if "theta" in self._parameter_transforms:
            val = self._parameter_transforms["theta"].evaluate({})
            if isinstance(val, complex):
                return val.real
            return val
        return self.get_parameters()["theta"]

    def _generate_matrix(self) -> QTensor:
        theta = self.theta
        cos_half = np.cos(theta / 2)
        sin_half = np.sin(theta / 2)
        return QTensor(np.array([[cos_half, -sin_half], [sin_half, cos_half]], dtype=_complex_dtype()))


@yaml.register_class
class RZ(BasicGate):
    """
    Represents a `phi` angle rotation around the Z-axis (azimuthal) in the Bloch sphere.

    The associated matrix is:

    .. code-block:: text

        [[exp(-i*phi/2),              0],
         [0,               exp(i*phi/2)]]

    This is an exponential of the Pauli-Z operator:
        ``RZ(phi) = exp(-i*phi*Z/2)``

    Which is equivalent to the U1 gate plus a global phase:
        ``RZ(phi) = exp(-i*phi/2)U1(phi)``

    Other unitaries you can get from this one are:
        - ``RZ(phi=pi) = exp(-i*pi/2) Z = -i Z``
        - ``RZ(phi=pi/2) = exp(-i*pi/4) S``
        - ``RZ(phi=pi/4) = exp(-i*pi/8) T``
    """

    PARAMETER_NAMES: ClassVar[list[str]] = ["phi"]

    def __init__(self, qubit: int, *, phi: ParameterizedNumber) -> None:
        """
        Initialize an RZ gate.

        Args:
            qubit (int): The target qubit index for the rotation.
            phi (ParameterizedNumber): The rotation angle (azimuthal) in radians.

        """

        # Initialize parameter terms dictionary
        params_to_init: dict[str, Parameter] = {}
        terms_to_init: dict[str, Expression] = {}

        # Process the parameters
        _process_param("phi", phi, params_to_init, terms_to_init)

        # Initialize the base class
        super().__init__(
            target_qubits=(qubit,),
            parameters=params_to_init,
            parameter_transforms=terms_to_init,
        )

    @property
    def name(self) -> str:
        return "RZ"

    @property
    def phi(self) -> float:
        if "phi" in self._parameter_transforms:
            val = self._parameter_transforms["phi"].evaluate({})
            if isinstance(val, complex):
                return val.real
            return val
        return self.get_parameters()["phi"]

    def _generate_matrix(self) -> QTensor:
        phi = self.phi
        return QTensor(np.array([[np.exp(-0.5j * phi), 0.0], [0.0, np.exp(0.5j * phi)]], dtype=_complex_dtype()))


@yaml.register_class
class U1(BasicGate):
    """
    Represents the U1 gate defined by an azimuthal angle `phi`.

    The associated matrix is:

    .. code-block:: text

        [[1,            0],
         [0, exp(i*phi)]]

    Which is equivalent to the RZ gate plus a global phase:
        ``U1(phi) = exp(i*phi/2)RZ(phi)``

    Other unitaries you can get from this one are:
        - ``U1(phi=np.pi) = Z``
        - ``U1(phi=np.pi/2) = S``
        - ``U1(phi=np.pi/4) = T``
    """

    PARAMETER_NAMES: ClassVar[list[str]] = ["phi"]

    def __init__(self, qubit: int, *, phi: ParameterizedNumber) -> None:
        """
        Initialize a U1 gate.

        Args:
            qubit (int): The target qubit index for the U1 gate.
            phi (ParameterizedNumber): The phase to add, or equivalently the rotation angle (azimuthal) in radians.
        """
        # Initialize parameter terms dictionary
        params_to_init: dict[str, Parameter] = {}
        terms_to_init: dict[str, Expression] = {}

        # Process the parameters
        _process_param("phi", phi, params_to_init, terms_to_init)

        # Initialize the base class
        super().__init__(
            target_qubits=(qubit,),
            parameters=params_to_init,
            parameter_transforms=terms_to_init,
        )

    @property
    def name(self) -> str:
        return "U1"

    @property
    def phi(self) -> float:
        if "phi" in self._parameter_transforms:
            val = self._parameter_transforms["phi"].evaluate({})
            if isinstance(val, complex):
                return val.real
            return val
        return self.get_parameters()["phi"]

    def _generate_matrix(self) -> QTensor:
        phi = self.phi
        return QTensor(np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=_complex_dtype()))


@yaml.register_class
class U2(BasicGate):
    """
    Represents the U2 gate defined by the angles `phi` and `gamma`.

    The associated matrix is:

    .. code-block:: text

        1/sqrt(2)*[[1,                   -exp(i*gamma)],
                   [exp(i*phi),    exp(i*(phi+gamma))]]

    Which is equivalent to two azimuthal rotations of `phi` and `gamma`, with a pi/2 polar rotation in between:
        ``U2(phi, gamma) = exp(i*(phi+gamma)/2) RZ(phi) RY(pi/2) RZ(gamma)``

    This is the same matrix of `QASM`, `qiskit` and `pennylane`, differing from `qibo` implementation on a global phase:
        ``U2(phi, gamma) = U2_QASM/qiskit/pennylane(phi, gamma) = exp(i*(phi+gamma)/2) U2_qibo(phi, gamma)``

    Other unitaries you can get from this one are:
        - ``U2(phi=0, gamma=pi) = H``
        - ``U2(phi=0, gamma=0) = RY(theta=pi/2)``
        - ``U2(phi=-pi/2, gamma=pi/2) = RX(theta=pi/2)``
    """

    PARAMETER_NAMES: ClassVar[list[str]] = ["phi", "gamma"]

    def __init__(self, qubit: int, *, phi: ParameterizedNumber, gamma: ParameterizedNumber) -> None:
        """
        Initialize a U2 gate.

        Args:
            qubit (int): The target qubit index for the U2 gate.
            phi (ParameterizedNumber): The first phase parameter, or equivalently the first rotation angle (azimuthal) in radians.
            gamma (ParameterizedNumber): The second phase parameter, or equivalently the second rotation angle (azimuthal) in radians.

        """
        # Initialize parameter terms dictionary
        params_to_init: dict[str, Parameter] = {}
        terms_to_init: dict[str, Expression] = {}

        # Process the parameters
        _process_param("phi", phi, params_to_init, terms_to_init)
        _process_param("gamma", gamma, params_to_init, terms_to_init)

        # Initialize the base class
        super().__init__(
            target_qubits=(qubit,),
            parameters=params_to_init,
            parameter_transforms=terms_to_init,
        )

    @property
    def name(self) -> str:
        return "U2"

    @property
    def phi(self) -> float:
        if "phi" in self._parameter_transforms:
            val = self._parameter_transforms["phi"].evaluate({})
            if isinstance(val, complex):
                return val.real
            return val
        return self.get_parameters()["phi"]

    @property
    def gamma(self) -> float:
        if "gamma" in self._parameter_transforms:
            val = self._parameter_transforms["gamma"].evaluate({})
            if isinstance(val, complex):
                return val.real
            return val
        return self.get_parameters()["gamma"]

    def _generate_matrix(self) -> QTensor:
        phi = self.phi
        gamma = self.gamma
        return QTensor(
            (1 / np.sqrt(2))
            * np.array(
                [
                    [1, -np.exp(1j * gamma)],
                    [np.exp(1j * phi), np.exp(1j * (phi + gamma))],
                ],
                dtype=_complex_dtype(),
            )
        )


@yaml.register_class
class U3(BasicGate):
    """
    Represents the U3 gate defined by the angles `theta`, `phi` and `gamma`.

    The associated matrix is:

    .. code-block:: text

        [[cos(theta/2),                 -exp(i*gamma)*sin(theta/2)],
         [exp(i*phi)*sin(theta/2),  exp(i*(phi+gamma))*cos(theta/2)]]

    Which is equivalent to two azimuthal rotations of `phi` and `gamma`, with a 'theta' polar rotation in between:
        ``U3(theta, phi, gamma) = exp(i*(phi+gamma)/2) RZ(phi) RY(theta) RZ(gamma)``

    This is the same matrix of `QASM`, `qiskit` and `pennylane`, differing from `qibo` implementation on a global phase:
        ``U3(theta, phi, gamma) = U3_QASM/qiskit/pennylane(theta, phi, gamma) = exp(i*(phi+gamma)/2) U3_qibo(theta, phi, gamma)``

    Other unitaries you can get from this one are:
        - ``U3(theta=pi/2, phi, gamma) = U2(phi, gamma)``
        - ``U3(theta=0, phi=0, gamma) = U1(gamma)`` and ``U3(theta=0, phi, gamma=0) = U1(phi)``
        - ``U3(theta, phi=0, gamma=0) = RY(theta)``
        - ``U3(theta, phi=-pi/2, gamma=pi/2) = RX(theta)``
    """

    PARAMETER_NAMES: ClassVar[list[str]] = ["theta", "phi", "gamma"]

    def __init__(
        self,
        qubit: int,
        *,
        theta: ParameterizedNumber,
        phi: ParameterizedNumber,
        gamma: ParameterizedNumber,
    ) -> None:
        """
        Initialize a U3 gate.

        Args:
            qubit (int): The target qubit index for the U3 gate.
            theta (ParameterizedNumber): The rotation angle (polar), in between both phase rotations (azimuthal).
            phi (ParameterizedNumber): The first phase parameter, or equivalently the first rotation angle (azimuthal) in radians.
            gamma (ParameterizedNumber): The second phase parameter, or equivalently the second rotation angle (azimuthal) in radians.

        """

        # Initialize parameter terms dictionary
        params_to_init: dict[str, Parameter] = {}
        terms_to_init: dict[str, Expression] = {}

        # Process the parameters
        _process_param("theta", theta, params_to_init, terms_to_init)
        _process_param("phi", phi, params_to_init, terms_to_init)
        _process_param("gamma", gamma, params_to_init, terms_to_init)

        # Initialize the base class
        super().__init__(
            target_qubits=(qubit,),
            parameters=params_to_init,
            parameter_transforms=terms_to_init,
        )

    @property
    def name(self) -> str:
        return "U3"

    @property
    def theta(self) -> float:
        if "theta" in self._parameter_transforms:
            val = self._parameter_transforms["theta"].evaluate({})
            if isinstance(val, complex):
                return val.real
            return val
        return self.get_parameters()["theta"]

    @property
    def phi(self) -> float:
        if "phi" in self._parameter_transforms:
            val = self._parameter_transforms["phi"].evaluate({})
            if isinstance(val, complex):
                return val.real
            return val
        return self.get_parameters()["phi"]

    @property
    def gamma(self) -> float:
        if "gamma" in self._parameter_transforms:
            val = self._parameter_transforms["gamma"].evaluate({})
            if isinstance(val, complex):
                return val.real
            return val
        return self.get_parameters()["gamma"]

    def _generate_matrix(self) -> QTensor:
        theta = self.theta
        phi = self.phi
        gamma = self.gamma
        return QTensor(
            np.array(
                [
                    [np.cos(theta / 2), -np.exp(1j * gamma) * np.sin(theta / 2)],
                    [np.exp(1j * phi) * np.sin(theta / 2), np.exp(1j * (phi + gamma)) * np.cos(theta / 2)],
                ],
                dtype=_complex_dtype(),
            )
        )


@yaml.register_class
class CNOT(Controlled[X]):
    """
    Represents the CNOT gate.

    The associated matrix is:

    .. code-block:: text

        [[1, 0, 0, 0],
         [0, 1, 0, 0],
         [0, 0, 0, 1],
         [0, 0, 1, 0]]

    Which is equivalent to the CZ gate surrounded by two H's gates on the target qubit:
        ``CNOT(control, target) = H(target) CZ(control, target) H(target)``
    """

    def __init__(self, control: int, target: int) -> None:
        super().__init__(control, basic_gate=X(target))

    @property
    def name(self) -> str:
        return "CNOT"


@yaml.register_class
class CZ(Controlled[Z]):
    """
    Represents the CZ gate.

    The associated matrix is:

    .. code-block:: text

        [[1, 0, 0, 0],
         [0, 1, 0, 0],
         [0, 0, 1, 0],
         [0, 0, 0, -1]]

    This gate is totally symmetric respect control and target, meaning that both are control and target in reality:
        ``CZ(control, target) = CZ(target, control)``

    It is also equivalent to the CNOT gate surrounded by two H's gates on the target qubit:
        ``CZ(control, target) = H(target) CNOT(control, target) H(target)``
    """

    def __init__(self, control: int, target: int) -> None:
        super().__init__(control, basic_gate=Z(target))


@yaml.register_class
class SWAP(BasicGate):
    """
    The SWAP gate.

    The associated matrix is:

    .. code-block:: text

       [[1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1]]

    """

    def __init__(self, qubit_a: int, qubit_b: int) -> None:
        """
        Args:
            qubit_a (int): First qubit to swap with.
            qubit_b (int): Second qubit to swap with.
        """
        super().__init__(target_qubits=(qubit_a, qubit_b))

    @property
    def name(self) -> str:
        return "SWAP"

    def _generate_matrix(self) -> QTensor:  # ruff: ignore[no-self-use]
        return QTensor(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=_complex_dtype()))
