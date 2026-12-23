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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, overload

from qilisdk.yaml import yaml

from .exceptions import BitOutOfRangeError

if TYPE_CHECKING:
    from collections.abc import Iterator

# Name of the register that measurements store their outcomes in when they are not given any bits
DEFAULT_REGISTER: Final = "default"


@yaml.register_class
@dataclass(frozen=True)
class ClassicalRegister:
    """
    A named group of classical bits, which measurements store their outcomes in.

    A register joins a circuit the first time a measurement stores into it, and can then be retrieved with
    :meth:`~qilisdk.digital.circuit.Circuit.get_classical_register`. Registers are plain values, so two of them with
    the same name and size are the same register, while a circuit can't have two with the same name and a different size.
    Only the ``"default"`` register of a circuit can grow. Indexing one gives a :class:`Bit`, and slicing it a list
    of them.

    Example:
        .. code-block:: python

            from qilisdk.digital import Circuit, ClassicalRegister, M

            syndrome = ClassicalRegister(nbits=2, name="syndrome")
            circuit = Circuit(3)
            circuit.add(M(0, 1, onto=syndrome))
            circuit.add(M(2, onto=syndrome[0]))

    Args:
        nbits (int): The number of bits in the register.
        name (str): The name of the register, which has to be a valid Python identifier. The name ``"default"`` is
            that of the register used by measurements that are not given any bits.

    Raises:
        ValueError: If the register has no bits or its name is not a valid identifier.
    """

    nbits: int
    name: str

    def __post_init__(self) -> None:
        if self.nbits < 1:
            raise ValueError(f"A classical register needs at least one bit, got {self.nbits}.")
        if not self.name.isidentifier():
            raise ValueError(f"The name of a classical register has to be a valid identifier, got {self.name!r}.")

    def __len__(self) -> int:
        return self.nbits

    def __iter__(self) -> Iterator[Bit]:
        return (Bit(self, i) for i in range(self.nbits))

    @overload
    def __getitem__(self, index: int) -> Bit: ...
    @overload
    def __getitem__(self, index: slice) -> list[Bit]: ...
    def __getitem__(self, index: int | slice) -> Bit | list[Bit]:
        if isinstance(index, slice):
            return [Bit(self, i) for i in range(self.nbits)[index]]
        position = operator.index(index)
        if not -self.nbits <= position < self.nbits:
            raise BitOutOfRangeError(f"Bit {position} is outside the register '{self.name}' of {self.nbits} bits.")
        return Bit(self, position % self.nbits)


@yaml.register_class
@dataclass(frozen=True)
class Bit:
    """
    One bit of a :class:`ClassicalRegister`, obtained by indexing the register.

    Args:
        register (ClassicalRegister): The register the bit belongs to.
        index (int): The position of the bit in the register.

    Raises:
        BitOutOfRangeError: If the register has no bit at that position.
    """

    register: ClassicalRegister
    index: int

    def __post_init__(self) -> None:
        if not 0 <= self.index < self.register.nbits:
            raise BitOutOfRangeError(
                f"Bit {self.index} is outside the register '{self.register.name}' of {self.register.nbits} bits."
            )

    def __repr__(self) -> str:
        return f"{self.register.name}[{self.index}]"
