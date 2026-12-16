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

import re
from typing import TYPE_CHECKING, Final

from qilisdk.digital.classical_register import DEFAULT_REGISTER, ClassicalRegister

if TYPE_CHECKING:
    from collections.abc import Iterable

# Name of the "default" register in OpenQASM, where "default" is a keyword
_QASM_DEFAULT_REGISTER: Final = "c"


def to_qasm_names(
    registers: Iterable[ClassicalRegister], reserved: Iterable[str], pattern: str
) -> dict[ClassicalRegister, str]:
    """
    Name classical registers in OpenQASM.

    Args:
        registers (Iterable[ClassicalRegister]): The registers to name.
        reserved (Iterable[str]): The names that are already taken, such as those of the gates.
        pattern (str): Regular expression that the names have to match.

    Returns:
        dict[ClassicalRegister, str]: The name of each register, which is its own except for the ``"default"`` one's.

    Raises:
        ValueError: If a register has a name that OpenQASM does not allow or that is already taken.
    """
    names: dict[ClassicalRegister, str] = {}
    for register in registers:
        name = _QASM_DEFAULT_REGISTER if register.name == DEFAULT_REGISTER else register.name
        if name in {*reserved, *names.values()} or not re.fullmatch(pattern, name):
            raise ValueError(f"The classical register '{register.name}' can't be named '{name}' in OpenQASM.")
        names[register] = name
    return names


def from_qasm_name(name: str, nbits: int, nqubits: int) -> ClassicalRegister:
    """
    Build the classical register that an OpenQASM declaration stands for.

    Args:
        name (str): The name of the register in OpenQASM.
        nbits (int): The number of bits in the register.
        nqubits (int): The number of qubits in the circuit.

    Returns:
        ClassicalRegister: The register, which is the ``"default"`` one if it has the name and size that one is
            exported with.
    """
    is_default = name == _QASM_DEFAULT_REGISTER and nbits == nqubits
    return ClassicalRegister(nbits, DEFAULT_REGISTER if is_default else name)
