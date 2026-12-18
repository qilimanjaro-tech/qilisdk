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

from typing import TYPE_CHECKING

from loguru import logger

from qilisdk.digital.gates import Barrier, ClassicallyConditioned, M

if TYPE_CHECKING:
    from qilisdk.digital.circuit import Circuit


def raise_if_classically_conditioned(circuit: Circuit, target: str, error: type[Exception]) -> None:
    """
    Raise an error if a circuit has classically conditioned gates, for a backend or format that does not support them.

    Args:
        circuit (Circuit): The circuit being run or exported.
        target (str): The name of the backend or format.
        error (type[Exception]): The type of error to raise.

    Raises:
        Exception: An ``error`` if the circuit has a classically conditioned gate.
    """
    if any(isinstance(gate, ClassicallyConditioned) for gate in circuit.gates):
        raise error(f"Classically conditioned gates are not supported by {target}.")


def warn_if_collapse_is_lost(circuit: Circuit, target: str) -> None:
    """
    Warn if exporting a circuit to a format where every measurement collapses the state would change its results.

    Args:
        circuit (Circuit): The circuit being exported.
        target (str): The name of the format.
    """
    leaves_state = False
    for gate in circuit.gates:
        if isinstance(gate, M):
            leaves_state = leaves_state or not gate.collapse
        elif leaves_state and not isinstance(gate, Barrier):
            logger.warning(
                "{} can't express a measurement with collapse=False. It is exported as one that collapses the state, "
                "so the circuit may give different results.",
                target,
            )
            return
