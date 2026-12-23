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

from typing import TYPE_CHECKING, Any

from qilisdk.core.result import Result
from qilisdk.yaml import yaml

if TYPE_CHECKING:
    from qilisdk.functionals.functional_result import FunctionalResult


@yaml.register_class
class ShorsAlgorithmResult(Result):
    """The factors found by :class:`~qilisdk.algorithms.shors_algorithm.ShorsAlgorithm`, and the base and period they came from."""

    def __init__(
        self,
        factors: tuple[int, int],
        base: int | None = None,
        period: int | None = None,
        original_results: list[FunctionalResult[Any, Any, Any]] | None = None,
    ) -> None:
        """
        Args:
            factors (tuple[int, int]): Two non-trivial factors whose product is the factored number.
            base (int | None): The random base that led to the factors. Defaults to None.
            period (int | None): The period of ``base`` found by the quantum circuit. Defaults to None.
            original_results (list[FunctionalResult] | None): The result of every circuit executed on the backend.
                Defaults to an empty list.
        """
        self._factors = factors
        self._base = base
        self._period = period
        self._original_results = original_results or []

    @property
    def factors(self) -> tuple[int, int]:
        """Two non-trivial factors, smallest first, whose product is the factored number. They may not be prime."""
        return self._factors

    @property
    def base(self) -> int | None:
        """The random base that led to the factors, or ``None`` if the number was even or a perfect power."""
        return self._base

    @property
    def period(self) -> int | None:
        """The measured period of :attr:`base`, or ``None`` if the factors were found without a quantum circuit."""
        return self._period

    def get_original_results(self) -> list[FunctionalResult[Any, Any, Any]]:
        """Result of every period finding circuit executed on the backend, including those that gave no factors.

        Returns:
            list[FunctionalResult]: One result per executed circuit.
        """
        return self._original_results

    def __repr__(self) -> str:
        return f"{type(self).__name__}(factors={self.factors}, base={self.base}, period={self.period})"
