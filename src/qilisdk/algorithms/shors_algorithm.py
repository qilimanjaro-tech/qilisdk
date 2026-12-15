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

import math
import random
from fractions import Fraction
from itertools import combinations_with_replacement, starmap
from typing import TYPE_CHECKING, Any

from loguru import logger

from qilisdk.algorithms.algorithm import Algorithm
from qilisdk.algorithms.shors_algorithm_result import ShorsAlgorithmResult
from qilisdk.digital.circuit import Circuit
from qilisdk.functionals.digital_propagation import DigitalPropagation
from qilisdk.yaml import yaml

if TYPE_CHECKING:
    from qilisdk.backends.backend import Backend
    from qilisdk.functionals.functional_result import FunctionalResult
    from qilisdk.readout import Readout


@yaml.register_class
class ShorsAlgorithm(Algorithm):
    """
    Factor an integer with Shor's algorithm.

    Even numbers and perfect powers, which the quantum part cannot handle in general, are split classically. Otherwise
    random bases are tried in turn: a base sharing a factor with the number gives the answer directly, and for any other
    base the period is measured with :meth:`~qilisdk.digital.circuit.Circuit.period_finding` and turned into factors.

    Example:
        .. code-block:: python

            from qilisdk.algorithms import ShorsAlgorithm
            from qilisdk.backends import QiliSim
            from qilisdk.readout import Readout

            result = QiliSim().execute(ShorsAlgorithm(15), Readout().with_sampling(nshots=100))
            print(result.factors)  # (3, 5)
    """

    def __init__(self, to_factor: int, max_attempts: int = 10, seed: int | None = None) -> None:
        """
        Args:
            to_factor (int): The composite number to factor, at least 4.
            max_attempts (int): The maximum number of random bases to try. Defaults to 10.
            seed (int | None): Seed for the choice of bases. Defaults to None.

        Raises:
            ValueError: If ``to_factor`` is smaller than 4 or ``max_attempts`` is smaller than 1.
        """
        if to_factor < 4:  # ruff: ignore[magic-value-comparison]
            raise ValueError(f"The number to factor must be at least 4, got {to_factor}.")
        if max_attempts < 1:
            raise ValueError(f"The number of attempts must be at least 1, got {max_attempts}.")
        self._to_factor = to_factor
        self._max_attempts = max_attempts
        self._seed = seed

    @property
    def to_factor(self) -> int:
        """The number to factor."""
        return self._to_factor

    @property
    def max_attempts(self) -> int:
        """The maximum number of random bases to try."""
        return self._max_attempts

    @property
    def seed(self) -> int | None:
        """Seed for the choice of bases."""
        return self._seed

    def _period_from_samples(self, base: int, nprecision: int, samples: dict[str, int]) -> int | None:
        """Find the period of ``base`` modulo the number to factor from samples of the period finding circuit.

        Args:
            base (int): The base the circuit was built for.
            nprecision (int): The number of counting qubits, which come first in each bitstring.
            samples (dict[str, int]): The samples of the circuit.

        Returns:
            int | None: The smallest period consistent with the samples, or None if they do not reveal one.
        """
        n = self._to_factor
        # Each sample gives m / 2^nprecision ~ s / r, whose denominator is r or, if s and r share a factor, a divisor
        # of it. Combining pairs of divisors recovers r when no single sample does. Wrong candidates, which noise can
        # also cause, are discarded by checking them against the definition of the period.
        denominators = {
            Fraction(int(bits[:nprecision], 2), 2**nprecision).limit_denominator(n).denominator for bits in samples
        }
        candidates = set(starmap(math.lcm, combinations_with_replacement(denominators, 2)))
        return min((r for r in candidates if pow(base, r, n) == 1), default=None)

    def _execute(self, backend: Backend, readout: Readout[Any, Any, Any]) -> ShorsAlgorithmResult:
        """Factor the number, running the period finding circuits on ``backend``.

        Args:
            backend (Backend): The backend used to run the period finding circuits.
            readout (Readout): The readout used for every circuit, which must include sampling.

        Returns:
            ShorsAlgorithmResult: The factors, with the base and period that led to them.

        Raises:
            ValueError: If ``readout`` does not include sampling, or no factors are found within the allowed attempts,
                which is always the case for a prime number.
        """
        logger.info("[ShorsAlgorithm] Factoring {}", self._to_factor)
        if readout.sampling is None:
            raise ValueError(
                "ShorsAlgorithm reads the period from samples, so the readout must include with_sampling()."
            )
        n = self._to_factor
        if n % 2 == 0:
            return ShorsAlgorithmResult((2, n // 2))
        for exponent in range(2, n.bit_length()):
            root = round(n ** (1 / exponent))
            if root**exponent == n:
                return ShorsAlgorithmResult((root, n // root))

        # The bases 1 and n - 1 are left out, as they never give a factor.
        bases = range(2, n - 1)
        original_results: list[FunctionalResult[Any, Any, Any]] = []
        for base in random.Random(self._seed).sample(bases, min(self._max_attempts, len(bases))):
            period = None
            factor = math.gcd(base, n)
            if factor == 1:
                circuit = Circuit.period_finding(base, n)
                result = backend.execute(DigitalPropagation(circuit), readout)
                original_results.append(result)
                nprecision = circuit.nqubits - (n - 1).bit_length()
                period = self._period_from_samples(base, nprecision, result.get_samples())
                logger.debug("[ShorsAlgorithm] Base {} modulo {} has measured period {}", base, n, period)
                if period is None or period % 2 == 1:
                    continue
                factor = math.gcd(pow(base, period // 2, n) - 1, n)
            if 1 < factor < n:
                factors = (min(factor, n // factor), max(factor, n // factor))
                return ShorsAlgorithmResult(factors, base, period, original_results)
        raise ValueError(f"No factors of {n} found after trying {self._max_attempts} bases at most, it may be prime.")
