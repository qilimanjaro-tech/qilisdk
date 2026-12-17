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

from typing import Any

from loguru import logger

from qilisdk.functionals.functional_result import FunctionalResult
from qilisdk.readout.readout_result import E, ReadoutCompositeResults, S, T
from qilisdk.yaml import yaml


@yaml.register_class
class ModifiedResult(FunctionalResult[S, E, T]):
    """Result of an algorithm that post-processes the results of the circuits it executes, such as error mitigation.

    It is used exactly like the result of executing the functional itself: every
    :class:`~qilisdk.functionals.functional_result.FunctionalResult` accessor, such as ``get_samples()``,
    ``get_probabilities()`` or ``get_expectation_values()``, returns the modified values. The unmodified executions
    they were computed from are returned by :meth:`get_original_results`, and the details specific to the algorithm by
    :meth:`get_metadata`. Error-mitigation algorithms set the following metadata:

    - zero-noise extrapolation: ``scale_factors``, the noise scale factor realised by each original result.
    - probabilistic error cancellation: ``standard_errors`` of the mitigated expectation values,
      ``probability_standard_errors`` of each mitigated bitstring probability, ``sampling_overhead``, ``num_circuits``
      and the ``noise_model`` cancelled.
    - readout mitigation: ``assignment_matrices`` and the ``noise_model`` they were built from.
    """

    def __init__(
        self,
        readout_results: ReadoutCompositeResults[S, E, T],
        original_results: list[FunctionalResult[Any, Any, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Args:
            readout_results (ReadoutCompositeResults): The modified readout results.
            original_results (list[FunctionalResult]): The unmodified result of every circuit executed on the
                backend.
            metadata (dict[str, Any] | None): Details specific to the algorithm. Defaults to an empty dict.
        """
        super().__init__(readout_results)
        self._original_results = original_results
        self._metadata = metadata or {}
        logger.debug("[ModifiedResult] Created result from {} executed circuits", len(original_results))

    def get_original_results(self) -> list[FunctionalResult[Any, Any, Any]]:
        """Unmodified result of every circuit executed on the backend.

        Returns:
            list[FunctionalResult]: One result per executed circuit.
        """
        return self._original_results

    def get_metadata(self) -> dict[str, Any]:
        """Details specific to the algorithm that produced this result.

        Returns:
            dict[str, Any]: The algorithm's details, keyed by name.
        """
        return self._metadata

    def __repr__(self) -> str:
        details = "".join(f"\n  {key}={value!r}" for key, value in self._metadata.items() if key != "noise_model")
        return f"{super().__repr__()}\n\n- Original Results: {len(self._original_results)} executions" + (
            f"\n\n- Metadata:{details}" if details else ""
        )
