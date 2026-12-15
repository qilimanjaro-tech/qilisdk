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
import random
from unittest.mock import MagicMock

import pytest

from qilisdk.algorithms import ShorsAlgorithm, ShorsAlgorithmResult
from qilisdk.backends import ExecutionConfig, QiliSim
from qilisdk.readout import Readout
from qilisdk.utils.serialization import deserialize, serialize

SAMPLING = Readout().with_sampling(nshots=100)


@pytest.fixture
def fix_base(monkeypatch):
    """Replace the random choice of bases by a given list."""

    def _fix(*bases):
        monkeypatch.setattr(random.Random, "sample", lambda *_: list(bases))

    return _fix


def _seeded_qilisim(seed: int) -> QiliSim:
    return QiliSim(execution_config=ExecutionConfig(seed=seed))


def _backend_sampling(*samples: dict[str, int]) -> MagicMock:
    """A backend returning the given samples, one dictionary per executed circuit."""
    backend = MagicMock()
    backend.execute.return_value.get_samples.side_effect = samples
    return backend


@pytest.mark.parametrize(
    ("to_factor", "base", "period", "factors"), [(15, 7, 4, (3, 5)), (15, 11, 2, (3, 5)), (21, 2, 6, (3, 7))]
)
def test_factors_from_the_measured_period(fix_base, to_factor, base, period, factors):
    fix_base(base)
    result = _seeded_qilisim(1).execute(ShorsAlgorithm(to_factor), SAMPLING)
    assert result.factors == factors
    assert result.base == base
    assert result.period == period
    assert result.execution_time is not None
    assert len(result.get_original_results()) == 1


@pytest.mark.parametrize("seed", range(5))
def test_random_bases_factor_15(seed):
    assert _seeded_qilisim(seed).execute(ShorsAlgorithm(15, seed=seed), SAMPLING).factors == (3, 5)


@pytest.mark.parametrize(
    ("to_factor", "factors"), [(4, (2, 2)), (14, (2, 7)), (9, (3, 3)), (27, (3, 9)), (125, (5, 25)), (225, (15, 15))]
)
def test_even_numbers_and_perfect_powers_need_no_circuit(to_factor, factors):
    backend = MagicMock()
    result = ShorsAlgorithm(to_factor)._execute(backend, SAMPLING)
    assert result.factors == factors
    assert result.base is None
    assert result.period is None
    backend.execute.assert_not_called()


def test_base_sharing_a_factor_needs_no_circuit(fix_base):
    fix_base(10)
    backend = MagicMock()
    result = ShorsAlgorithm(15)._execute(backend, SAMPLING)
    assert result.factors == (3, 5)
    assert result.base == 10
    assert result.period is None
    backend.execute.assert_not_called()


def test_period_is_recovered_from_samples_that_only_give_divisors(fix_base):
    # 2 has period 6 modulo 21. These samples are 1/2 and 1/3 of 2^10, so the period is only given by combining them.
    fix_base(2)
    backend = _backend_sampling({f"{512:010b}00001": 1, f"{341:010b}00001": 1})
    result = ShorsAlgorithm(21)._execute(backend, SAMPLING)
    assert result.period == 6
    assert result.factors == (3, 7)


def test_unsuccessful_bases_are_skipped(fix_base):
    # Modulo 21: 4 has the odd period 3, 5 has period 6 but 5^3 = -1, and the first run with 2 only measures zero.
    fix_base(4, 5, 2, 2)
    third, sixth, zero = ({f"{m:010b}00001": 1} for m in (341, 171, 0))
    backend = _backend_sampling(third, sixth, zero, sixth)
    result = ShorsAlgorithm(21)._execute(backend, SAMPLING)
    assert backend.execute.call_count == 4
    assert len(result.get_original_results()) == 4
    assert result.factors == (3, 7)
    assert result.base == 2


def test_prime_number_raises():
    backend = _seeded_qilisim(1)
    algorithm = ShorsAlgorithm(7, seed=1)
    with pytest.raises(ValueError, match="No factors of 7 found"):
        backend.execute(algorithm, SAMPLING)


def test_sampling_readout_is_required():
    backend = QiliSim()
    algorithm = ShorsAlgorithm(15)
    readout = Readout().with_state_tomography()
    with pytest.raises(ValueError, match="must include with_sampling"):
        backend.execute(algorithm, readout)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"to_factor": 3}, "at least 4, got 3"), ({"to_factor": 15, "max_attempts": 0}, "at least 1, got 0")],
)
def test_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ShorsAlgorithm(**kwargs)


def test_serialization_round_trip():
    algorithm = deserialize(serialize(ShorsAlgorithm(15, max_attempts=3, seed=2)), ShorsAlgorithm)
    assert (algorithm.to_factor, algorithm.max_attempts, algorithm.seed) == (15, 3, 2)
    result = deserialize(serialize(ShorsAlgorithmResult((3, 5), 7, 4)), ShorsAlgorithmResult)
    assert repr(result) == "ShorsAlgorithmResult(factors=(3, 5), base=7, period=4)"
