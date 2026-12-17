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

from qilisdk.algorithms import ModifiedResult
from qilisdk.functionals import FunctionalResult
from qilisdk.noise import NoiseModel
from qilisdk.readout.readout_result import ExpectationReadoutResult, ReadoutCompositeResults, SamplingReadoutResult


def _expectation_readout(values: list[float]) -> ReadoutCompositeResults:
    return ReadoutCompositeResults(expectation_values=ExpectationReadoutResult.from_expectations(values))


def test_modified_result_behaves_like_a_functional_result_of_the_modified_values():
    original = [FunctionalResult(_expectation_readout([0.8, 0.1])), FunctionalResult(_expectation_readout([0.6, 0.05]))]
    noise_model = NoiseModel()
    result = ModifiedResult(
        _expectation_readout([1.0, 0.15]),
        original_results=original,
        metadata={"sampling_overhead": 1.25, "noise_model": noise_model},
    )
    assert isinstance(result, FunctionalResult)
    assert result.get_expectation_values() == [1.0, 0.15]
    assert not result.has_samples()
    assert result.get_original_results() == original
    assert result.get_metadata()["noise_model"] is noise_model

    as_str = repr(result)
    assert "expectation_values=[1.0, 0.15]" in as_str
    assert "- Original Results: 2 executions" in as_str
    assert as_str.endswith("- Metadata:\n  sampling_overhead=1.25")
    assert "noise_model" not in as_str


def test_modified_result_of_samples_without_metadata():
    samples = SamplingReadoutResult(samples={"00": 70, "11": 30}, probabilities={"00": 0.7, "11": 0.3})
    original = FunctionalResult(ReadoutCompositeResults(sampling=SamplingReadoutResult(samples={"00": 60, "11": 40})))
    result = ModifiedResult(ReadoutCompositeResults(sampling=samples), original_results=[original])
    assert result.get_samples() == {"00": 70, "11": 30}
    assert result.get_probabilities() == {"00": 0.7, "11": 0.3}
    assert result.get_metadata() == {}
    assert repr(result).endswith("- Original Results: 1 executions")
