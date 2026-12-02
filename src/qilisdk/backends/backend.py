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

from abc import ABC
from time import perf_counter
from typing import TYPE_CHECKING, Any, Callable, cast, overload

import numpy as np
from loguru import logger

from qilisdk.analog import Schedule
from qilisdk.core import InitialState, reset_qubits
from qilisdk.core.result import Result
from qilisdk.digital import Circuit, M
from qilisdk.functionals import QuantumReservoir
from qilisdk.functionals.analog_evolution import AnalogEvolution
from qilisdk.functionals.digital_propagation import DigitalPropagation
from qilisdk.functionals.functional_result import FunctionalResult
from qilisdk.functionals.variational_program import VariationalProgram
from qilisdk.functionals.variational_program_result import VariationalProgramResult
from qilisdk.optimizers.optimizer_result import OptimizerResult
from qilisdk.readout import (
    E,
    ExpectationReadout,
    ExpectationReadoutResult,
    Readout,
    ReadoutMethod,
    S,
    SamplingReadout,
    SamplingReadoutResult,
    StateTomographyReadout,
    StateTomographyReadoutResult,
    T,
)
from qilisdk.readout.readout_result import ReadoutCompositeResults
from qilisdk.settings import get_settings

if TYPE_CHECKING:
    from qilisdk.core import QTensor
    from qilisdk.functionals.functional import Functional, PrimitiveFunctional
    from qilisdk.noise import NoiseModel


class Backend(ABC):
    """Abstract base class for all quantum simulation backends.

    Subclasses must override one or more of the ``_execute_*`` methods to
    provide concrete simulation logic. The public :meth:`execute` method
    dispatches to the appropriate handler based on the functional type.
    """

    # Whether the backend can simulate non-Markovian noise
    _supports_non_markovian_noise: bool = False

    def __init__(
        self,
        noise_model: NoiseModel | None = None,
        seed: int | None = None,
    ) -> None:
        """Initialise the backend with an optional noise model.

        Args:
            noise_model (NoiseModel | None): Optional noise model applied
                during execution. Defaults to ``None``.
            seed (int | None): Seed for the random number generator used to draw
                samples from a state. Repeated executions on one backend give new
                samples, reproducible for a given seed. If ``None``, the samples
                are not reproducible. Defaults to ``None``.
        """
        self._handlers: dict[type[Functional], Callable[[Functional, list[ReadoutMethod]], Result]] = {
            DigitalPropagation: lambda f, readout: self._execute_digital_propagation(
                cast("DigitalPropagation", f), readout
            ),
            AnalogEvolution: lambda f, readout: self._execute_analog_evolution(cast("AnalogEvolution", f), readout),
            QuantumReservoir: lambda f, readout: self._execute_quantum_reservoir(cast("QuantumReservoir", f), readout),
            VariationalProgram: lambda f, readout: self._execute_variational_program(
                cast("VariationalProgram", f), readout
            ),
        }
        self._noise_model = noise_model
        self._rng = np.random.default_rng(seed)

    @overload
    def execute(
        self, functional: VariationalProgram, readout: Readout[S, E, T]
    ) -> VariationalProgramResult[FunctionalResult[S, E, T]]: ...

    @overload
    def execute(self, functional: PrimitiveFunctional, readout: Readout[S, E, T]) -> FunctionalResult[S, E, T]: ...

    def execute(self, functional: Functional, readout: Readout[Any, Any, Any]) -> Result:
        """Execute a quantum functional with the specified readout methods.

        This is the main entry point for running any supported functional on
        the backend.  The method validates the readout specification, then
        dispatches to the appropriate ``_execute_*`` handler registered for
        the functional type.

        Args:
            functional: The quantum functional to execute.
            readout: A :class:`~qilisdk.readout.Readout` built via
                the builder pattern.

        Returns:
            The execution result whose concrete type depends on the
            functional and readout specification. Its ``execution_time``
            attribute holds the wall-clock time, in seconds, taken by the
            backend to run the simulation.

        Raises:
            NotImplementedError: If the backend does not support the given
                functional type, or the noise model contains non-Markovian
                noise the backend cannot simulate.
            ValueError: If the readout specification is empty.
        """
        logger.debug("[Backend] Dispatching {} to {}", type(functional).__qualname__, type(self).__qualname__)
        try:
            handler = self._handlers[type(functional)]
        except KeyError as exc:
            raise NotImplementedError(
                f"{type(self).__qualname__} does not support {type(functional).__qualname__}"
            ) from exc
        if (
            self._noise_model is not None
            and self._noise_model.non_markovian_noise
            and not self._supports_non_markovian_noise
        ):
            raise NotImplementedError(f"{type(self).__qualname__} does not support non-Markovian noise")

        readout_list = readout.to_list()
        if not readout_list:
            raise ValueError("At least one readout method must be provided in the Readout.")
        logger.opt(lazy=True).debug("[Backend] Readout methods: {}", lambda: [type(ro).__name__ for ro in readout_list])

        # The samples are the classical bits written by the final block of measurements, the last write winning
        bit_sources: dict[int, int] | None = None
        measured_qubits: list[int] = []
        nqubits = nbits = 0
        if isinstance(functional, DigitalPropagation):
            circuit = functional.circuit
            nqubits, nbits = circuit.nqubits, circuit.nbits
            gates = circuit.gates
            final_block = len(gates)
            while final_block > 0 and isinstance(gates[final_block - 1], M):
                final_block -= 1
            final_measures = cast("list[M]", gates[final_block:])
            bit_sources = {bit: q for gate in final_measures for q, bit in zip(gate.target_qubits, gate.bits)}
            measured_qubits = sorted({q for gate in final_measures for q in gate.target_qubits})
            # Without final measurements, every qubit is read into its own bit at the end
            if not final_measures:
                bit_sources = {q: q for q in range(min(circuit.nqubits, circuit.nbits))}
                measured_qubits = list(range(circuit.nqubits))

        start = perf_counter()
        result = handler(functional, readout_list)
        if isinstance(result, Result):
            result.execution_time = perf_counter() - start

        if bit_sources is not None and isinstance(result, FunctionalResult) and result.sampling is not None:
            sampling = result.sampling
            expand_samples = next((ro.expand_samples for ro in readout_list if isinstance(ro, SamplingReadout)), True)
            # Expanded bitstrings hold every qubit, the others only the measured ones in ascending order
            expanded = len(next(iter(sampling.samples), "")) == nqubits
            position = {q: q if expanded else i for i, q in enumerate(measured_qubits)}
            # Unwritten bits read the "_" appended to each bitstring
            positions = [
                position.get(bit_sources.get(b), -1) for b in range(nbits) if expand_samples or b in bit_sources
            ]
            samples: dict[str, int] = {}
            probabilities: dict[str, float] = {}
            for bitstring, count in sampling.samples.items():
                key = "".join((bitstring + "_")[i] for i in positions)
                samples[key] = samples.get(key, 0) + count
            for bitstring, probability in sampling.probabilities.items():
                key = "".join((bitstring + "_")[i] for i in positions)
                probabilities[key] = probabilities.get(key, 0.0) + probability
            sampling._samples = samples  # ruff: ignore[private-member-access]
            sampling._probabilities = probabilities  # ruff: ignore[private-member-access]
        return result

    def _execute_digital_propagation(
        self, functional: DigitalPropagation, readout: list[ReadoutMethod]
    ) -> FunctionalResult:
        raise NotImplementedError(f"{type(self).__qualname__} has no DigitalPropagation implementation")

    def _execute_analog_evolution(self, functional: AnalogEvolution, readout: list[ReadoutMethod]) -> FunctionalResult:
        raise NotImplementedError(f"{type(self).__qualname__} has no AnalogEvolution implementation")

    def _execute_quantum_reservoir(
        self, functional: QuantumReservoir, readout: list[ReadoutMethod]
    ) -> FunctionalResult:
        """Execute a quantum reservoir computing functional.

        Returns:
            FunctionalResult: the final quantum reservoir execution results.

        Raises:
            ValueError:if throughout the execution the state becomes invalid due to numerical instabilities.
        """
        logger.info("[Backend] Executing Quantum Reservoir")
        if self._noise_model:
            logger.warning("[Backend] Noise Models are not supported with Quantum Reservoirs, so they will be ignored.")
        state = functional.initial_state
        if isinstance(state, InitialState):
            state = state.as_qtensor(functional.reservoir_layer.nqubits).to_density_matrix()
        else:
            state = state.to_density_matrix()
        inter_results: list[ReadoutCompositeResults] = []
        cache: dict[Circuit, tuple[tuple[float, ...], QTensor]] = {}
        for layer_index, input_dict in enumerate(functional.input_per_layer):
            logger.debug("[Backend] Reservoir layer {}/{}", layer_index + 1, len(functional.input_per_layer))
            functional.reservoir_layer.set_parameters(input_dict)
            for step in functional.reservoir_layer:
                if isinstance(step, Circuit):
                    param_signature = tuple(step.get_parameter_values())
                    cached = cache.get(step)
                    if cached is None or cached[0] != param_signature:
                        logger.trace("[Backend] Reservoir circuit cache miss, computing unitary")
                        U = step.to_qtensor()
                        cache[step] = (param_signature, U)
                    else:
                        logger.trace("[Backend] Reservoir circuit cache hit")
                        U = cached[1]
                    state = U @ state @ U.adjoint()
                elif isinstance(step, Schedule):
                    res = self._execute_analog_evolution(
                        AnalogEvolution(step, state), readout=[StateTomographyReadout()]
                    )
                    state: QTensor = res.get_state()

            try:
                state: QTensor = state.to_density_matrix()
            except ValueError as exc:
                raise ValueError(
                    "Reservoir Runtime Error: state repair failed before expectation value computation. "
                    f"{exc} "
                    "Try improving simulation precision (e.g., smaller dt, more integrator substeps, or higher precision)."
                ) from exc

            inter_results.append(Backend._construct_results_list(state, readout, seed=self._rng))

            if functional.reservoir_layer.qubits_to_reset:
                logger.trace("[Backend] Resetting qubits {}", functional.reservoir_layer.qubits_to_reset)
                state = reset_qubits(state, functional.reservoir_layer.qubits_to_reset)

        logger.info("[Backend] Quantum Reservoir finished")
        return FunctionalResult(readout_results=inter_results[-1], intermediate_results=inter_results[:-1])

    def _execute_variational_program(
        self, functional: VariationalProgram, readout: list[ReadoutMethod]
    ) -> VariationalProgramResult[FunctionalResult[Any, Any, Any]]:
        logger.info("[Backend] Executing Variational Program")
        # Wrap the flat readout list back into a spec for the recursive execute() call
        spec = _readout_list_to_spec(readout)

        def evaluate_sample(parameters: list[float]) -> float:
            logger.trace("[Backend] Evaluating cost sample at {} parameters", len(parameters))
            param_names = functional.functional.get_parameter_names(where=lambda param: param.is_trainable)
            param_bounds = functional.functional.get_parameter_bounds()
            new_param_dict = {}
            for i, param in enumerate(parameters):
                name = param_names[i]
                lower_bound, upper_bound = param_bounds[name]
                if lower_bound != upper_bound:
                    # Ensure we clamp the parameter within its bounds, since some methods might ignore bounds
                    new_param_dict[name] = min(max(param, lower_bound), upper_bound)
            err = functional.check_parameter_constraints(new_param_dict)
            if err > 0:
                return err
            functional.functional.set_parameters(new_param_dict)
            results = self.execute(functional.functional, spec)
            final_results = functional.cost_function.compute_cost(results)
            if isinstance(final_results, float):
                return final_results
            if isinstance(final_results, complex) and abs(final_results.imag) < get_settings().atol:
                return final_results.real
            raise ValueError(f"Unsupported result type {type(final_results)}.")

        if len(functional.functional.get_parameters(where=lambda param: param.is_trainable)) == 0:
            raise ValueError("Functional provided does not contain trainable parameters.")

        logger.debug("[Backend] Starting optimization with {}", type(functional.optimizer).__name__)
        optimizer_result = functional.optimizer.optimize(
            cost_function=evaluate_sample,
            init_parameters=list(functional.functional.get_parameters(where=lambda param: param.is_trainable).values()),
            bounds=list(functional.functional.get_parameter_bounds(where=lambda param: param.is_trainable).values()),
            store_intermediate_results=functional.store_intermediate_results,
        )

        param_bounds = functional.functional.get_parameter_bounds(where=lambda param: param.is_trainable)
        optimal_parameter_dict = {}
        for name, param in zip(param_bounds, optimizer_result.optimal_parameters, strict=False):
            lower_bound, upper_bound = param_bounds[name]
            optimal_parameter_dict[name] = min(max(param, lower_bound), upper_bound)
            if optimal_parameter_dict[name] != param:
                logger.warning(
                    "[Backend] Optimal value {} for parameter '{}' is outside its bounds {}, clamping to {}. "
                    "The chosen optimizer method may not honour bounds.",
                    param,
                    name,
                    (lower_bound, upper_bound),
                    optimal_parameter_dict[name],
                )
        err = functional.check_parameter_constraints(optimal_parameter_dict)
        if err > 0:
            raise ValueError(
                "Optimizer Failed at finding an optimal solution. Check the parameter constraints or try with a different optimization method."
            )
        functional.functional.set_parameters(optimal_parameter_dict)
        optimal_results = self.execute(functional.functional, spec)

        # Report the clamped parameters, since those are the ones the functional was left with
        optimizer_result = OptimizerResult(
            optimal_cost=optimizer_result.optimal_cost,
            optimal_parameters=list(optimal_parameter_dict.values()),
            intermediate_results=optimizer_result.intermediate_results,
        )

        logger.info("[Backend] Variational Program finished")
        return VariationalProgramResult(optimizer_result=optimizer_result, result=optimal_results)

    def __repr__(self) -> str:
        """Return a developer-friendly string representation of the backend."""
        return f"{type(self).__qualname__}()"

    @classmethod
    def _construct_results_list(
        cls,
        final_state: QTensor,
        readout: list[ReadoutMethod],
        seed: int | np.random.Generator | None = None,
        qubits_to_measure: list[int] | None = None,
    ) -> ReadoutCompositeResults:
        sampling_result: SamplingReadoutResult | None = None
        expectation_result: ExpectationReadoutResult | None = None
        state_tomography_result: StateTomographyReadoutResult | None = None

        for ro in readout:
            if isinstance(ro, StateTomographyReadout):
                if ro.method != "exact":
                    raise ValueError("State Tomography methods that are not exact are not supported yet.")
                state_tomography_result: StateTomographyReadoutResult = StateTomographyReadoutResult.from_state(
                    state=final_state.partial_trace(set(qubits_to_measure))
                    if qubits_to_measure is not None
                    else final_state
                )
            elif isinstance(ro, ExpectationReadout):
                ro.expanded_observables(nqubits=final_state.nqubits)
                expectation_result: ExpectationReadoutResult = ExpectationReadoutResult.from_state(
                    expectation_readout=ro, state=final_state, seed=seed
                )
            elif isinstance(ro, SamplingReadout):
                sampling_result: SamplingReadoutResult = SamplingReadoutResult.from_state(
                    sampling_readout=ro,
                    state=final_state,
                    qubits_to_measure=qubits_to_measure,
                    expand_samples=ro.expand_samples,
                    seed=seed,
                )
            else:
                raise ValueError(f"Unsupported Readout Method provided: {ro}")

        return ReadoutCompositeResults(
            sampling=sampling_result,  # ty:ignore[invalid-argument-type]
            expectation_values=expectation_result,  # ty:ignore[invalid-argument-type]
            state_tomography=state_tomography_result,  # ty:ignore[invalid-argument-type]
        )


def _readout_list_to_spec(readout: list[ReadoutMethod]) -> Readout:
    """Convert a flat readout list back to a :class:`Readout`.

    Used internally when the variational program handler needs to reconstruct a spec from the list received from the dispatcher.

    Returns:
        Readout: the constructed Readout.
    """
    spec: Readout = Readout()
    for ro in readout:
        if isinstance(ro, SamplingReadout):
            spec = spec.with_sampling(nshots=ro.nshots)
        elif isinstance(ro, ExpectationReadout):
            spec = spec.with_expectation(observables=ro.observables, nshots=ro.nshots)
        elif isinstance(ro, StateTomographyReadout):
            spec = spec.with_state_tomography(method=ro.method)
    return spec
