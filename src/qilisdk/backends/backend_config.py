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

import secrets
from abc import ABC, abstractmethod
from typing import Any, Literal

import psutil
from loguru import logger
from pydantic import BaseModel, Field, field_validator
from pydantic import ConfigDict as PydanticConfigDict

# ----------------------------
# Base config interface
# ----------------------------

ConfigValue = bool | int | float | str
SolverConfigDict = dict[str, ConfigValue]

# Limit int fields, since if given a value too big they can cause a seg fault on the C++ side
INT32_MAX = 2**31 - 1


class BaseSimulatorConfig(BaseModel, ABC):
    """Abstract base class for all QiliSim configuration sections."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Disallow positional arguments to keep configuration explicit.

        Raises:
            TypeError: If positional arguments are provided.
        """
        if args:
            cls = self.__class__
            field_names = ", ".join(cls.model_fields.keys())

            raise TypeError(
                f"{cls.__name__} does not accept positional arguments. "
                f"Use keyword arguments instead. "
                f"Valid fields: [{field_names}].\n"
                f"Received positional arguments: {args!r}."
            )
        super().__init__(**kwargs)

    @abstractmethod
    def get_config(self) -> SolverConfigDict:
        """Serialize the configuration to the flat dictionary consumed by the C++ backend."""


# ----------------------------
# Analog (time evolution) config
# ----------------------------


class MonteCarloConfig(BaseSimulatorConfig):
    """
    Configuration for Monte Carlo trajectory sampling in open-system simulations.

    A mixed state is represented as an ensemble of state vectors instead of a density matrix, which
    keeps the memory cost at ``2**nqubits`` amplitudes per trajectory.

    Args:
        trajectories (int): Number of Monte Carlo trajectories to simulate
            when Monte Carlo mode is enabled. Defaults to ``100``.
        max_expected_jumps_per_step (float): How finely analog evolutions resolve quantum jumps in
            time. Lower values are more accurate but slower, higher values are faster but less
            accurate. Methods with a fixed time step cannot refine themselves, so instead they warn
            when the schedule is too coarse for this setting. Defaults to ``0.5``.
    """

    trajectories: int = Field(
        default=100,
        gt=0,
        le=INT32_MAX,
        description="Number of Monte Carlo trajectories to simulate when Monte Carlo mode is enabled.",
    )
    max_expected_jumps_per_step: float = Field(
        default=0.5,
        gt=0,
        description="How finely analog evolutions resolve quantum jumps in time: lower is more accurate but slower, higher is faster but less accurate.",
    )

    def get_config(self) -> SolverConfigDict:
        """Return Monte Carlo settings in backend-compatible key names."""
        return {
            "num_monte_carlo_trajectories": self.trajectories,
            "max_expected_jumps_per_step": self.max_expected_jumps_per_step,
        }


class AnalogMethod(BaseSimulatorConfig):
    """Configuration for analog time-evolution method selection and its hyperparameters.

    Preferred constructors:
        - :meth:`integrator` for integrate-based evolution.
        - :meth:`arnoldi` for Krylov/Arnoldi-based evolution.
        - :meth:`direct` for direct evolution.

    Args:
        evolution_method (str): Analog time-evolution method to use:
            ``"direct"``, ``"arnoldi"``, ``"integrate_rk4"``, ``"integrate_rk45_matrix_free"``, ``"integrate_rk4_matrix_free"``, or ``"variational_exponential"``. Defaults to ``"integrate_rk4_matrix_free"``.
        arnoldi_dim (int): Dimension of the Arnoldi Krylov subspace used
            when ``evolution_method="arnoldi"``. Defaults to ``10``.
        num_arnoldi_substeps (int): Number of integration substeps per
            schedule step for the Arnoldi method. Defaults to ``1``.
    """

    evolution_method: Literal[
        "direct",
        "arnoldi",
        "arnoldi_matrix_free",
        "integrate_rk4",
        "integrate_rk45_matrix_free",
        "integrate_rk4_matrix_free",
        "variational_exponential",
    ] = Field(
        default="integrate_rk4_matrix_free",
        description="Analog time-evolution method to use: 'direct', 'arnoldi', 'arnoldi_matrix_free', 'integrate_rk4', 'integrate_rk45_matrix_free', 'integrate_rk4_matrix_free', or 'variational_exponential'.",
    )
    arnoldi_dim: int = Field(
        default=10,
        gt=0,
        le=INT32_MAX,
        description="Dimension of the Arnoldi Krylov subspace used when `evolution_method='arnoldi'`.",
    )
    num_arnoldi_substeps: int = Field(
        default=1,
        gt=0,
        le=INT32_MAX,
        description="Number of integration substeps per schedule step when using the Arnoldi method.",
    )
    adaptive_tol: float = Field(
        default=1e-2,
        gt=0,
        description="Tolerance for the adaptive integrator method when `evolution_method='integrate_rk45_matrix_free'`.",
    )
    variational_shots: int = Field(
        default=100,
        gt=0,
        le=INT32_MAX,
        description="Number of shots to use when estimating expectation values for the variational optimization when `evolution_method='variational_exponential'`.",
    )
    variational_warmups: int = Field(
        default=10,
        ge=0,
        le=INT32_MAX,
        description="Number of warmup iterations to perform before collecting samples for the variational optimization when `evolution_method='variational_exponential'`.",
    )
    variational_order: int = Field(
        default=2,
        gt=0,
        le=INT32_MAX,
        description="Order of the polynomial expansion used in the variational ansatz when `evolution_method='variational_exponential'`.",
    )

    def get_config(self) -> SolverConfigDict:
        """Return a complete analog solver configuration for the C++ backend."""
        d: SolverConfigDict = {
            "evolution_method": self.evolution_method,
            "arnoldi_dim": self.arnoldi_dim,
            "num_arnoldi_substeps": self.num_arnoldi_substeps,
            "adaptive_tol": self.adaptive_tol,
            "variational_shots": self.variational_shots,
            "variational_warmups": self.variational_warmups,
            "variational_order": self.variational_order,
        }
        return d

    @classmethod
    def integrator(cls, *, matrix_free: bool = True) -> AnalogMethod:
        """Build an ``integrate`` analog method configuration.

        Args:
            matrix_free (bool): Whether to use the matrix-free
                implementation for the Integrate method. Defaults to
                ``False``.

        Returns:
            AnalogMethod: Configured integrate-method analog configuration.
        """
        evolution_method = "integrate_rk4_matrix_free" if matrix_free else "integrate_rk4"
        logger.debug("[BackendConfig] Configuring integrator analog method (matrix_free={})", matrix_free)
        return cls(evolution_method=evolution_method)

    @classmethod
    def variational_annealing(cls, *, order: int = 2, shots: int = 100, warmups: int = 10) -> AnalogMethod:
        """
        Anneal a variational ansatz rather than the full state.

        Based on this paper: https://arxiv.org/pdf/2403.05147

        Args:
            order (int): Order of the polynomial expansion used in the variational ansatz.
            shots (int): Number of samples to use when estimating expectation values for the variational optimization.
            warmups (int): Number of warmup iterations to perform before collecting samples for the variational optimization.

        Returns:
            AnalogMethod: Configured variational-method analog configuration.
        """
        logger.debug(
            "[BackendConfig] Configuring variational_annealing analog method (order={}, shots={}, warmups={})",
            order,
            shots,
            warmups,
        )
        return cls(
            evolution_method="variational_exponential",
            variational_order=order,
            variational_shots=shots,
            variational_warmups=warmups,
        )

    @classmethod
    def adaptive_integrator(cls, *, tol: float = 1e-2) -> AnalogMethod:
        """Build an ``adaptive_integrate`` analog method configuration.

        This uses a Dormand-Prince Runge-Kutta 4/5 method with adaptive step size control.
        It automatically adjusts the integration timestep to maintain a local error estimate
        below the specified tolerance, which can improve efficiency for problems with varying timescales.

        Args:
            tol (float): Tolerance for the adaptive algorithm. Defaults to ``1e-2``. This relates to the allowed fidelity error between the RK4 and RK5 estimates.

        Returns:
            AnalogMethod: Configured integrate-method analog configuration.
        """
        logger.debug("[BackendConfig] Configuring adaptive_integrator analog method (tol={})", tol)
        return cls(evolution_method="integrate_rk45_matrix_free", adaptive_tol=tol)

    @classmethod
    def arnoldi(
        cls,
        *,
        num_substeps: int = 1,
        dim: int = 10,
        matrix_free: bool = True,
    ) -> AnalogMethod:
        """Build an ``arnoldi`` analog method configuration.

        Args:
            num_substeps (int): Number of integration substeps per schedule
                step when using the Arnoldi method. Defaults to ``1``.
            dim (int): Dimension of the Arnoldi Krylov subspace. Defaults
                to ``10``.
            matrix_free (bool): Whether to use the matrix-free implementation.

        Returns:
            AnalogMethod: Configured arnoldi-method analog configuration.
        """
        logger.debug("[BackendConfig] Configuring arnoldi analog method (dim={}, num_substeps={})", dim, num_substeps)
        return cls(
            evolution_method="arnoldi_matrix_free" if matrix_free else "arnoldi",
            arnoldi_dim=dim,
            num_arnoldi_substeps=num_substeps,
        )

    @classmethod
    def direct(cls) -> AnalogMethod:
        """Build a ``direct`` analog method configuration.

        Returns:
            AnalogMethod: Configured direct-method analog configuration.
        """
        logger.debug("[BackendConfig] Configuring direct analog method")
        return cls(evolution_method="direct")


# ----------------------------
# Execution config
# ----------------------------


class ExecutionConfig(BaseSimulatorConfig):
    """Configuration for execution-level controls (threading and randomness).

    Args:
        num_threads (int): Number of CPU threads used for simulation. If
            set to ``0``, all available cores are selected. Defaults to
            ``0``.
        seed (int | None): Random seed used by the simulator, in ``[0, 2**31 - 1]``. If ``None``,
            a random seed is generated. Defaults to ``None``. Each execution
            derives its own sub-seed from this root, so repeated executions on
            one backend give new randomness (although still reproducible for a given initial seed).
        monte_carlo (MonteCarloConfig | None): Monte Carlo configuration.
            If ``None``, Monte Carlo is disabled and deterministic
            evolution is used. Defaults to ``None``.
    """

    model_config = PydanticConfigDict(validate_default=True)
    # 0 means "use all cores"
    num_threads: int = Field(
        default=0,
        ge=0,
        le=INT32_MAX,
        description=("Number of CPU threads used for simulation. If set to 0, all available cores are selected."),
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        le=INT32_MAX,
        description=(
            f"Initial random seed used by the simulator, between 0 and {INT32_MAX}. If `None`, a random seed is generated. Each execution derives its own sub-seed from this."
        ),
    )
    # None means Monte-Carlo disabled
    monte_carlo: MonteCarloConfig | None = Field(
        default=None,
        description=(
            "Monte Carlo configuration. If `None`, Monte Carlo is disabled and deterministic evolution is used."
        ),
    )
    measurement_collapse: bool = Field(
        default=False,
        description=(
            "Whether to apply state collapse immediately after measurements. If `False`, measurements are recorded but the state is not collapsed."
        ),
    )
    normalize_state: bool = Field(
        default=True,
        description=("Whether to normalize the quantum state during simulation"),
    )
    gpu: bool = Field(
        default=False,
        description=(
            "Whether to use GPU acceleration for simulation. If `True`, the simulator will attempt to use available GPU resources for the methods that support it."
        ),
    )

    def get_config(self) -> SolverConfigDict:
        """Return execution settings with resolved defaults."""
        d: dict[str, float | str] = {
            "num_threads": self.num_threads,
            "seed": int(self.seed) if self.seed is not None else 0,  # defensive
            "monte_carlo": self.monte_carlo is not None,
            "measurement_collapse": self.measurement_collapse,
            "normalize_state": self.normalize_state,
            "gpu": self.gpu,
        }
        if self.monte_carlo is not None:
            d.update(self.monte_carlo.get_config())
        else:
            d.update({"num_monte_carlo_trajectories": 100})
        return d

    @field_validator("num_threads", mode="after")
    @classmethod
    def _validate_num_threads(cls, num_threads: int) -> int:
        if num_threads <= 0:
            resolved = psutil.cpu_count(logical=False) or 1
            logger.debug("[BackendConfig] num_threads=0 requested, resolved to {} physical cores", resolved)
            return resolved
        return num_threads

    @field_validator("seed", mode="after")
    @classmethod
    def _validate_seed(cls, seed: int | None) -> int:
        if seed is None:
            generated = secrets.randbelow(2**31 - 1)
            logger.debug("[BackendConfig] No seed provided, generated random seed {}", generated)
            return generated
        return seed


# ----------------------------
# Digital config
# ----------------------------


class DigitalMethod(BaseSimulatorConfig):
    """Configuration for digital-circuit simulation options.

    Preferred constructors:
        - :meth:`statevector` for standard state-vector simulation settings.

    Args:
        max_cache_size (int): Maximum number of cached gate
            representations used by the digital simulator. Defaults to
            ``1000``.
        normalize_after_each_gate (bool): Whether to normalize the
            statevector after each gate application to mitigate numerical
            errors at the cost of increased runtime. Defaults to ``True``.
        combine_single_qubit_gates (bool): Whether to combine consecutive
            single-qubit gates into a single operation to reduce overhead
            at the cost of increased memory usage. Defaults to ``True``.
        fuse_gates (bool): Whether to fuse runs of adjacent gates acting on a
            small set of qubits into a single dense multi-qubit operation. This
            reduces the number of passes over the statevector (the memory
            bandwidth bottleneck for large qubit counts) at the cost of extra
            arithmetic per fused block. Supersedes ``combine_single_qubit_gates``
            when enabled, and applies to the matrix-free statevector path
            (disabled automatically when a noise model is present) and to the
            MPS and BP paths, where blocks span at most two qubits. Defaults to ``True``.
        max_fused_qubits (int): Maximum number of qubits a single fused block may
            span. Larger values fuse more aggressively but build larger dense
            matrices (``2**max_fused_qubits`` square). Defaults to ``4``.
        matrix_free (bool): Whether to use the matrix-free implementation
            for statevector simulation. Defaults to ``True``.
    """

    digital_method: Literal["statevector", "statevector_matrix_free", "stabilizer", "mps", "bp"] = Field(
        default="statevector_matrix_free",
        description=(
            "Digital simulation method to use: 'statevector', 'statevector_matrix_free', 'stabilizer', 'mps', or 'bp'. "
            "This is set automatically by the preferred constructors like `statevector`."
        ),
    )
    max_cache_size: int = Field(
        default=1000,
        ge=0,
        le=INT32_MAX,
        description="Maximum number of cached gate representations used by the digital simulator.",
    )
    normalize_after_each_gate: bool = Field(
        default=False,
        description="Whether to normalize the statevector after each gate application to mitigate numerical errors at the cost of increased runtime.",
    )
    combine_single_qubit_gates: bool = Field(
        default=True,
        description="Whether to combine consecutive single-qubit gates into a single operation to reduce overhead at the cost of increased memory usage.",
    )
    fuse_gates: bool = Field(
        default=True,
        description="Whether to fuse runs of adjacent gates on a small set of qubits into a single dense multi-qubit operation to reduce passes over the statevector. Applies to the matrix-free statevector, MPS and BP paths.",
    )
    max_fused_qubits: int = Field(
        default=0,
        ge=0,
        le=INT32_MAX,
        description="Maximum number of qubits a single fused block may span. 0 (the default) selects the depth automatically from the qubit count.",
    )
    matrix_free: bool = Field(
        default=True,
        description="Whether to use the matrix-free implementation for statevector simulation.",
    )
    stabilizer_max_states: int = Field(
        default=100,
        ge=0,
        le=INT32_MAX,
        description="Maximum number of stabilizer states to track when using the stabilizer digital simulation method. Set to zero for unlimited.",
    )
    mps_max_bond_dimension: int = Field(
        default=64,
        gt=0,
        le=INT32_MAX,
        description="Largest bond dimension kept when using the MPS digital simulation method. Larger values are more accurate but cost memory and runtime.",
    )
    mps_truncation_cutoff: float = Field(
        default=1e-7,
        ge=0.0,
        lt=1.0,
        description="Singular values smaller than this fraction of the largest are discarded when using the MPS digital simulation method.",
    )
    bp_max_bond_dimension: int = Field(
        default=16,
        gt=0,
        le=INT32_MAX,
        description="Largest bond dimension kept on each edge when using the BP digital simulation method.",
    )
    bp_truncation_cutoff: float = Field(
        default=1e-10,
        ge=0.0,
        lt=1.0,
        description="Singular values smaller than this fraction of the largest are discarded when using the BP digital simulation method.",
    )
    bp_max_iterations: int = Field(
        default=50,
        gt=0,
        le=INT32_MAX,
        description="Most message-passing sweeps a single belief propagation run may take when using the BP digital simulation method.",
    )
    bp_tolerance: float = Field(
        default=1e-8,
        gt=0.0,
        description="Largest change in any message at which belief propagation counts as converged when using the BP digital simulation method.",
    )

    def get_config(self) -> SolverConfigDict:
        """Return digital simulation settings in backend-compatible key names."""
        d: SolverConfigDict = {
            "max_cache_size": self.max_cache_size,
            "digital_method": self.digital_method,
            "normalize_after_each_gate": self.normalize_after_each_gate,
            "combine_single_qubit_gates": self.combine_single_qubit_gates,
            "fuse_gates": self.fuse_gates,
            "max_fused_qubits": self.max_fused_qubits,
            "stabilizer_max_states": self.stabilizer_max_states,
            "mps_max_bond_dimension": self.mps_max_bond_dimension,
            "mps_truncation_cutoff": self.mps_truncation_cutoff,
            "bp_max_bond_dimension": self.bp_max_bond_dimension,
            "bp_truncation_cutoff": self.bp_truncation_cutoff,
            "bp_max_iterations": self.bp_max_iterations,
            "bp_tolerance": self.bp_tolerance,
        }
        return d

    @classmethod
    def statevector(
        cls,
        *,
        max_cache_size: int = 1000,
        normalize_after_each_gate: bool = False,
        matrix_free: bool = True,
        combine_single_qubit_gates: bool = True,
        fuse_gates: bool = True,
        max_fused_qubits: int = 0,
    ) -> DigitalMethod:
        """Build the standard statevector simulation configuration.

        Args:
            max_cache_size (int): Maximum number of cached gate representations used by the digital simulator.
                Defaults to ``1000``.
            normalize_after_each_gate (bool): Whether to normalize the statevector after each gate application to
                mitigate numerical errors at the cost of increased runtime. Defaults to ``False``.
            matrix_free (bool): Whether to use the matrix-free implementation for statevector simulation.
                Defaults to ``True``.
            combine_single_qubit_gates (bool): Whether to combine consecutive single-qubit gates into a single operation.
                Defaults to ``True``.
            fuse_gates (bool): Whether to fuse runs of adjacent gates on a small set of qubits into a single dense
                multi-qubit operation (matrix-free statevector path only). Defaults to ``True``.
            max_fused_qubits (int): Maximum number of qubits a single fused block may span. ``0`` (the default)
                selects the depth automatically from the qubit count.

        Returns:
            DigitalMethod: Configured statevector digital configuration.
        """
        logger.debug(
            "[BackendConfig] Configuring statevector digital method (max_cache_size={}, matrix_free={}, "
            "normalize_after_each_gate={}, combine_single_qubit_gates={})",
            max_cache_size,
            matrix_free,
            normalize_after_each_gate,
            combine_single_qubit_gates,
        )
        return cls(
            digital_method="statevector_matrix_free" if matrix_free else "statevector",
            max_cache_size=max_cache_size,
            normalize_after_each_gate=normalize_after_each_gate,
            combine_single_qubit_gates=combine_single_qubit_gates,
            fuse_gates=fuse_gates,
            max_fused_qubits=max_fused_qubits,
            matrix_free=matrix_free,
        )

    @classmethod
    def mps(
        cls,
        max_bond_dimension: int = 64,
        truncation_cutoff: float = 1e-7,
        combine_single_qubit_gates: bool = True,
        fuse_gates: bool = True,
    ) -> DigitalMethod:
        """Return a matrix-product-state simulation configuration.

        The circuit is applied gate by gate to an MPS, whose memory cost grows with the
        entanglement the circuit generates and only linearly with the qubit count. The only
        approximation is the truncation after each two-qubit gate, and the total weight
        discarded is reported as a warning when it exceeds 1%.

        Mid-circuit measurements are reported as intermediate results, but cannot collapse
        the state, so ``measurement_collapse`` is ignored with a warning. Noise models are
        limited to readout error and parameter perturbations.

        Args:
            max_bond_dimension (int): Largest bond dimension to keep. Circuits whose
                entanglement stays below this are simulated exactly.
            truncation_cutoff (float): Singular values below this fraction of the largest
                are discarded regardless of the bond dimension. Must be in ``[0, 1)``.
            combine_single_qubit_gates (bool): Whether to combine consecutive single-qubit gates into a single
                operation. Defaults to ``True``.
            fuse_gates (bool): Whether to fuse runs of adjacent gates into a single dense operation. An MPS applies
                one- and two-qubit gates only, so blocks never span more than a pair and there is no depth to tune,
                but fusing a distant pair means routing it with swaps once instead of once per gate in the block.
                Defaults to ``True``.

        Returns:
            DigitalMethod: Configured MPS digital configuration.
        """
        logger.debug(
            "[BackendConfig] Configuring MPS digital method (max_bond_dimension={}, truncation_cutoff={}, "
            "combine_single_qubit_gates={}, fuse_gates={})",
            max_bond_dimension,
            truncation_cutoff,
            combine_single_qubit_gates,
            fuse_gates,
        )
        return DigitalMethod(
            digital_method="mps",
            mps_max_bond_dimension=max_bond_dimension,
            mps_truncation_cutoff=truncation_cutoff,
            combine_single_qubit_gates=combine_single_qubit_gates,
            fuse_gates=fuse_gates,
        )

    @classmethod
    def bp(
        cls,
        max_bond_dimension: int = 16,
        truncation_cutoff: float = 1e-10,
        max_iterations: int = 50,
        tolerance: float = 1e-8,
        combine_single_qubit_gates: bool = True,
        fuse_gates: bool = True,
    ) -> DigitalMethod:
        """Return a belief-propagation tensor network simulation configuration.

        The state is a tensor network with one tensor per qubit and a bond for every pair of qubits a two-qubit
        gate acts on, so its shape follows the circuit's interaction graph and no swaps are needed. Gates are applied
        in the gauge given by the belief propagation messages of the norm network and truncated by SVD, and
        expectation values are estimated by contracting the cluster each observable acts on with the messages entering
        it. Both steps are exact on a tree, and on a loopy graph they neglect the correlations around loops, which is
        accurate for sparse, low-degree graphs with decaying correlations.

        Sampling and exact state tomography contract the whole network into its statevector, so they are limited to 24
        qubits, and noise models are limited to readout error and parameter perturbations.

        Args:
            max_bond_dimension (int): Largest bond dimension to keep on each edge. Defaults to ``16``.
            truncation_cutoff (float): Singular values below this fraction of the largest are discarded regardless of
                the bond dimension. Must be in ``[0, 1)``. Defaults to ``1e-10``.
            max_iterations (int): Most message-passing sweeps a single belief propagation run may take. Defaults to
                ``50``.
            tolerance (float): Largest change in any message at which belief propagation counts as converged. Defaults
                to ``1e-8``.
            combine_single_qubit_gates (bool): Whether to combine consecutive single-qubit gates into a single
                operation. Defaults to ``True``.
            fuse_gates (bool): Whether to fuse runs of adjacent gates on the same pair into a single two-qubit
                operation. Defaults to ``True``.

        Returns:
            DigitalMethod: Configured BP digital configuration.
        """
        logger.debug(
            "[BackendConfig] Configuring BP digital method (max_bond_dimension={}, truncation_cutoff={}, "
            "max_iterations={}, tolerance={}, combine_single_qubit_gates={}, fuse_gates={})",
            max_bond_dimension,
            truncation_cutoff,
            max_iterations,
            tolerance,
            combine_single_qubit_gates,
            fuse_gates,
        )
        return DigitalMethod(
            digital_method="bp",
            bp_max_bond_dimension=max_bond_dimension,
            bp_truncation_cutoff=truncation_cutoff,
            bp_max_iterations=max_iterations,
            bp_tolerance=tolerance,
            combine_single_qubit_gates=combine_single_qubit_gates,
            fuse_gates=fuse_gates,
        )

    @classmethod
    def stabilizer(cls, max_states: int = 100) -> DigitalMethod:
        """Return a stabilizer-based simulation configuration.

        Args:
            max_states (int): Maximum number of stabilizer states to track. Set to zero for unlimited.
        """
        return DigitalMethod(
            digital_method="stabilizer",
            stabilizer_max_states=max_states,
        )
