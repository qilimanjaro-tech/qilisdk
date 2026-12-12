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

import copy
import itertools
import math
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, Mapping, Type, cast

import numpy as np
from loguru import logger

from qilisdk.settings import get_settings
from qilisdk.yaml import yaml

from .comparison import EQ, GEQ, LEQ, Comparison, ComparisonOperation
from .expression import Add, Constant, Expression, Mul, Pow
from .types import Number, QiliEnum, RealNumber
from .variables import BaseVariable, BinaryVariable, Bitwise, Domain, SpinVariable, Variable

if TYPE_CHECKING:
    from qilisdk.analog.hamiltonian import Hamiltonian


_EMPTY_GRAPH_MSG = "The graph must have at least one edge."

# Upper limit on the number of binary variables a single variable may be expanded into
_MAX_BINARY_VARS = 32

# The integer form of a real-valued constraint is kept within 2**_MAX_SLACK_BITS, so that its squared penalty (up to
# 2**52) is exactly representable in float64
_MAX_SLACK_BITS = 26

# By default an inequality whose exact integer form needs more slack bits than this is rounded to fit
_DEFAULT_SLACK_BITS = 12


def _real_coefficients(term: Expression) -> tuple[RealNumber, dict[Expression, RealNumber]]:
    """Expands ``term`` into its constant and the coefficient of each of its monomials.

    Raises:
        ValueError: if any of the values is complex.

    Returns:
        tuple[RealNumber, dict[Expression, RealNumber]]: the constant, and the coefficient of each monomial.
    """

    def to_real(num: Number) -> RealNumber:
        if isinstance(num, RealNumber):
            return num
        if isinstance(num, complex) and abs(num.imag) < get_settings().atol:
            return num.real
        raise ValueError("Complex values encountered in the constraint.")

    # Distribute first: ``Mul`` no longer auto-distributes, so an un-expanded term such as
    # ``-1 * (1 - (x + y))`` would otherwise report an additive constant of 0 instead of -1.
    expanded = term.expand()
    coeffs = {monomial: to_real(coeff) for monomial, coeff in expanded.as_coefficients_dict().items()}
    return to_real(expanded.get_constant()), coeffs


def _validate_undirected_edges(edges: list[tuple[int, int]]) -> None:
    """Validate that ``edges`` describes a simple undirected graph.

    Each edge is treated as undirected, so ``(u, v)`` and ``(v, u)`` denote the same edge. This
    rejects self-loops and any edge that is repeated (in either orientation), which would otherwise
    silently double-count weights in the generated model.

    Args:
        edges (list[tuple[int, int]]): the edges of the graph as ``(u, v)`` pairs.

    Raises:
        ValueError: if an edge is a self-loop (``u == v``).
        ValueError: if an edge appears more than once, in either orientation.
    """
    seen: set[tuple[int, int]] = set()
    for u, v in edges:
        if u == v:
            raise ValueError(f"Self-loop ({u}, {v}) is not allowed; edges must connect two distinct nodes.")
        key = (min(u, v), max(u, v))
        if key in seen:
            raise ValueError(
                f"Duplicate edge ({u}, {v}) found; edges are undirected and must be unique "
                "(so (u, v) and (v, u) count as the same edge)."
            )
        seen.add(key)


def _validate_positive_count(value: int, name: str) -> None:
    """Validate that a count used to size a random instance is strictly positive.

    Args:
        value (int): the count to validate.
        name (str): the name of the count, used in the error message.

    Raises:
        ValueError: if ``value`` is not greater than zero.
    """
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero, got {value}.")


def _validate_range(value_range: tuple[float, float], name: str) -> None:
    """Validate that a ``(low, high)`` sampling range is well ordered.

    Args:
        value_range (tuple[float, float]): the range to validate.
        name (str): the name of the range, used in the error message.

    Raises:
        ValueError: if the lower bound is greater than the upper bound.
    """
    if value_range[0] > value_range[1]:
        raise ValueError(f"{name} must be a (low, high) pair with low <= high, got {value_range}.")


def _random_connected_edges(
    num_nodes: int, edge_probability: float, generator: np.random.Generator
) -> list[tuple[int, int]]:
    """Generate the edges of a random connected undirected graph on ``num_nodes`` nodes.

    Args:
        num_nodes (int): the number of nodes in the graph. Must be greater than one.
        edge_probability (float): the probability of adding each edge that is not part of the
            spanning tree. Must be in ``[0, 1]``.
        generator (np.random.Generator): the random number generator to draw from.

    Returns:
        list[tuple[int, int]]: the edges of the graph as ``(u, v)`` pairs with ``u < v``.

    Raises:
        ValueError: if ``num_nodes`` is smaller than two.
        ValueError: if ``edge_probability`` is outside ``[0, 1]``.
    """
    if num_nodes < 2:  # ruff: ignore[magic-value-comparison]
        raise ValueError(f"A graph must have at least two nodes, got {num_nodes}.")
    if not 0 <= edge_probability <= 1:
        raise ValueError(f"edge_probability must be between 0 and 1, got {edge_probability}.")

    order = [int(node) for node in generator.permutation(num_nodes)]
    edges: set[tuple[int, int]] = set()
    for index in range(1, num_nodes):
        parent = order[int(generator.integers(index))]
        child = order[index]
        edges.add((min(parent, child), max(parent, child)))

    for u, v in itertools.combinations(range(num_nodes), 2):
        if (u, v) not in edges and generator.random() < edge_probability:
            edges.add((u, v))

    return sorted(edges)


class SlackCounter:
    """A singleton class to generate a slack counter id that increments continuously within the user's active session."""

    _instance: SlackCounter | None = None
    _count: int = 0

    def __new__(cls: Type[SlackCounter]) -> SlackCounter:  # ruff: ignore[non-self-return-type]
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def next(self) -> int:
        """Return the next counter value and increment the counter."""
        value = self._count
        self._count += 1
        return value

    def reset_counter(self) -> None:
        self._count = 0


@yaml.register_class
class ObjectiveSense(QiliEnum):
    """An Enumeration of the Objective sense options."""

    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


@yaml.register_class
class Constraint:
    """
    Represent a symbolic constraint inside a ``Model``.

    Example:
        .. code-block:: python

            from qilisdk.core import LEQ, BinaryVariable, Constraint

            x = BinaryVariable("x")
            constraint = Constraint("limit", LEQ(x, 1))
    """

    def __init__(self, label: str, term: Comparison) -> None:
        """
        Build a constraint defined by a comparison term such as ``x + y <= 2``.

        Args:
            label (str): The constraint's label.
            term (Comparison): The comparison term that defines the constraint.

        Raises:
            ValueError: if the term provided is not a ConstraintTerm.
        """
        self._label = label
        if not isinstance(term, Comparison):
            raise ValueError(f"the parameter term is expecting a {Comparison} but received {term.__class__}")

        self._term = term

    @property
    def label(self) -> str:
        """
        Returns:
            str: The label of the constraint object.
        """
        return self._label

    @property
    def term(self) -> Comparison:
        """
        Returns:
            Comparison: The comparison term of the constraint object.
        """
        return self._term

    def variables(self) -> list[BaseVariable]:
        """
        Returns the list of variables in the constraint term.

        :rtype: list[BaseVariable]
        Returns:
            list[BaseVariable]: the list of variables in the constraint term.
        """
        return self._term.variables()

    @property
    def lhs(self) -> Expression:
        """
        Returns:
            Expression: The left hand side of the constraint term.
        """
        return self.term.lhs

    @property
    def rhs(self) -> Expression:
        """
        Returns:
            Expression: The right hand side of the constraint term.
        """
        return self.term.rhs

    @property
    def degree(self) -> int:
        """
        Returns:
            int: The degree of the constraint term.
        """
        return max(self.lhs.degree, self.rhs.degree)

    def __copy__(self) -> Constraint:
        return Constraint(label=self.label, term=copy.copy(self.term))

    def __repr__(self) -> str:
        return f"{self.label}: {self.term}"

    def __str__(self) -> str:
        return f"{self.label}: {self.term}"


@yaml.register_class
class Objective:
    """
    Represent the scalar objective function optimized by a ``Model``.

    Example:
        .. code-block:: python

            from qilisdk.core.model import Objective, ObjectiveSense
            from qilisdk.core.variables import BinaryVariable

            x = BinaryVariable("x")
            obj = Objective("profit", 3 * x, sense=ObjectiveSense.MAXIMIZE)
    """

    def __init__(
        self, label: str, term: BaseVariable | Expression, sense: ObjectiveSense = ObjectiveSense.MINIMIZE
    ) -> None:
        """
        Build a new objective function.

        Args:
            label (str): Objective label.
            term (BaseVariable | Expression): Expression to minimize or maximize.
            sense (ObjectiveSense, optional): Optimization sense. Defaults to ``ObjectiveSense.MINIMIZE``.

        Raises:
            ValueError: if the term provided is not a Expression Object.
            ValueError: if the optimization sense provided is not one that is defined by the ObjectiveSense Enum.
        """
        if isinstance(term, (int, float, complex)):
            term = Constant(term)
        if not isinstance(term, Expression):
            raise ValueError(f"the parameter term is expecting an {Expression} but received {term.__class__}")
        if not isinstance(sense, ObjectiveSense):
            raise ValueError(f"the objective sense is expecting a {ObjectiveSense} but received {sense.__class__}")
        self._term = term
        self._label = label
        self._sense = sense

    @property
    def label(self) -> str:
        """
        Returns:
            str: the label of the objective.
        """
        return self._label

    @property
    def term(self) -> Expression:
        """
        Returns:
            Expression: the objective term.
        """
        return self._term

    @property
    def sense(self) -> ObjectiveSense:
        """
        Returns:
            ObjectiveSense: the objective optimization sense.
        """
        return self._sense

    def variables(self) -> list[BaseVariable]:
        """Gathers a list of all the variables in the objective term.

        Returns:
            list[BaseVariable]: the list of variables in the objective term.
        """
        return self._term.variables()

    def __repr__(self) -> str:
        return f"{self.label}: {self.term}"

    def __str__(self) -> str:
        return f"{self.label}: {self.term}"

    def __copy__(self) -> Objective:
        return Objective(label=self.label, term=copy.copy(self.term), sense=self.sense)


@yaml.register_class
class Model:
    """
    Aggregate an objective and constraints into an optimization problem.

    Example:
        .. code-block:: python

            from qilisdk.core import BinaryVariable, LEQ, Model

            num_items = 4
            values = [1, 3, 5, 2]
            weights = [3, 2, 4, 5]
            max_weight = 6
            bin_vars = [BinaryVariable(f"b{i}") for i in range(num_items)]
            model = Model("Knapsack")
            objective = sum(values[i] * bin_vars[i] for i in range(num_items))
            model.set_objective(objective)
            constraint = LEQ(sum(weights[i] * bin_vars[i] for i in range(num_items)), max_weight)
            model.add_constraint("maximum weight", constraint)

            print(model)
    """

    def __init__(self, label: str) -> None:
        """
        Args:
            label (str): Model label.
        """
        self._constraints: dict[str, Constraint] = {}
        self._encoding_constraints: dict[str, Constraint] = {}
        self._lagrange_multipliers: dict[str, float] = {}
        self._objective = Objective("objective", Constant(0))
        self._label = label

    @property
    def lagrange_multipliers(self) -> dict[str, float]:
        return self._lagrange_multipliers

    def set_lagrange_multiplier(self, constraint_label: str, lagrange_multiplier: float) -> None:
        """Sets the lagrange multiplier value for a given constraint.

        Args:
            constraint_label (str): the constraint to which the lagrange multiplier value corresponds.
            lagrange_multiplier (float): the lagrange multiplier value.

        Raises:
            ValueError: if the constraint provided is not in the model.
        """
        if constraint_label not in self._lagrange_multipliers:
            raise ValueError(f'constraint "{constraint_label}" not in model.')
        self.lagrange_multipliers[constraint_label] = lagrange_multiplier

    @property
    def label(self) -> str:
        """
        Returns:
            str: The model label.
        """
        return self._label

    @property
    def constraints(self) -> list[Constraint]:
        """
        Returns:
            list[Constraint]: a list of all the constraints in the model.
        """
        return list(self._constraints.values())

    @property
    def encoding_constraints(self) -> list[Constraint]:
        """
        Returns:
            list[Constraint]: a list of all variable encoding constraints in the model.
        """
        return list(self._encoding_constraints.values())

    @property
    def objective(self) -> Objective:
        """
        Returns:
            Objective: The objective of the model.
        """
        return self._objective

    def variables(self) -> list[BaseVariable]:
        """
        Returns:
            list[BaseVariable]: a list of variables that are used in the model whether that is in the constraints
            or the objective.
        """
        var = set()

        for c in self.constraints:
            var.update(c.variables())

        var.update(self.objective.variables())

        return sorted(var, key=lambda x: x.label)

    def _generate_encoding_constraints(
        self,
        lagrange_multiplier: float = 100,
    ) -> None:
        for var in self.variables():
            if not isinstance(var, Variable) or var.domain in {Domain.BINARY, Domain.SPIN}:
                continue
            ub_encoding_name = f"{var}_upper_bound_constraint"
            lb_encoding_name = f"{var}_lower_bound_constraint"
            if ub_encoding_name not in self._encoding_constraints:
                self._encoding_constraints[ub_encoding_name] = Constraint(
                    label=ub_encoding_name, term=LEQ(var, var.upper_bound)
                )
                self._lagrange_multipliers[ub_encoding_name] = lagrange_multiplier
            if lb_encoding_name not in self._encoding_constraints:
                self._encoding_constraints[lb_encoding_name] = Constraint(
                    label=lb_encoding_name, term=GEQ(var, var.lower_bound)
                )
                self._lagrange_multipliers[lb_encoding_name] = lagrange_multiplier

    def __str__(self) -> str:
        output = f"Model name: {self.label} \n"
        if self.objective is not None:
            output += (
                f"objective ({self.objective.label}):"
                + f" \n\t {self.objective.sense.value} : \n\t {self.objective.term} \n\n"
            )
        if len(self.constraints) > 0:
            output += "subject to the constraint/s: \n"
            for c in self.constraints:
                output += f"\t {c} \n"
            output += "\n"

        if len(self.encoding_constraints) > 0:
            output += "subject to the encoding constraint/s: \n"
            for c in self.encoding_constraints:
                output += f"\t {c} \n"
            output += "\n"

        if len(self.lagrange_multipliers) > 0:
            output += "With Lagrange Multiplier/s: \n"
            for key, value in self.lagrange_multipliers.items():
                output += f"\t {key} : {value} \n"
        return output

    def __repr__(self) -> str:
        return self.label

    def __copy__(self) -> Model:
        out = Model(label=self.label)
        obj = copy.copy(self.objective)
        out.set_objective(term=obj.term, label=obj.label, sense=obj.sense)
        for c in self.constraints:
            out.add_constraint(label=c.label, term=copy.copy(c.term))
        return out

    def add_constraint(
        self,
        label: str,
        term: Comparison,
        lagrange_multiplier: float = 100,
    ) -> None:
        """Add a constraint to the model.

        Args:
            label (str): constraint label.
            term (Comparison): The constraint's comparison term.

        Raises:
            ValueError: if the constraint label is already used in the model.
        """
        if label in self._constraints:
            raise ValueError((f'Constraint "{label}" already exists:\n \t\t{self._constraints[label]}'))
        c = Constraint(label=label, term=copy.copy(term))
        self._constraints[label] = c
        self._lagrange_multipliers[label] = lagrange_multiplier
        self._generate_encoding_constraints(lagrange_multiplier=lagrange_multiplier)

    def set_objective(
        self, term: Expression, label: str = "obj", sense: ObjectiveSense = ObjectiveSense.MINIMIZE
    ) -> None:
        """Sets the model's objective.

        Args:
            term (Expression): the objective term.
            label (str, optional): the objective's label. Defaults to "obj".
            sense (ObjectiveSense, optional): The optimization sense of the model's objective.
                                                Defaults to ObjectiveSense.MINIMIZE.
        """
        self._objective = Objective(label=label, term=copy.copy(term), sense=sense)
        self._generate_encoding_constraints()

    def evaluate(self, sample: Mapping[BaseVariable, RealNumber | list[int]]) -> dict[str, Number]:
        """Evaluates the objective and the constraints of the model given a set of values for the variables.

        Args:
            sample (Mapping[BaseVariable, Number  |  list[int]]): The dictionary maps the variable to the value to be
                                                                used during the evaluation. In case the variable is
                                                                continuous (Not Binary or Spin) then the value could
                                                                either be a number or a list of binary bits that
                                                                correspond to the encoding of the variable.
                                                                Note: All the model's variables must be provided for
                                                                the model to be evaluated.

        Returns:
            dict[str, float]: a dictionary that maps the name of the objective/constraint to it's evaluated value.
                            Note: For constraints, the value is equal to lagrange multiplier of that constraint if
                            the constraint is not satisfied or 0 otherwise.
        """
        results = {}

        results[self.objective.label] = self.objective.term.evaluate(sample)
        results[self.objective.label] *= -1 if self.objective.sense is ObjectiveSense.MAXIMIZE else 1

        for c in self.constraints:
            results[c.label] = float(not c.term.evaluate(sample)) * self.lagrange_multipliers[c.label]
        return results

    def to_qubo(
        self,
        lagrange_multiplier_dict: dict[str, float] | None = None,
        penalization: Literal["unbalanced", "slack"] = "slack",
        parameters: list[float] | None = None,
        linearize: bool = True,
        linearization_lagrange_multiplier: float = 100,
        max_slack_bits: int | None = None,
    ) -> QUBO:
        """Export the model to a qubo model.

        When ``linearize`` is ``True``, any pseudo-Boolean monomial of degree greater than two, coming either from the
        objective or from the squared/slack penalty of a constraint, is automatically rewritten to quadratic form by
        introducing auxiliary binary variables and corresponding Rosenberg penalty constraints.
        See :meth:`QUBO.from_model` for details on the reduction scheme.

        Args:
            lagrange_multiplier_dict (dict[str, float] | None, optional): A dictionary with lagrange multiplier values
                            to scale the model's constraints. Defaults to None.
            penalization (Literal[&quot;unbalanced&quot;, &quot;slack&quot;], optional): the penalization used to handle
                            inequality constraints. Defaults to "slack".
            parameters (list[float] | None, optional): the parameters used for the unbalanced penalization method.
                            Defaults to None.
            linearize (bool, optional): Automatically reduce high-degree pseudo-Boolean monomials to quadratic form by
                            introducing auxiliary binary variables. When ``False``, exporting a model whose objective or
                            constraints contain terms of degree three or higher raises a ``ValueError``.
                            Defaults to ``True``.
            linearization_lagrange_multiplier (float, optional): The Lagrange multiplier applied to each Rosenberg
                            penalty constraint added during linearization. Defaults to 100.
            max_slack_bits (int | None, optional): The coefficients of an inequality are scaled to integers
                            before its slack penalty is built, so that the penalty vanishes on every feasible
                            assignment. If that exact integer form needs more slack bits than this, its coefficients
                            are rounded so that it fits, never admitting an assignment that the original constraint
                            rejects, at the cost of a slightly tighter constraint. Constraints whose coefficients are
                            already integers are never rounded. It is capped at 26, past which float64 cannot resolve
                            the penalty. If None, 12. Must be positive. Defaults to None.

        Returns:
            QUBO: A QUBO model that is generated from the model object.
        """
        if lagrange_multiplier_dict is None:
            lagrange_multiplier_dict = {}
        for lm in self.lagrange_multipliers:
            if lm not in lagrange_multiplier_dict:
                lagrange_multiplier_dict[lm] = self.lagrange_multipliers[lm]
        return QUBO.from_model(
            self,
            lagrange_multiplier_dict,
            penalization,
            parameters,
            linearize=linearize,
            linearization_lagrange_multiplier=linearization_lagrange_multiplier,
            max_slack_bits=max_slack_bits,
        )

    @classmethod
    def knapsack(
        cls,
        values: list[float],
        weights: list[float],
        max_weight: float,
        label: str = "Knapsack",
        lagrange_multiplier: float = 100,
    ) -> Model:
        """Factory method to generate a knapsack model.

        Binary variable ``b_i = 1`` if item *i* is selected. The objective
        maximises total value subject to a single weight inequality:

        .. math::

            \\text{maximise} \\quad \\sum_i v_i b_i

            \\text{subject to} \\quad \\sum_i w_i b_i \\leq W

        Args:
            values (list[float]): the value of each item.
            weights (list[float]): the non-negative weight of each item.
            max_weight (float): the maximum weight the knapsack can carry.
            label (str, optional): the model label. Defaults to "Knapsack".
            lagrange_multiplier (float, optional): penalty scale for the weight
                constraint when converting to QUBO. Defaults to 100.

        Returns:
            Model: a model of the knapsack problem with the given parameters.

        Raises:
            ValueError: if the number of values and weights differ.
            ValueError: if the number of items is zero.
        """
        num_items = len(values)
        if len(weights) != num_items:
            raise ValueError("The number of weights must be equal to the number of values.")
        if num_items == 0:
            raise ValueError("The number of items must be greater than zero.")

        x = [BinaryVariable(f"b{i}") for i in range(num_items)]
        model = cls(label)
        obj = sum(values[i] * x[i] for i in range(num_items))
        if not isinstance(obj, Expression):
            raise ValueError("The objective term is empty. Please provide a non-empty list of values.")
        model.set_objective(
            obj,
            sense=ObjectiveSense.MAXIMIZE,
        )
        model.add_constraint(
            "weight",
            LEQ(sum(weights[i] * x[i] for i in range(num_items)), max_weight),
            lagrange_multiplier=lagrange_multiplier,
        )
        return model

    @classmethod
    def random_knapsack(
        cls,
        num_items: int,
        value_range: tuple[float, float] = (1, 10),
        weight_range: tuple[float, float] = (1, 10),
        capacity_ratio: float = 0.5,
        label: str = "Random Knapsack",
        seed: int = 1,
        lagrange_multiplier: float = 100,
        integer: bool = False,
    ) -> Model:
        """
        Factory method to generate a random knapsack model.

        Values and weights are drawn uniformly at random from the given ranges, and the capacity of
        the knapsack is set to ``capacity_ratio`` times the total weight of all items, so that the
        instance is neither trivially feasible nor infeasible.

        With ``integer`` set, values and weights are integers drawn from the inclusive ranges and the
        capacity is rounded down to an integer. Integer coefficients suit the QUBO conversion better, since the slack
        variables of the weight constraint can then represent its gap exactly.

        Args:
            num_items (int): the number of items to generate.
            value_range (tuple[float, float], optional): the range from which item values are drawn uniformly at random. Defaults to (1, 10).
            weight_range (tuple[float, float], optional): the range from which item weights are drawn uniformly at random. Defaults to (1, 10).
            capacity_ratio (float, optional): the fraction of the total weight that the knapsack can carry. Defaults to 0.5.
            label (str, optional): the model label. Defaults to "Random Knapsack".
            seed (int, optional): the seed for the random number generator. Defaults to 1.
            lagrange_multiplier (float, optional): penalty scale for the weight constraint when converting to QUBO. Defaults to 100.
            integer (bool, optional): whether to generate integer values, weights and capacity rather than real
                ones. Defaults to False.

        Returns:
            Model: a model of a random knapsack problem with the given parameters.

        Raises:
            ValueError: if the number of items is not greater than zero.
            ValueError: if a range is not a well-ordered ``(low, high)`` pair.
            ValueError: if ``integer`` is set and a range contains no integer.
            ValueError: if ``capacity_ratio`` is negative.
        """
        _validate_positive_count(num_items, "num_items")
        _validate_range(value_range, "value_range")
        _validate_range(weight_range, "weight_range")
        if capacity_ratio < 0:
            raise ValueError(f"capacity_ratio must be non-negative, got {capacity_ratio}.")

        if integer:
            for bounds, name in ((value_range, "value_range"), (weight_range, "weight_range")):
                if math.ceil(bounds[0]) > math.floor(bounds[1]):
                    raise ValueError(f"{name} must contain an integer when integer is True, got {bounds}.")

        generator = np.random.default_rng(seed)

        def sample(low: float, high: float) -> float:
            if integer:
                return int(generator.integers(math.ceil(low), math.floor(high), endpoint=True))
            return float(generator.uniform(low=low, high=high))

        values = [sample(*value_range) for _ in range(num_items)]
        weights = [sample(*weight_range) for _ in range(num_items)]
        max_weight = capacity_ratio * sum(weights)
        return cls.knapsack(
            values=values,
            weights=weights,
            max_weight=math.floor(round(max_weight, 9)) if integer else max_weight,
            label=label,
            lagrange_multiplier=lagrange_multiplier,
        )

    @classmethod
    def ising(
        cls,
        edges: list[tuple[int, int]],
        couplings: list[float] | None = None,
        fields: Mapping[int, float] | list[float] | None = None,
        label: str = "Ising",
    ) -> Model:
        """Factory method to generate an Ising model from a weighted graph.

        The variables are spins, so each one takes a value in ``{-1, 1}``:

        .. math::

            \\text{minimise} \\quad \\sum_{(u,v) \\in E} J_{uv}\\, s_u s_v + \\sum_i h_i s_i

        Args:
            edges (list[tuple[int, int]]): the edges of the graph as ``(u, v)`` pairs.
            couplings (list[float] | None, optional): the coupling ``J`` of each edge, parallel to ``edges``. Defaults to 1 for all edges.
            fields (Mapping[int, float] | list[float] | None, optional): the local field ``h`` of each node, either as a
                mapping from node to field (which may introduce nodes that are not part of any edge) or as a list
                parallel to the sorted nodes of the graph. Defaults to no local fields.
            label (str, optional): the model label. Defaults to "Ising".

        Returns:
            Model: a model of the Ising problem for the given graph.

        Raises:
            ValueError: if couplings are provided and their number is different from the number of edges.
            ValueError: if fields are provided as a list whose length differs from the number of nodes.
            ValueError: if the graph contains a self-loop or a duplicate (undirected) edge.
            ValueError: if the resulting model has no variables.
        """
        if couplings is not None and len(couplings) != len(edges):
            raise ValueError("the number of couplings must be equal to the number of edges.")
        _validate_undirected_edges(edges)

        nodes = sorted({n for u, v in edges for n in (u, v)})
        field_map: dict[int, float] = {}
        if isinstance(fields, Mapping):
            field_map = dict(cast("Mapping[int, float]", fields))
            nodes = sorted(set(nodes) | set(field_map))
        elif fields is not None:
            if len(fields) != len(nodes):
                raise ValueError("the number of fields must be equal to the number of nodes in the graph.")
            field_map = dict(zip(nodes, cast("list[float]", fields)))

        if not nodes:
            raise ValueError(_EMPTY_GRAPH_MSG)

        s = {n: SpinVariable(f"s{n}") for n in nodes}
        list_of_terms: list[Expression] = [field_map[n] * s[n] for n in nodes if field_map.get(n, 0) != 0]
        list_of_terms.extend((1 if couplings is None else couplings[i]) * s[u] * s[v] for i, (u, v) in enumerate(edges))

        model = cls(label)
        model.set_objective(Add.build(tuple(list_of_terms)), sense=ObjectiveSense.MINIMIZE)
        return model

    @classmethod
    def random_ising(
        cls,
        num_variables: int,
        edge_probability: float = 1.0,
        coefficient_range: tuple[float, float] = (-1, 1),
        label: str = "Random Ising",
        seed: int = 1,
    ) -> Model:
        """Factory method to generate a random Ising model.

        Every node carries a local field, and the nodes are coupled according to a random connected
        graph, with all coefficients drawn uniformly at random. By default the graph is fully
        connected, so every pair of nodes is coupled. As in :meth:`ising`, the variables are spins.

        Args:
            num_variables (int): the number of variables in the Ising model.
            edge_probability (float, optional): the probability of coupling each pair of nodes that is not part of the random spanning tree that keeps the graph connected. Defaults to 1.0, i.e. a fully connected model.
            coefficient_range (tuple[float, float], optional): the range from which the coefficients of the Ising model are drawn uniformly at random. Defaults to (-1, 1).
            label (str, optional): the model label. Defaults to "Random Ising".
            seed (int, optional): the seed for the random number generator. Defaults to 1.

        Returns:
            Model: a model of a random Ising problem with the given parameters.

        Raises:
            ValueError: if the number of variables is not greater than zero.
            ValueError: if ``edge_probability`` is outside ``[0, 1]``.
            ValueError: if ``coefficient_range`` is not a well-ordered ``(low, high)`` pair.
        """
        _validate_positive_count(num_variables, "num_variables")
        _validate_range(coefficient_range, "coefficient_range")
        if not 0 <= edge_probability <= 1:
            raise ValueError(f"edge_probability must be between 0 and 1, got {edge_probability}.")

        generator = np.random.default_rng(seed)
        if num_variables == 1:
            edges: list[tuple[int, int]] = []
        elif edge_probability >= 1:
            edges = list(itertools.combinations(range(num_variables), 2))
        else:
            edges = _random_connected_edges(num_variables, edge_probability, generator)

        fields = {
            i: float(generator.uniform(low=coefficient_range[0], high=coefficient_range[1]))
            for i in range(num_variables)
        }
        couplings = [float(generator.uniform(low=coefficient_range[0], high=coefficient_range[1])) for _ in edges]
        return cls.ising(edges=edges, couplings=couplings, fields=fields, label=label)

    @classmethod
    def factoring(
        cls,
        number: int,
        label: str = "Factoring",
        lagrange_multiplier: float = 100,
    ) -> Model:
        """Factory method to generate a factoring model.

        Binary variables ``x_i`` and ``y_j`` encode two factors whose product
        must equal *number*. The problem is a constraint satisfaction instance
        with no objective:

        .. math::

            \\text{subject to} \\quad \\sum_{i,j} 2^{i+j}\\, x_i y_j = N

        Args:
            number (int): the number to factor.
            label (str, optional): the model label. Defaults to "Factoring".
            lagrange_multiplier (float, optional): penalty scale for the
                factoring constraint when converting to QUBO. Defaults to 100.

        Returns:
            Model: a model of the factoring problem for the given number.
        """
        model = cls(label)
        num_bits = (number // 2).bit_length()
        x = [BinaryVariable(f"x{i}") for i in range(num_bits)]
        y = [BinaryVariable(f"y{i}") for i in range(num_bits)]
        product: Expression = Constant(0)
        for i in range(num_bits):
            for j in range(num_bits):
                product += (2 ** (i + j)) * x[i] * y[j]
        model.add_constraint("factoring", EQ(product, number), lagrange_multiplier=lagrange_multiplier)
        return model

    @classmethod
    def max_cut(
        cls,
        edges: list[tuple[int, int]],
        weights: list[float] | None = None,
        label: str = "Max-Cut",
    ) -> Model:
        """Factory method to generate a max-cut model.

        Args:
            edges (list[tuple[int, int]]): the edges of the graph as ``(u, v)`` pairs.
            weights (list[float] | None, optional): a weight for each edge. Defaults to 1 for all edges.
            label (str, optional): the model label. Defaults to "Max-Cut".

        Returns:
            Model: a model of the max-cut problem for the given graph.

        Raises:
            ValueError: if weights are provided and their number is different from the number of edges.
            ValueError: if the graph contains a self-loop or a duplicate (undirected) edge.
        """
        if weights is not None and len(weights) != len(edges):
            raise ValueError("the number of weights must be equal to the number of edges.")
        _validate_undirected_edges(edges)
        nodes = sorted({n for u, v in edges for n in (u, v)})
        x = {n: BinaryVariable(f"x{n}") for n in nodes}
        model = cls(label)
        objective = sum(
            (1 if weights is None else weights[i]) * (x[u] + x[v] - 2 * x[u] * x[v]) for i, (u, v) in enumerate(edges)
        )
        if isinstance(objective, Number):
            raise ValueError(_EMPTY_GRAPH_MSG)
        model.set_objective(objective, sense=ObjectiveSense.MAXIMIZE)
        return model

    @classmethod
    def random_max_cut(
        cls,
        num_nodes: int,
        edge_probability: float = 0.5,
        weight_range: tuple[float, float] | None = None,
        label: str = "Random Max-Cut",
        seed: int = 1,
    ) -> Model:
        """Factory method to generate a max-cut model on a random connected graph.

        Args:
            num_nodes (int): the number of nodes in the graph. Must be greater than one.
            edge_probability (float, optional): the probability of adding each edge that is not part of the random spanning tree that keeps the graph connected. Defaults to 0.5.
            weight_range (tuple[float, float] | None, optional): the range from which the edge weights are drawn uniformly at random. Defaults to unweighted (all weights equal to 1).
            label (str, optional): the model label. Defaults to "Random Max-Cut".
            seed (int, optional): the seed for the random number generator. Defaults to 1.

        Returns:
            Model: a model of the max-cut problem for a random graph with the given parameters.

        Raises:
            ValueError: if ``num_nodes`` is smaller than two.
            ValueError: if ``edge_probability`` is outside ``[0, 1]``.
            ValueError: if ``weight_range`` is not a well-ordered ``(low, high)`` pair.
        """
        if weight_range is not None:
            _validate_range(weight_range, "weight_range")
        generator = np.random.default_rng(seed)
        edges = _random_connected_edges(num_nodes, edge_probability, generator)
        weights = (
            None
            if weight_range is None
            else [float(generator.uniform(low=weight_range[0], high=weight_range[1])) for _ in edges]
        )
        return cls.max_cut(edges=edges, weights=weights, label=label)

    @classmethod
    def graph_coloring(
        cls,
        edges: list[tuple[int, int]],
        num_colors: int,
        label: str = "Graph Coloring",
        lagrange_multiplier: float = 100,
    ) -> Model:
        """Factory method to generate a graph coloring model.

        Binary variable ``x_{v,k} = 1`` if vertex *v* has color *k*. Each vertex
        must have exactly one color (an equality constraint), while the objective
        minimises the number of edges whose endpoints share a color:

        .. math::

            \\text{minimise} \\quad \\sum_{(u,v)\\in E} \\sum_k x_{u,k}\\, x_{v,k}

            \\text{subject to} \\quad \\sum_k x_{v,k} = 1 \\quad \\forall v

        A valid ``num_colors``-coloring exists if and only if the optimal
        objective value is zero.

        Args:
            edges (list[tuple[int, int]]): the edges of the graph as ``(u, v)`` pairs.
            num_colors (int): the number of colors available.
            label (str, optional): the model label. Defaults to "Graph Coloring".
            lagrange_multiplier (float, optional): penalty scale for the one-color
                constraints when converting to QUBO. Defaults to 100.

        Returns:
            Model: a model of the graph coloring problem for the given graph.

        Raises:
            ValueError: if the graph contains a self-loop or a duplicate (undirected) edge.
        """
        _validate_undirected_edges(edges)
        nodes = sorted({n for u, v in edges for n in (u, v)})
        x = {(n, k): BinaryVariable(f"x{n}_{k}") for n in nodes for k in range(num_colors)}
        model = cls(label)

        for v in nodes:
            model.add_constraint(
                f"vertex_{v}_one_color",
                EQ(sum(x[v, k] for k in range(num_colors)), 1),
                lagrange_multiplier=lagrange_multiplier,
            )

        conflict_terms = [x[u, k] * x[v, k] for u, v in edges for k in range(num_colors)]
        if conflict_terms:
            objective = sum(conflict_terms)
            if not isinstance(objective, Number):
                model.set_objective(objective, sense=ObjectiveSense.MINIMIZE)

        return model

    @classmethod
    def random_graph_coloring(
        cls,
        num_nodes: int,
        num_colors: int,
        edge_probability: float = 0.5,
        label: str = "Random Graph Coloring",
        seed: int = 1,
        lagrange_multiplier: float = 100,
    ) -> Model:
        """Factory method to generate a graph coloring model on a random connected graph.

        Args:
            num_nodes (int): the number of nodes in the graph. Must be greater than one.
            num_colors (int): the number of colors available.
            edge_probability (float, optional): the probability of adding each edge that is not part of the random spanning tree that keeps the graph connected. Defaults to 0.5.
            label (str, optional): the model label. Defaults to "Random Graph Coloring".
            seed (int, optional): the seed for the random number generator. Defaults to 1.
            lagrange_multiplier (float, optional): penalty scale for the one-color constraints when converting to QUBO. Defaults to 100.

        Returns:
            Model: a model of the graph coloring problem for a random graph with the given parameters.

        Raises:
            ValueError: if ``num_nodes`` is smaller than two.
            ValueError: if ``num_colors`` is not greater than zero.
            ValueError: if ``edge_probability`` is outside ``[0, 1]``.
        """
        _validate_positive_count(num_colors, "num_colors")
        generator = np.random.default_rng(seed)
        edges = _random_connected_edges(num_nodes, edge_probability, generator)
        return cls.graph_coloring(
            edges=edges,
            num_colors=num_colors,
            label=label,
            lagrange_multiplier=lagrange_multiplier,
        )

    @classmethod
    def travelling_salesman(
        cls,
        edges: list[tuple[int, int]],
        distances: list[float],
        label: str = "Travelling Salesman",
        lagrange_multiplier: float = 100,
    ) -> Model:
        """Factory method to generate a travelling salesman model.

        Binary variable ``x_{i,t} = 1`` if city *i* is at tour position *t*.
        The objective minimises total travel distance; two sets of equality
        constraints enforce a valid tour:

        .. math::

            \\text{minimise} \\quad
            \\sum_{(u,v)\\in E} W_{uv} \\sum_t \\bigl(x_{u,t}\\,x_{v,t+1} + x_{v,t}\\,x_{u,t+1}\\bigr)

            \\text{subject to} \\quad \\sum_t x_{i,t} = 1 \\quad \\forall i

            \\sum_i x_{i,t} = 1 \\quad \\forall t

        where index arithmetic on positions is modulo *n*.

        Args:
            edges (list[tuple[int, int]]): list of undirected edges as ``(city_i, city_j)`` pairs.
            distances (list[float]): travel cost for each edge, parallel to ``edges``.
            label (str, optional): the model label. Defaults to "Travelling Salesman".
            lagrange_multiplier (float, optional): penalty scale for the tour
                validity constraints when converting to QUBO. Defaults to 100.

        Returns:
            Model: a model of the travelling salesman problem for the given graph.

        Raises:
            ValueError: if ``edges`` and ``distances`` have different lengths.
            ValueError: if the graph has no edges.
            ValueError: if the graph contains a self-loop or a duplicate (undirected) edge.
        """
        if len(edges) != len(distances):
            raise ValueError("edges and distances must have the same length.")
        if not edges:
            raise ValueError(_EMPTY_GRAPH_MSG)
        _validate_undirected_edges(edges)

        n = max(node for edge in edges for node in edge) + 1
        x = [[BinaryVariable(f"x{i}_{t}") for t in range(n)] for i in range(n)]
        model = cls(label)

        for i in range(n):
            model.add_constraint(
                f"city_{i}_once",
                EQ(sum(x[i][t] for t in range(n)), 1),
                lagrange_multiplier=lagrange_multiplier,
            )
        for t in range(n):
            model.add_constraint(
                f"position_{t}_once",
                EQ(sum(x[i][t] for i in range(n)), 1),
                lagrange_multiplier=lagrange_multiplier,
            )

        dist_terms = []
        for k, (u, v) in enumerate(edges):
            w = distances[k]
            for t in range(n):
                dist_terms.extend({w * x[u][t] * x[v][(t + 1) % n], w * x[v][t] * x[u][(t + 1) % n]})

        if dist_terms:
            objective = sum(dist_terms)
            if not isinstance(objective, Number):
                model.set_objective(objective, sense=ObjectiveSense.MINIMIZE)
            else:
                raise ValueError(_EMPTY_GRAPH_MSG)
        else:
            raise ValueError(_EMPTY_GRAPH_MSG)

        return model

    @classmethod
    def random_travelling_salesman(
        cls,
        num_cities: int,
        edge_probability: float = 1.0,
        distance_range: tuple[float, float] = (1, 10),
        label: str = "Random Travelling Salesman",
        seed: int = 1,
        lagrange_multiplier: float = 100,
    ) -> Model:
        """Factory method to generate a travelling salesman model on a random graph.

        The distance of each edge is drawn uniformly at random from ``distance_range``. By default
        the graph is complete, so every pair of cities is connected.

        Note that a sparser graph is only guaranteed to be connected, not Hamiltonian, and that the
        objective charges nothing for travelling between two cities that are not connected by an
        edge, so the optimal tour of a sparse instance may use city pairs that have no edge.

        Args:
            num_cities (int): the number of cities. Must be greater than one.
            edge_probability (float, optional): the probability of connecting each pair of cities that is not part of the random spanning tree that keeps the graph connected. Defaults to 1.0, i.e. a complete graph.
            distance_range (tuple[float, float], optional): the range from which the distances are drawn uniformly at random. Defaults to (1, 10).
            label (str, optional): the model label. Defaults to "Random Travelling Salesman".
            seed (int, optional): the seed for the random number generator. Defaults to 1.
            lagrange_multiplier (float, optional): penalty scale for the tour validity constraints when converting to QUBO. Defaults to 100.

        Returns:
            Model: a model of the travelling salesman problem for a random graph with the given parameters.

        Raises:
            ValueError: if ``num_cities`` is smaller than two.
            ValueError: if ``edge_probability`` is outside ``[0, 1]``.
            ValueError: if ``distance_range`` is not a well-ordered ``(low, high)`` pair.
        """
        if num_cities < 2:  # ruff: ignore[magic-value-comparison]
            raise ValueError(f"num_cities must be greater than one, got {num_cities}.")
        if not 0 <= edge_probability <= 1:
            raise ValueError(f"edge_probability must be between 0 and 1, got {edge_probability}.")
        _validate_range(distance_range, "distance_range")

        generator = np.random.default_rng(seed)
        if edge_probability >= 1:
            edges = list(itertools.combinations(range(num_cities), 2))
        else:
            edges = _random_connected_edges(num_cities, edge_probability, generator)
        distances = [float(generator.uniform(low=distance_range[0], high=distance_range[1])) for _ in edges]
        return cls.travelling_salesman(
            edges=edges,
            distances=distances,
            label=label,
            lagrange_multiplier=lagrange_multiplier,
        )


class _Linearizer:
    """Degree-reduction helper that rewrites binary polynomials as quadratic expressions.

    Given a pseudo-Boolean term (i.e. a polynomial in ``BinaryVariable``'s obtained via
    :meth:`~qilisdk.core.expression.Expression.to_binary`), :meth:`reduce` iteratively replaces each monomial of degree greater
    than two with an auxiliary binary variable that represents the product of two of its factors. Let's say the pair
    ``a`` and ``b`` are two binary variables contributing in a non-linear term, we can add an auxiliary binary
    variable ``w`` to substitute the pair, and the correctness of the substitution is enforced by the **Rosenberg** penalty:

    .. math::

        P(a, b, w) = a \\cdot b - 2 \\cdot a \\cdot w - 2 \\cdot b \\cdot w + 3 \\cdot w,

    which is quadratic, non-negative for ``a``, ``b``, ``w`` binary, and equal to zero if and only
    if ``w = a * b``.

    Auxiliary variables are cached per (unordered) pair of factors so that the same product shared across several
    monomials — for example ``x*y*z`` and ``x*y*w`` both reusing ``x*y`` — introduces a single auxiliary and a single
    Rosenberg penalty. Variables participating in a monomial are sorted deterministically by label so generated
    auxiliary names are reproducible across runs.

    Example:
        .. code-block:: python

            from qilisdk.core.model import _Linearizer
            from qilisdk.core.variables import BinaryVariable

            x, y, z = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z")
            linearizer = _Linearizer()
            reduced = linearizer.reduce(x * y * z)
            # reduced has degree 2, auxiliary variables are registered on the linearizer
            penalties = linearizer.rosenberg_constraints()
    """

    _AUX_PREFIX = "_linearization_aux"

    def __init__(self) -> None:
        self._substitutions: dict[tuple[str, str], tuple[BaseVariable, BaseVariable, BinaryVariable]] = {}
        self._preferred_pairs: set[tuple[str, str]] = set()
        self._counter = 0

    @property
    def substitutions(self) -> dict[tuple[str, str], tuple[BaseVariable, BaseVariable, BinaryVariable]]:
        """Mapping from the ordered labels of a substituted pair ``(a_label, b_label)`` to the
        triple ``(a, b, aux)`` where ``aux`` is the binary variable that stands in for ``a * b``.

        Returns:
            dict: a dictionary of the currently registered pair-to-auxiliary substitutions.
        """
        return self._substitutions

    def reduce(self, term: Expression) -> Expression:
        """Rewrite ``term`` so that every monomial has degree at most two.

        The input is expected to be in binary-encoded form (i.e. the output of
        :meth:`~qilisdk.core.expression.Expression.to_binary`). Terms that are already quadratic are returned unchanged
        (up to a structural copy).

        Args:
            term (Expression): the polynomial expression to reduce.

        Returns:
            Expression: an expression whose monomials all have degree at most two, with new auxiliary
            binary variables standing in for higher-degree sub-products.
        """
        if not isinstance(term, Expression):
            return term

        term = term.expand()
        monomials = list(term.as_coefficients_dict().items())
        self._collect_preferred_pairs([monomial for monomial, _ in monomials])
        reduced = [self._reduce_monomial(monomial) for monomial, _ in monomials]
        # If nothing changed, return the original term to avoid unnecessary reconstruction
        if all(new is old for new, (old, _) in zip(reduced, monomials)):
            return term
        new_elements: list[Expression] = [Constant(term.get_constant())]
        new_elements.extend(Constant(coeff) * monomial for (_, coeff), monomial in zip(monomials, reduced))
        return Add.build(tuple(new_elements))

    def _collect_preferred_pairs(self, monomials: list[Expression]) -> None:
        """Mark variable pairs shared by two or more high-degree monomials as preferred.

        Because the canonical ordering of monomials in an :class:`~qilisdk.core.expression.Add` is
        deterministic but not insertion-based, this pre-pass ensures a shared pair (e.g. ``x*y`` in
        both ``x*y*z`` and ``x*y*w``) collapses to a single auxiliary regardless of which monomial is
        reduced first.
        """
        counts: dict[tuple[str, str], int] = {}
        for monomial in monomials:
            labels = sorted({base.label for base, _ in monomial.monomial_factors() if isinstance(base, BinaryVariable)})
            if len(labels) <= 2:  # ruff: ignore[magic-value-comparison]
                continue
            for pair in itertools.combinations(labels, 2):
                counts[pair] = counts.get(pair, 0) + 1
        self._preferred_pairs.update(pair for pair, count in counts.items() if count >= 2)  # ruff: ignore[magic-value-comparison]

    def rosenberg_constraints(self) -> list[tuple[str, Comparison]]:
        """Materialize the Rosenberg penalty constraints that pin each auxiliary to its product.

        One equality constraint ``P(a, b, w) = 0`` is returned per registered pair. Each penalty is
        already quadratic in binary variables and can be added to a QUBO model verbatim, i.e. with
        ``transform_to_qubo=False``.

        Returns:
            list[tuple[str, Comparison]]: pairs of ``(label, penalty_constraint)``.
        """
        out: list[tuple[str, Comparison]] = []
        for _, (a, b, w) in self._substitutions.items():
            penalty = a * b - 2 * a * w - 2 * b * w + 3 * w
            out.append((f"linearization_{w.label}", EQ(penalty, 0)))
        return out

    def _get_or_create_aux(self, a: BaseVariable, b: BaseVariable) -> BinaryVariable:
        a_sorted, b_sorted = sorted([a, b], key=lambda v: v.label)
        key = (a_sorted.label, b_sorted.label)
        if key not in self._substitutions:
            aux = BinaryVariable(f"{self._AUX_PREFIX}({self._counter})")
            self._counter += 1
            self._substitutions[key] = (a_sorted, b_sorted, aux)
        return self._substitutions[key][2]

    def _reduce_monomial(self, monomial: Expression) -> Expression:
        variables: list[BaseVariable] = []
        for base, power in monomial.monomial_factors():
            if isinstance(base, BinaryVariable):
                variables.extend([base] * power)
            elif isinstance(base, BaseVariable):
                raise ValueError(
                    f"_Linearizer only operates on binary-encoded terms but received variable {base}"
                    f" of domain {base.domain}. Call `to_binary()` before linearizing."
                )
            else:
                raise ValueError(f"_Linearizer does not support nested sub-term {base} inside a term.")

        if len(variables) <= 2:  # ruff: ignore[magic-value-comparison]
            return monomial

        variables.sort(key=lambda v: v.label)

        while len(variables) > 2:  # ruff: ignore[magic-value-comparison]
            a, b = self._pick_pair(variables)
            variables.remove(a)
            variables.remove(b)
            variables.insert(0, self._get_or_create_aux(a, b))

        result: Expression = Constant(1)
        for v in variables:
            result *= v
        return result

    def _pick_pair(self, variables: list[BaseVariable]) -> tuple[BaseVariable, BaseVariable]:
        """Select which pair of factors to collapse into an auxiliary next.

        Preference order:

        1. A pair that is already registered with an auxiliary, so the existing aux is reused and
           no new Rosenberg penalty is introduced. This maximizes aux sharing across monomials
           (e.g. ``x*y*z`` and ``x*y*w`` both end up using the same ``w_{xy}``).
        2. Otherwise, the lexicographically smallest pair, which keeps aux generation
           deterministic and independent of the monomial ordering in the source term.

        Returns:
            tuple[BaseVariable, BaseVariable]: the pair of factors to replace with an auxiliary.
        """
        for a, b in itertools.combinations(variables, 2):
            a_sorted, b_sorted = sorted([a, b], key=lambda v: v.label)
            if (a_sorted.label, b_sorted.label) in self._substitutions:
                return a, b
        for a, b in itertools.combinations(variables, 2):
            a_sorted, b_sorted = sorted([a, b], key=lambda v: v.label)
            if (a_sorted.label, b_sorted.label) in self._preferred_pairs:
                return a, b
        return variables[0], variables[1]


@yaml.register_class
class QUBO(Model):
    """
    Specialized ``Model`` constrained to Quadratic Unconstrained Binary Optimization form.

    Example:
        .. code-block:: python

            from qilisdk.core.model import QUBO
            from qilisdk.core.variables import BinaryVariable

            x0, x1 = BinaryVariable("x0"), BinaryVariable("x1")
            qubo = QUBO("Example")
            qubo.set_objective((x0 + x1) ** 2)
    """

    def __init__(self, label: str) -> None:
        """
        Args:
            label (str): QUBO model label.
        """
        super().__init__(label)
        self.continuous_vars: dict[str, Variable] = {}
        self.__qubo_objective: Objective | None = None
        self.__qubo_objective_needs_refresh: bool = True
        self._linearizer: _Linearizer | None = None

    def _reduce(self, term: Expression) -> Expression:
        """Reduce the degree of ``term`` if a :class:`_Linearizer` is attached.

        The reduction introduces auxiliary binary variables that stand in for products of existing factors. Those
        auxiliaries are registered on the linearizer, and the corresponding Rosenberg penalty constraints are
        added in :meth:`from_model` once all objective and constraint terms have been processed.

        Args:
            term (Expression): the term to potentially reduce.

        Returns:
            Expression: the (possibly degree-reduced) term.
        """
        if self._linearizer is None:
            return term
        return self._linearizer.reduce(term)

    @property
    def qubo_objective(self) -> Objective | None:
        """
        Returns:
            Objective | None: The QUBO objective (factoring in the constraints and objective of the model). If the objective and constraints are not defined in the model, this property returns None.
        """
        if not self.__qubo_objective_needs_refresh:
            return self.__qubo_objective
        self.__qubo_objective = None
        if self.objective is not None:
            # The objective is already binary (set_objective binarises it), so skip that conversion
            self._build_qubo_objective(
                self.objective.term, self.objective.label, self.objective.sense, already_binary=True
            )
        for constraint in self.constraints:
            if constraint.label in self.lagrange_multipliers:
                self._build_qubo_objective(
                    constraint.term.lhs * self.lagrange_multipliers[constraint.label]
                    - constraint.term.rhs * self.lagrange_multipliers[constraint.label]
                )
            else:
                self._build_qubo_objective(
                    constraint.term.lhs - constraint.term.rhs
                )  # I don't think this line can be reached.
        self.__qubo_objective_needs_refresh = False
        return self.__qubo_objective

    def __repr__(self) -> str:
        return self.label

    def _compute_lower_and_upper_limits(  # ruff: ignore[no-self-use]
        self,
        term: Expression,
    ) -> tuple[RealNumber, RealNumber, RealNumber]:
        """Computes the lower and upper bounds of a term.

        Args:
            term (Expression): The term to compute the lower and upper limits for.

        Returns:
            tuple[RealNumber, RealNumber, RealNumber]: The Constant terms, lower limit, upper limit in this order.

        Raises:
            ValueError: if the operation the term uses is not addition or multiplication.
        """

        const, coeffs = _real_coefficients(term)
        term_upper_limit: RealNumber = 0
        term_lower_limit: RealNumber = 0
        for coeff_value in coeffs.values():
            if coeff_value > 0:
                term_upper_limit += coeff_value
            elif coeff_value < 0:
                term_lower_limit += coeff_value

        return const, term_lower_limit, term_upper_limit

    def _check_valid_constraint(self, label: str, term: Expression, operation: ComparisonOperation) -> int | None:
        """Checks if a given constraint is valid. Assumes that the right hand side of the constraint is set to zero.

        Args:
            label (str): the label of the constraint.
            term (Expression): the left hand side of the constraint term.
            operation (ComparisonOperation): the comparison operation between the left and right hand sides.

        Raises:
            ValueError: if the constraint is never feasible given the variable ranges.

        Returns:
            int | None: the upper bound of the continuous slack variable needed for this given constraint.
                        None in case the constraint is always feasible.
        """
        ub = np.iinfo(np.int64).max if operation in {ComparisonOperation.GEQ, ComparisonOperation.GT} else 0
        lb = np.iinfo(np.int64).min if operation in {ComparisonOperation.LEQ, ComparisonOperation.LT} else 0

        const, term_lower_limit, term_upper_limit = self._compute_lower_and_upper_limits(term)

        if operation == ComparisonOperation.GT and term_upper_limit + const <= 0:
            raise ValueError(f"Constraint {label} is unsatisfiable.")
        if operation == ComparisonOperation.LT and term_lower_limit + const >= 0:
            raise ValueError(f"Constraint {label} is unsatisfiable.")

        upper_cut = min(term_upper_limit, ub - const)
        lower_cut = max(term_lower_limit, lb - const)

        if term_upper_limit <= upper_cut and term_lower_limit >= lower_cut:
            logger.warning(
                '[Model] constraint "{}" was not added to model "{}" because it is always feasible.',
                label,
                self.label,
            )
            return None

        ub_slack = int(upper_cut - lower_cut)

        if upper_cut < lower_cut:
            raise ValueError(f"Constraint {label} is unsatisfiable.")

        return ub_slack

    @staticmethod
    def _to_integer_constraint(
        label: str, h: Expression, operation: ComparisonOperation, max_slack_bits: int | None = None
    ) -> tuple[Expression, RealNumber, ComparisonOperation]:
        """Rescales the inequality ``h <= 0`` or ``h >= 0`` to an equivalent one with integer coefficients.

        The coefficients are scaled by their smallest common denominator, then divided by their greatest common
        divisor, rounding the constant so that the binary assignments satisfying the constraint are unchanged. With
        integer coefficients every feasible assignment has an integer slack value that zeroes its penalty. Multiplying
        the integer form by the returned step brings it back to the constraint's own units, so that a penalty built
        from it keeps the meaning of the constraint's Lagrange multiplier. Since the integer form only takes integer
        values, a strict inequality becomes the non-strict one a unit further in.

        The exact integer form is kept whenever its slack fits in ``max_slack_bits`` bits. Otherwise the constraint is
        scaled so that it does, truncated to its leading digit so that coefficients with few decimals stay exact, and
        the coefficients are rounded to the nearest integer. The constant is moved past the largest error this can
        make, so that every assignment satisfying the rounded constraint also satisfies the original one. A
        coefficient that tightens the constraint is never rounded to zero, but to one. If that leaves no assignment
        satisfying the rounded constraint, it is retried with ``_MAX_SLACK_BITS``. The scale is never below one, so
        integer coefficients are never rounded, even when their slack exceeds the budget. A constraint that is
        satisfied by every assignment, or by none even with ``_MAX_SLACK_BITS``, is returned unchanged.

        Args:
            label (str): the label of the constraint.
            h (Expression): the left hand side of the constraint, compared against zero.
            operation (ComparisonOperation): the comparison operation between ``h`` and zero.
            max_slack_bits (int | None, optional): the most slack bits the integer form may need, capped at
                ``_MAX_SLACK_BITS``. If None, ``_DEFAULT_SLACK_BITS``. Defaults to None.

        Returns:
            tuple[Expression, RealNumber, ComparisonOperation]: the rescaled left hand side, the step (the value in the
                constraint's units of one unit of the rescaled left hand side), and the operation comparing the
                rescaled left hand side against zero.
        """
        # h >= 0 and h > 0 are rescaled as -h <= 0 and -h < 0, and negated back at the end
        sign = 1 if operation in {ComparisonOperation.LEQ, ComparisonOperation.LT} else -1
        strict = operation in {ComparisonOperation.LT, ComparisonOperation.GT}
        const, coeffs = _real_coefficients(h)
        values = sign * np.array([const, *coeffs.values()], dtype=float)
        coeff_values = values[1:]
        highest = values[0] + coeff_values[coeff_values > 0].sum()
        span = float(np.abs(coeff_values).sum())
        if span == 0 or highest < 0 or (highest == 0 and not strict):
            # _check_valid_constraint decides these as they are: the constraint is constant, or never binds
            return h, 1, operation

        bits = min(_DEFAULT_SLACK_BITS if max_slack_bits is None else max_slack_bits, _MAX_SLACK_BITS)
        # The slack never exceeds the sum of the integer coefficients, so a sum within this fits in the budget
        budget = 2**bits - 1
        finest_scale = max(1, math.floor(2**_MAX_SLACK_BITS / span))
        exact_scale = min(
            math.lcm(*(Fraction(value).limit_denominator(finest_scale).denominator for value in coeff_values)),
            finest_scale,
        )
        # Rounding grows each coefficient by less than one, which the budget is reduced by
        limit = max(1.0, (budget - len(coeff_values)) / span)
        magnitude = 10 ** math.floor(math.log10(limit))
        rounded_scale = int(limit // magnitude) * magnitude

        for scale in (exact_scale, rounded_scale):
            scaled = values * scale
            nearest = np.round(scaled)
            # Relative to the largest value, so that only float64 noise counts as integer: tiny coefficients are not
            # taken for zero, nor large ones with a fractional part for integers. Capped at the integer form's range,
            # past which a relative tolerance would also accept genuine fractional parts
            tolerance = 1e-12 * min(np.abs(scaled).max(), 2**_MAX_SLACK_BITS)
            is_integer = np.abs(scaled - nearest) <= tolerance
            divisor = math.gcd(*(int(value) for value in nearest[1:]))
            fits = scale == 1 or np.abs(nearest[1:]).sum() <= budget * divisor
            if is_integer[1:].all() and fits:
                break

        # A positive coefficient rounded to zero would raise the bound below for every assignment, which can exclude
        # its variable entirely, such as 1e-4 next to 1. Rounded up to one instead, it only excludes assignments close
        # to the bound
        bumped = ~is_integer[1:] & (nearest[1:] == 0) & (scaled[1:] > 0)
        rounded = np.where(bumped, 1, nearest[1:])
        # Every monomial is a product of binary variables, so it is never negative: the rounded coefficients lower h by
        # at most the sum of the negative rounding errors. Raising the constant past it keeps every assignment
        # satisfying the rounded constraint feasible in the original one. Bumped coefficients were rounded up instead.
        errors = np.where(is_integer[1:] | bumped, 0, nearest[1:] - scaled[1:])
        bound = scaled[0] - errors[errors < 0].sum()
        if abs(bound - round(bound)) <= tolerance:
            bound = round(bound)
        # The integer form only takes integer values, so h < 0 becomes h + 1 <= 0
        int_const = math.floor(bound) + 1 if strict else math.ceil(bound)
        # Raising the bound past the rounding error can leave no assignment satisfying the rounded constraint although
        # the original has some, such as when -0.5 is rounded to 0 next to 100. These are retried with the most slack
        # bits, and kept as they are if even that is not enough, so that only an unsatisfiable constraint is reported
        excludes_all = int_const + rounded[rounded < 0].sum() > 0
        if excludes_all and bits < _MAX_SLACK_BITS:
            return QUBO._to_integer_constraint(label, h, operation, _MAX_SLACK_BITS)
        if excludes_all:
            return h, 1, operation
        if not is_integer[1:].all():
            logger.warning(
                '[Model] constraint "{}" cannot be kept exact within {} slack bits, so its coefficients are rounded and '
                "assignments close to its bound may be excluded. Raising max_slack_bits keeps more.",
                label,
                bits,
            )
        int_coeffs = {monomial: int(value) for monomial, value in zip(coeffs, rounded, strict=True) if value != 0}
        divisor = math.gcd(*int_coeffs.values()) or 1
        # Dividing the constant by the gcd leaves a fraction: round it up, which rounds the bound down
        int_const = -(-int_const // divisor)
        int_h = Add.build(
            (
                Constant(sign * int_const),
                *(sign * (coeff // divisor) * monomial for monomial, coeff in int_coeffs.items()),
            )
        )
        return int_h, divisor / scale, ComparisonOperation.LEQ if sign == 1 else ComparisonOperation.GEQ

    def _transform_constraint(
        self,
        label: str,
        term: Comparison,
        penalization: Literal["unbalanced", "slack"] = "slack",
        parameters: list[float] | None = None,
        max_slack_bits: int | None = None,
    ) -> Expression | None:
        """Transforms a constraint into QUBO format.

        Args:
            label (str): the constraint's label.
            term (Comparison): the constraint term.
            penalization (Literal[&quot;unbalanced&quot;, &quot;slack&quot;], optional): The penalization used to
                            handel inequality constraints. Defaults to "slack".
            parameters (list[float] | None, optional): the parameters used for the unbalanced penalization method.
                            Defaults to None.
            max_slack_bits (int | None, optional): the most slack bits an inequality with real-valued coefficients
                            may need before its coefficients are rounded to fit. If None, 12. Defaults to None.

        Raises:
            ValueError: if a penalization method is provided that is not (&quot;unbalanced&quot;, &quot;slack&quot;)
            ValueError: if unbalanced penalization method is used and not enough parameters are provided.

        Returns:
            Expression | None: A transformed term that is in QUBO format.
                        None if the constraint is always feasible.
        """

        lower_penalization = penalization.lower()

        if lower_penalization not in {"unbalanced", "slack"}:
            raise ValueError('Only penalization of type "unbalanced" or "slack" is supported.')

        if parameters is None:
            parameters = []

        if term.operation is ComparisonOperation.EQ:
            h = term.lhs - term.rhs
            ub_slack = self._check_valid_constraint(label, h, term.operation)
            if ub_slack is None:
                return None
            return h**2

        if term.operation in {
            ComparisonOperation.GEQ,
            ComparisonOperation.GT,
        }:
            # assuming the operation is h >= 0 or h > 0
            h = term.lhs - term.rhs
            if lower_penalization == "unbalanced":
                if len(parameters) < 2:  # ruff: ignore[magic-value-comparison]
                    raise ValueError("using unbalanced penalization requires at least 2 parameters.")
                return -parameters[0] * h + parameters[1] * (h**2)

            if lower_penalization == "slack":
                h, step, operation = self._to_integer_constraint(label, h, term.operation, max_slack_bits)
                ub_slack = self._check_valid_constraint(label, h, operation)

                if ub_slack is None:
                    return None
                if ub_slack == 0:
                    return step**2 * h**2

                slack = Variable(
                    f"{label}_slack", domain=Domain.POSITIVE_INTEGER, bounds=(0, ub_slack), encoding=Bitwise
                )
                self._check_encodable_bounds(slack)
                slack_terms = slack.to_binary()
                out = h - slack_terms
                return step**2 * out**2

        if term.operation in {
            ComparisonOperation.LEQ,
            ComparisonOperation.LT,
        }:
            if lower_penalization == "unbalanced":
                # assuming the operation is -> 0 < h  or 0 <= h
                h = term.rhs - term.lhs
                if len(parameters) < 2:  # ruff: ignore[magic-value-comparison]
                    raise ValueError("using unbalanced penalization requires at least 2 parameters.")
                return -parameters[0] * h + parameters[1] * (h**2)
            if lower_penalization == "slack":
                # assuming the operation is h <= 0 or h < 0
                h, step, operation = self._to_integer_constraint(
                    label, term.lhs - term.rhs, term.operation, max_slack_bits
                )
                ub_slack = self._check_valid_constraint(label, h, operation)

                if ub_slack is None:
                    return None
                if ub_slack == 0:
                    return step**2 * h**2

                slack = Variable(
                    f"{label}_slack", domain=Domain.POSITIVE_INTEGER, bounds=(0, ub_slack), encoding=Bitwise
                )
                self._check_encodable_bounds(slack)

                slack_terms = slack.to_binary()
                out = h + slack_terms
                return step**2 * out**2
        return None

    def add_constraint(
        self,
        label: str,
        term: Comparison,
        lagrange_multiplier: float = 100,
        penalization: Literal["unbalanced", "slack"] = "slack",
        parameters: list[float] | None = None,
        transform_to_qubo: bool = True,
        linearize: bool = True,
        max_slack_bits: int | None = None,
    ) -> None:
        """Adds a constraint to the QUBO model.

        Args:
            label (str): the constraint label.
            term (Comparison): the constraint's comparison term.
            lagrange_multiplier (float, optional): the lagrange multiplier used to scale this constraint.
                                                    Defaults to 100.
            penalization (Literal[&quot;unbalanced&quot;, &quot;slack&quot;], optional): the penalization used to
                            handel inequality constraints. Defaults to "slack".
            parameters (list[float] | None, optional): the parameters used for the unbalanced penalization method.
                            Defaults to None.
            transform_to_qubo (bool, optional): Automatically transform a given constraint to QUBO format.
                                                Defaults to True.
            linearize (bool, optional): linearize the constraints if they are above degree 2.
            max_slack_bits (int | None, optional): the most slack bits an inequality with real-valued coefficients
                            may need before its coefficients are rounded to fit. If None, 12. Defaults to None.

        Raises:
            ValueError: if constraint label already exists in the model.
            ValueError: if max_slack_bits is not positive.
            ValueError: if a penalization method is provided that is not (&quot;unbalanced&quot;, &quot;slack&quot;)
            ValueError: if unbalanced penalization method is used and not enough parameters are provided.
            ValueError: if the degree of the provided term is larger than 2.
            ValueError: if the constraint term contains variables that are not from the binary, positive integer,
                integer or real domains.
        """

        if label in self._constraints:
            raise ValueError((f'Constraint "{label}" already exists:\n \t\t{self._constraints[label]}'))
        if max_slack_bits is not None and max_slack_bits < 1:
            raise ValueError(f"max_slack_bits must be positive, but {max_slack_bits} was given.")

        # Adding a constraint changes the QUBO objective, so we need a refresh
        self.__qubo_objective_needs_refresh = True

        lower_penalization = penalization.lower()

        if lower_penalization not in {"unbalanced", "slack"}:
            raise ValueError(
                'Only penalization of type "unbalanced" or "slack" is supported for inequality constraints.'
            )

        if parameters is None:
            parameters = [1, 1] if lower_penalization == "unbalanced" else []

        if term.operation in {ComparisonOperation.GEQ, ComparisonOperation.GT}:
            c = Comparison(lhs=(term.lhs - term.rhs), rhs=0, operation=term.operation)
        elif term.operation in {ComparisonOperation.LEQ, ComparisonOperation.LT}:
            c = Comparison(lhs=0, rhs=(term.rhs - term.lhs), operation=term.operation)
        else:
            c = copy.copy(term)

        if linearize and self._linearizer is None:
            self._linearizer = _Linearizer()

        if self._linearizer is None and c.degree > 2:  # ruff: ignore[magic-value-comparison]
            raise ValueError(
                f"QUBO constraints can not contain terms of order 2 or higher but received terms with degree {c.degree}. Set linearize=True to allow linearization."
            )

        self._check_variables(c, lagrange_multiplier=lagrange_multiplier)

        if transform_to_qubo:
            c = c.to_binary()
            if self._linearizer:
                c = Comparison(
                    lhs=self._linearizer.reduce(c.lhs),
                    rhs=self._linearizer.reduce(c.rhs),
                    operation=c.operation,
                )
            transformed_c = self._transform_constraint(
                label,
                c,
                penalization=penalization,
                parameters=parameters,
                max_slack_bits=max_slack_bits,
            )
            if transformed_c is None:
                return
            transformed_c = self._reduce(transformed_c)
            if lower_penalization == "unbalanced" and lagrange_multiplier != 1:
                self.lagrange_multipliers[label] = 1
                logger.warning(
                    "[Model] add_constraint() in QUBO model:"
                    + f' The Lagrange Multiplier for the constraint "{label}" in the QUBO model ({self.label})'
                    + " has been set to 1 because the constraint uses unbalanced"
                    + " penalization method."
                    + ' To customize the penalization coefficient, please use the "parameters" field.',
                )
            else:
                self.lagrange_multipliers[label] = lagrange_multiplier
            self._constraints[label] = Constraint(label, term=Comparison(transformed_c, 0, ComparisonOperation.EQ))

        else:
            self.lagrange_multipliers[label] = lagrange_multiplier
            self._constraints[label] = Constraint(label, term=c)

    def set_objective(
        self, term: Expression, label: str = "obj", sense: ObjectiveSense = ObjectiveSense.MINIMIZE
    ) -> None:
        """Set the QUBO objective.

        If a :class:`_Linearizer` has been attached to this QUBO instance (via :meth:`from_model`
        with ``linearize=True``), the binary-encoded objective is additionally rewritten so that
        every monomial has degree at most two. Auxiliary variables introduced by the rewrite are
        registered on the linearizer.

        Args:
            term (Expression): The objective's term.
            label (str, optional): the objective's label. Defaults to "obj".
            sense (ObjectiveSense, optional): The optimization sense of the model's objective.
                                                Defaults to ObjectiveSense.MINIMIZE.

        Raises:
            ValueError: if the degree of the provided term is larger than 2.

        """

        self._check_variables(term)

        if self._linearizer is None and term.degree > 2:  # ruff: ignore[magic-value-comparison]
            raise ValueError(
                f"QUBO objective can not contain terms of order higher than 2 but received terms with degree {term.degree}. Set linearize=True to enable linearization."
            )

        term = term.to_binary()
        term = self._reduce(term)
        self._objective = Objective(label=label, term=term, sense=sense)
        self.__qubo_objective_needs_refresh = True

    def set_lagrange_multiplier(self, constraint_label: str, lagrange_multiplier: float) -> None:
        super().set_lagrange_multiplier(constraint_label, lagrange_multiplier)
        self.__qubo_objective_needs_refresh = True

    @staticmethod
    def _check_encodable_bounds(var: Variable) -> None:
        """Check that ``var`` expands into few enough binary variables to be encodable.

        Encodings differ wildly in how many binary variables a given range of values needs, so the
        size of the variable's actual encoding is what gets checked. A variable that is left
        unbounded defaults to the full range of its domain, which needs more binary variables than
        the limit allows under every encoding, and so is rejected here too.

        Args:
            var (Variable): the variable to check.

        Raises:
            ValueError: if the variable's encoding would expand into more than ``_MAX_BINARY_VARS``
                binary variables.
        """
        span = float(var.upper_bound) - float(var.lower_bound)
        if var.domain is Domain.REAL:
            span /= var.precision
        num_binary = var.num_binary_equivalent() if np.isfinite(span) else np.inf
        if num_binary > _MAX_BINARY_VARS:
            hint = "" if var.encoding is Bitwise else ", or use a more compact encoding such as Bitwise"
            raise ValueError(
                f"Variable {var} expands into too many binary variables ({num_binary:.3g}) under the"
                f" {var.encoding.name} encoding, the maximum supported being {_MAX_BINARY_VARS}."
                f" Set tighter bounds on the variable (or a coarser precision for real variables){hint}."
            )

    def _check_variables(self, term: Expression | Comparison, lagrange_multiplier: RealNumber = 100) -> None:
        """checks if the variables in the provided term are valid to be used in a QUBO model. Moreover, we add all the
        encoding constraint for supported continuous variables.

        Args:
            term (Expression): the term to be checked.

        Raises:
            ValueError: if the constraint term contains a spin that is not a ``SpinVariable``.
            ValueError: if the constraint term contains a variable whose encoding expands into too many binary
                variables.
        """
        for v in term.variables():
            if v.domain is Domain.SPIN and not isinstance(v, SpinVariable):
                raise ValueError(
                    f"Variable {v} has domain {v.domain.value} but is not a SpinVariable, so it has no exact binary encoding."
                )
            if isinstance(v, Variable):
                self._check_encodable_bounds(v)
            if isinstance(v, Variable) and v.domain is not Domain.BINARY and v.label not in self.continuous_vars:
                self.continuous_vars[v.label] = v
                encoding_constraint = v.encoding_constraint()
                if encoding_constraint is not None:
                    enc_label = f"{v.label}_encoding_constraint"
                    self.add_constraint(
                        label=enc_label, term=encoding_constraint, lagrange_multiplier=lagrange_multiplier
                    )

    def _build_qubo_objective(
        self,
        term: Expression,
        label: str | None = None,
        sense: ObjectiveSense = ObjectiveSense.MINIMIZE,
        already_binary: bool = False,
    ) -> None:
        """updates the internal qubo objective term.

        Args:
            term (Expression): A term to be added to the qubo objective.
            label (str | None, optional): the label of the objective (if None then the current label is maintained).
                                            Defaults to None.
            sense (ObjectiveSense, optional): The optimization sense of the model's objective.
                                                Defaults to ObjectiveSense.MINIMIZE.
            already_binary (bool, optional): set when ``term`` is already in binary form (e.g. the
                                                QUBO objective, which is binarised in set_objective),
                                                to skip the costly ``to_binary`` rebuild.
                                                Defaults to False.
        """
        term = copy.copy(term) if already_binary else copy.copy(term.to_binary())
        if self.__qubo_objective is None:
            self.__qubo_objective = Objective(
                label=label if label is not None else "obj",
                term=-term if sense == ObjectiveSense.MAXIMIZE else term,
                sense=ObjectiveSense.MINIMIZE,
            )
        else:
            self.__qubo_objective = Objective(
                label=label if label is not None else self.__qubo_objective.label,
                term=(
                    copy.copy(self.__qubo_objective.term) - term
                    if sense == ObjectiveSense.MAXIMIZE
                    else copy.copy(self.__qubo_objective.term) + term
                ),
                sense=ObjectiveSense.MINIMIZE,
            )

    def evaluate(self, sample: Mapping[BaseVariable, RealNumber | list[int]]) -> dict[str, Number]:
        """Evaluates the objective and the constraints of the model given a set of values for the variables.

        Args:
            sample (Mapping[BaseVariable, RealNumber  |  list[int]]): The dictionary maps the variable to the value to be
                                                                used during the evaluation. In case the variable is
                                                                continuous (Not Binary or Spin) then the value could
                                                                either be a number or a list of binary bits that
                                                                correspond to the encoding of the variable.
                                                                Note: All the model's variables must be provided for
                                                                the model to be evaluated.

        Returns:
            dict[str, float]: a dictionary that maps the name of the objective/constraint to it's evaluated value.
                            Note: For constraints, the value is equal to the value of the evaluated constraint term
                            multiplied by the lagrange multiplier of that constraint.
        """
        results = {}

        results[self.objective.label] = self.objective.term.evaluate(sample)
        results[self.objective.label] *= -1 if self.objective.sense is ObjectiveSense.MAXIMIZE else 1

        for c in self.constraints:
            results[c.label] = c.term.lhs.evaluate(sample) - c.term.rhs.evaluate(sample)
            results[c.label] *= self.lagrange_multipliers[c.label]
        return results

    @classmethod
    def from_model(
        cls,
        model: Model,
        lagrange_multiplier_dict: dict[str, float] | None = None,
        penalization: Literal["unbalanced", "slack"] = "slack",
        parameters: list[float] | None = None,
        linearize: bool = True,
        linearization_lagrange_multiplier: float = 100,
        max_slack_bits: int | None = None,
    ) -> QUBO:
        """A class method that constructs a QUBO model from a regular model if possible.

        When ``linearize`` is ``True`` (default), any pseudo-Boolean monomial of degree greater
        than two that appears in the objective or in a transformed constraint penalty is rewritten
        using auxiliary binary variables via the **Rosenberg** penalty

        .. math::

            P(a, b, w) = a \\cdot b - 2 \\cdot a \\cdot w - 2 \\cdot b \\cdot w + 3 \\cdot w,

        so ``w`` is forced to equal the product ``a * b`` at the optimum. One such penalty is
        added as an equality QUBO constraint for every unique pair substitution. Setting
        ``linearize=False`` restores the previous behaviour, where a ``ValueError`` is raised if
        the model contains terms of degree three or higher.

        Args:
            model (Model): the model to be used to construct the QUBO model.
            lagrange_multiplier_dict (dict[str, float] | None, optional): A dictionary with lagrange multiplier values
                                    to scale the model's constraints. Defaults to None.
            penalization (Literal[&quot;unbalanced&quot;, &quot;slack&quot;], optional): the penalization used to
                            handel inequality constraints. Defaults to "slack".
            parameters (list[float] | None, optional): the parameters used for the unbalanced penalization method.
                            Defaults to None.
            linearize (bool, optional): Automatically reduce high-degree pseudo-Boolean monomials to
                            quadratic form by introducing auxiliary binary variables. Defaults to ``True``.
            linearization_lagrange_multiplier (float, optional): The Lagrange multiplier applied to
                            each Rosenberg penalty constraint added as part of the linearization.
                            Must be large enough to dominate any incentive to violate the
                            auxiliary equalities ``w = a * b``. Defaults to 100.
            max_slack_bits (int | None, optional): the most slack bits an inequality with real-valued coefficients
                            may need before its coefficients are rounded to fit. If None, 12. Defaults to None.

        Raises:
            ValueError: if max_slack_bits is not positive.

        Returns:
            QUBO: a QUBO model equivalent to the input model, with any high-degree terms rewritten
            via auxiliary binary variables when ``linearize`` is enabled.
        """
        if max_slack_bits is not None and max_slack_bits < 1:
            raise ValueError(f"max_slack_bits must be positive, but {max_slack_bits} was given.")
        instance = QUBO(label="QUBO_" + model.label)
        if linearize:
            instance._linearizer = _Linearizer()
        instance.set_objective(term=model.objective.term, label=model.objective.label, sense=model.objective.sense)
        for constraint in model.constraints:
            if lagrange_multiplier_dict is not None and constraint.label in lagrange_multiplier_dict:
                lagrange_multiplier = lagrange_multiplier_dict[constraint.label]

            else:
                lagrange_multiplier = 100

            instance.add_constraint(
                label=constraint.label,
                term=constraint.term,
                lagrange_multiplier=lagrange_multiplier,
                penalization=penalization,
                parameters=parameters,
                linearize=linearize,
                max_slack_bits=max_slack_bits,
            )
        if instance._linearizer is not None:
            for pen_label, pen_term in instance._linearizer.rosenberg_constraints():
                instance.add_constraint(
                    label=pen_label,
                    term=pen_term,
                    lagrange_multiplier=linearization_lagrange_multiplier,
                    transform_to_qubo=False,
                    linearize=linearize,
                )
        return instance

    def to_hamiltonian(self) -> Hamiltonian:
        """Construct an ising hamiltonian from the current QUBO model.

        Raises:
            ValueError: if the QUBO model is empty (doesn't have an objective nor constraints.)
            ValueError: if the QUBO model uses operations that are not addition or multiplications.

        Returns:
            Hamiltonian: An ising hamiltonian that represents the QUBO model.
        """
        from qilisdk.analog.hamiltonian import Hamiltonian, Z  # ruff: ignore[import-outside-top-level]

        spins: dict[BaseVariable, Hamiltonian] = {}
        obj = self.qubo_objective

        if obj is None:
            raise ValueError("Can't transform empty QUBO model to a Hamiltonian.")

        for i, v in enumerate(obj.variables()):
            spins[v] = (1 - Z(i)) / 2

        def _parse_term(expr: Expression) -> Number | Hamiltonian:
            if isinstance(expr, Constant):
                return expr.value
            if isinstance(expr, BaseVariable):
                return spins[expr]
            if isinstance(expr, Add):
                return Hamiltonian.sum(_parse_term(term) for term in expr.args)
            if isinstance(expr, Mul):
                mul_acc: Number | Hamiltonian = 1.0
                for factor in expr.args:
                    mul_acc *= _parse_term(factor)
                return mul_acc
            if isinstance(expr, Pow):
                base = _parse_term(expr.base)
                pow_acc: Number | Hamiltonian = 1.0
                for _ in range(int(expr.exp.value)):  # ty:ignore[missing-attribute]
                    pow_acc *= base
                return pow_acc
            raise ValueError(f"expression {expr} is not supported when building a Hamiltonian")

        result = _parse_term(obj.term.expand())
        ham = result if isinstance(result, Hamiltonian) else Hamiltonian() + result

        return ham

    def to_qubo(
        self,
        lagrange_multiplier_dict: dict[str, float] | None = None,
        penalization: Literal["unbalanced", "slack"] = "slack",
        parameters: list[float] | None = None,
        linearize: bool = True,
        linearization_lagrange_multiplier: float = 100,
        max_slack_bits: int | None = None,
    ) -> QUBO:
        """Return a copy of this QUBO model.

        QUBO models are already in quadratic form, so the conversion arguments are accepted for
        signature compatibility with :meth:`Model.to_qubo` but have no effect. A warning is
        emitted noting that no conversion was performed.
        """
        logger.warning(
            "[Model] Running `to_qubo()` on the model {} that is already in QUBO format.",
            self.label,
        )
        return copy.copy(self)

    def __copy__(self) -> QUBO:
        out = QUBO(label=self.label)
        obj = copy.copy(self.objective)
        out.set_objective(term=obj.term, label=obj.label, sense=obj.sense)

        for label, constraint in self._constraints.items():
            out._constraints[copy.copy(label)] = Constraint(
                label=copy.copy(constraint.label), term=copy.copy(constraint.term)
            )

        out._lagrange_multipliers = copy.copy(self._lagrange_multipliers)

        out.continuous_vars = copy.copy(self.continuous_vars)
        out._linearizer = copy.copy(self._linearizer)

        for label, constraint in self._encoding_constraints.items():
            out._encoding_constraints[copy.copy(label)] = Constraint(
                label=copy.copy(constraint.label), term=copy.copy(constraint.term)
            )

        return out
