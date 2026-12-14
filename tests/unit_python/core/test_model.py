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


import copy
import math
import operator
import re
from fractions import Fraction
from unittest.mock import MagicMock

import numpy as np
import pytest

import qilisdk.core.model as model_module
from qilisdk.analog.hamiltonian import Z
from qilisdk.core.comparison import EQ, GEQ, GT, LEQ, LT, NEQ, Comparison, ComparisonOperation
from qilisdk.core.expression import Constant, Expression, Sin
from qilisdk.core.model import (
    QUBO,
    Constraint,
    Model,
    Objective,
    ObjectiveSense,
    SlackCounter,
    _Linearizer,
    _validate_undirected_edges,
)
from qilisdk.core.variables import (
    BinaryVariable,
    Bitwise,
    Domain,
    DomainWall,
    OneHot,
    Parameter,
    SpinVariable,
    Variable,
)
from qilisdk.utils.classical_solvers import BruteForceSolver


# ---------- SlackCounter ----------
def test_slackcounter_singleton_and_increment():
    c1 = SlackCounter()
    c2 = SlackCounter()
    assert c1 is c2
    # reset counter for test
    c1.reset_counter()
    assert c1.next() == 0
    assert c2.next() == 1
    c1.reset_counter()
    assert c1.next() == 0


# ---------- Constraint ----------
def test_constraint_init_and_repr():
    var = Variable("x", Domain.BINARY)
    ct = Comparison(lhs=var, rhs=0, operation=ComparisonOperation.GEQ)
    cons = Constraint(label="c1", term=ct)
    assert cons.label == "c1"
    assert cons.term is ct
    assert "c1" in repr(cons)
    assert hash(cons.lhs) == hash(ct.lhs)
    assert hash(cons.rhs) == hash(ct.rhs)
    assert cons.degree == max(ct.lhs.degree, ct.rhs.degree)
    # errors
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        Constraint(label="bad", term=Constant(0))


def test_constraint_variables():
    var = Variable("x", Domain.INTEGER)
    ct = Comparison(lhs=var + 1, rhs=2, operation=ComparisonOperation.EQ)
    cons = Constraint(label="c1", term=ct)
    var_list = cons.variables()
    assert len(var_list) == 1
    assert var in var_list

    var2 = Variable("x2", Domain.INTEGER)
    ct = Comparison(lhs=var + var2, rhs=2 - var, operation=ComparisonOperation.EQ)
    cons2 = Constraint(label="c1", term=ct)
    var_list = cons2.variables()
    assert len(var_list) == 2


def test_constraint_copy():
    var = Variable("x", Domain.INTEGER)
    ct = Comparison(lhs=var + 1, rhs=2, operation=ComparisonOperation.EQ)
    cons = Constraint(label="c1", term=ct)
    cons2 = copy.copy(cons)

    assert hash(cons2.lhs) == hash(cons.lhs)
    assert cons2.term.operation == cons.term.operation
    assert hash(cons2.rhs) == hash(cons.rhs)
    assert cons2.label == cons.label


# ---------- Objective ----------
def test_objective_init_and_copy_and_errors():
    var = Variable("b", Domain.BINARY)
    t = var
    obj = Objective(label="o1", term=t, sense=ObjectiveSense.MAXIMIZE)
    obj2 = Objective(label="o2", term=var, sense=ObjectiveSense.MAXIMIZE)
    assert obj.label == "o1"
    assert hash(obj.term) == hash(t)
    assert obj.sense == ObjectiveSense.MAXIMIZE
    assert obj2.label == "o2"
    assert hash(obj2.term) == hash(t)
    assert obj2.sense == ObjectiveSense.MAXIMIZE
    assert "o1" in str(obj)
    assert f"{t}" in str(obj)
    assert "o2" in repr(obj2)
    assert f"{t}" in repr(obj2)
    # copy
    obj3 = copy.copy(obj)
    assert obj3.label == obj.label
    assert hash(obj3.term) == hash(obj.term)
    assert obj3.sense == obj.sense
    # errors
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        Objective(label="bad", term="not-an-expression", sense=ObjectiveSense.MINIMIZE)
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        Objective(label="bad", term=t, sense="wrong")


def test_objective_variables():
    var = Variable("x", Domain.INTEGER)
    t = var + 1
    obj = Objective(label="o1", term=t)
    var_list = obj.variables()
    assert len(var_list) == 1
    assert var in var_list

    var2 = Variable("x2", Domain.INTEGER)
    t = var + var2 + var
    obj2 = Objective(label="o2", term=t)
    var_list = obj2.variables()
    assert len(var_list) == 2


# ---------- Model ----------
@pytest.fixture
def simple_model():
    return Model(label="m1")


def test_model_add_duplicate_constraint(simple_model):
    m = simple_model
    var = Variable("x", Domain.BINARY)
    ct = Comparison(lhs=var, rhs=0, operation=ComparisonOperation.EQ)
    m.add_constraint("c", ct)
    assert len(m.encoding_constraints) == 0
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        m.add_constraint("c", ct)


def test_model_lagrange_multipliers(simple_model):
    m = simple_model
    var = Variable("x", Domain.BINARY)
    ct = Comparison(lhs=var, rhs=0, operation=ComparisonOperation.EQ)
    m.add_constraint("c", ct, lagrange_multiplier=10)
    assert m.lagrange_multipliers["c"] == 10
    m.set_lagrange_multiplier("c", 20)
    assert m.lagrange_multipliers["c"] == 20
    with pytest.raises(ValueError, match=r'constraint "c2" not in model.'):
        m.set_lagrange_multiplier("c2", 20)


def test_model_set_objective_and_repr(simple_model):
    m = simple_model
    var = Variable("y", Domain.BINARY)
    t = var
    m.set_objective(term=t, label="obj1", sense=ObjectiveSense.MINIMIZE)
    assert m.objective.label == "obj1"
    assert m.objective.term == t
    s = str(m)
    assert "Model name: m1" in s
    assert "objective (obj1)" in s
    assert "subject to the constraint" not in s

    var2 = Variable("x2", Domain.INTEGER)
    ct = Comparison(lhs=var + var2, rhs=2 - var, operation=ComparisonOperation.EQ)
    cons1 = Constraint(label="cons1", term=ct)

    m.add_constraint("cons1", ct)
    s = str(m)
    assert "subject to the constraint" in s
    assert str(cons1) in s
    assert m.label == repr(m)


def test_model_variables(simple_model):
    m = simple_model
    var = Variable("x", Domain.INTEGER)
    t = var + 1

    var2 = Variable("x2", Domain.INTEGER)
    ct = Comparison(lhs=var + var2, rhs=2 - var, operation=ComparisonOperation.EQ)

    m.set_objective(t)
    assert len(m.variables()) == 1
    m.add_constraint("cons1", ct)
    assert len(m.variables()) == 2


def test_model_copy(simple_model):
    m = simple_model
    var = Variable("x", Domain.INTEGER)
    t = var + 1

    var2 = Variable("x2", Domain.INTEGER)
    ct = Comparison(lhs=var + var2, rhs=2 - var, operation=ComparisonOperation.EQ)

    m.set_objective(t)
    m.add_constraint("cons1", ct)

    m2 = copy.copy(m)
    assert m2.label == m.label
    assert hash(m2.objective.term) == hash(m.objective.term)
    assert len(m2.constraints) == len(m.constraints)
    for i, c in enumerate(m.constraints):
        assert m2.constraints[i].label == c.label
        assert hash(m2.constraints[i].term.lhs) == hash(c.term.lhs)
        assert hash(m2.constraints[i].term.rhs) == hash(c.term.rhs)
        assert m2.constraints[i].term.operation == c.term.operation


def test_model_to_ham():
    m = Model("test")
    b = [BinaryVariable(f"b{i}") for i in range(3)]

    term = b[0] + 2 * b[1] + 3 * b[2]
    m.set_objective(term)
    assert m.to_qubo().to_hamiltonian() == (3 - Z(1) - 0.5 * Z(0) - 1.5 * Z(2))
    m.add_constraint("c", EQ(b[0], 0), lagrange_multiplier=10)
    assert m.to_qubo().to_hamiltonian() == (
        (1 - Z(0)) / 2 + 2 * (1 - Z(1)) / 2 + 3 * (1 - Z(2)) / 2 + 10 * ((1 - Z(0)) / 2) * ((1 - Z(0)) / 2)
    )


# ---------- Model constructors ----------


def test_model_knapsack_basic():
    m = Model.knapsack(values=[3, 2, 5], weights=[2, 1, 3], max_weight=4)
    assert m.label == "Knapsack"
    # one binary variable per item (b0..b2)
    assert len(m.variables()) == 3
    # objective maximises total value; a single weight inequality constraint
    assert m.objective.sense == ObjectiveSense.MAXIMIZE
    assert len(m.constraints) == 1
    assert m.constraints[0].label == "weight"


def test_model_knapsack_custom_label():
    m = Model.knapsack(values=[1, 2], weights=[1, 1], max_weight=1, label="MyKnapsack")
    assert m.label == "MyKnapsack"


def test_model_knapsack_mismatched_lengths():
    with pytest.raises(ValueError, match=r"number of weights must be equal"):
        Model.knapsack(values=[1, 2, 3], weights=[1, 2], max_weight=5)


def test_model_knapsack_brute_force_solution():
    # items: value=5 weight=3, value=4 weight=2; max_weight=3
    # optimal: b0=1 only (value=5, weight=3); taking both violates constraint (weight=5>3)
    m = Model.knapsack(values=[5, 4], weights=[3, 2], max_weight=3)
    result = BruteForceSolver().solve(m)
    by_label = {v.label: v for v in m.variables()}
    b0, b1 = by_label["b0"], by_label["b1"]
    assert 3 * result.sample[b0] + 2 * result.sample[b1] <= 3
    assert result.sample[b0] == 1
    assert result.sample[b1] == 0


def test_model_random_ising_structure():
    m = Model.random_ising(num_variables=3)
    assert m.label == "Random Ising"
    assert len(m.variables()) == 3
    assert len(m.constraints) == 0


def test_model_random_ising_custom_label_and_seed():
    m1 = Model.random_ising(num_variables=4, seed=42, label="RandIsing")
    m2 = Model.random_ising(num_variables=4, seed=42)
    assert m1.label == "RandIsing"
    # Same seed produces identical objective terms
    assert hash(m1.objective.term) == hash(m2.objective.term)


def test_model_random_ising_different_seeds_differ():
    m1 = Model.random_ising(num_variables=4, seed=1)
    m2 = Model.random_ising(num_variables=4, seed=2)
    assert hash(m1.objective.term) != hash(m2.objective.term)


def test_model_random_ising_is_fully_connected_by_default():
    # 5 fields + one coupling per pair of nodes.
    m = Model.random_ising(num_variables=5)
    assert len(m.objective.term.as_coefficients_dict()) == 5 + 10


def test_model_random_ising_sparse():
    # With no extra edges the couplings are those of a spanning tree, i.e. num_variables - 1.
    m = Model.random_ising(num_variables=5, edge_probability=0.0)
    assert len(m.variables()) == 5
    assert len(m.objective.term.as_coefficients_dict()) == 5 + 4


def test_model_random_ising_single_variable():
    m = Model.random_ising(num_variables=1)
    assert len(m.variables()) == 1
    assert len(m.objective.term.as_coefficients_dict()) == 1


def test_model_factoring_basic():
    m = Model.factoring(6)
    assert m.label == "Factoring"
    # constraint-satisfaction problem: a single equality constraint, no objective
    assert len(m.constraints) == 1
    assert m.constraints[0].label == "factoring"
    # brute-force should find factors (6 = 2*3) with the constraint satisfied (penalty 0)
    result = BruteForceSolver().solve(m)
    assert result.results["factoring"] == 0


def test_model_factoring_custom_label():
    m = Model.factoring(4, label="Factor4")
    assert m.label == "Factor4"


def test_model_max_cut_basic():
    # Triangle graph: 3 nodes, 3 edges
    m = Model.max_cut(edges=[(0, 1), (1, 2), (0, 2)])
    assert m.label == "Max-Cut"
    assert m.objective.sense == ObjectiveSense.MAXIMIZE
    assert len(m.variables()) == 3
    assert len(m.constraints) == 0


def test_model_max_cut_custom_label_and_weights():
    m = Model.max_cut(edges=[(0, 1), (1, 2)], weights=[2.0, 3.0], label="WMax-Cut")
    assert m.label == "WMax-Cut"
    assert len(m.variables()) == 3


def test_model_max_cut_mismatched_weights():
    with pytest.raises(ValueError, match=r"number of weights must be equal"):
        Model.max_cut(edges=[(0, 1), (1, 2)], weights=[1.0])


def test_validate_undirected_edges_accepts_simple_graph():
    # A simple undirected graph with no self-loops or duplicates should not raise.
    _validate_undirected_edges([(0, 1), (1, 2), (0, 2)])


def test_validate_undirected_edges_rejects_self_loop():
    with pytest.raises(ValueError, match=r"Self-loop"):
        _validate_undirected_edges([(0, 1), (2, 2)])


def test_validate_undirected_edges_rejects_exact_duplicate():
    with pytest.raises(ValueError, match=r"Duplicate edge"):
        _validate_undirected_edges([(0, 1), (0, 1)])


def test_validate_undirected_edges_rejects_reversed_duplicate():
    # (1, 0) is the same undirected edge as (0, 1).
    with pytest.raises(ValueError, match=r"Duplicate edge"):
        _validate_undirected_edges([(0, 1), (1, 0)])


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (Model.max_cut, {}),
        (Model.graph_coloring, {"num_colors": 2}),
        (Model.travelling_salesman, {"distances": [1.0, 1.0]}),
    ],
)
def test_graph_factories_reject_reversed_duplicate_edge(factory, kwargs):
    with pytest.raises(ValueError, match=r"Duplicate edge"):
        factory(edges=[(0, 1), (1, 0)], **kwargs)


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (Model.max_cut, {}),
        (Model.graph_coloring, {"num_colors": 2}),
        (Model.travelling_salesman, {"distances": [1.0, 1.0]}),
    ],
)
def test_graph_factories_reject_self_loop(factory, kwargs):
    with pytest.raises(ValueError, match=r"Self-loop"):
        factory(edges=[(0, 1), (1, 1)], **kwargs)


def test_model_max_cut_brute_force_solution():
    # Path graph 0-1-2: max cut = 2 (put nodes 0,2 on one side, node 1 on the other).
    # evaluate() negates MAXIMIZE objectives, so brute_force returns the negated value (-2).
    m = Model.max_cut(edges=[(0, 1), (1, 2)])
    result = BruteForceSolver().solve(m)
    obj_val = result.objective
    assert obj_val == -2


def test_model_graph_coloring_basic():
    # Triangle graph needs 3 colors
    m = Model.graph_coloring(edges=[(0, 1), (1, 2), (0, 2)], num_colors=3)
    assert m.label == "Graph Coloring"
    # one "exactly one color" equality constraint per vertex
    assert len(m.constraints) == 3
    assert len(m.variables()) == 9  # 3 nodes * 3 colors
    # objective minimises same-color edge conflicts
    assert m.objective.sense == ObjectiveSense.MINIMIZE


def test_model_graph_coloring_custom_label():
    m = Model.graph_coloring(edges=[(0, 1)], num_colors=2, label="MyColoring")
    assert m.label == "MyColoring"


def test_model_graph_coloring_one_color_constraints():
    # One equality constraint per vertex enforcing exactly one color
    m = Model.graph_coloring(edges=[(0, 1)], num_colors=2)
    labels = {c.label for c in m.constraints}
    assert labels == {"vertex_0_one_color", "vertex_1_one_color"}


def test_model_graph_coloring_brute_force_solution():
    # The triangle is 3-colorable, so the optimal conflict objective is 0.
    m = Model.graph_coloring(edges=[(0, 1), (1, 2), (0, 2)], num_colors=3)
    result = BruteForceSolver().solve(m)
    assert result.objective == 0
    # every vertex receives exactly one color
    by_label = {v.label: v for v in m.variables()}
    for v in range(3):
        assert sum(result.sample[by_label[f"x{v}_{k}"]] for k in range(3)) == 1


def test_model_travelling_salesman_basic():
    edges = [(0, 1), (0, 2), (1, 2)]
    distances = [1.0, 2.0, 3.0]
    m = Model.travelling_salesman(edges, distances)
    assert m.label == "Travelling Salesman"
    # full n*n assignment for 3 cities: 9 variables
    assert len(m.variables()) == 9
    # n city-uniqueness + n position-uniqueness equality constraints
    assert len(m.constraints) == 6
    assert m.objective.sense == ObjectiveSense.MINIMIZE


def test_model_travelling_salesman_custom_label():
    edges = [(0, 1)]
    distances = [1.0]
    m = Model.travelling_salesman(edges, distances, label="TSP")
    assert m.label == "TSP"


def test_model_travelling_salesman_mismatched_lengths():
    with pytest.raises(ValueError, match=r"edges and distances must have the same length"):
        Model.travelling_salesman([(0, 1), (1, 2)], [1.0])


def test_model_travelling_salesman_tour_constraints():
    # One equality constraint per city and per position enforcing a valid tour
    edges = [(0, 1), (0, 2), (1, 2)]
    distances = [1.0, 2.0, 3.0]
    m = Model.travelling_salesman(edges, distances)
    labels = {c.label for c in m.constraints}
    assert labels == {
        "city_0_once",
        "city_1_once",
        "city_2_once",
        "position_0_once",
        "position_1_once",
        "position_2_once",
    }


def test_model_travelling_salesman_evaluate_valid_tour():
    edges = [(0, 1), (0, 2), (1, 2)]
    distances = [1.0, 2.0, 3.0]
    m = Model.travelling_salesman(edges, distances)
    # Tour 0 → 1 → 2 → 0: place city i at position i.
    # distance = d(0,1) + d(1,2) + d(2,0) = 1 + 3 + 2 = 6, all constraints satisfied.
    vars_by_label = {v.label: v for v in m.variables()}
    sample = dict.fromkeys(m.variables(), 0)
    sample[vars_by_label["x0_0"]] = 1  # city 0 at position 0
    sample[vars_by_label["x1_1"]] = 1  # city 1 at position 1
    sample[vars_by_label["x2_2"]] = 1  # city 2 at position 2
    results = m.evaluate(sample)
    assert results[m.objective.label] == 6
    assert all(results[c.label] == 0 for c in m.constraints)


# ---------- Ising ----------


def test_model_ising_basic():
    m = Model.ising(edges=[(0, 1), (1, 2)])
    assert m.label == "Ising"
    assert m.objective.sense == ObjectiveSense.MINIMIZE
    assert len(m.variables()) == 3
    assert len(m.constraints) == 0


def test_model_ising_couplings_and_fields_evaluate():
    # H = 2*s0*s1 - 3*s1*s2 + 0.5*s0 - s2
    m = Model.ising(edges=[(0, 1), (1, 2)], couplings=[2.0, -3.0], fields=[0.5, 0.0, -1.0], label="MyIsing")
    assert m.label == "MyIsing"
    vars_by_label = {v.label: v for v in m.variables()}
    sample = {vars_by_label["s0"]: 1, vars_by_label["s1"]: 1, vars_by_label["s2"]: 1}
    assert m.evaluate(sample)[m.objective.label] == pytest.approx(2.0 - 3.0 + 0.5 - 1.0)
    sample = {vars_by_label["s0"]: -1, vars_by_label["s1"]: 1, vars_by_label["s2"]: -1}
    assert m.evaluate(sample)[m.objective.label] == pytest.approx(-2.0 + 3.0 - 0.5 + 1.0)


def test_model_ising_variables_are_spins():
    m = Model.ising(edges=[(0, 1), (1, 2)])
    assert all(isinstance(v, SpinVariable) for v in m.variables())
    # An antiferromagnetic chain of n spins reaches -(n - 1), which binary variables cannot express.
    assert BruteForceSolver().solve(m).objective == pytest.approx(-2.0)


def test_model_ising_fields_as_mapping_adds_isolated_nodes():
    m = Model.ising(edges=[(0, 1)], fields={2: 1.0})
    assert {v.label for v in m.variables()} == {"s0", "s1", "s2"}


def test_model_ising_mismatched_couplings():
    with pytest.raises(ValueError, match=r"number of couplings must be equal"):
        Model.ising(edges=[(0, 1), (1, 2)], couplings=[1.0])


def test_model_ising_mismatched_fields():
    with pytest.raises(ValueError, match=r"number of fields must be equal"):
        Model.ising(edges=[(0, 1)], fields=[1.0])


def test_model_ising_rejects_empty_graph():
    with pytest.raises(ValueError, match=r"at least one edge"):
        Model.ising(edges=[])


def test_model_ising_rejects_reversed_duplicate_edge():
    with pytest.raises(ValueError, match=r"Duplicate edge"):
        Model.ising(edges=[(0, 1), (1, 0)])


# ---------- Random constructors ----------


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (Model.random_ising, {"num_variables": 4}),
        (Model.random_knapsack, {"num_items": 4}),
        (Model.random_max_cut, {"num_nodes": 5, "weight_range": (1.0, 2.0)}),
        (Model.random_graph_coloring, {"num_nodes": 5, "num_colors": 3}),
        (Model.random_travelling_salesman, {"num_cities": 4}),
    ],
)
def test_random_factories_are_seed_reproducible(factory, kwargs):
    m1 = factory(seed=7, **kwargs)
    m2 = factory(seed=7, **kwargs)
    m3 = factory(seed=8, **kwargs)
    assert hash(m1.objective.term) == hash(m2.objective.term)
    assert hash(m1.objective.term) != hash(m3.objective.term)


@pytest.mark.parametrize(
    ("factory", "kwargs", "expected_label"),
    [
        (Model.random_knapsack, {"num_items": 4}, "Random Knapsack"),
        (Model.random_max_cut, {"num_nodes": 5}, "Random Max-Cut"),
        (Model.random_graph_coloring, {"num_nodes": 5, "num_colors": 3}, "Random Graph Coloring"),
        (Model.random_travelling_salesman, {"num_cities": 4}, "Random Travelling Salesman"),
    ],
)
def test_random_factories_labels(factory, kwargs, expected_label):
    assert factory(**kwargs).label == expected_label
    assert factory(label="Custom", **kwargs).label == "Custom"


def test_model_random_knapsack_structure():
    m = Model.random_knapsack(num_items=5, value_range=(1, 2), weight_range=(3, 4), capacity_ratio=0.5)
    assert m.objective.sense == ObjectiveSense.MAXIMIZE
    assert len(m.variables()) == 5
    assert [c.label for c in m.constraints] == ["weight"]
    # capacity is half the total weight, which lies within [5 * 3, 5 * 4] / 2
    capacity = m.constraints[0].rhs.evaluate({})
    assert 7.5 <= capacity <= 10


def test_model_random_knapsack_integer_coefficients():
    m = Model.random_knapsack(
        num_items=6, value_range=(1.5, 3.5), weight_range=(3, 4), capacity_ratio=0.3, integer=True
    )
    coefficients = [
        *m.objective.term.as_coefficients_dict().values(),
        *m.constraints[0].lhs.as_coefficients_dict().values(),
    ]
    # value_range (1.5, 3.5) contains only the integers 2 and 3
    assert all(float(c).is_integer() for c in coefficients)
    capacity = m.constraints[0].rhs.evaluate({})
    assert float(capacity).is_integer()
    assert 5 <= capacity <= 7


@pytest.mark.parametrize(
    ("factory", "kwargs", "message"),
    [
        (Model.random_ising, {"num_variables": 0}, r"num_variables must be greater than zero"),
        (Model.random_ising, {"num_variables": 3, "coefficient_range": (1, -1)}, r"coefficient_range must be"),
        (Model.random_ising, {"num_variables": 3, "edge_probability": 1.5}, r"edge_probability must be between"),
        (Model.random_knapsack, {"num_items": 0}, r"num_items must be greater than zero"),
        (Model.random_knapsack, {"num_items": 3, "value_range": (5, 1)}, r"value_range must be"),
        (Model.random_knapsack, {"num_items": 3, "weight_range": (5, 1)}, r"weight_range must be"),
        (Model.random_knapsack, {"num_items": 3, "capacity_ratio": -0.1}, r"capacity_ratio must be non-negative"),
        (
            Model.random_knapsack,
            {"num_items": 3, "value_range": (1.2, 1.8), "integer": True},
            r"value_range must contain an integer",
        ),
        (
            Model.random_knapsack,
            {"num_items": 3, "weight_range": (1.2, 1.8), "integer": True},
            r"weight_range must contain an integer",
        ),
        (Model.random_max_cut, {"num_nodes": 1}, r"at least two nodes"),
        (Model.random_max_cut, {"num_nodes": 4, "edge_probability": 1.5}, r"edge_probability must be between"),
        (Model.random_max_cut, {"num_nodes": 4, "weight_range": (2, 1)}, r"weight_range must be"),
        (Model.random_graph_coloring, {"num_nodes": 4, "num_colors": 0}, r"num_colors must be greater than zero"),
        (Model.random_graph_coloring, {"num_nodes": 1, "num_colors": 2}, r"at least two nodes"),
        (Model.random_travelling_salesman, {"num_cities": 1}, r"num_cities must be greater than one"),
        (
            Model.random_travelling_salesman,
            {"num_cities": 4, "edge_probability": -0.1},
            r"edge_probability must be between",
        ),
        (Model.random_travelling_salesman, {"num_cities": 4, "distance_range": (5, 1)}, r"distance_range must be"),
    ],
)
def test_random_factories_reject_invalid_arguments(factory, kwargs, message):
    with pytest.raises(ValueError, match=message):
        factory(**kwargs)


def test_model_random_max_cut_graph_is_connected_and_simple():
    m = Model.random_max_cut(num_nodes=6, edge_probability=0.0)
    # A spanning tree keeps every node present even when no extra edges are added.
    assert len(m.variables()) == 6


def test_model_random_graph_coloring_structure():
    m = Model.random_graph_coloring(num_nodes=5, num_colors=3)
    assert len(m.variables()) == 15  # 5 nodes * 3 colors
    assert len(m.constraints) == 5  # one "exactly one color" constraint per node
    assert m.objective.sense == ObjectiveSense.MINIMIZE


def test_model_random_travelling_salesman_structure():
    m = Model.random_travelling_salesman(num_cities=4)
    assert len(m.variables()) == 16  # 4 cities * 4 positions
    assert len(m.constraints) == 8  # one per city plus one per position
    assert m.objective.sense == ObjectiveSense.MINIMIZE


def test_model_random_travelling_salesman_sparse():
    # With no extra edges only the 3 spanning-tree edges contribute distance terms, but all 4
    # cities still take part in the tour.
    m = Model.random_travelling_salesman(num_cities=4, edge_probability=0.0)
    assert len(m.variables()) == 16
    assert len(m.constraints) == 8
    assert len(m.objective.term.as_coefficients_dict()) == 3 * 4 * 2  # edges * positions * both orientations


def test_random_connected_edges_is_connected():
    generator = np.random.default_rng(3)
    edges = model_module._random_connected_edges(8, 0.3, generator)
    assert all(u < v for u, v in edges)
    assert len(edges) == len(set(edges))
    reached = {0}
    frontier = [0]
    while frontier:
        node = frontier.pop()
        for u, v in edges:
            for a, b in ((u, v), (v, u)):
                if a == node and b not in reached:
                    reached.add(b)
                    frontier.append(b)
    assert reached == set(range(8))


# ---------- BruteForceSolver ----------


def test_brute_force_minimize():
    m = Model("bf_min")
    x, y = BinaryVariable("x"), BinaryVariable("y")
    m.set_objective(x + 2 * y, sense=ObjectiveSense.MINIMIZE)
    result = BruteForceSolver().solve(m)
    assert result.sample[x] == 0
    assert result.sample[y] == 0
    assert result.objective == 0


def test_brute_force_maximize():
    m = Model("bf_max")
    x, y = BinaryVariable("x"), BinaryVariable("y")
    m.set_objective(x + 2 * y, sense=ObjectiveSense.MAXIMIZE)
    result = BruteForceSolver().solve(m)
    assert result.sample[x] == 1
    assert result.sample[y] == 1
    # evaluate() negates MAXIMIZE objectives, so the returned value is -(x + 2y) = -3.
    assert result.objective == -3


def test_brute_force_respects_constraints():
    # Without constraint handling, brute_force would greedily pick all items (value=18, weight=14)
    # which violates max_weight=5. The correct answer is b0=1,b1=1 (value=7, weight=5).
    m = Model.knapsack(values=[3, 4, 5, 6], weights=[2, 3, 4, 5], max_weight=5)
    result = BruteForceSolver().solve(m)
    by_label = {v.label: v for v in m.variables()}
    b0, b1, b2, b3 = by_label["b0"], by_label["b1"], by_label["b2"], by_label["b3"]
    assert 2 * result.sample[b0] + 3 * result.sample[b1] + 4 * result.sample[b2] + 5 * result.sample[b3] <= 5
    assert result.sample[b0] == 1
    assert result.sample[b1] == 1
    assert result.sample[b2] == 0
    assert result.sample[b3] == 0


def test_brute_force_returns_evaluate_dict():
    m = Model("bf_eval")
    x = BinaryVariable("x")
    m.set_objective(x + 0, sense=ObjectiveSense.MINIMIZE)
    m.add_constraint("must_be_zero", EQ(x, 0))
    result = BruteForceSolver().solve(m)
    # result.results should contain both the objective label and the constraint label
    assert m.objective.label in result.results
    assert "must_be_zero" in result.results


def test_brute_force_with_bounded_variable():
    m = Model("bf_bounded")
    v = Variable("v", Domain.POSITIVE_INTEGER, bounds=(0, 3))
    m.set_objective(v + 0, sense=ObjectiveSense.MINIMIZE)
    result = BruteForceSolver().solve(m)
    assert result.sample[v] == 0


def test_brute_force_raises_for_unsupported_variable():
    # Parameter is not a BinaryVariable, SpinVariable or Variable, so BruteForceSolver raises ValueError.
    m = Model("bf_parameter")
    p = Parameter("p", 1.0)
    m.set_objective(p + 0)
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        BruteForceSolver().solve(m)


# ---------- QUBO ----------
def test_qubo_print_and_str():
    q = QUBO(label="q1")
    v = BinaryVariable("b")

    t = 2 * v
    q.set_objective(t)
    s = str(q)
    assert "Model name: q1" in s

    ct = EQ(v, 1)
    q.add_constraint("con1", ct, lagrange_multiplier=2)
    s = str(q)
    assert "subject to the constraint/s:" in s
    assert "\nWith Lagrange Multiplier/s: \n" in s

    assert repr(q) == q.label


def test_qubo_check_valid_constraint_always_feasible_and_unsat():
    q = QUBO(label="q2")
    v = BinaryVariable("b2")
    # always feasible: term 0 >= 0
    h = Comparison(lhs=v, rhs=v, operation=ComparisonOperation.GEQ)
    slack = q._check_valid_constraint("c1", h.lhs - h.rhs, h.operation)
    assert slack is None
    # unsatisfiable: v > 2
    h2 = GT(v, 2)
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        q._check_valid_constraint("c2", h2.lhs - h2.rhs, h2.operation)

    h2 = LT(v, -1)
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        q._check_valid_constraint("c2", h2.lhs - h2.rhs, h2.operation)

    h2 = LT(v, -1)
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        q._check_valid_constraint("c2", h2.lhs - h2.rhs, h2.operation)

    h2 = LEQ(v, -10)
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        q._check_valid_constraint("c2", h2.lhs - h2.rhs, h2.operation)


def test_qubo_add_constraint_and_objective_errors():
    q = QUBO(label="q3")
    x = BinaryVariable("x")
    term = Comparison(lhs=x, rhs=0, operation=ComparisonOperation.EQ)
    # invalid penalization
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        q.add_constraint("c", term, penalization="bad")
    # add valid
    q.add_constraint("c", term)
    assert "c" in q.lagrange_multipliers
    # unbounded integer var: not encodable
    y = Variable("y", Domain.INTEGER)
    t2 = Comparison(lhs=y, rhs=0, operation=ComparisonOperation.EQ)
    q2 = QUBO(label="q4")
    with pytest.raises(ValueError, match=r"Variable y expands into too many binary variables"):
        q2.add_constraint("c2", t2)


# ---------- set_objective QUBO ----------
def test_qubo_set_objective_errors():
    q = QUBO(label="q5")
    # unsupported (spin) domain, which only SpinVariable has an encoding for
    y = Variable("y", Domain.SPIN, bounds=(-1, 1))
    t = y
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        q.set_objective(term=t)
    # valid binary
    b = BinaryVariable("b3")
    t2 = b
    q.set_objective(term=t2, label="o2", sense=ObjectiveSense.MAXIMIZE)
    assert q.objective.label == "o2"
    assert q.qubo_objective.sense.value == ObjectiveSense.MINIMIZE.value  # always stored as minimize


def test_qubo_transform_unsupported_penalization_error():
    q = QUBO(label="test")
    y = Variable("y", Domain.REAL, bounds=(0, 1))
    ct = GT(y, 0)
    q._transform_constraint("c", term=ct, penalization="slack", parameters=None)
    with pytest.raises(ValueError, match=r"Only penalization of type \"unbalanced\" or \"slack\" is supported."):
        q._transform_constraint("c2", term=ct, penalization="test", parameters=None)

    with pytest.raises(ValueError, match=r"using unbalanced penalization requires at least 2 parameters."):
        q._transform_constraint("c2", term=ct, penalization="unbalanced", parameters=None)
    ct = LT(y, 1)
    with pytest.raises(ValueError, match=r"using unbalanced penalization requires at least 2 parameters."):
        q._transform_constraint("c2", term=ct, penalization="unbalanced", parameters=None)


def test_qubo_transform_unbalanced_penalization():
    q = QUBO(label="test")
    x = Variable("x", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 10))

    ct = GT(x, 5)

    q.add_constraint("c", ct, penalization="unbalanced", parameters=(2, 1))

    h = ct.lhs - ct.rhs
    assert (q._constraints["c"].lhs - q._constraints["c"].rhs).expand() == (-2 * h + h**2).to_binary().expand()

    ct = LT(x, 5)

    q.add_constraint("c2", ct, penalization="unbalanced", parameters=(2, 1))

    h = ct.rhs - ct.lhs
    assert (q._constraints["c2"].lhs - q._constraints["c2"].rhs).expand() == (-2 * h + h**2).to_binary().expand()


def test_qubo_transform_slack_penalization():
    q = QUBO(label="test")
    x = Variable("x", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 2))

    # x > 1 is penalised as x >= 2, and x < 2 as x <= 1
    ct = GT(x, 1)

    ub_slack = q._check_valid_constraint("c", (ct.lhs - ct.rhs - 1).to_binary(), ComparisonOperation.GEQ)
    slack = Variable("c_slack", domain=Domain.POSITIVE_INTEGER, bounds=(0, ub_slack), encoding=Bitwise)
    assert ub_slack == 1
    q.add_constraint("c", ct, penalization="slack")

    c = q._constraints["c"].term.lhs - q._constraints["c"].term.rhs
    assert slack[0] in c

    ct = LT(x, 2)

    ub_slack = q._check_valid_constraint("c2", (ct.lhs - ct.rhs + 1).to_binary(), ComparisonOperation.LEQ)
    slack = Variable("c2_slack", domain=Domain.POSITIVE_INTEGER, bounds=(0, ub_slack), encoding=Bitwise)
    assert ub_slack == 1
    q.add_constraint("c2", ct, penalization="slack")

    c = q._constraints["c2"].term.lhs - q._constraints["c2"].term.rhs
    assert slack[0] in c


def test_qubo_transform_eq_always_feasible():
    q = QUBO(label="test")
    x = Variable("x", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 0))

    ct = EQ(x, 0)

    q.add_constraint("c", ct, penalization="slack")
    assert len(q._constraints) == 1


def test_qubo_transform_gt_always_feasible():
    q = QUBO(label="test")
    x = Variable("x", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 2))

    ct = GT(x, -1)

    q.add_constraint("c", ct, penalization="slack")
    assert len(q._constraints) == 1


def test_qubo_transform_lt_always_feasible():
    q = QUBO(label="test")
    x = Variable("x", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 1))

    ct = LT(x, 2)

    q.add_constraint("c", ct, penalization="slack")
    assert len(q._constraints) == 1


def test_qubo_transform_gt_zero_slack(monkeypatch):
    # Pretend that we are somehow able to add an inequality constraint that requires no slack but isn't always feasible
    check_valid_mock = MagicMock(return_value=0)

    monkeypatch.setattr(QUBO, "_check_valid_constraint", check_valid_mock)
    q = QUBO(label="test")
    x = Variable("x", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 2))

    ct = GT(x, 1)
    q.add_constraint("c", ct, penalization="slack")
    assert len(q._constraints) == 2
    assert "c_slack" not in q._constraints


def test_qubo_transform_lt_zero_slack(monkeypatch):
    # Pretend that we are somehow able to add an inequality constraint that requires no slack but isn't always feasible
    check_valid_mock = MagicMock(return_value=0)

    monkeypatch.setattr(QUBO, "_check_valid_constraint", check_valid_mock)
    q = QUBO(label="test")
    x = Variable("x", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 2))

    ct = LT(x, 1)
    q.add_constraint("c", ct, penalization="slack")
    assert len(q._constraints) == 2
    assert "c_slack" not in q._constraints


def test_add_constraint_unknown_type():
    q = QUBO(label="test")
    x = Variable("x", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 2))

    ct = NEQ(x, 1)

    q.add_constraint("c", ct, penalization="slack")
    assert len(q._constraints) == 1


def test_add_constraint_error_constraint_already_xists():
    q = QUBO(label="test")
    x = Variable("x", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 2))

    ct = GT(x, 1)
    q.add_constraint("c", ct, penalization="slack")

    with pytest.raises(ValueError, match=r'Constraint "c" already exists'):
        q.add_constraint("c", ct, penalization="slack")


def test_add_constraint_error_degree_greater_than_two():
    q = QUBO(label="test")
    x = Variable("x", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 2))

    ct = GT(x**3, 1)

    with pytest.raises(
        ValueError,
        match=r"QUBO constraints can not contain terms of order 2 or higher but received terms with degree 3",
    ):
        q.add_constraint("c", ct, penalization="slack", linearize=False)


def test_add_constraint_without_transform_to_qubo():
    q = QUBO(label="test")
    x = Variable("x", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 2))

    ct = EQ(x**2, 1)
    q.add_constraint("c", ct, transform_to_qubo=False)

    assert q._constraints["c"].term.lhs == ct.lhs
    assert q._constraints["c"].term.rhs == ct.rhs


def test_check_variables_rejects_a_spin_that_is_not_a_spin_variable():
    q = QUBO(label="test")
    x = Variable("x", Domain.SPIN, encoding=OneHot, bounds=(-1, 1))

    ct = EQ(x**2, 1)
    with pytest.raises(
        ValueError,
        match=r"Variable x has domain Spin Domain but is not a SpinVariable, so it has no exact binary encoding",
    ):
        q._check_variables(ct)


def test_check_variables_accepts_spin_variable():
    q = QUBO(label="test")
    s = SpinVariable("s")

    q.set_objective(s)
    # The spin is encoded as 2 * b - 1, exactly, so it needs no encoding constraint
    assert q.qubo_objective.term == 2 * BinaryVariable("s(0)") - 1
    assert len(q.constraints) == 0


@pytest.mark.parametrize(
    ("domain", "bounds"),
    [
        (Domain.POSITIVE_INTEGER, (0, 2)),
        (Domain.POSITIVE_INTEGER, (1, 5)),
        (Domain.INTEGER, (-2, 2)),
        (Domain.INTEGER, (-5, -1)),
        (Domain.REAL, (1.0, 2.0)),
        (Domain.REAL, (-1.0, 1.0)),
        (Domain.BINARY, (0, 1)),
    ],
)
@pytest.mark.parametrize("encoding", [Bitwise, OneHot])
def test_check_variables_accepts_supported_domains(domain, bounds, encoding):
    q = QUBO(label="test")
    x = Variable("x", domain, encoding=encoding, bounds=bounds, precision=1e-1)

    q._check_variables(EQ(x, 1))

    # Binary-domain variables need no encoding, every other supported domain is registered for encoding.
    assert ("x" in q.continuous_vars) is (domain is not Domain.BINARY)


def test_qubo_model_to_qubo():
    q = QUBO(label="test")
    x = Variable("x", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 2))

    q.set_objective(x + x**2)
    ct = EQ(x, 1)
    q.add_constraint("c", ct)

    assert q.qubo_objective.term == q.to_qubo().qubo_objective.term


def test_model_to_qubo_with_default_bitwise_encoding():
    """A variable with the default (Bitwise) encoding needs no encoding constraint, so to_qubo() must work."""
    m = Model("m")
    v = Variable("n", Domain.POSITIVE_INTEGER, bounds=(0, 5))
    b = BinaryVariable("b")
    m.set_objective(v + b)

    q = m.to_qubo()

    assert not any(label.endswith("_encoding_constraint") for label in q.lagrange_multipliers)
    # 3 binary variables encode n in [0, 5], plus b itself.
    assert len(q.variables()) == 4


def test_qubo_model_evaluation():
    m = QUBO("test")
    v = Variable("v", Domain.POSITIVE_INTEGER, (0, 10), encoding=OneHot)

    m.set_objective(v * 2 + 3, sense=ObjectiveSense.MAXIMIZE)
    # 2v < 15 is rescaled to v <= 7, whose slack takes 3 bits
    m.add_constraint("c", LT(v * 2, 15), lagrange_multiplier=20)
    variables = m.variables()
    values = dict.fromkeys(m.variables(), 0)
    values[v[5]] = 1
    values[variables[0]] = 0
    values[variables[1]] = 1
    values[variables[2]] = 0
    results = m.evaluate(values)
    assert results["obj"] == -(5 * 2 + 3)
    assert results["c"] == 0
    values = dict.fromkeys(m.variables(), 0)
    values[v[7]] = 1

    results = m.evaluate(values)
    assert results["obj"] == -(7 * 2 + 3)
    assert results["c"] == 0


def test_to_hamiltonian_with_empty_qubo():
    q = QUBO("test")
    q._objective = None
    with pytest.raises(ValueError, match=r"Can't transform empty QUBO model to a Hamiltonian."):
        q.to_hamiltonian()


def test_qubo_constraint_name_mismatch():
    """
    Test what happens when lagrange multipliers are set wrong (somehow)
    """
    q = QUBO(label="q1")
    v = BinaryVariable("b")

    t = 2 * v
    q.set_objective(t)
    assert q.lagrange_multipliers == {}
    assert q.qubo_objective.sense.value == ObjectiveSense.MINIMIZE.value

    # add a constraint
    ct = EQ(v, 1)
    q.add_constraint("con1", ct)
    q._constraints["con1"]._label = "con2"  # force a mismatch
    assert "con1" in q.lagrange_multipliers
    assert q.qubo_objective.sense.value == ObjectiveSense.MINIMIZE.value


def test_model_evaluate():
    m = Model("test")
    v = Variable("v", Domain.INTEGER, (-10, 10))

    m.set_objective(v * 2 + 3)
    m.add_constraint("c", LT(v * 2, 15), lagrange_multiplier=20)

    results = m.evaluate({v: 5})
    assert results["obj"] == 13
    assert results["c"] == 0
    results = m.evaluate({v: 10})
    assert results["obj"] == 23
    assert results["c"] == 20


def test_complex_constraint_raises():
    q = QUBO(label="test")
    x = Variable("x", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 2))
    complex_constraint = Comparison(lhs=2 * x + 1j, rhs=1, operation=ComparisonOperation.EQ)
    with pytest.raises(ValueError, match=r"Complex values"):
        q.add_constraint("c", complex_constraint)


def test_qubo_from_model():
    m = Model("test")
    b = [BinaryVariable(f"b{i}") for i in range(3)]

    term = b[0] + 2 * b[1] + 3 * b[2]
    m.set_objective(term)
    m.add_constraint("c", EQ(b[0], 0), lagrange_multiplier=10)

    q = QUBO.from_model(m)
    assert q.label == "QUBO_" + m.label
    assert q.objective.term == m.objective.term
    assert q.lagrange_multipliers == {"c": 100}
    assert len(q._constraints) == len(m.constraints)


def test_parse_term_unsupported_element(monkeypatch):
    x = Variable("x", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 2))
    bad_objective = MagicMock()
    bad_objective.term = Sin(x)
    bad_objective.variables = MagicMock(return_value=[x])
    monkeypatch.setattr(QUBO, "qubo_objective", bad_objective)
    q = QUBO(label="test")
    with pytest.raises(ValueError, match=r"is not supported"):
        q.to_hamiltonian()


# ---------- Linearization ----------


def _qubo_minimum(qubo: QUBO) -> tuple[dict, float]:
    """Brute-force: minimise the QUBO objective over all binary assignments."""
    obj = qubo.qubo_objective.term
    var_list = qubo.variables()
    best_val = float("inf")
    best_args: dict = {}
    for mask in range(2 ** len(var_list)):
        assignment = {v: (mask >> i) & 1 for i, v in enumerate(var_list)}
        value = obj.evaluate(assignment)
        if value < best_val:
            best_val = value
            best_args = assignment
    return best_args, best_val


def test_linearizer_reduce_cubic_monomial():
    linearizer = _Linearizer()
    x, y, z = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z")
    reduced = linearizer.reduce(x * y * z)
    assert reduced.degree == 2
    assert len(linearizer.substitutions) == 1


def test_linearizer_quadratic_passthrough():
    linearizer = _Linearizer()
    x, y = BinaryVariable("x"), BinaryVariable("y")
    reduced = linearizer.reduce(x * y + 2 * x + 3)
    assert reduced.degree == 2
    # No aux should be introduced when the input is already quadratic.
    assert linearizer.substitutions == {}


def test_linearizer_rejects_non_binary():
    linearizer = _Linearizer()
    x = Variable("x", Domain.POSITIVE_INTEGER, bounds=(0, 3))
    y = Variable("y", Domain.POSITIVE_INTEGER, bounds=(0, 3))
    z = Variable("z", Domain.POSITIVE_INTEGER, bounds=(0, 3))
    # x*y*z involves non-binary Variable objects directly — should fail.
    with pytest.raises(ValueError, match=r"binary-encoded"):
        linearizer.reduce(x * y * z)


def test_linearizer_reuses_auxiliary_across_monomials():
    linearizer = _Linearizer()
    x, y, z, w = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z"), BinaryVariable("w")
    linearizer.reduce(x * y * z + x * y * w)
    # Both monomials share the x*y pair, so only one aux should be registered.
    assert len(linearizer.substitutions) == 1
    assert ("x", "y") in linearizer.substitutions


def test_to_qubo_linearises_cubic_objective():
    m = Model("cubic_obj")
    x, y, z = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z")
    m.set_objective(-(x * y * z), sense=ObjectiveSense.MINIMIZE)  # forces xyz=1 at optimum
    qubo = m.to_qubo(linearization_lagrange_multiplier=50)
    aux_labels = [v.label for v in qubo.variables() if v.label.startswith("_linearization_aux")]
    assert len(aux_labels) == 1
    rosenberg = [c for c in qubo.constraints if c.label.startswith("linearization_")]
    assert len(rosenberg) == 1
    best_args, _ = _qubo_minimum(qubo)
    assert best_args[x] * best_args[y] * best_args[z] == 1


def test_to_qubo_linearises_cubic_equality_constraint():
    m = Model("cubic_eq")
    x, y, z = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z")
    m.set_objective(-x - y - z)  # maximise population, unconstrained optimum is (1,1,1)
    m.add_constraint("forbid_triple", EQ(x * y * z, 0), lagrange_multiplier=20)
    qubo = m.to_qubo(linearization_lagrange_multiplier=50)
    best_args, _ = _qubo_minimum(qubo)
    assert best_args[x] * best_args[y] * best_args[z] == 0
    assert best_args[x] + best_args[y] + best_args[z] == 2


def test_to_qubo_linearises_cubic_inequality_constraint():
    m = Model("cubic_leq")
    x, y, z = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z")
    m.set_objective(-x - y - z)
    m.add_constraint("triple_cap", LEQ(x * y * z, 0), lagrange_multiplier=20)
    qubo = m.to_qubo(linearization_lagrange_multiplier=50)
    best_args, _ = _qubo_minimum(qubo)
    assert best_args[x] * best_args[y] * best_args[z] == 0


def test_to_qubo_auxiliary_reused_between_objective_and_constraint():
    m = Model("shared_aux")
    x, y, z, w = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z"), BinaryVariable("w")
    m.set_objective(x * y * z)
    m.add_constraint("c", EQ(x * y * w, 0), lagrange_multiplier=10)
    qubo = m.to_qubo()
    aux_labels = [v.label for v in qubo.variables() if v.label.startswith("_linearization_aux")]
    assert len(aux_labels) == 1


def test_to_qubo_linearize_false_still_rejects_cubic_constraint():
    m = Model("reject")
    x, y, z = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z")
    m.set_objective(x + y + z)
    m.add_constraint("c", EQ(x * y * z, 1), lagrange_multiplier=10)
    with pytest.raises(ValueError, match=r"can not contain terms of order 2 or higher"):
        m.to_qubo(linearize=False)


def test_to_qubo_no_auxes_when_terms_are_quadratic():
    m = Model("quadratic_only")
    x, y, z = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z")
    m.set_objective(x * y + 2 * z)
    m.add_constraint("c", LEQ(x + y + z, 2), lagrange_multiplier=5)
    qubo = m.to_qubo()
    aux_labels = [v.label for v in qubo.variables() if v.label.startswith("_linearization_aux")]
    assert aux_labels == []


def test_to_qubo_linearises_quartic_monomial():
    m = Model("quartic")
    a, b, c, d = (BinaryVariable(name) for name in ("a", "b", "c", "d"))
    m.set_objective(-(a * b * c * d))  # minimise = maximise abcd
    qubo = m.to_qubo(linearization_lagrange_multiplier=100)
    aux_labels = [v.label for v in qubo.variables() if v.label.startswith("_linearization_aux")]
    assert len(aux_labels) == 2
    best_args, _ = _qubo_minimum(qubo)
    assert best_args[a] * best_args[b] * best_args[c] * best_args[d] == 1


def test_generate_encoding_constraints_idempotent():
    m = Model("enc")
    v = Variable("v", Domain.POSITIVE_INTEGER, bounds=(0, 3))
    m.add_constraint("c1", EQ(v, 1))
    enc_count = len(m.encoding_constraints)
    assert enc_count > 0
    m.add_constraint("c2", LEQ(v, 2))
    assert len(m.encoding_constraints) == enc_count


def test_model_str_with_encoding_constraints():
    m = Model("enc_str")
    v = Variable("v", Domain.POSITIVE_INTEGER, bounds=(0, 3))
    m.add_constraint("c", EQ(v, 1))
    s = str(m)
    assert "subject to the encoding constraint/s:" in s


def test_model_knapsack_zero_items():
    with pytest.raises(ValueError, match=r"number of items must be greater than zero"):
        Model.knapsack(values=[], weights=[], max_weight=5)


def test_model_knapsack_empty_objective_guard(monkeypatch):
    # The objective is always an Expression for non-empty inputs; force the defensive
    # `not isinstance(obj, Expression)` guard by making the summation return a bare number.
    monkeypatch.setattr(model_module, "sum", lambda *args, **kwargs: 0, raising=False)
    with pytest.raises(ValueError, match=r"objective term is empty"):
        Model.knapsack(values=[1, 2], weights=[1, 1], max_weight=1)


def test_model_travelling_salesman_numeric_objective_guard(monkeypatch):
    # The distance objective is always an Expression; force the defensive numeric-objective
    # guard by treating Expression as a Number.
    monkeypatch.setattr(model_module, "Number", Expression)
    with pytest.raises(ValueError, match="at least one edge"):
        Model.travelling_salesman(edges=[(0, 1)], distances=[1.0])


def test_model_travelling_salesman_empty_dist_terms_guard(monkeypatch):
    # `dist_terms` is always populated for valid edges; force the defensive
    # empty-`dist_terms` guard by making the position loops iterate over nothing.
    monkeypatch.setattr(model_module, "range", lambda *args: [], raising=False)
    with pytest.raises(ValueError, match="at least one edge"):
        Model.travelling_salesman(edges=[(0, 1)], distances=[1.0])


def test_model_max_cut_empty_edges():
    with pytest.raises(ValueError, match=r"The graph must have at least one edge"):
        Model.max_cut(edges=[])


def test_model_travelling_salesman_reversed_city0_edge():
    edges = [(0, 1), (2, 0), (1, 2)]
    distances = [1.0, 2.0, 3.0]
    m = Model.travelling_salesman(edges, distances)
    assert len(m.variables()) == 9  # n*n with n=3


def test_model_travelling_salesman_empty_edges():
    with pytest.raises(ValueError, match="at least one edge"):
        Model.travelling_salesman([], [])


def test_model_to_qubo_lagrange_multiplier_override():
    m = Model("lm_override")
    b = BinaryVariable("b")
    term = b * 1
    m.set_objective(term)
    m.add_constraint("c", EQ(b, 0), lagrange_multiplier=100)
    q = m.to_qubo(lagrange_multiplier_dict={"c": 42})
    assert q.lagrange_multipliers.get("c") == 42


def test_linearizer_reduce_non_term():
    linearizer = _Linearizer()
    assert linearizer.reduce(42) == 42


def test_compute_lower_upper_limits_mul_positive_coefficient():
    q = QUBO("test")
    b = BinaryVariable("b")
    mul_term = 2 * b
    _, lower, upper = q._compute_lower_and_upper_limits(mul_term)
    assert upper == 2
    assert lower == 0


def test_compute_lower_upper_limits_mul_negative_coefficient():
    q = QUBO("test")
    b = BinaryVariable("b")
    mul_term = -2 * b
    _, lower, upper = q._compute_lower_and_upper_limits(mul_term)
    assert lower == -2
    assert upper == 0


def test_compute_lower_upper_limits_complex_coefficient_raises():
    q = QUBO("test")
    b = BinaryVariable("b")
    with pytest.raises(ValueError, match=r"Complex values encountered in the constraint"):
        q._compute_lower_and_upper_limits(1j * b)


def test_qubo_set_objective_cubic_without_linearizer_raises():
    q = QUBO("test")
    x, y, z = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z")
    with pytest.raises(ValueError, match=r"QUBO objective can not contain terms of order higher than 2"):
        q.set_objective(x * y * z)


def test_linearizer_reduce_expands_nested_sums():
    x, y, z, w = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z"), BinaryVariable("w")
    # Mul no longer auto-distributes, so reduce() has to expand before it can see the monomials.
    linearizer = _Linearizer()
    result = linearizer.reduce((x + y) * z * w)
    assert result.degree <= 2
    assert result == linearizer.reduce(x * z * w + y * z * w)


def test_linearizer_reduce_returns_non_expression_unchanged():
    linearizer = _Linearizer()
    assert linearizer.reduce("not an expression") == "not an expression"


def test_linearizer_reduce_monomial_rejects_unexpanded_sum():
    x, y, z, w = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z"), BinaryVariable("w")
    # _reduce_monomial expects a monomial. A factored sum only reaches it if expand() was skipped.
    linearizer = _Linearizer()
    with pytest.raises(ValueError, match=r"does not support nested sub-term"):
        linearizer._reduce_monomial((x + y) * z * w)


def test_linearizer_reduce_monomial_rejects_non_binary_variable():
    x, y = BinaryVariable("x"), BinaryVariable("y")
    v = Variable("v", Domain.INTEGER, bounds=(0, 3))
    linearizer = _Linearizer()
    with pytest.raises(ValueError, match=r"only operates on binary-encoded terms"):
        linearizer._reduce_monomial(x * y * v)


def test_linearizer_reduce_add_with_cubic_and_linear_terms():
    x, y, z, w = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z"), BinaryVariable("w")
    linearizer = _Linearizer()
    result = linearizer.reduce(x * y * z + w)
    assert result.degree <= 2


def test_linearizer_reduce_keeps_the_additive_constant():
    x, y, z = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z")
    linearizer = _Linearizer()
    result = linearizer.reduce(x * y * z + 7)
    assert result.degree <= 2
    assert result.get_constant() == 7


def test_linearizer_reduce_monomial_returns_low_degree_monomials_unchanged():
    x, y = BinaryVariable("x"), BinaryVariable("y")
    linearizer = _Linearizer()
    for monomial in (Constant(5), x, x * y, 3 * x * y):
        assert linearizer._reduce_monomial(monomial) is monomial
    assert not linearizer.substitutions


def test_compute_lower_upper_limits_add_negative_coefficient():
    q = QUBO("test")
    b1, b2 = BinaryVariable("b1"), BinaryVariable("b2")
    h = b1 - b2
    _, lower, upper = q._compute_lower_and_upper_limits(h)
    assert lower == -1
    assert upper == 1


def test_qubo_copy_includes_encoding_constraints():
    q = QUBO("test")
    b = BinaryVariable("b")
    q.set_objective(2 * b)
    q._encoding_constraints["enc"] = Constraint("enc", EQ(b, 0))
    q2 = copy.copy(q)
    assert "enc" in q2._encoding_constraints


# ---------- QUBO conversion of shifted / integer / real variables ----------


def _all_bit_assignments(n: int):
    """Yield every binary string of length ``n`` as a list of 0/1 ints."""
    for i in range(2**n):
        yield [(i >> b) & 1 for b in range(n)]


def _evaluate_binary_term(term, bits_by_label):
    """Evaluate a fully binary ``term`` given a ``{label: bit}`` mapping.

    Binary variables that were cancelled out of the term (e.g. the zero-coefficient one-hot slot)
    are simply absent from ``term.variables()`` and therefore ignored.
    """
    return term.evaluate({v: bits_by_label[v.label] for v in term.variables()})


@pytest.mark.parametrize(
    ("domain", "bounds", "precision"),
    [
        (Domain.POSITIVE_INTEGER, (1, 5), 1e-2),
        (Domain.INTEGER, (-2, 2), 1e-2),
        (Domain.INTEGER, (-5, -1), 1e-2),
        (Domain.REAL, (1, 2), 1e-1),
    ],
)
def test_to_qubo_uses_the_expansion_the_encoding_produces(domain, bounds, precision):
    # The model has no constraints and Bitwise needs no encoding constraint, so the QUBO objective
    # must be exactly the binary expansion of the variable. Both sides are expanded first because
    # the QUBO build distributes the precision factor over the bits while to_binary() leaves it
    # factored out, which are equal expressions but different trees.
    x = Variable("x", domain, bounds=bounds, encoding=Bitwise, precision=precision)
    m = Model("m")
    m.set_objective(x)

    q = m.to_qubo()

    assert q.qubo_objective.term.expand() == x.to_binary().expand()


def test_to_qubo_real_variable_from_the_docs_example():
    x = Variable("x", domain=Domain.REAL, bounds=(1, 2), encoding=Bitwise, precision=1e-1)
    m = Model("m")
    m.set_objective(x)

    q = m.to_qubo()

    # 4 bits are enough to cover [1, 2] in steps of 0.1, and the offset shows up as the constant.
    assert len(q.qubo_objective.term.variables()) == x.num_binary_equivalent()
    assert q.qubo_objective.term.get_constant() == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("domain", "bounds"),
    [
        (Domain.POSITIVE_INTEGER, (0, 5)),
        (Domain.POSITIVE_INTEGER, (1, 5)),
        (Domain.POSITIVE_INTEGER, (3, 4)),
        (Domain.INTEGER, (-2, 2)),
        (Domain.INTEGER, (-5, -1)),
        (Domain.INTEGER, (-1, 0)),
    ],
)
def test_bitwise_expansion_in_qubo_spans_exactly_the_bounds(domain, bounds):
    x = Variable("x", domain, bounds=bounds, encoding=Bitwise)
    m = Model("m")
    m.set_objective(x)
    q = m.to_qubo()

    term = q.qubo_objective.term
    labels = [v.label for v in x.bin_vars]
    reachable = {_evaluate_binary_term(term, dict(zip(labels, bits))) for bits in _all_bit_assignments(len(labels))}

    assert min(reachable) == bounds[0]
    assert max(reachable) == bounds[1]
    assert set(range(bounds[0], bounds[1] + 1)) <= reachable


@pytest.mark.parametrize(
    ("domain", "bounds"),
    [
        (Domain.POSITIVE_INTEGER, (2, 6)),
        (Domain.INTEGER, (-3, 1)),
        (Domain.INTEGER, (-4, -2)),
    ],
)
def test_qubo_objective_agrees_with_the_original_objective(domain, bounds):
    # Compare f(x) evaluated on the integer variable against the QUBO objective evaluated on the
    # corresponding bit string, for every bit string.
    x = Variable("x", domain, bounds=bounds, encoding=Bitwise)
    objective = 3 * x + 2
    m = Model("m")
    m.set_objective(objective)
    q = m.to_qubo()

    term = q.qubo_objective.term
    labels = [v.label for v in x.bin_vars]
    for bits in _all_bit_assignments(len(labels)):
        value = x.evaluate({x: list(bits)})
        assert _evaluate_binary_term(term, dict(zip(labels, bits))) == pytest.approx(3 * value + 2)


def test_qubo_with_degenerate_bounds_reduces_to_a_constant():
    x = Variable("x", Domain.INTEGER, bounds=(3, 3), encoding=Bitwise)
    m = Model("m")
    m.set_objective(x)
    q = m.to_qubo()

    term = q.qubo_objective.term
    labels = [v.label for v in x.bin_vars]
    reachable = {_evaluate_binary_term(term, dict(zip(labels, bits))) for bits in _all_bit_assignments(len(labels))}
    assert reachable == {3}


def test_bitwise_shifted_variable_needs_no_encoding_constraint():
    q = QUBO("test")
    x = Variable("x", Domain.INTEGER, bounds=(-2, 2), encoding=Bitwise)

    q.set_objective(x + 0)

    assert "x" in q.continuous_vars
    assert "x_encoding_constraint" not in q._constraints


def test_one_hot_shifted_variable_gets_an_encoding_constraint():
    q = QUBO("test")
    x = Variable("x", Domain.INTEGER, bounds=(-2, 2), encoding=OneHot)

    q.set_objective(x + 0)

    assert "x" in q.continuous_vars
    assert "x_encoding_constraint" in q._constraints
    # One binary per value in [-2, 2].
    assert x.num_binary_equivalent() == 5


def test_encoding_constraint_is_only_added_once_for_a_shifted_variable():
    q = QUBO("test")
    x = Variable("x", Domain.INTEGER, bounds=(-2, 2), encoding=OneHot)

    q.set_objective(x + 0)
    q.add_constraint("c", LEQ(x, 1))

    assert sum(label.startswith("x_encoding_constraint") for label in q._constraints) == 1


def test_qubo_constraint_on_a_negative_lower_bound_variable():
    # x in [-3, 3] with x >= 0: the slack penalty must vanish exactly on the feasible values.
    x = Variable("x", Domain.INTEGER, bounds=(-3, 3), encoding=Bitwise)
    m = Model("m")
    m.set_objective(x + 0)
    m.add_constraint("c", GEQ(x, 0))

    q = m.to_qubo()

    assert "c" in q._constraints
    assert len(q.qubo_objective.term.variables()) > len(x.bin_vars)  # a slack was introduced


def test_brute_force_solves_a_shifted_integer_model():
    x = Variable("x", Domain.INTEGER, bounds=(-2, 2), encoding=Bitwise)
    m = Model("m")
    m.set_objective(x + 0, sense=ObjectiveSense.MINIMIZE)
    m.add_constraint("c", GEQ(x, -1))

    result = BruteForceSolver().solve(m)

    assert result.sample[x] == -1


def test_brute_force_solves_a_positive_integer_model_with_nonzero_lower_bound():
    x = Variable("x", Domain.POSITIVE_INTEGER, bounds=(2, 6), encoding=Bitwise)
    m = Model("m")
    m.set_objective(x + 0, sense=ObjectiveSense.MINIMIZE)

    result = BruteForceSolver().solve(m)

    assert result.sample[x] == 2


def test_to_qubo_mixes_binary_and_shifted_integer_variables():
    b = BinaryVariable("b")
    x = Variable("x", Domain.INTEGER, bounds=(-1, 1), encoding=Bitwise)
    m = Model("m")
    m.set_objective(b + x)

    q = m.to_qubo()

    labels = {v.label for v in q.qubo_objective.term.variables()}
    assert "b" in labels
    assert {v.label for v in x.bin_vars} <= labels


@pytest.mark.parametrize("domain", [Domain.INTEGER, Domain.POSITIVE_INTEGER, Domain.REAL])
def test_check_variables_rejects_unbounded_variables(domain):
    q = QUBO("test")
    x = Variable("x", domain)

    con = EQ(x, 1)
    with pytest.raises(ValueError, match=r"Variable x expands into too many binary variables"):
        q._check_variables(con)


def test_to_qubo_rejects_an_unbounded_positive_integer():
    x = Variable("x", Domain.POSITIVE_INTEGER)
    m = Model("m")
    m.set_objective(x)
    m.add_constraint("c", EQ(x, 3))

    with pytest.raises(ValueError, match=r"Variable x expands into too many binary variables"):
        m.to_qubo()


def test_check_variables_rejects_real_variable_whose_precision_is_too_fine():
    q = QUBO("test")
    x = Variable("x", Domain.REAL, bounds=(0, 1), precision=1e-15)

    con = EQ(x, 1)
    with pytest.raises(ValueError, match=r"Variable x expands into too many binary variables"):
        q._check_variables(con)


@pytest.mark.parametrize(
    ("encoding", "accepted_bounds", "rejected_bounds"),
    [
        (Bitwise, (0, 2**32 - 1), (0, 2**32)),
        (OneHot, (0, 31), (0, 32)),
        (DomainWall, (0, 32), (0, 33)),
    ],
)
def test_check_variables_accepts_32_binary_variables_and_rejects_33(encoding, accepted_bounds, rejected_bounds):
    accepted = Variable("x", Domain.INTEGER, bounds=accepted_bounds, encoding=encoding)
    QUBO("test")._check_variables(EQ(accepted, 1))

    rejected = Variable("y", Domain.INTEGER, bounds=rejected_bounds, encoding=encoding)
    con = EQ(rejected, 1)
    q = QUBO("test")
    with pytest.raises(ValueError, match=r"Variable y expands into too many binary variables \(33\)"):
        q._check_variables(con)


def test_check_variables_error_suggests_bitwise_for_other_encodings():
    x = Variable("x", Domain.INTEGER, bounds=(0, 40), encoding=OneHot)
    con = EQ(x, 1)
    q = QUBO("test")
    expected = (
        "Variable x expands into too many binary variables (41) under the One-Hot encoding, the maximum supported"
        " being 32. Set tighter bounds on the variable (or a coarser precision for real variables), or use a more"
        " compact encoding such as Bitwise."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(expected)}$"):
        q._check_variables(con)


def test_check_variables_error_does_not_suggest_bitwise_for_bitwise():
    x = Variable("x", Domain.INTEGER, bounds=(0, 2**40), encoding=Bitwise)
    con = EQ(x, 1)
    q = QUBO("test")
    expected = (
        "Variable x expands into too many binary variables (41) under the Bitwise encoding, the maximum supported"
        " being 32. Set tighter bounds on the variable (or a coarser precision for real variables)."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(expected)}$"):
        q._check_variables(con)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bounds": (0, math.inf)},
        {"bounds": (-1e308, 1e308)},
        {"bounds": (0, 1e10), "precision": 1e-300},
    ],
)
def test_check_variables_rejects_real_variables_with_an_infinite_span(kwargs):
    x = Variable("x", Domain.REAL, **kwargs)
    con = EQ(x, 1)
    q = QUBO("test")
    with pytest.raises(ValueError, match=r"Variable x expands into too many binary variables \(inf\)"):
        q._check_variables(con)


def test_check_variables_rejects_one_hot_but_accepts_bitwise_at_the_same_precision():
    one_hot = Variable("x", Domain.REAL, bounds=(0, 1), encoding=OneHot, precision=1e-2)
    con = EQ(one_hot, 1)
    q = QUBO("test")
    with pytest.raises(ValueError, match=r"Variable x expands into too many binary variables"):
        q._check_variables(con)

    bitwise = Variable("y", Domain.REAL, bounds=(0, 1), encoding=Bitwise, precision=1e-2)
    q._check_variables(EQ(bitwise, 1))
    assert "y" in q.continuous_vars


def test_to_qubo_rejects_a_bounded_one_hot_variable_that_is_too_wide():
    x = Variable("x", Domain.INTEGER, bounds=(0, 40), encoding=OneHot)
    m = Model("m")
    m.set_objective(x)
    m.add_constraint("c", EQ(x, 3))

    with pytest.raises(ValueError, match=r"Variable x expands into too many binary variables"):
        m.to_qubo()


def test_check_variables_accepts_a_rejected_variable_once_its_bounds_are_tightened():
    x = Variable("x", Domain.INTEGER, bounds=(0, 40), encoding=OneHot)
    con = EQ(x, 1)
    q = QUBO("test")
    with pytest.raises(ValueError, match=r"Variable x expands into too many binary variables"):
        q._check_variables(con)

    x.set_bounds(0, 10)
    q._check_variables(con)

    assert x.num_binary_equivalent() == 11
    assert "x" in q.continuous_vars


def test_add_constraint_rejects_a_slack_variable_that_expands_into_too_many_binary_variables():
    x = Variable("x", Domain.INTEGER, bounds=(0, 10**6))
    y = Variable("y", Domain.INTEGER, bounds=(0, 10**6))
    con = GEQ(10**6 * x + (10**6 + 1) * y, 5)
    q = QUBO("q")
    with pytest.raises(ValueError, match=r"Variable c_slack expands into too many binary variables"):
        q.add_constraint("c", con)


def test_check_variables_accepts_a_wide_range_of_values_under_a_compact_encoding():
    """Bitwise needs only log2 of the range, so a range far wider than the limit is still encodable."""
    q = QUBO("test")
    x = Variable("x", Domain.INTEGER, bounds=(0, 2**20), encoding=Bitwise)

    q._check_variables(EQ(x, 1))

    assert x.num_binary_equivalent() <= model_module._MAX_BINARY_VARS
    assert "x" in q.continuous_vars


def test_check_variables_accepts_a_real_variable_with_a_workable_precision():
    q = QUBO("test")
    x = Variable("x", Domain.REAL, bounds=(0, 1), precision=1e-2)

    q._check_variables(EQ(x, 1))

    assert "x" in q.continuous_vars


# ---------- constraint penalties agree with the feasible set ----------


def _min_penalty_by_value(x, comparison, penalization="slack"):
    """Build a QUBO whose objective is nothing but one constraint's penalty.

    Returns ``{value of x: lowest penalty reachable at that value}``, minimising over every slack and
    auxiliary binary variable. A correct slack penalty is 0 exactly on the feasible values of ``x``.
    """
    m = Model("m")
    m.set_objective(0 * x)
    m.add_constraint("c", comparison)
    term = m.to_qubo(penalization=penalization).qubo_objective.term

    x_term = x.to_binary()
    bins = sorted(set(term.variables()) | set(x_term.variables()), key=lambda v: v.label)
    penalties: dict[float, float] = {}
    for i in range(2 ** len(bins)):
        assignment = {v: (i >> k) & 1 for k, v in enumerate(bins)}
        value = x_term.evaluate({v: assignment[v] for v in x_term.variables()})
        penalty = term.evaluate(assignment)
        penalties[value] = min(penalties.get(value, float("inf")), penalty)
    return penalties


_STRICT_INEQUALITY_XFAIL = pytest.mark.xfail(
    reason="unbalanced penalization treats strict inequalities as non-strict: `x > 0` does not penalise x == 0",
    strict=True,
)


@pytest.mark.parametrize(
    ("name", "operation", "rhs", "feasible"),
    [
        ("x >= 0", GEQ, 0, {0, 1, 2, 3}),
        ("x >= 2", GEQ, 2, {2, 3}),
        ("x >= -2", GEQ, -2, {-2, -1, 0, 1, 2, 3}),
        ("x <= 0", LEQ, 0, {-3, -2, -1, 0}),
        ("x <= -2", LEQ, -2, {-3, -2}),
        ("x == 1", EQ, 1, {1}),
        ("x == -2", EQ, -2, {-2}),
        ("x > 0", GT, 0, {1, 2, 3}),
        ("x < 0", LT, 0, {-3, -2, -1}),
    ],
)
def test_slack_penalty_vanishes_exactly_on_the_feasible_set(name, operation, rhs, feasible):
    # The defining property of a slack penalty: zero on every feasible value of x, strictly positive
    # on every infeasible one. A wrong sign, a wrong slack range or a mirrored comparison all break it.
    x = Variable("x", Domain.INTEGER, bounds=(-3, 3), encoding=Bitwise)

    penalties = _min_penalty_by_value(x, operation(x, rhs))

    assert set(penalties) == set(range(-3, 4))
    for value, penalty in sorted(penalties.items()):
        if value in feasible:
            assert penalty == pytest.approx(0), f"{name}: feasible x={value} was penalised ({penalty})"
        else:
            assert penalty > 0, f"{name}: infeasible x={value} was not penalised"


@pytest.mark.parametrize(
    ("name", "operation", "rhs", "feasible"),
    [
        ("x >= 0", GEQ, 0, {0, 1, 2, 3}),
        ("x >= 2", GEQ, 2, {2, 3}),
        ("x <= 0", LEQ, 0, {-3, -2, -1, 0}),
        ("x <= -2", LEQ, -2, {-3, -2}),
        pytest.param("x > 0", GT, 0, {1, 2, 3}, marks=_STRICT_INEQUALITY_XFAIL),
        pytest.param("x < 0", LT, 0, {-3, -2, -1}, marks=_STRICT_INEQUALITY_XFAIL),
    ],
)
def test_unbalanced_penalty_is_positive_off_the_feasible_set(name, operation, rhs, feasible):
    # Unbalanced penalization deliberately does not vanish across the whole feasible set (it keeps
    # rewarding slack), so only the infeasible half can be pinned down. A mirrored comparison still
    # shows up here, because the violated values would come out free.
    x = Variable("x", Domain.INTEGER, bounds=(-3, 3), encoding=Bitwise)

    penalties = _min_penalty_by_value(x, operation(x, rhs), penalization="unbalanced")

    for value, penalty in sorted(penalties.items()):
        if value not in feasible:
            assert penalty > 0, f"{name}: infeasible x={value} was not penalised"


def test_slack_penalty_does_not_mirror_geq_into_leq():
    # `x >= 0` and `x <= 0` share a slack construction and differ only by the sign of the slack term,
    # so a copy-paste between the two branches makes them collapse onto the same penalty.
    x = Variable("x", Domain.INTEGER, bounds=(-3, 3), encoding=Bitwise)

    geq = _min_penalty_by_value(x, GEQ(x, 0))
    leq = _min_penalty_by_value(x, LEQ(x, 0))

    assert geq != leq
    assert geq[3] == pytest.approx(0)
    assert geq[-3] > 0
    assert leq[-3] == pytest.approx(0)
    assert leq[3] > 0


@pytest.mark.parametrize(
    ("domain", "bounds"),
    [
        (Domain.POSITIVE_INTEGER, (0, 3)),
        (Domain.POSITIVE_INTEGER, (2, 5)),
        (Domain.INTEGER, (-3, 3)),
        (Domain.INTEGER, (-5, -1)),
    ],
)
@pytest.mark.parametrize("operation", [GEQ, LEQ])
def test_slack_penalty_matches_feasible_set_across_domains(domain, bounds, operation):
    # The same property, over shifted and negative ranges: the slack bound is derived from the term's
    # limits, so an off-by-one there shows up as a feasible value that costs something.
    lower, upper = bounds
    threshold = (lower + upper) // 2
    x = Variable("x", domain, bounds=bounds, encoding=Bitwise)

    penalties = _min_penalty_by_value(x, operation(x, threshold))

    for value, penalty in sorted(penalties.items()):
        feasible = value >= threshold if operation is GEQ else value <= threshold
        if feasible:
            assert penalty == pytest.approx(0), f"feasible x={value} was penalised ({penalty})"
        else:
            assert penalty > 0, f"infeasible x={value} was not penalised"


@pytest.mark.parametrize(
    ("name", "operation", "coefficient", "rhs", "feasible"),
    [
        ("2.5x <= 4.9", LEQ, 2.5, 4.9, {-3, -2, -1, 0, 1}),
        ("2.5x >= -4.9", GEQ, 2.5, -4.9, {-1, 0, 1, 2, 3}),
        ("0.3x <= 0.1", LEQ, 0.1 + 0.2, 0.1, {-3, -2, -1, 0}),
        ("2.5x == -5.0", EQ, 2.5, -5.0, {-2}),
        ("0.3x == 0.6", EQ, 0.1 + 0.2, 0.6, {2}),
        ("2.5x < 5.0", LT, 2.5, 5.0, {-3, -2, -1, 0, 1}),
        ("2.5x > -2.5", GT, 2.5, -2.5, {0, 1, 2, 3}),
    ],
)
def test_slack_penalty_vanishes_exactly_on_real_valued_feasible_set(name, operation, coefficient, rhs, feasible):
    # Real coefficients are rescaled to integers before the penalty is built. With an integer slack on the raw
    # coefficients, feasible values whose distance to the bound is not an integer would still be penalised.
    x = Variable("x", Domain.INTEGER, bounds=(-3, 3), encoding=Bitwise)

    penalties = _min_penalty_by_value(x, operation(coefficient * x, rhs))

    for value, penalty in sorted(penalties.items()):
        if value in feasible:
            assert penalty == pytest.approx(0), f"{name}: feasible x={value} was penalised ({penalty})"
        else:
            assert penalty > 0, f"{name}: infeasible x={value} was not penalised"


def _min_energy_by_items(qubo, *items):
    """Lowest energy of ``qubo`` at each assignment of ``items``, minimising over every other variable."""
    term = qubo.qubo_objective.term
    # An item whose coefficient was rounded to zero no longer appears in the QUBO, but still takes both values
    bins = list({*items, *term.variables()})
    energies = {}
    for i in range(2 ** len(bins)):
        assignment = {v: (i >> k) & 1 for k, v in enumerate(bins)}
        key = tuple(assignment[item] for item in items)
        energies[key] = min(energies.get(key, np.inf), term.evaluate(assignment))
    return energies


def test_max_slack_bits_rounds_coefficients():
    # Kept exact, 2.53a + 1.01b <= 3.1 becomes 253a + 101b <= 310 and needs a 9 bit slack. Within 4 bits it is scaled by
    # 3 instead, becoming 8a + 3b <= 9 with the bound lowered by the 0.03 that 1.01 was rounded down, which needs 4 bits
    # and still only excludes a = b = 1.
    a, b = BinaryVariable("a"), BinaryVariable("b")
    m = Model("m")
    m.set_objective(0 * a)
    m.add_constraint("c", LEQ(2.53 * a + 1.01 * b, 3.1))

    exact = m.to_qubo()
    rounded = m.to_qubo(max_slack_bits=4)
    penalties = _min_energy_by_items(rounded, a, b)

    assert len(exact.variables()) == 2 + 9
    assert len(rounded.variables()) == 2 + 4
    assert penalties[1, 1] > 0
    for key in [(0, 0), (0, 1), (1, 0)]:
        assert penalties[key] == pytest.approx(0), f"feasible (a, b)={key} was penalised"


@pytest.mark.parametrize(
    ("constraint", "feasible"),
    [
        # Rounded to the nearest integer at scale 10 these would be 10a + 10b <= 21 and 10a + 10b >= 11, admitting an
        # infeasible assignment
        (lambda a, b: LEQ(1.04 * a + 1.04 * b, 2.07), {(0, 0), (0, 1), (1, 0)}),
        (lambda a, b: GEQ(1.04 * a + 1.04 * b, 1.05), {(1, 1)}),
    ],
)
def test_rounded_coefficients_never_admit_an_infeasible_assignment(constraint, feasible):
    a, b = BinaryVariable("a"), BinaryVariable("b")
    m = Model("m")
    m.set_objective(0 * a)
    m.add_constraint("c", constraint(a, b))

    penalties = _min_energy_by_items(m.to_qubo(max_slack_bits=5), a, b)

    for key, penalty in penalties.items():
        if key in feasible:
            assert penalty == pytest.approx(0), f"feasible (a, b)={key} was penalised"
        else:
            assert penalty > 0, f"infeasible (a, b)={key} was not penalised"


def test_slack_penalty_is_in_the_constraints_units():
    # The Lagrange multiplier is calibrated in the constraint's own units, so rescaling the constraint to integers must
    # not change its penalty: a tenth of the constraint costs a hundredth as much.
    a, b = BinaryVariable("a"), BinaryVariable("b")
    integer, real = Model("integer"), Model("real")
    integer.set_objective(0 * a)
    real.set_objective(0 * a)
    integer.add_constraint("c", LEQ(2 * a + 3 * b, 4))
    real.add_constraint("c", LEQ(0.2 * a + 0.3 * b, 0.4))

    integer_penalties = _min_energy_by_items(integer.to_qubo(), a, b)
    real_penalties = _min_energy_by_items(real.to_qubo(), a, b)

    assert integer_penalties[1, 1] > 0
    for key, penalty in integer_penalties.items():
        assert real_penalties[key] == pytest.approx(penalty / 100), f"(a, b)={key}"


def test_non_terminating_coefficients_keep_feasible_assignments_on_the_bound():
    # a/3 + 2b/3 <= 2/3 has no exact decimal form, but scaled by the common denominator 3 it becomes a + 2b <= 2
    # exactly, instead of being rounded to one that excludes b = 1 although it lies exactly on the bound.
    a, b = BinaryVariable("a"), BinaryVariable("b")
    m = Model("m")
    m.set_objective(0 * a)
    m.add_constraint("c", LEQ(a / 3 + 2 * b / 3, 2 / 3))

    penalties = _min_energy_by_items(m.to_qubo(), a, b)

    assert penalties[0, 1] == pytest.approx(0)
    assert penalties[1, 1] > 0


@pytest.mark.parametrize("max_slack_bits", [12, 26])
def test_many_slack_bits_do_not_take_fractions_for_integers(max_slack_bits):
    # Scaled by a large power of ten, a relative tolerance alone would take a/3 for an integer and round each value to
    # the nearest on its own, excluding b = 1 although it lies exactly on the bound
    a, b = BinaryVariable("a"), BinaryVariable("b")
    m = Model("m")
    m.set_objective(0 * a)
    m.add_constraint("c", LEQ(a / 3 + 2 * b / 3, 2 / 3))

    penalties = _min_energy_by_items(m.to_qubo(max_slack_bits=max_slack_bits), a, b)

    assert penalties[0, 1] == pytest.approx(0)
    assert penalties[1, 1] > 0


def test_max_slack_bits_is_capped_at_float64_resolution():
    # Within 60 bits, pi and e would be scaled until taken for integers and need a slack whose squared penalty float64
    # cannot represent. Capped at 26 bits, the integer form stays within 2**26.
    a, b = BinaryVariable("a"), BinaryVariable("b")
    m = Model("m")
    m.set_objective(0 * a)
    m.add_constraint("c", LEQ(np.pi * a + np.e * b, 5))

    qubo = m.to_qubo(max_slack_bits=60)

    assert len(qubo.variables()) <= 2 + 26


def test_real_valued_coefficients_are_rounded_to_fit_twelve_slack_bits_by_default():
    # 3.14159a + 2.71828b + c <= 4 has no exact form within 12 slack bits, so it is scaled by 500, the leading digit of
    # the largest scale within the budget, and rounded to 1571a + 1359b + 500c <= 1999: an 11 bit slack, with the same
    # feasible assignments
    a, b, c = BinaryVariable("a"), BinaryVariable("b"), BinaryVariable("c")
    m = Model("m")
    m.set_objective(0 * a)
    m.add_constraint("c", LEQ(np.pi * a + np.e * b + c, 4))

    qubo = m.to_qubo()
    penalties = _min_energy_by_items(qubo, a, b, c)

    assert len(qubo.variables()) == 3 + 11
    for key, penalty in penalties.items():
        if np.pi * key[0] + np.e * key[1] + key[2] <= 4:
            assert penalty == pytest.approx(0), f"feasible (a, b, c)={key} was penalised"
        else:
            assert penalty > 0, f"infeasible (a, b, c)={key} was not penalised"


@pytest.mark.parametrize(
    ("constraint", "max_slack_bits"),
    [
        (lambda a, b: LEQ(a / 3 + b / 3, 2 / 3), None),
        # Rounded up to integers this would become a + b <= 0, excluding three feasible assignments
        (lambda a, b: LEQ(0.7 * a + 0.2 * b, 0.9), 1),
    ],
)
def test_constraint_that_never_binds_is_dropped_without_rounding(monkeypatch, constraint, max_slack_bits):
    a, b = BinaryVariable("a"), BinaryVariable("b")
    m = Model("m")
    m.set_objective(0 * a)
    m.add_constraint("c", constraint(a, b))
    warning = MagicMock()
    monkeypatch.setattr(model_module.logger, "warning", warning)

    qubo = m.to_qubo(max_slack_bits=max_slack_bits)

    assert qubo.constraints == []
    warning.assert_called_once()
    assert "always feasible" in warning.call_args.args[0]


def test_constant_constraint_is_not_reported_as_real_valued(monkeypatch):
    h = Constant(-0.5)
    warning = MagicMock()
    monkeypatch.setattr(model_module.logger, "warning", warning)

    result = QUBO._to_integer_constraint("c", h, ComparisonOperation.LEQ)

    assert result == (h, 1, ComparisonOperation.LEQ)
    warning.assert_not_called()


@pytest.mark.parametrize("has_constraint", [True, False])
def test_non_positive_max_slack_bits_is_rejected(has_constraint):
    a = BinaryVariable("a")
    m = Model("m")
    m.set_objective(0 * a)
    if has_constraint:
        m.add_constraint("c", LEQ(0.5 * a, 0.25))

    with pytest.raises(ValueError, match=r"max_slack_bits must be positive"):
        m.to_qubo(max_slack_bits=0)


def test_add_constraint_rejects_non_positive_max_slack_bits():
    a = BinaryVariable("a")
    con = LEQ(0.5 * a, 0.25)
    q = QUBO("q")

    with pytest.raises(ValueError, match=r"max_slack_bits must be positive"):
        q.add_constraint("c", con, max_slack_bits=0)


def test_tiny_real_valued_coefficients_are_not_taken_for_zero():
    a = BinaryVariable("a")
    m = Model("m")
    m.set_objective(0 * a)
    m.add_constraint("c", LEQ(1e-11 * a, 5e-12))

    term = m.to_qubo().qubo_objective.term

    assert term.evaluate({a: 0}) == pytest.approx(0)
    assert term.evaluate({a: 1}) > 0


def test_real_valued_knapsack_qubo_minimum_is_model_optimum():
    # Overfilling by 0.1 used to cost less than the value it gained, while the feasible optimum was charged for the
    # leftover capacity its integer slack could not fill.
    a, b = BinaryVariable("a"), BinaryVariable("b")
    m = Model("knapsack")
    m.set_objective(3 * a + 2 * b, sense=ObjectiveSense.MAXIMIZE)
    m.add_constraint("capacity", LEQ(2.5 * a + 2.5 * b, 4.9))

    energies = _min_energy_by_items(m.to_qubo(), a, b)

    assert min(energies, key=energies.get) == (1, 0)


def test_tiny_coefficient_is_not_rounded_to_zero():
    # Rounded to zero, 1e-4 would have to raise the bound of a + 1e-4b <= 1 for every assignment, excluding a = 1
    # entirely. Rounded up to one instead it becomes 100a + b <= 100, which keeps exactly the feasible assignments.
    a, b = BinaryVariable("a"), BinaryVariable("b")
    m = Model("m")
    m.set_objective(0 * a)
    m.add_constraint("c", LEQ(a + 1e-4 * b, 1))

    penalties = _min_energy_by_items(m.to_qubo(), a, b)

    assert penalties[1, 1] > 0
    for key in [(0, 0), (0, 1), (1, 0)]:
        assert penalties[key] == pytest.approx(0), f"feasible (a, b)={key} was penalised"


@pytest.mark.parametrize(
    ("operation", "holds", "coefficients", "rhs", "max_slack_bits", "exact"),
    [
        # Exact within the default slack bits, so the integer form keeps exactly the same feasible assignments
        (LEQ, operator.le, [2.5, 2.5, 1.25], 4.9, None, True),
        (GEQ, operator.ge, [1.25, -0.75, 2.0], 1.5, None, True),
        (LT, operator.lt, [0.01, 0.02, -0.03], 0.0, None, True),
        (GT, operator.gt, [-1.5, 3.25, 0.125], 1.75, None, True),
        # Rounding the small coefficients away and moving the bound past their error would exclude every assignment,
        # so these are retried at the finest scale, where they are exact
        (LEQ, operator.le, [100, 0.5, 100, -0.5], -0.5, None, True),
        (GEQ, operator.ge, [-0.001, -0.001, -1, 0.001], 0.001, None, True),
        (LT, operator.lt, [1, -0.001, -0.001], -0.001, None, True),
        (GT, operator.gt, [0.001, 0.001, -1], 0.001, None, True),
        # Rounded, which may exclude feasible assignments close to the bound, but never admits an infeasible one
        (GEQ, operator.ge, [100, 0.5, -0.7], 99.6, None, True),
        (LEQ, operator.le, [0.3, 0.3], 0.5, 1, False),
        (LEQ, operator.le, [np.pi, np.e, -1 / 3], 2.5, None, False),
        (LT, operator.lt, [0.123456, -0.654321, 0.5], 0.1, None, False),
        (GT, operator.gt, [1000, -0.001, 0.37], 0.2, None, False),
    ],
)
def test_slack_penalty_agrees_with_real_valued_feasible_set(
    monkeypatch, operation, holds, coefficients, rhs, max_slack_bits, exact
):
    items = [BinaryVariable(f"x{i}") for i in range(len(coefficients))]
    m = Model("m")
    m.set_objective(0 * items[0])
    m.add_constraint("c", operation(sum(c * x for c, x in zip(coefficients, items, strict=True)), rhs))
    warning = MagicMock()
    monkeypatch.setattr(model_module.logger, "warning", warning)

    penalties = _min_energy_by_items(m.to_qubo(max_slack_bits=max_slack_bits), *items)

    # Decided on the decimals as written, since float64 sums can land either side of a bound they lie on
    feasible = {
        key
        for key in penalties
        if holds(sum(Fraction(str(c)) * k for c, k in zip(coefficients, key, strict=True)), Fraction(str(rhs)))
    }
    for key, penalty in penalties.items():
        if key not in feasible:
            assert penalty > 0, f"infeasible {key} was not penalised"
        elif exact:
            assert penalty == pytest.approx(0, abs=1e-6), f"feasible {key} was penalised ({penalty})"
    assert min(penalties[key] for key in feasible) == pytest.approx(0, abs=1e-6)
    assert warning.called is not exact


@pytest.mark.parametrize(
    "constraint",
    [
        # Only a = b = 1 is feasible, lying exactly on the bound, which rounding at any scale moves past
        lambda a, b: LEQ(-np.pi * a - np.e * b, -(np.pi + np.e)),
        lambda a, b: GEQ(np.pi * a + np.e * b, np.pi + np.e),
    ],
)
def test_constraint_that_no_scale_can_round_keeps_its_real_coefficients(constraint):
    a, b = BinaryVariable("a"), BinaryVariable("b")
    m = Model("m")
    m.set_objective(0 * a)
    m.add_constraint("c", constraint(a, b))

    penalties = _min_energy_by_items(m.to_qubo(), a, b)

    assert penalties[1, 1] == pytest.approx(0)
    for key in [(0, 0), (0, 1), (1, 0)]:
        assert penalties[key] > 0, f"infeasible (a, b)={key} was not penalised"


@pytest.mark.parametrize(
    "constraint",
    [
        lambda a, b: LEQ(0.5 * a + 0.5 * b, -0.1),
        lambda a, b: GEQ(0.5 * a + 0.5 * b, 1.1),
        lambda a, b: LT(0.5 * a + 0.5 * b, 0),
        lambda a, b: GT(0.5 * a + 0.5 * b, 1),
        # Rounding 0.5 to 0 next to 100 also excludes every assignment, but so does the original constraint
        lambda a, b: LEQ(100 * a + 0.5 * b, -0.1),
    ],
)
def test_unsatisfiable_real_valued_constraint_is_rejected(constraint):
    a, b = BinaryVariable("a"), BinaryVariable("b")
    m = Model("m")
    m.set_objective(0 * a)
    m.add_constraint("c", constraint(a, b))

    with pytest.raises(ValueError, match=r"unsatisfiable"):
        m.to_qubo()


# ---------------------------------------------------------------------------
# Regression tests for the qubo_objective cache. The property memoizes an
# expensive build and only rebuilds when the objective or the constraints
# change. These tests populate the cache, then mutate the model, and assert the
# next read reflects the change (i.e. the cache is not served stale), comparing
# against an independently, freshly-built QUBO.
# ---------------------------------------------------------------------------


def test_qubo_objective_cache_is_consistent_across_repeated_reads():
    x = BinaryVariable("x")
    y = BinaryVariable("y")
    q = QUBO("q")
    q.set_objective(2 * x + 3 * y)

    first = q.qubo_objective
    second = q.qubo_objective

    # repeated reads without mutation must be consistent (and are served from cache)
    assert first is second
    assert first.term == second.term


def test_qubo_objective_cache_refreshes_after_set_objective():
    x = BinaryVariable("x")
    y = BinaryVariable("y")

    q = QUBO("q")
    q.set_objective(2 * x)
    before = q.qubo_objective.term  # populate the cache

    q.set_objective(3 * y)  # replacing the objective must invalidate the cache
    after = q.qubo_objective.term

    assert after != before

    reference = QUBO("ref")
    reference.set_objective(3 * y)
    assert after == reference.qubo_objective.term


def test_qubo_objective_cache_refreshes_after_add_constraint():
    x = BinaryVariable("x")
    y = BinaryVariable("y")

    q = QUBO("q")
    q.set_objective(x + y)
    before = q.qubo_objective.term  # populate the cache without any penalties

    q.add_constraint("c", EQ(x + y, 1))  # folds a penalty into the objective
    after = q.qubo_objective.term

    assert after != before  # the penalty must now be part of the objective

    reference = QUBO("ref")
    reference.set_objective(x + y)
    reference.add_constraint("c", EQ(x + y, 1))
    assert after == reference.qubo_objective.term


def test_qubo_objective_cache_reflects_multiple_mutations_in_sequence():
    x = BinaryVariable("x")
    y = BinaryVariable("y")

    q = QUBO("q")
    q.set_objective(x + y)
    _ = q.qubo_objective  # populate
    q.add_constraint("c1", EQ(x, 0))
    _ = q.qubo_objective  # populate again, now with one constraint
    q.add_constraint("c2", EQ(y, 1))
    final = q.qubo_objective.term

    reference = QUBO("ref")
    reference.set_objective(x + y)
    reference.add_constraint("c1", EQ(x, 0))
    reference.add_constraint("c2", EQ(y, 1))
    assert final == reference.qubo_objective.term


def test_qubo_objective_cache_matches_uncached_read_on_encoded_variable():
    # A QUBO with an encoded (integer) variable exercises the already-binary
    # objective path; the cached read must equal a fresh to_qubo() build.
    q = QUBO("q")
    v = Variable("v", Domain.POSITIVE_INTEGER, encoding=OneHot, bounds=(0, 2))
    q.set_objective(v + v**2)
    q.add_constraint("c", EQ(v, 1))

    cached = q.qubo_objective.term
    assert q.qubo_objective.term == cached  # stable across reads
    assert cached == q.to_qubo().qubo_objective.term
