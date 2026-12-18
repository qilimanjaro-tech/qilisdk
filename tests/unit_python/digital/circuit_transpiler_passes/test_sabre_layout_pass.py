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

import itertools
import math
import random
from itertools import starmap
from unittest.mock import MagicMock

import pytest
from rustworkx import PyGraph

from qilisdk.digital import (
    CNOT,
    CZ,
    RX,
    RY,
    RZ,
    SWAP,
    U1,
    U2,
    U3,
    Adjoint,
    Circuit,
    Controlled,
    Exponential,
    Gate,
    H,
    M,
    S,
    T,
    X,
    Y,
    Z,
)
from qilisdk.digital.circuit_transpiler_passes.sabre_layout_pass import SabreLayoutPass
from qilisdk.digital.circuit_transpiler_passes.transpilation_context import TranspilationContext


def make_graph(edges, nodes=None):
    graph = PyGraph()
    if nodes is None:
        if edges:
            max_node = max(starmap(max, edges))
            nodes = range(max_node + 1)
        else:
            nodes = []
    graph.add_nodes_from(nodes)
    for u, v in edges:
        graph.add_edge(u, v, None)
    return graph


def test_sabre_layout_accepts_edge_list_topology():
    layout_pass = SabreLayoutPass([(0, 1), (1, 2)], num_trials=1, seed=0)
    circuit = Circuit(2)
    circuit.add(CZ(0, 1))

    out = layout_pass.run(circuit)

    assert out is not None
    assert out.nqubits == 3
    assert layout_pass.last_layout is not None
    assert len(layout_pass.last_layout) == circuit.nqubits


def test_sabre_layout_rejects_empty_topology():
    topology = PyGraph()
    layout_pass = SabreLayoutPass(topology)
    circuit = Circuit(1)
    with pytest.raises(ValueError, match="Coupling graph has no nodes"):
        layout_pass.run(circuit)


def test_sabre_layout_raises_when_circuit_needs_more_qubits():
    topology = make_graph([(0, 1)], nodes=range(2))
    layout_pass = SabreLayoutPass(topology)
    circuit = Circuit(3)
    with pytest.raises(ValueError, match="circuit needs 3 qubits"):
        layout_pass.run(circuit)


def test_sabre_layout_identity_when_no_two_qubit_gates():
    topology = make_graph([(0, 1), (1, 2)])
    layout_pass = SabreLayoutPass(topology, seed=123)
    context = TranspilationContext()
    layout_pass.attach_context(context)

    circuit = Circuit(2)
    circuit.add(RX(0, theta=0.1))
    circuit.add(RY(1, theta=0.2))

    out = layout_pass.run(circuit)

    assert out is not None
    assert out.nqubits == 3
    assert [gate.qubits for gate in out.gates] == [(0,), (1,)]
    assert layout_pass.last_layout == [0, 1]
    assert math.isclose(layout_pass.last_score, 0.0)
    assert context.initial_layout == [0, 1]
    assert context.circuits == {}

    # Original circuit untouched
    assert [gate.qubits for gate in circuit.gates] == [(0,), (1,)]


def test_sabre_layout_retargets_generic_gate_set_and_updates_diagnostics():
    topology = make_graph([(0, 1), (1, 2), (2, 3), (3, 4)])
    layout_pass = SabreLayoutPass(topology, num_trials=1, seed=7, lookahead_size=2)
    context = TranspilationContext()
    layout_pass.attach_context(context)

    circuit = Circuit(4)
    circuit.add(H(0))
    circuit.add(S(1))
    circuit.add(T(2))
    circuit.add(X(3))
    circuit.add(Y(0))
    circuit.add(Z(1))
    circuit.add(RX(2, theta=0.1))
    circuit.add(RY(3, theta=0.2))
    circuit.add(RZ(0, phi=0.3))
    circuit.add(U1(1, phi=0.4))
    circuit.add(U2(2, phi=0.5, gamma=0.6))
    circuit.add(U3(3, theta=0.7, phi=0.8, gamma=0.9))
    circuit.add(CNOT(0, 1))
    circuit.add(CZ(2, 3))
    circuit.add(SWAP(1, 2))
    circuit.add(Controlled(0, 2, basic_gate=RY(3, theta=1.1)))
    circuit.add(Adjoint(RX(0, theta=1.2)))
    circuit.add(Exponential(RZ(1, phi=1.3)))
    circuit.add(M(3))

    out = layout_pass.run(circuit)

    assert out.nqubits == 5
    assert len(out.gates) == len(circuit.gates)
    assert all(type(o) is type(i) for o, i in zip(out.gates, circuit.gates))
    assert layout_pass.last_layout is not None
    for in_gate, out_gate in zip(circuit.gates, out.gates):
        mapped_qubits = tuple(layout_pass.last_layout[q] for q in in_gate.qubits)
        assert out_gate.qubits == mapped_qubits
    assert layout_pass.last_layout is not None
    assert len(layout_pass.last_layout) == circuit.nqubits
    assert sorted(layout_pass.last_layout) == sorted(set(layout_pass.last_layout))
    assert layout_pass.last_score is not None
    assert context.initial_layout == layout_pass.last_layout
    assert any(key.startswith("SabreLayoutPass") for key in context.circuits)


def test_sabre_layout_records_layout_without_applying_it():
    topology = make_graph([(0, 1), (1, 2), (2, 3), (3, 4)])
    layout_pass = SabreLayoutPass(topology, seed=2, apply_layout=False)
    context = TranspilationContext()
    layout_pass.attach_context(context)

    circuit = Circuit(3)
    circuit.add(H(0))
    circuit.add(CNOT(0, 1))
    circuit.add(CNOT(0, 2))

    out = layout_pass.run(circuit)

    # Circuit comes back untouched, so the router applies the mapping instead.
    assert out is circuit
    assert [gate.qubits for gate in out.gates] == [(0,), (0, 1), (0, 2)]
    assert layout_pass.last_layout is not None
    assert len(layout_pass.last_layout) == circuit.nqubits
    assert context.initial_layout == layout_pass.last_layout
    assert context.layout_applied is False


def test_sabre_layout_marks_layout_as_applied_by_default():
    topology = make_graph([(0, 1), (1, 2)])
    layout_pass = SabreLayoutPass(topology, seed=0)
    context = TranspilationContext()
    layout_pass.attach_context(context)

    circuit = Circuit(2)
    circuit.add(CZ(0, 1))

    layout_pass.run(circuit)

    assert context.layout_applied is True


def test_sabre_layout_without_two_qubit_gates_honours_apply_layout():
    topology = make_graph([(0, 1), (1, 2)])
    layout_pass = SabreLayoutPass(topology, seed=1, apply_layout=False)
    context = TranspilationContext()
    layout_pass.attach_context(context)

    circuit = Circuit(2)
    circuit.add(RX(0, theta=0.1))

    out = layout_pass.run(circuit)

    assert out is circuit
    assert context.initial_layout == [0, 1]
    assert context.layout_applied is False


def test_sabre_layout_handles_sparse_physical_indices():
    topology = PyGraph()
    topology.add_nodes_from(range(5))
    for node in (3, 1):
        topology.remove_node(node)
    topology.add_edge(0, 2, None)
    topology.add_edge(2, 4, None)
    assert sorted(topology.node_indices()) == [0, 2, 4]

    layout_pass = SabreLayoutPass(topology, num_trials=1, seed=5)

    circuit = Circuit(2)
    circuit.add(CZ(0, 1))

    out = layout_pass.run(circuit)

    assert out.nqubits >= 5
    assert layout_pass.last_layout is not None
    assert set(layout_pass.last_layout).issubset({0, 2, 4})
    assert len(set(layout_pass.last_layout)) == circuit.nqubits
    assert all(q in {0, 2, 4} for gate in out.gates for q in gate.qubits)


def _line_graph(num_nodes: int) -> PyGraph:
    graph = PyGraph()
    graph.add_nodes_from(range(num_nodes))
    for i in range(num_nodes - 1):
        graph.add_edge(i, i + 1, None)
    return graph


def _circuit_with_cz() -> Circuit:
    circuit = Circuit(3)
    circuit.add(CZ(0, 2))
    return circuit


def test_layout_breaks_when_no_candidates(monkeypatch):
    graph = _line_graph(3)
    layout_pass = SabreLayoutPass(graph, lookahead_size=1, seed=0)
    circuit = _circuit_with_cz()

    # Force all logical qubits onto the same physical node so touched_phys contains a single entry.
    monkeypatch.setattr(layout_pass, "_random_initial_layout", lambda *_args: [0, 0, 0])

    layout_pass.run(circuit)
    assert layout_pass.last_layout is not None


def test_layout_handles_empty_extended_set(monkeypatch):
    graph = _line_graph(3)
    layout_pass = SabreLayoutPass(graph, lookahead_size=0, seed=0)
    circuit = _circuit_with_cz()

    layout_pass.run(circuit)

    assert layout_pass.last_layout is not None


def test_layout_tie_break(monkeypatch):
    graph = _line_graph(3)
    layout_pass = SabreLayoutPass(graph, lookahead_size=1, seed=0)
    circuit = _circuit_with_cz()

    # Both edges next to the CZ endpoints shorten it equally, so their scores tie.
    monkeypatch.setattr(random.Random, "random", lambda self: 0.4)

    layout_pass.run(circuit)

    assert layout_pass.last_layout is not None


def test_sabre_layout_simulation_breaks_on_degenerate_no_candidate_case() -> None:
    graph = make_graph([], nodes=[0, 1])
    layout_pass = SabreLayoutPass(graph, num_trials=1, seed=0)
    physical_nodes = [0, 1]
    physical_to_dense_index = {node: node for node in physical_nodes}
    distance_matrix = layout_pass._all_pairs_shortest_path_unweighted(graph, physical_nodes, physical_to_dense_index)

    final_layout, score = layout_pass._sabre_simulate_layout(
        [0, 0],
        distance_matrix,
        [(0, 1)],
        [[0], [0]],
        random.Random(0),
        physical_nodes,
        physical_to_dense_index,
    )

    assert final_layout == [0, 0]
    assert math.isinf(score)


def test_sabre_layout_simulation_uses_sampled_candidate_when_neighbors_are_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SampledCandidateUsed(RuntimeError):
        pass

    graph = make_graph([], nodes=[0, 1])
    layout_pass = SabreLayoutPass(graph, num_trials=1, seed=0)
    random_generator = MagicMock()
    random_generator.sample.side_effect = SampledCandidateUsed()

    with pytest.raises(SampledCandidateUsed):
        layout_pass._sabre_simulate_layout(
            [0, 1],
            [[0, 2], [2, 0]],
            [(0, 1)],
            [[0], [0]],
            random_generator,
            [0, 1],
            {0: 0, 1: 1},
        )


def test_sabre_layout_simulation_applies_sampled_candidate_when_neighbors_are_unavailable() -> None:
    # No coupling edges, but the distance matrix makes a 1 <-> 2 swap bring both front gates together.
    graph = make_graph([], nodes=[0, 1, 2, 3])
    layout_pass = SabreLayoutPass(graph, num_trials=1, seed=0)
    distance_matrix = [[0, 2, 1, 2], [2, 0, 2, 1], [1, 2, 0, 2], [2, 1, 2, 0]]
    random_generator = MagicMock()
    random_generator.sample.return_value = [2, 1]
    random_generator.random.return_value = 0.9

    final_layout, score = layout_pass._sabre_simulate_layout(
        [0, 1, 2, 3],
        distance_matrix,
        [(0, 1), (2, 3)],
        [[0], [0], [1], [1]],
        random_generator,
        [0, 1, 2, 3],
        {0: 0, 1: 1, 2: 2, 3: 3},
    )

    random_generator.sample.assert_called_once_with([0, 1, 2, 3], 2)
    assert final_layout == [0, 2, 1, 3]
    assert math.isclose(score, 1.0)


def test_sabre_layout_release_valve_breaks_swap_cycles() -> None:
    pairs = [(3, 2), (1, 4), (3, 2), (4, 2), (3, 0), (1, 0), (3, 1), (1, 2)]
    pairs += [(1, 2), (4, 0), (0, 4), (3, 2), (1, 0), (2, 3), (1, 0), (0, 4)]
    circuit = Circuit(5)
    for control, target in pairs:
        circuit.add(CNOT(control, target))
    layout_pass = SabreLayoutPass([(0, 1), (1, 2), (2, 3), (3, 4)], seed=2, num_trials=1)

    # Without the release valve this circuit makes the greedy heuristic swap back and forth forever.
    layout_pass.run(circuit)

    assert sorted(layout_pass.last_layout) == [0, 1, 2, 3, 4]


def test_sabre_layout_release_valve_walks_closest_gate_into_adjacency() -> None:
    circuit = Circuit(2)
    circuit.add(CNOT(0, 1))
    layout_pass = SabreLayoutPass([(0, 1), (1, 2), (2, 3), (3, 4)], num_trials=1, seed=0, release_valve_factor=0)
    physical_nodes = [0, 1, 2, 3, 4]
    physical_to_dense_index = {node: node for node in physical_nodes}
    distance_matrix = layout_pass._all_pairs_shortest_path_unweighted(
        layout_pass.topology, physical_nodes, physical_to_dense_index
    )

    final_layout, score = layout_pass._sabre_simulate_layout(
        [0, 4],
        distance_matrix,
        [(0, 1)],
        [[0], [0]],
        random.Random(0),
        physical_nodes,
        physical_to_dense_index,
    )

    # Logical qubit 0 walks 0 -> 1 -> 2 -> 3, one SWAP per step.
    assert final_layout == [3, 4]
    assert math.isclose(score, 3.0)


def test_sabre_layout_release_valve_stops_on_disconnected_topology() -> None:
    graph = make_graph([(0, 1), (2, 3)])
    layout_pass = SabreLayoutPass(graph, num_trials=1, seed=0, release_valve_factor=0)
    physical_nodes = [0, 1, 2, 3]
    physical_to_dense_index = {node: node for node in physical_nodes}
    distance_matrix = layout_pass._all_pairs_shortest_path_unweighted(graph, physical_nodes, physical_to_dense_index)

    final_layout, score = layout_pass._sabre_simulate_layout(
        [0, 2],
        distance_matrix,
        [(0, 1)],
        [[0], [0]],
        random.Random(0),
        physical_nodes,
        physical_to_dense_index,
    )

    assert final_layout == [0, 2]
    assert math.isinf(score)


def test_sabre_layout_rescales_decay_when_it_underflows() -> None:
    # A tiny decay_lambda drives the lazy decay scale below the rescale threshold within two swaps.
    layout_pass = SabreLayoutPass(_line_graph(5), num_trials=1, seed=0, decay_lambda=1e-60)
    physical_nodes = [0, 1, 2, 3, 4]
    physical_to_dense_index = {node: node for node in physical_nodes}
    distance_matrix = layout_pass._all_pairs_shortest_path_unweighted(
        layout_pass.topology, physical_nodes, physical_to_dense_index
    )

    final_layout, score = layout_pass._sabre_simulate_layout(
        [0, 4],
        distance_matrix,
        [(0, 1)],
        [[0], [0]],
        random.Random(0),
        physical_nodes,
        physical_to_dense_index,
    )

    assert abs(final_layout[0] - final_layout[1]) == 1
    assert math.isclose(score, 3.0)


def test_sabre_layout_drops_decay_entries_that_rescale_to_zero() -> None:
    # decay_lambda=0 rescales every swap and zeroes all decay, so the decayed list must not keep growing.
    layout_pass = SabreLayoutPass(_line_graph(8), num_trials=1, seed=0, decay_lambda=0.0)
    physical_nodes = list(range(8))
    physical_to_dense_index = {node: node for node in physical_nodes}
    distance_matrix = layout_pass._all_pairs_shortest_path_unweighted(
        layout_pass.topology, physical_nodes, physical_to_dense_index
    )

    final_layout, score = layout_pass._sabre_simulate_layout(
        [0, 7],
        distance_matrix,
        [(0, 1)],
        [[0], [0]],
        random.Random(0),
        physical_nodes,
        physical_to_dense_index,
    )

    assert abs(final_layout[0] - final_layout[1]) == 1
    assert math.isclose(score, 6.0)


@pytest.mark.parametrize("seed", range(10))
def test_sabre_layout_prefers_routable_layout_on_disconnected_topology(seed: int) -> None:
    # A split layout stops early with few SWAPs; it must still lose to a layout that keeps the triangle together.
    topology = [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6)]
    circuit = Circuit(3)
    for _ in range(50):
        circuit.add(CNOT(0, 1))
        circuit.add(CNOT(1, 2))
        circuit.add(CNOT(0, 2))
    layout_pass = SabreLayoutPass(topology, seed=seed, apply_layout=False)

    layout_pass.run(circuit)

    assert layout_pass.last_layout is not None
    assert all(physical <= 4 for physical in layout_pass.last_layout)
    assert math.isfinite(layout_pass.last_score)


def test_sabre_layout_reports_infinite_score_when_no_layout_is_routable() -> None:
    # A triangle cannot fit on two disjoint edges, so every extra trial fails too.
    circuit = Circuit(3)
    circuit.add(CNOT(0, 1))
    circuit.add(CNOT(1, 2))
    circuit.add(CNOT(0, 2))
    layout_pass = SabreLayoutPass([(0, 1), (2, 3)], num_trials=1, seed=0, apply_layout=False)
    simulate_spy = MagicMock(wraps=layout_pass._sabre_simulate_layout)
    layout_pass._sabre_simulate_layout = simulate_spy

    layout_pass.run(circuit)

    assert layout_pass.last_layout is not None
    assert math.isinf(layout_pass.last_score)
    assert simulate_spy.call_count == 2 * 8 * layout_pass.num_iterations


def test_sabre_layout_scores_disconnected_front_gates_with_finite_penalty() -> None:
    # Gate (2, 3) can never be routed across components; gate (0, 1) must still be brought together.
    graph = make_graph([(0, 1), (1, 2), (3, 4)])
    layout_pass = SabreLayoutPass(graph, num_trials=1, seed=0)
    physical_nodes = [0, 1, 2, 3, 4]
    physical_to_dense_index = {node: node for node in physical_nodes}
    distance_matrix = layout_pass._all_pairs_shortest_path_unweighted(graph, physical_nodes, physical_to_dense_index)

    final_layout, _ = layout_pass._sabre_simulate_layout(
        [0, 2, 1, 3],
        distance_matrix,
        [(0, 1), (2, 3)],
        [[0], [0], [1], [1]],
        random.Random(0),
        physical_nodes,
        physical_to_dense_index,
    )

    assert sorted(final_layout) == [0, 1, 2, 3]


@pytest.mark.parametrize("seed", range(5))
def test_sabre_layout_finds_swap_free_layout_for_scrambled_chain(seed: int) -> None:
    # The chain 3-0-5-1-4-2 fits a line exactly once laid out; forward-backward refinement must find it.
    order = [3, 0, 5, 1, 4, 2]
    circuit = Circuit(6)
    for control, target in itertools.pairwise(order):
        circuit.add(CNOT(control, target))
    layout_pass = SabreLayoutPass([(i, i + 1) for i in range(5)], seed=seed)

    out = layout_pass.run(circuit)

    assert math.isclose(layout_pass.last_score, 0.0)
    assert all(abs(gate.qubits[0] - gate.qubits[1]) == 1 for gate in out.gates)


def test_sabre_layout_clamps_iteration_and_trial_counts() -> None:
    layout_pass = SabreLayoutPass(_line_graph(2), num_trials=0, num_iterations=0)

    assert layout_pass.num_trials == 1
    assert layout_pass.num_iterations == 1


def test_sabre_layout_random_initial_layout_requires_enough_physical_nodes() -> None:
    with pytest.raises(ValueError, match="need ≥ 2"):
        SabreLayoutPass._random_initial_layout(random.Random(0), 2, [0])


def test_sabre_layout_remap_gate_qubits_rejects_unsupported_type() -> None:
    class UnsupportedGate(Gate):
        @property
        def name(self) -> str:
            return "Unsupported"

        @property
        def matrix(self):
            return None

        @property
        def target_qubits(self) -> tuple[int, ...]:
            return (0,)

    gate = UnsupportedGate()
    with pytest.raises(NotImplementedError, match="UnsupportedGate"):
        SabreLayoutPass._remap_gate_qubits_inplace(gate, {0: 1})


def test_sabre_layout_multi_qubit_measurement_needs_no_connectivity() -> None:
    circuit = Circuit(4)
    circuit.add(RX(0, theta=0.3))
    circuit.add(M(0, 3))
    layout_pass = SabreLayoutPass(make_graph([(0, 1), (1, 2), (2, 3)]), seed=0)

    layout_pass.run(circuit)

    assert layout_pass.last_layout == [0, 1, 2, 3]
    assert math.isclose(layout_pass.last_score, 0.0)
