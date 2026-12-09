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
    U3,
    Adjoint,
    Circuit,
    Controlled,
    Exponential,
    Gate,
    H,
    M,
    S,
    X,
)
from qilisdk.digital.circuit_transpiler_passes.custom_layout_pass import CustomLayoutPass
from qilisdk.digital.circuit_transpiler_passes.transpilation_context import TranspilationContext


def _make_topology(n_nodes: int) -> PyGraph:
    graph = PyGraph()
    graph.add_nodes_from(range(n_nodes))
    return graph


def test_custom_layout_routing_inserts_swaps_when_needed():
    topology = _make_topology(3)
    topology.add_edge(0, 1, None)
    topology.add_edge(1, 2, None)

    circuit = Circuit(2)
    circuit.add(RX(0, theta=0.5))
    circuit.add(CZ(0, 1))
    circuit.add(M(1))

    user_mapping = {0: 2, 1: 0}
    layout_pass = CustomLayoutPass(topology, user_mapping)

    context = TranspilationContext()
    layout_pass.attach_context(context)

    output = layout_pass.run(circuit)

    assert output is not None
    assert output.nqubits == 3
    assert [type(g).__name__ for g in output.gates] == ["RX", "SWAP", "CZ", "SWAP", "M"]
    assert [gate.qubits for gate in output.gates] == [(2,), (1, 0), (2, 1), (1, 0), (0,)]
    assert [gate.qubits for gate in circuit.gates] == [(0,), (0, 1), (1,)]
    assert context.initial_layout == [2, 0]
    assert layout_pass.last_layout == [2, 0]
    assert layout_pass.last_swap_count == 2
    assert context.metrics == {"swap_count": 2}
    assert "CustomLayoutPass" in context.circuits
    assert context.circuits["CustomLayoutPass"] is output


def test_custom_layout_respects_adjacent_mapping_without_swaps():
    topology = _make_topology(3)
    topology.add_edge(0, 1, None)
    topology.add_edge(1, 2, None)

    circuit = Circuit(2)
    circuit.add(RX(0, theta=0.5))
    circuit.add(CZ(0, 1))
    circuit.add(M(1))

    user_mapping = {0: 0, 1: 1}
    layout_pass = CustomLayoutPass(topology, user_mapping)

    output = layout_pass.run(circuit)

    assert [type(g).__name__ for g in output.gates] == ["RX", "CZ", "M"]
    assert [gate.qubits for gate in output.gates] == [(0,), (0, 1), (1,)]
    assert layout_pass.last_swap_count == 0


def test_custom_layout_retargets_non_basis_gates():
    topology = _make_topology(3)
    topology.add_edge(0, 1, None)
    topology.add_edge(1, 2, None)

    circuit = Circuit(2)
    circuit.add(H(0))
    circuit.add(X(1))
    circuit.add(S(0))
    circuit.add(U1(1, phi=0.3))
    circuit.add(Controlled(0, basic_gate=RX(1, theta=0.4)))
    circuit.add(Adjoint(S(1)))
    circuit.add(CNOT(1, 0))

    layout_pass = CustomLayoutPass(topology, {0: 2, 1: 1})

    output = layout_pass.run(circuit)

    assert [type(g) for g in output.gates] == [type(g) for g in circuit.gates]
    assert [gate.qubits for gate in output.gates] == [(2,), (1,), (2,), (1,), (2, 1), (1,), (1, 2)]
    assert output.gates[3].phi == pytest.approx(0.3)
    assert output.gates[4].basic_gate.theta == pytest.approx(0.4)
    assert [gate.qubits for gate in circuit.gates][4] == (0, 1)


def test_custom_layout_restores_mapping_after_two_qubit_gate():
    topology = _make_topology(3)
    topology.add_edge(0, 1, None)
    topology.add_edge(1, 2, None)

    circuit = Circuit(2)
    circuit.add(CZ(0, 1))
    circuit.add(RX(0, theta=0.7))

    user_mapping = {0: 2, 1: 0}
    layout_pass = CustomLayoutPass(topology, user_mapping)

    output = layout_pass.run(circuit)

    assert [type(g).__name__ for g in output.gates] == ["SWAP", "CZ", "SWAP", "RX"]
    assert [gate.qubits for gate in output.gates] == [(1, 0), (2, 1), (1, 0), (2,)]


def test_custom_layout_mapping_requires_all_logical_qubits():
    topology = _make_topology(2)
    circuit = Circuit(2)

    layout_pass = CustomLayoutPass(topology, {0: 0})

    with pytest.raises(ValueError, match=r"missing logical qubits \[1\]"):
        layout_pass.run(circuit)


def test_custom_layout_mapping_rejects_extra_logical_keys():
    topology = _make_topology(2)
    circuit = Circuit(2)

    layout_pass = CustomLayoutPass(topology, {0: 0, 1: 1, 2: 2})

    with pytest.raises(ValueError, match=r"extraneous logical keys \[2\]"):
        layout_pass.run(circuit)


def test_custom_layout_mapping_must_be_injective():
    topology = _make_topology(2)
    circuit = Circuit(2)

    layout_pass = CustomLayoutPass(topology, {0: 0, 1: 0})

    with pytest.raises(ValueError, match=r"duplicated physical qubits: \[0\]"):
        layout_pass.run(circuit)


def test_custom_layout_rejects_out_of_range_physical_indices():
    topology = _make_topology(3)
    circuit = Circuit(2)

    layout_pass = CustomLayoutPass(topology, {0: 0, 1: 3})

    with pytest.raises(ValueError, match=r"Mapping refers to physical qubits not present in the coupling graph: \[3\]"):
        layout_pass.run(circuit)


def test_custom_layout_raises_when_no_route_possible():
    topology = _make_topology(3)
    topology.add_edge(0, 1, None)
    # Physical qubit 2 is isolated: no edges

    circuit = Circuit(2)
    circuit.add(CZ(0, 1))

    layout_pass = CustomLayoutPass(topology, {0: 0, 1: 2})

    with pytest.raises(ValueError, match=r"no path between physical qubits 0 and 2"):
        layout_pass.run(circuit)


def test_custom_layout_failed_run_clears_previous_diagnostics():
    topology = _make_topology(3)
    topology.add_edge(0, 1, None)

    routable_circuit = Circuit(3)
    routable_circuit.add(CZ(0, 1))
    unroutable_circuit = Circuit(3)
    unroutable_circuit.add(CZ(0, 2))

    layout_pass = CustomLayoutPass(topology, {0: 0, 1: 1, 2: 2})
    layout_pass.run(routable_circuit)

    with pytest.raises(ValueError, match=r"no path between physical qubits 0 and 2"):
        layout_pass.run(unroutable_circuit)

    assert layout_pass.last_layout is None
    assert layout_pass.last_swap_count is None


def test_custom_layout_context_layouts_are_copies():
    topology = _make_topology(2)
    topology.add_edge(0, 1, None)

    circuit = Circuit(2)
    circuit.add(CZ(0, 1))

    layout_pass = CustomLayoutPass(topology, {0: 1, 1: 0})
    context = TranspilationContext()
    layout_pass.attach_context(context)
    layout_pass.run(circuit)

    context.final_layout[0] = 0
    context.initial_layout[0] = 0

    assert layout_pass._user_layout == {0: 1, 1: 0}
    assert layout_pass.last_layout == [1, 0]


def test_custom_layout_accepts_edge_list_topology():
    circuit = Circuit(2)
    circuit.add(CZ(0, 1))

    layout_pass = CustomLayoutPass([(0, 1), (1, 2)], {0: 0, 1: 1})
    output = layout_pass.run(circuit)

    assert output is not None
    assert output.nqubits == 3
    assert [type(g).__name__ for g in output.gates] == ["CZ"]
    assert [gate.qubits for gate in output.gates] == [(0, 1)]


def test_custom_layout_rejects_empty_topology():
    topology = PyGraph()
    layout_pass = CustomLayoutPass(topology, {0: 0})
    circuit = Circuit(1)

    with pytest.raises(ValueError, match="Coupling graph has no nodes"):
        layout_pass.run(circuit)


def test_custom_layout_raises_for_multi_qubit_gate():
    topology = _make_topology(3)
    topology.add_edge(0, 1, None)
    topology.add_edge(1, 2, None)

    class FakeGate:
        def __init__(self, qubits):
            self.qubits = qubits
            self.nqubits = len(qubits)

    circuit = Circuit(3)
    circuit._gates = [FakeGate((0, 1, 2))]

    layout_pass = CustomLayoutPass(topology, {0: 0, 1: 1, 2: 2})

    with pytest.raises(NotImplementedError, match="FakeGate"):
        layout_pass.run(circuit)


@pytest.mark.parametrize(
    ("gate", "mapped_qubits", "expected_type"),
    [
        (RY(0, theta=0.2), (2,), RY),
        (RZ(0, phi=0.3), (1,), RZ),
        (U3(0, theta=0.4, phi=0.5, gamma=0.6), (2,), U3),
        (SWAP(0, 1), (2, 0), SWAP),
        (M(0), (1,), M),
        (Controlled(0, basic_gate=RX(1, theta=0.4)), (2, 0), Controlled),
        (Adjoint(S(0)), (1,), Adjoint),
        (Exponential(X(0)), (2,), Exponential),
    ],
)
def test_custom_layout_retarget_gate_supports_all_gate_kinds(gate: Gate, mapped_qubits, expected_type) -> None:
    retargeted = CustomLayoutPass._retarget_gate(gate, mapped_qubits)

    assert isinstance(retargeted, expected_type)
    assert retargeted.qubits == mapped_qubits


def test_custom_layout_retarget_gate_shares_cached_matrix() -> None:
    gate = Adjoint(RX(0, theta=0.4))
    gate.matrix  # populate the cached matrix

    retargeted = CustomLayoutPass._retarget_gate(gate, (1,))

    assert retargeted.matrix is gate.matrix
    assert retargeted.basic_gate.matrix is gate.basic_gate.matrix
    assert retargeted.basic_gate is not gate.basic_gate


def test_custom_layout_retarget_gate_rejects_unsupported_type() -> None:
    class UnsupportedGate(Gate):
        @property
        def name(self) -> str:
            return "Unsupported"

        @property
        def matrix(self):
            return None

        @property
        def target_qubits(self) -> tuple[int, ...]:
            return (0, 1, 2)

    gate = UnsupportedGate()
    with pytest.raises(NotImplementedError, match="UnsupportedGate"):
        CustomLayoutPass._retarget_gate(gate, (0, 1, 2))


def test_custom_layout_shortest_path_handles_identical_endpoints() -> None:
    topology = _make_topology(2)
    topology.add_edge(0, 1, None)

    layout_pass = CustomLayoutPass(topology, {0: 0})

    assert layout_pass._shortest_path(1, 1) == [1]


def test_custom_layout_raises_when_swaps_fail_to_make_gate_adjacent(monkeypatch) -> None:
    topology = _make_topology(3)
    topology.add_edge(0, 1, None)
    topology.add_edge(1, 2, None)

    circuit = Circuit(2)
    circuit.add(CZ(0, 1))

    layout_pass = CustomLayoutPass(topology, {0: 0, 1: 2})
    monkeypatch.setattr(layout_pass, "_shortest_path", lambda start, goal: [start, goal])

    with pytest.raises(RuntimeError, match="still non-adjacent"):
        layout_pass.run(circuit)
