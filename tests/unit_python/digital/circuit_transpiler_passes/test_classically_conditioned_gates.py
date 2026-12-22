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

from rustworkx import PyGraph

from qilisdk.digital import CNOT, RX, SWAP, Circuit, ClassicallyConditioned, ClassicalRegister, H, M, X
from qilisdk.digital.circuit_transpiler import CircuitTranspiler
from qilisdk.digital.circuit_transpiler_passes import (
    CancelIdentityPairsPass,
    DecomposeMultiControlledGatesPass,
    DecomposeToCanonicalBasisPass,
    FuseSingleQubitGatesPass,
    SingleQubitGateBasis,
)
from qilisdk.digital.circuit_transpiler_passes.custom_layout_pass import CustomLayoutPass
from qilisdk.digital.circuit_transpiler_passes.transpilation_context import TranspilationContext
from qilisdk.digital.gates import Controlled

FLAG = ClassicalRegister(2, "flag")


def _decomposed_with_and_without_condition(transpiler_pass, gate):
    conditioned, plain = Circuit(gate.nqubits), Circuit(gate.nqubits)
    conditioned.add(gate.conditioned_on(FLAG, value=2))
    plain.add(gate)
    return transpiler_pass.run(conditioned).gates, transpiler_pass.run(plain).gates


def test_multi_controlled_decomposition_conditions_every_piece():
    conditioned, plain = _decomposed_with_and_without_condition(
        DecomposeMultiControlledGatesPass(), Controlled(0, 1, basic_gate=X(2))
    )
    assert len(conditioned) == len(plain) > 1
    assert conditioned == [gate.conditioned_on(FLAG, value=2) for gate in plain]


def test_canonical_decomposition_conditions_every_piece():
    conditioned, plain = _decomposed_with_and_without_condition(DecomposeToCanonicalBasisPass(), SWAP(0, 1))
    assert len(conditioned) == len(plain) > 1
    assert conditioned == [gate.conditioned_on(FLAG, value=2) for gate in plain]


def test_conditioned_gates_are_never_cancelled_or_fused():
    circuit = Circuit(1)
    circuit.add([X(0).conditioned_on(FLAG[0]), X(0).conditioned_on(FLAG[0])])
    assert CancelIdentityPairsPass().run(circuit).gates == circuit.gates
    split = Circuit(1)
    split.add([RX(0, theta=0.1), H(0).conditioned_on(FLAG[0]), RX(0, theta=0.2)])
    fused = FuseSingleQubitGatesPass(single_qubit_basis=SingleQubitGateBasis.U3).run(split).gates
    assert [type(gate).__name__ for gate in fused] == ["U3", "ClassicallyConditioned", "U3"]


def test_layout_retargets_the_conditioned_gate():
    topology = PyGraph()
    topology.add_nodes_from(range(2))
    topology.add_edge(0, 1, None)
    circuit = Circuit(2)
    circuit.add([M(0, onto=FLAG[0]), CNOT(0, 1).conditioned_on(FLAG[0])])
    layout_pass = CustomLayoutPass(topology, {0: 1, 1: 0})
    layout_pass.attach_context(TranspilationContext())
    output = layout_pass.run(circuit)
    assert output.gates[-1] == CNOT(1, 0).conditioned_on(FLAG[0])
    assert circuit.gates[-1] == CNOT(0, 1).conditioned_on(FLAG[0])


def test_default_transpilation_keeps_every_condition():
    circuit = Circuit(3)
    circuit.add([H(0), M(0, onto=FLAG[1]), Controlled(0, 1, basic_gate=X(2)).conditioned_on(FLAG, value=1)])
    transpiled = CircuitTranspiler.default(topology=[(0, 1), (1, 2)]).transpile(circuit).circuit
    conditioned = [gate for gate in transpiled.gates if isinstance(gate, ClassicallyConditioned)]
    assert conditioned
    assert all(gate.bits == tuple(FLAG) and gate.value == 1 for gate in conditioned)
