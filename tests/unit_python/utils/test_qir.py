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
from loguru_caplog import loguru_caplog as caplog  # ruff: ignore[unused-import]

pyqir = pytest.importorskip("pyqir")

from qilisdk.digital import (  # ruff: ignore[module-import-not-at-top-of-file]
    CNOT,
    CZ,
    RX,
    RY,
    RZ,
    SWAP,
    U1,
    Adjoint,
    Circuit,
    ClassicalRegister,
    H,
    I,
    M,
    S,
    T,
    X,
    Y,
    Z,
)
from qilisdk.utils.qir import (  # ruff: ignore[module-import-not-at-top-of-file]
    from_qir,
    from_qir_file,
    to_qir,
    to_qir_file,
)


def _summarize(circuit: Circuit) -> list[tuple]:
    """Return a (name, qubits, angle) tuple per gate for compact comparisons."""
    out = []
    for g in circuit.gates:
        angle = None
        if hasattr(g, "theta") and "theta" in getattr(g, "PARAMETER_NAMES", []):
            angle = float(g.theta)
        elif hasattr(g, "phi") and "phi" in getattr(g, "PARAMETER_NAMES", []):
            angle = float(g.phi)
        out.append((g.name, tuple(g.qubits), angle))
    return out


# --- Header / module structure ----------------------------------------------------


def test_to_qir_includes_entry_point_and_qubit_count():
    circuit = Circuit(2)
    circuit.add(H(0))
    text = to_qir(circuit, name="hdr")
    assert "entry_point" in text
    assert '"required_num_qubits"="2"' in text
    assert '"required_num_results"="2"' in text


def test_to_qir_module_name_appears_in_ir():
    circuit = Circuit(1)
    circuit.add(X(0))
    assert "my-module" in to_qir(circuit, name="my-module")


# --- Single-qubit non-parameterized gates -----------------------------------------


@pytest.mark.parametrize(
    ("gate_cls", "intrinsic"),
    [(X, "x"), (Y, "y"), (Z, "z"), (H, "h"), (S, "s"), (T, "t")],
)
def test_simple_single_qubit_gates_emit_expected_intrinsic(gate_cls, intrinsic):
    circuit = Circuit(1)
    circuit.add(gate_cls(0))
    assert f"__quantum__qis__{intrinsic}__body" in to_qir(circuit)


def test_identity_gate_is_a_noop_in_qir():
    circuit = Circuit(1)
    circuit.add(I(0))
    circuit.add(X(0))
    text = to_qir(circuit)
    # I emits nothing; only the X call shows up.
    assert "__quantum__qis__x__body" in text
    assert "__quantum__qis__i" not in text


def test_adjoint_s_and_t_emit_adj_intrinsics():
    circuit = Circuit(2)
    circuit.add(Adjoint(S(0)))
    circuit.add(Adjoint(T(1)))
    text = to_qir(circuit)
    assert "__quantum__qis__s__adj" in text
    assert "__quantum__qis__t__adj" in text


# --- Parameterized gates ----------------------------------------------------------


def test_rotation_gates_emit_angle_arguments():
    circuit = Circuit(1)
    circuit.add(RX(0, theta=0.5))
    circuit.add(RY(0, theta=1.25))
    circuit.add(RZ(0, phi=-0.75))
    text = to_qir(circuit)
    assert "__quantum__qis__rx__body" in text
    assert "__quantum__qis__ry__body" in text
    assert "__quantum__qis__rz__body" in text


# --- Two-qubit gates --------------------------------------------------------------


def test_cnot_emits_cnot_intrinsic_with_correct_qubits():
    circuit = Circuit(3)
    circuit.add(CNOT(2, 0))
    text = to_qir(circuit)
    assert "__quantum__qis__cnot__body" in text
    # Control comes first in the call argument list.
    assert "i64 2" in text


def test_cz_and_swap_emit_their_intrinsics():
    circuit = Circuit(2)
    circuit.add(CZ(0, 1))
    circuit.add(SWAP(0, 1))
    text = to_qir(circuit)
    assert "__quantum__qis__cz__body" in text
    assert "__quantum__qis__swap__body" in text


# --- Measurement ------------------------------------------------------------------


def test_multi_qubit_measurement_emits_one_mz_per_target():
    circuit = Circuit(3)
    circuit.add(M(0, 2))
    text = to_qir(circuit)
    # Count only call-site occurrences, not the trailing `declare` line.
    assert text.count("call void @__quantum__qis__mz__body") == 2


# --- Unsupported gates ------------------------------------------------------------


def test_unsupported_gate_raises_not_implemented():
    circuit = Circuit(1)
    circuit.add(U1(0, phi=0.5))
    with pytest.raises(NotImplementedError, match="QIR Base-Profile"):
        to_qir(circuit)


# --- Round-trip parity ------------------------------------------------------------


def test_round_trip_preserves_gate_sequence():
    circuit = Circuit(3)
    circuit.add(H(0))
    circuit.add(CNOT(0, 1))
    circuit.add(RX(2, theta=0.7))
    circuit.add(CZ(1, 2))
    circuit.add(M(0, 1, 2))

    reparsed = from_qir(to_qir(circuit))
    # M(0, 1, 2) round-trips as three separate M(q) gates, so compare names per qubit.
    original_summary = []
    for g in circuit.gates:
        if g.name == "M":
            original_summary.extend([("M", (q,), None) for q in g.qubits])
        else:
            angle = None
            if hasattr(g, "theta") and "theta" in getattr(g, "PARAMETER_NAMES", []):
                angle = float(g.theta)
            elif hasattr(g, "phi") and "phi" in getattr(g, "PARAMETER_NAMES", []):
                angle = float(g.phi)
            original_summary.append((g.name, tuple(g.qubits), angle))

    assert _summarize(reparsed) == original_summary


def test_round_trip_preserves_nqubits():
    circuit = Circuit(4)
    circuit.add(X(0))
    circuit.add(X(3))
    reparsed = from_qir(to_qir(circuit))
    assert reparsed.nqubits == 4


def test_round_trip_adjoint_s_and_t():
    circuit = Circuit(2)
    circuit.add(Adjoint(S(0)))
    circuit.add(Adjoint(T(1)))
    reparsed = from_qir(to_qir(circuit))
    assert [g.name for g in reparsed.gates] == ["S†", "T†"]


# --- File I/O (.ll and .bc) -------------------------------------------------------


def test_to_qir_file_writes_textual_ll(tmp_path):
    circuit = Circuit(1)
    circuit.add(H(0))
    path = tmp_path / "out.ll"
    to_qir_file(circuit, str(path))
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "__quantum__qis__h__body" in text
    assert from_qir_file(str(path)).nqubits == 1


def test_to_qir_file_writes_bitcode_bc(tmp_path):
    circuit = Circuit(2)
    circuit.add(H(0))
    circuit.add(CNOT(0, 1))
    path = tmp_path / "out.bc"
    to_qir_file(circuit, str(path))
    assert path.exists()
    # Bitcode files start with magic 'BC\xc0\xde'.
    assert path.read_bytes()[:4] == b"BC\xc0\xde"
    reparsed = from_qir_file(str(path))
    assert [g.name for g in reparsed.gates] == ["H", "CNOT"]


def test_from_qir_file_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        from_qir_file(str(tmp_path / "nope.ll"))


# --- Failure modes ----------------------------------------------------------------


def test_module_without_entry_point_raises():
    bare = """
; ModuleID = 'bare'
declare void @__quantum__qis__h__body(ptr)
"""
    with pytest.raises(ValueError, match="entry-point"):
        from_qir(bare)


def test_classical_registers_are_exported_to_consecutive_qir_results():
    flag, data = ClassicalRegister(1, "flag"), ClassicalRegister(2, "data")
    circuit = Circuit(2)
    circuit.add([M(1, onto=flag), M(0, 1, onto=[data[1], data[0]])])
    qir = to_qir(circuit)
    assert '"required_num_results"="3"' in qir

    # QIR does not name the registers, so they come back as one
    merged = ClassicalRegister(3, "default")
    expected = Circuit(2)
    expected.add([M(1, onto=merged[0]), M(0, onto=merged[2]), M(1, onto=merged[1])])
    assert from_qir(qir) == expected


def test_measurements_moved_by_a_layout_round_trip_through_qir():
    default = ClassicalRegister(2, "default")
    circuit = Circuit(3)
    circuit.add([H(2), M(2, onto=default[0]), M(1, onto=default[1])])
    assert from_qir(to_qir(circuit)) == circuit


def test_to_qir_warns_when_collapse_is_lost(caplog):  # ruff: ignore[redefined-while-unused]
    circuit = Circuit(1)
    circuit.add([H(0), M(0, collapse=False), H(0)])
    to_qir(circuit)
    assert "QIR can't express a measurement with collapse=False" in caplog.text


@pytest.mark.parametrize("extension", ["ll", "bc"])
def test_qir_files_keep_the_bits_of_measurements(tmp_path, extension):
    register = ClassicalRegister(2, "data")
    circuit, expected = Circuit(3), Circuit(3)
    circuit.add([X(0), M(0, 2, onto=[register[1], register[0]])])
    default = ClassicalRegister(2, "default")
    expected.add([X(0), M(0, onto=default[1]), M(2, onto=default[0])])
    path = str(tmp_path / f"circuit.{extension}")
    to_qir_file(circuit, path)
    assert from_qir_file(path) == expected


def test_measurements_overwriting_a_bit_share_a_qir_result():
    flag = ClassicalRegister(1, "flag")
    circuit = Circuit(2)
    circuit.add([M(0, onto=flag), M(1, onto=flag)])
    bit = ClassicalRegister(1, "default")[0]
    assert [gate.bits for gate in from_qir(to_qir(circuit)).gates] == [(bit,), (bit,)]


def test_circuit_without_measurements_declares_one_qir_result_per_qubit():
    assert '"required_num_results"="3"' in to_qir(Circuit(3))


def test_qir_result_outside_the_declared_ones_is_imported():
    circuit = Circuit(2)
    circuit.add([M(0), M(1)])
    qir = to_qir(circuit).replace('"required_num_results"="2"', '"required_num_results"="1"')
    assert from_qir(qir) == circuit


def test_conditioned_gates_cannot_be_exported():
    circuit = Circuit(1)
    circuit.add(X(0).conditioned_on(ClassicalRegister(1, "flag")))
    with pytest.raises(NotImplementedError, match="Classically conditioned gates"):
        to_qir(circuit)
