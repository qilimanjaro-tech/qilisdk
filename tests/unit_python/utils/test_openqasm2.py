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

# test_openqasm2.py

import math
import re

import numpy as np
import pytest

from qilisdk.digital.circuit import Circuit
from qilisdk.digital.classical_register import ClassicalRegister
from qilisdk.digital.exceptions import UnsupportedGateError
from qilisdk.digital.gates import (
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
    Controlled,
    Exponential,
    H,
    I,
    M,
    S,
    T,
    X,
    Y,
    Z,
)
from qilisdk.utils.openqasm import from_qasm2, from_qasm2_file, to_qasm2, to_qasm2_file
from qilisdk.utils.openqasm import openqasm2 as openqasm2_utils


# --- Helper functions for tests ---
def create_empty_circuit(nqubits=3) -> Circuit:
    """Return a circuit with nqubits and no gates."""
    return Circuit(nqubits)


def create_circuit_with_gates() -> Circuit:
    """
    Create a circuit with several types of gates:
      - A Hadamard gate on qubit 0.
      - A parameterized RX gate on qubit 1.
      - A two-qubit CNOT gate on qubits 0 and 1.
      - A measurement on qubit 2.
    """
    circuit = Circuit(3)
    circuit.add(H(0))
    circuit.add(RX(1, theta=math.pi))
    circuit.add(CNOT(0, 1))
    circuit.add(M(*range(3)))
    return circuit


# --- Test cases ---
def test_empty_circuit_to_qasm():
    """Test conversion of an empty circuit (with no gates)."""
    circuit = create_empty_circuit(nqubits=3)
    qasm_str = to_qasm2(circuit)
    # Check header lines and qreg declaration.
    assert 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3]' in qasm_str
    # No classical register since no measurement.
    assert "creg" not in qasm_str
    # No gate instructions should be present.
    # (Only header and qreg declaration exist.)
    # Splitting into lines: there should be exactly 3 lines.
    assert len(qasm_str.strip().splitlines()) == 3


def test_single_gate_to_qasm():
    """Test conversion of a circuit with a single one-qubit gate (Hadamard)."""
    circuit = Circuit(1)
    circuit.add(H(0))
    qasm_str = to_qasm2(circuit)
    # Check that the gate instruction for Hadamard is present.
    # According to the mapping, H should be converted to "h".
    assert re.search(r"^\s*h\s+q\[0\];\s*$", qasm_str, re.MULTILINE)


def test_parameterized_gate_to_qasm():
    """Test conversion of a parameterized gate (RX) on a single qubit."""
    circuit = Circuit(1)
    circuit.add(RX(0, theta=math.pi))
    qasm_str = to_qasm2(circuit)
    # Expect the RX gate to be converted to "rx(3.14) q[0];"
    assert re.search(rf"^\s*rx\(\s*{math.pi}\s*\)\s+q\[0\];\s*$", qasm_str, re.MULTILINE)


def test_two_qubit_gate_to_qasm():
    """Test conversion of a two-qubit gate (CNOT)."""
    circuit = Circuit(2)
    circuit.add(CNOT(0, 1))
    qasm_str = to_qasm2(circuit)
    # CNOT should map to "cx". Expect: "cx q[0], q[1];"
    assert re.search(r"^\s*cx\s+q\[0\],\s*q\[1\];\s*$", qasm_str, re.MULTILINE)


def test_measurement_to_qasm():
    """Test conversion of a measurement gate (M)."""
    circuit = Circuit(2)
    circuit.add(M(1))
    qasm_str = to_qasm2(circuit)
    # Expect a classical register declaration since a measurement is present.
    assert "creg c[2];" in qasm_str
    # Expect the measurement instruction.
    assert re.search(r"^\s*measure\s+q\[1\]\s*->\s*c\[1\];\s*$", qasm_str, re.MULTILINE)


def test_measurement_all_qubits_to_qasm():
    """Test conversion of a circuit with a single one-qubit gate (Hadamard)."""
    circuit = Circuit(2)
    circuit.add(M(*range(2)))
    qasm_str = to_qasm2(circuit)
    # Expect a classical register declaration since a measurement is present.
    assert "creg c[2];" in qasm_str
    # Expect the measurement instruction.
    assert re.search(r"^\s*measure\s+q\s*->\s*c\s*;\s*$", qasm_str, re.MULTILINE)


def test_full_circuit_to_qasm_and_from_qasm():
    """Test converting a full circuit to QASM and then parsing it back."""
    original_circuit = create_circuit_with_gates()
    qasm_str = to_qasm2(original_circuit)
    reconstructed_circuit = from_qasm2(qasm_str)
    # Check that the number of qubits is preserved.
    assert reconstructed_circuit.nqubits == original_circuit.nqubits
    # Check that the same number of gates are present.
    assert len(reconstructed_circuit.gates) == len(original_circuit.gates)
    # Check gate types and qubit assignments.
    for orig_gate, recon_gate in zip(original_circuit.gates, reconstructed_circuit.gates):
        # Compare the gate names.
        assert orig_gate.name == recon_gate.name
        # Compare qubit assignments.
        assert orig_gate.qubits == recon_gate.qubits
        # Compare parameters.
        assert orig_gate.get_parameter_values() == recon_gate.get_parameter_values()


def test_from_qasm2_no_qreg():
    """Test that from_qasm2 raises a ValueError when no quantum register is declared."""
    qasm_str = 'OPENQASM 2.0;\ninclude "qelib1.inc";'
    with pytest.raises(ValueError, match="No quantum register declaration found"):
        from_qasm2(qasm_str)


def test_from_qasm2_unsupported_gate():
    """Test that an unsupported gate in QASM raises an UnsupportedGateError."""
    # Create a QASM string with an unsupported gate "foo".
    qasm_str = "\n".join(["OPENQASM 2.0;", 'include "qelib1.inc";', "qreg q[1];", "foo q[0];"])
    with pytest.raises(UnsupportedGateError, match="Unknown gate: foo"):
        from_qasm2(qasm_str)


def test_to_qasm2_file_and_from_qasm2_file(tmp_path):
    """Test file I/O: writing to a file and reading it back."""
    circuit = create_circuit_with_gates()
    file_path = tmp_path / "test_circuit.qasm"
    # Write QASM to file.
    to_qasm2_file(circuit, str(file_path))
    # Read the file and reconstruct the circuit.
    reconstructed_circuit = from_qasm2_file(str(file_path))
    # Verify the reconstructed circuit matches the original.
    assert reconstructed_circuit.nqubits == circuit.nqubits
    assert len(reconstructed_circuit.gates) == len(circuit.gates)
    for orig_gate, recon_gate in zip(circuit.gates, reconstructed_circuit.gates):
        assert orig_gate.name == recon_gate.name
        assert orig_gate.qubits == recon_gate.qubits
        assert orig_gate.get_parameter_values() == recon_gate.get_parameter_values()


def test_skip_comments():
    """Test that comments in QASM are properly ignored during parsing."""
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "// This is a comment line",
            "qreg q[2];",
            "/* Multi-line",
            "   comment */",
            "h q[0]; // Another comment",
            "cx q[0], q[1];",
        ]
    )
    circuit = from_qasm2(qasm_str)
    # Check that the circuit has the correct number of qubits and gates.
    assert circuit.nqubits == 2
    assert len(circuit.gates) == 2
    # Verify the gates are as expected.
    assert circuit.gates[0].name == "H"
    assert circuit.gates[0].qubits == (0,)
    assert circuit.gates[1].name == "CNOT"
    assert circuit.gates[1].qubits == (0, 1)


def test_too_many_qubit_gates():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg q[3];",
            "h q[0] q[1] q[2];",
        ]
    )
    with pytest.raises(UnsupportedGateError):
        from_qasm2(qasm_str)


def test_register_not_declared():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "h q[0];",
        ]
    )
    with pytest.raises(ValueError, match="must be declared"):
        from_qasm2(qasm_str)


def test_two_qubit_parameterized_gate(monkeypatch):
    # pretend that CNOT can take a parameter for this test
    def mock_init(self, control: int, target: int, theta: float):
        self._control_qubits = (control,)
        self._target_qubits = (target,)
        self._basic_gate = CZ(control, target)._basic_gate

    monkeypatch.setattr(CNOT, "PARAMETER_NAMES", ["theta"])
    monkeypatch.setattr(CNOT, "__init__", mock_init)

    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg q[2];",
            "cx(1.57) q[0], q[1];",
        ]
    )
    circuit = from_qasm2(qasm_str)
    assert circuit.nqubits == 2
    assert len(circuit.gates) == 1
    gate = circuit.gates[0]
    assert gate.name == "CNOT"
    assert gate.qubits == (0, 1)
    assert gate.get_parameter_values() == []


def test_from_qasm2_parameter_expression_with_pi():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg q[1];",
            "rz(1.8762128220396368*pi) q[0];",
        ]
    )
    circuit = from_qasm2(qasm_str)
    assert circuit.nqubits == 1
    assert len(circuit.gates) == 1
    gate = circuit.gates[0]
    assert gate.name == "RZ"
    assert gate.qubits == (0,)
    assert gate.get_parameter_values() == [pytest.approx(1.8762128220396368 * math.pi)]


def test_from_qasm2_parameter_expression_with_function():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg q[1];",
            "rx(sin(pi/2)) q[0];",
        ]
    )
    circuit = from_qasm2(qasm_str)
    assert len(circuit.gates) == 1
    gate = circuit.gates[0]
    assert gate.name == "RX"
    assert gate.get_parameter_values() == [pytest.approx(1.0)]


def test_from_qasm2_rejects_deeper_parameter_nesting():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg q[1];",
            "rx(sin(cos(pi))) q[0];",
        ]
    )
    with pytest.raises(ValueError, match=r"nesting deeper than 2 levels is not supported."):
        from_qasm2(qasm_str)


def test_measurements_from_qasm():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg q[2];",
            "creg c[2];",
            "measure q[0] -> c[0];",
        ]
    )
    circuit = from_qasm2(qasm_str)
    assert circuit.nqubits == 2
    assert len(circuit.gates) == 1
    gate1 = circuit.gates[0]
    assert gate1.name == "M"
    assert gate1.qubits == (0,)


def test_measurement_without_qreg():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "measure q[0] -> c[0];",
        ]
    )
    with pytest.raises(ValueError, match="must be declared"):
        from_qasm2(qasm_str)


def test_measure_all_without_qreg():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "measure q -> c;",
        ]
    )
    with pytest.raises(ValueError, match="must be declared"):
        from_qasm2(qasm_str)


def test_to_qasm2_all_supported_gates():
    circuit = Circuit(2)
    circuit.add(X(0))
    circuit.add(Y(0))
    circuit.add(Z(0))
    circuit.add(H(0))
    circuit.add(S(0))
    circuit.add(T(0))
    circuit.add(RX(0, theta=0.1))
    circuit.add(RY(0, theta=0.2))
    circuit.add(RZ(0, phi=0.3))
    circuit.add(U1(0, phi=0.4))
    circuit.add(U2(0, phi=0.5, gamma=0.6))
    circuit.add(U3(0, theta=0.7, phi=0.8, gamma=0.9))
    circuit.add(CNOT(0, 1))
    circuit.add(CZ(0, 1))

    qasm_str = to_qasm2(circuit)
    expected_lines = [
        "x q[0];",
        "y q[0];",
        "z q[0];",
        "h q[0];",
        "s q[0];",
        "t q[0];",
        "rx(0.1) q[0];",
        "ry(0.2) q[0];",
        "rz(0.3) q[0];",
        "u1(0.4) q[0];",
        "u2(0.5, 0.6) q[0];",
        "u3(0.7, 0.8, 0.9) q[0];",
        "cx q[0], q[1];",
        "cz q[0], q[1];",
    ]
    for expected_line in expected_lines:
        assert expected_line in qasm_str


def test_from_qasm2_all_supported_gates():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            'include "qelib1.inc";',
            "qreg q[2];",
            "x q[0];",
            "y q[0];",
            "z q[0];",
            "h q[0];",
            "s q[0];",
            "t q[0];",
            "rx(0.1) q[0];",
            "ry(0.2) q[0];",
            "rz(0.3) q[0];",
            "u1(0.4) q[0];",
            "u2(0.5, 0.6) q[0];",
            "u3(0.7, 0.8, 0.9) q[0];",
            "cx q[0], q[1];",
            "cz q[0], q[1];",
        ]
    )
    circuit = from_qasm2(qasm_str)
    assert [gate.name for gate in circuit.gates] == [
        "X",
        "Y",
        "Z",
        "H",
        "S",
        "T",
        "RX",
        "RY",
        "RZ",
        "U1",
        "U2",
        "U3",
        "CNOT",
        "CZ",
    ]
    assert circuit.gates[6].get_parameter_values() == [pytest.approx(0.1)]
    assert circuit.gates[7].get_parameter_values() == [pytest.approx(0.2)]
    assert circuit.gates[8].get_parameter_values() == [pytest.approx(0.3)]
    assert circuit.gates[9].get_parameter_values() == [pytest.approx(0.4)]
    assert circuit.gates[10].get_parameter_values() == [pytest.approx(0.5), pytest.approx(0.6)]
    assert circuit.gates[11].get_parameter_values() == [
        pytest.approx(0.7),
        pytest.approx(0.8),
        pytest.approx(0.9),
    ]


def test_measure_all_from_qasm():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg q[2];",
            "creg c[2];",
            "measure q -> c;",
        ]
    )
    circuit = from_qasm2(qasm_str)
    assert len(circuit.gates) == 1
    assert circuit.gates[0].name == "M"
    assert circuit.gates[0].qubits == (0, 1)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("pi", math.pi),
        ("+pi", math.pi),
        ("-pi", -math.pi),
        ("pi^2", math.pi**2),
        ("sqrt(4)", 2.0),
        ("ln(exp(1))", 1.0),
        ("sin(pi/2)", 1.0),
    ],
)
def test_evaluate_qasm2_expression_valid(expression: str, expected: float):
    value = openqasm2_utils._evaluate_qasm2_expression(expression)
    assert value == pytest.approx(expected)


@pytest.mark.parametrize(
    ("expression", "error_match"),
    [
        ("", "Empty parameter expression"),
        ("pi/", "Invalid parameter expression"),
        ("theta", "Unsupported symbol"),
        ("foo(pi)", "Unsupported function"),
        ("sin(pi, 1)", "Unsupported function signature"),
        ("a.b(pi)", "Unsupported function"),
    ],
)
def test_evaluate_qasm2_expression_invalid(expression: str, error_match: str):
    with pytest.raises(ValueError, match=error_match):
        openqasm2_utils._evaluate_qasm2_expression(expression)


def test_parse_qasm2_gate_line_branches():
    assert openqasm2_utils._parse_qasm2_gate_line("h q[0]") is None
    assert openqasm2_utils._parse_qasm2_gate_line(";") is None
    assert openqasm2_utils._parse_qasm2_gate_line("@@@;") is None
    assert openqasm2_utils._parse_qasm2_gate_line("h;") is None
    assert openqasm2_utils._parse_qasm2_gate_line("h q[0];") == ("h", None, "q[0]")
    assert openqasm2_utils._parse_qasm2_gate_line("rx(pi/2) q[0];") == ("rx", "pi/2", "q[0]")

    with pytest.raises(ValueError, match="Unclosed parameter expression"):
        openqasm2_utils._parse_qasm2_gate_line("rx(pi/2 q[0];")


# --- Register names other than "q" and "c" (SDK-455) ---
def test_from_qasm2_honours_custom_register_names():
    """Measurements of registers not named "q" and "c" must be imported, not silently dropped."""
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            'include "qelib1.inc";',
            "qreg qubits[2];",
            "creg meas[2];",
            "h qubits[0];",
            "measure qubits[0] -> meas[0];",
            "measure qubits[1] -> meas[1];",
        ]
    )
    circuit = from_qasm2(qasm_str)
    assert circuit.nqubits == 2
    assert [gate.name for gate in circuit.gates] == ["H", "M", "M"]
    assert circuit.gates[1].qubits == (0,)
    assert circuit.gates[2].qubits == (1,)


def test_from_qasm2_honours_custom_register_names_when_measuring_everything():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg qubits[2];",
            "creg meas[2];",
            "measure qubits -> meas;",
        ]
    )
    circuit = from_qasm2(qasm_str)
    assert [gate.name for gate in circuit.gates] == ["M"]
    assert circuit.gates[0].qubits == (0, 1)


def test_from_qasm2_rejects_undeclared_quantum_register_in_measurement():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg q[1];",
            "creg c[1];",
            "measure other[0] -> c[0];",
        ]
    )
    with pytest.raises(ValueError, match="Undeclared quantum register 'other'"):
        from_qasm2(qasm_str)


def test_from_qasm2_rejects_undeclared_classical_register_in_measurement():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg q[1];",
            "creg c[1];",
            "measure q[0] -> other[0];",
        ]
    )
    with pytest.raises(ValueError, match="Undeclared classical register 'other'"):
        from_qasm2(qasm_str)


def test_from_qasm2_rejects_malformed_measurement():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg q[1];",
            "creg c[1];",
            "measure q[0];",
        ]
    )
    with pytest.raises(ValueError, match="Invalid measurement instruction"):
        from_qasm2(qasm_str)


def test_from_qasm2_rejects_gate_on_undeclared_register():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg q[1];",
            "h other[0];",
        ]
    )
    with pytest.raises(ValueError, match="Undeclared quantum register 'other' in gate"):
        from_qasm2(qasm_str)


def test_from_qasm2_concatenates_several_quantum_registers():
    """Several quantum registers are laid out one after another, in the order they are declared."""
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg a[2];",
            "qreg b[2];",
            "creg c[2];",
            "h a[0];",
            "cx a[1], b[0];",
            "x b[1];",
            "measure b -> c;",
        ]
    )
    circuit = from_qasm2(qasm_str)
    assert circuit.nqubits == 4
    assert [str(gate) for gate in circuit.gates] == ["H(0)", "CNOT(1, 2)", "X(3)", "M(2, 3, onto=c)"]


def test_from_qasm2_rejects_a_quantum_register_declared_after_an_instruction():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg a[1];",
            "h a[0];",
            "qreg b[1];",
        ]
    )
    with pytest.raises(ValueError, match="must all be declared before the first instruction"):
        from_qasm2(qasm_str)


def test_from_qasm2_rejects_a_repeated_quantum_register_name():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg a[1];",
            "qreg a[1];",
        ]
    )
    with pytest.raises(ValueError, match="'a' is declared more than once"):
        from_qasm2(qasm_str)


def test_from_qasm2_rejects_an_out_of_range_qubit_in_a_gate():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg a[2];",
            "qreg b[2];",
            "h a[2];",
        ]
    )
    with pytest.raises(ValueError, match="Qubit 2 is out of range for quantum register 'a'"):
        from_qasm2(qasm_str)


def test_from_qasm2_rejects_an_out_of_range_qubit_in_a_measurement():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg a[2];",
            "qreg b[2];",
            "creg c[2];",
            "measure a[2] -> c[0];",
        ]
    )
    with pytest.raises(ValueError, match="Qubit 2 is out of range for quantum register 'a'"):
        from_qasm2(qasm_str)


def test_from_qasm2_rejects_a_gate_whose_operands_name_no_register():
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg a[1];",
            "h a;",
        ]
    )
    with pytest.raises(ValueError, match="do not refer to a quantum register"):
        from_qasm2(qasm_str)


# --- Adjoint gates, which OpenQASM 2.0 has no inverse modifier for (SDK-455) ---
@pytest.mark.parametrize(
    ("gate", "expected_line"),
    [
        (Adjoint(S(0)), "sdg q[0];"),
        (Adjoint(T(0)), "tdg q[0];"),
        (Adjoint(H(0)), "h q[0];"),
        (Adjoint(I(0)), "id q[0];"),
        (Adjoint(SWAP(0, 1)), "swap q[0], q[1];"),
        (Adjoint(CNOT(0, 1)), "cx q[0], q[1];"),
        (Adjoint(CZ(0, 1)), "cz q[0], q[1];"),
        (Adjoint(Adjoint(S(0))), "s q[0];"),
        (Adjoint(RX(0, theta=0.5)), "rx(-0.5) q[0];"),
        (Adjoint(RZ(0, phi=0.5)), "rz(-0.5) q[0];"),
        (Adjoint(U1(0, phi=0.5)), "u1(-0.5) q[0];"),
        (Adjoint(U3(0, theta=0.1, phi=0.2, gamma=0.3)), "u3(-0.1, -0.3, -0.2) q[0];"),
        (Adjoint(U2(0, phi=0.2, gamma=0.3)), f"u3({-math.pi / 2}, -0.3, -0.2) q[0];"),
    ],
)
def test_to_qasm2_never_exports_an_adjoint_dagger(gate, expected_line):
    """The unicode dagger of an adjoint gate name is not valid OpenQASM 2.0 and must never be written out."""
    circuit = Circuit(2)
    circuit.add(gate)
    qasm_str = to_qasm2(circuit)
    assert "†" not in qasm_str
    assert qasm_str.splitlines()[-1] == expected_line


@pytest.mark.parametrize(
    "gate",
    [
        Adjoint(S(0)),
        Adjoint(T(0)),
        Adjoint(RX(0, theta=0.5)),
        Adjoint(U3(0, theta=0.1, phi=0.2, gamma=0.3)),
        Adjoint(U2(0, phi=0.2, gamma=0.3)),
        Adjoint(CNOT(0, 1)),
    ],
)
def test_qasm2_round_trip_preserves_an_adjoint_matrix(gate):
    """An adjoint gate must come back as the same unitary, rather than as the gate it is the adjoint of."""
    circuit = Circuit(2)
    circuit.add(gate)
    reconstructed = from_qasm2(to_qasm2(circuit))
    assert len(reconstructed.gates) == 1
    assert np.allclose(reconstructed.gates[0].matrix.dense(), gate.matrix.dense())


@pytest.mark.parametrize(
    "gate",
    [
        Adjoint(Controlled(0, basic_gate=H(1))),
        Controlled(0, basic_gate=Adjoint(S(1))),
        Controlled(0, 1, basic_gate=Z(2)),
        Controlled(0, basic_gate=RX(1, theta=0.5)),
        Exponential(X(0)),
    ],
)
def test_to_qasm2_raises_on_gates_it_cannot_name(gate):
    circuit = Circuit(3)
    circuit.add(gate)
    with pytest.raises(UnsupportedGateError, match="Cannot express"):
        to_qasm2(circuit)


def test_from_qasm2_rejects_an_unparseable_gate_name():
    """A dagger written by an older QiliSDK must not be silently truncated to the gate it is the adjoint of."""
    qasm_str = "\n".join(
        [
            "OPENQASM 2.0;",
            "qreg q[1];",
            "s† q[0];",
        ]
    )
    with pytest.raises(ValueError, match="Invalid gate name"):
        from_qasm2(qasm_str)


@pytest.mark.parametrize(("qasm_name", "gate"), [("sdg", S(0)), ("tdg", T(0))])
def test_from_qasm2_reads_dagger_gate_names(qasm_name, gate):
    circuit = from_qasm2("\n".join(["OPENQASM 2.0;", "qreg q[1];", f"{qasm_name} q[0];"]))
    assert len(circuit.gates) == 1
    assert np.allclose(circuit.gates[0].matrix.dense(), Adjoint(gate).matrix.dense())


# --- Gates of our own that could not be re-imported (SDK-455) ---
@pytest.mark.parametrize(
    ("gate", "expected_line"),
    [
        (I(0), "id q[0];"),
        (SWAP(0, 1), "swap q[0], q[1];"),
        (Controlled(1, basic_gate=Controlled(2, basic_gate=X(0))), "ccx q[1], q[2], q[0];"),
    ],
)
def test_qasm2_round_trip_of_our_own_gates(gate, expected_line):
    circuit = Circuit(3)
    circuit.add(gate)
    qasm_str = to_qasm2(circuit)
    assert qasm_str.splitlines()[-1] == expected_line
    reconstructed = from_qasm2(qasm_str)
    assert len(reconstructed.gates) == 1
    assert reconstructed.gates[0].name == gate.name
    assert reconstructed.gates[0].qubits == gate.qubits


def test_from_qasm2_still_reads_the_identity_written_as_i():
    circuit = from_qasm2("\n".join(["OPENQASM 2.0;", "qreg q[1];", "i q[0];"]))
    assert [gate.name for gate in circuit.gates] == ["I"]


def test_from_qasm2_rejects_a_toffoli_on_the_wrong_number_of_qubits():
    qasm_str = "\n".join(["OPENQASM 2.0;", "qreg q[2];", "ccx q[0], q[1];"])
    with pytest.raises(UnsupportedGateError, match="acts on three qubits, got 2"):
        from_qasm2(qasm_str)


def test_classical_registers_round_trip_through_qasm2():
    syndrome, flag = ClassicalRegister(2, "syndrome"), ClassicalRegister(1, "flag")
    circuit = Circuit(2)
    circuit.add([X(0), M(0, 1, onto=syndrome), M(0, onto=flag), M(1, onto=syndrome[0]), M(1)])
    qasm = to_qasm2(circuit)
    assert qasm.splitlines()[3:] == [
        "creg syndrome[2];",
        "creg flag[1];",
        "creg c[2];",
        "x q[0];",
        "measure q -> syndrome;",
        "measure q[0] -> flag[0];",
        "measure q[1] -> syndrome[0];",
        "measure q[1] -> c[1];",
    ]
    assert from_qasm2(qasm) == circuit


def test_measuring_every_qubit_out_of_order_is_exported_bit_by_bit_to_qasm2():
    data = ClassicalRegister(2, "data")
    circuit = Circuit(2)
    circuit.add(M(0, 1, onto=[data[1], data[0]]))
    assert to_qasm2(circuit).splitlines()[-2:] == ["measure q[0] -> data[1];", "measure q[1] -> data[0];"]


@pytest.mark.parametrize("name", ["q", "x", "measure", "Data"])
def test_to_qasm2_rejects_unusable_register_names(name):
    circuit = Circuit(1)
    circuit.add(M(0, onto=ClassicalRegister(1, name)))
    with pytest.raises(ValueError, match=f"'{name}' can't be named"):
        to_qasm2(circuit)


def test_to_qasm2_rejects_a_register_named_like_the_default_one():
    circuit = Circuit(1)
    circuit.add([M(0), M(0, onto=ClassicalRegister(1, "c"))])
    with pytest.raises(ValueError, match="'c' can't be named"):
        to_qasm2(circuit)


@pytest.mark.parametrize(
    ("measurement", "match"),
    [("measure q -> b;", "different sizes"), ("measure q[0] -> b[3];", "Bit 3 is out of range")],
)
def test_from_qasm2_rejects_measurements_that_do_not_fit_their_register(measurement, match):
    qasm = f"OPENQASM 2.0;\nqreg q[2];\ncreg b[3];\n{measurement}"
    with pytest.raises(ValueError, match=match):
        from_qasm2(qasm)
