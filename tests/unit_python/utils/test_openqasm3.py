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


import math
import pathlib
import tempfile

import numpy as np
import pytest
from loguru_caplog import loguru_caplog as caplog  # ruff: ignore[unused-import]

from qilisdk.core import Parameter, QTensor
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
    Barrier,
    BasicGate,
    Circuit,
    ClassicalRegister,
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
from qilisdk.digital.exceptions import UnsupportedGateError
from qilisdk.utils.openqasm import from_qasm2, from_qasm3, from_qasm3_file, to_qasm2, to_qasm3, to_qasm3_file


def test_quantum_reg():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qreg q[2];
        """)
    expected = Circuit(2)
    assert c == expected


def test_quantum_reg_init_with_classical_constant():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const int N = 2;
            qreg q[N];
        """)
    expected = Circuit(2)
    assert c == expected


def test_classical_expression_init():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const int N = 2 * (1 + 1);
            qreg q[N];
        """)
    expected = Circuit(4)
    assert c == expected


def test_classical_expression_assignment():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            int N;
            N = 2 * (1 + 1);
            qreg q[N];
        """)
    expected = Circuit(4)
    assert c == expected


def test_rx():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(3.2) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=3.2))
    assert c == expected


def test_ry():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            ry(1.5) q[0];
        """)
    expected = Circuit(1)
    expected.add(RY(0, theta=1.5))
    assert c == expected


def test_rz():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rz(0.5) q[0];
        """)
    expected = Circuit(1)
    expected.add(RZ(0, phi=0.5))
    assert c == expected


def test_x():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            x q[0];
        """)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_y():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            y q[0];
        """)
    expected = Circuit(1)
    expected.add(Y(0))
    assert c == expected


def test_z():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            z q[0];
        """)
    expected = Circuit(1)
    expected.add(Z(0))
    assert c == expected


def test_h():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            h q[0];
        """)
    expected = Circuit(1)
    expected.add(H(0))
    assert c == expected


def test_s():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            s q[0];
        """)
    expected = Circuit(1)
    expected.add(S(0))
    assert c == expected


def test_t():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            t q[0];
        """)
    expected = Circuit(1)
    expected.add(T(0))
    assert c == expected


def test_cz():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[2] q;
            cz q[0], q[1];
        """)
    expected = Circuit(2)
    expected.add(CZ(0, 1))
    assert c == expected


def test_cnot():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[2] q;
            cx q[0], q[1];
        """)
    expected = Circuit(2)
    expected.add(CNOT(0, 1))
    assert c == expected


def test_u1():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            u1(0.5) q[0];
        """)
    expected = Circuit(1)
    expected.add(U1(0, phi=0.5))
    assert c == expected


def test_u2():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            u2(0.5, 1.0) q[0];
        """)
    expected = Circuit(1)
    expected.add(U2(0, phi=0.5, gamma=1.0))
    assert c == expected


def test_u3():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            u3(0.5, 1.0, 1.5) q[0];
        """)
    expected = Circuit(1)
    expected.add(U3(0, theta=0.5, phi=1.0, gamma=1.5))
    assert c == expected


def test_x_on_multiple_qubits():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[3] q;
            x q;
        """)
    expected = Circuit(3)
    expected.add(X(0))
    expected.add(X(1))
    expected.add(X(2))
    assert c == expected


def test_x_on_multiple_qubits_partial_register():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[3] q;
            x q[0:2];
        """)
    expected = Circuit(3)
    expected.add(X(0))
    expected.add(X(1))
    assert c == expected


def test_x_on_multiple_qubits_partial_register_with_step():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[5] q;
            x q[0:2:5];
        """)
    expected = Circuit(5)
    expected.add(X(0))
    expected.add(X(2))
    expected.add(X(4))
    assert c == expected


def test_x_on_multiple_qubits_specific_qubits_in_register():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[5] q;
            x q[{0, 2, 4}];
        """)
    expected = Circuit(5)
    expected.add(X(0))
    expected.add(X(2))
    expected.add(X(4))
    assert c == expected


def test_measure():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            measure q[0];
        """)
    expected = Circuit(1)
    expected.add(M(0))
    assert c == expected


@pytest.mark.parametrize(
    "statements",
    [
        "bit[2] b; b[1] = measure q[0];",
        "bit[2] b; measure q[0] -> b[1];",
        "creg b[2]; measure q[0] -> b[1];",
    ],
)
def test_measure_onto_a_bit(statements):
    c = from_qasm3(f'OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; {statements}')
    expected = Circuit(3)
    expected.add(M(0, onto=ClassicalRegister(2, "b")[1]))
    assert c == expected


@pytest.mark.parametrize("statements", ["bit[2] b; b = measure q;", "bit[2] b = measure q;"])
def test_measure_onto_a_whole_register(statements):
    c = from_qasm3(f'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; {statements}')
    expected = Circuit(2)
    expected.add(M(0, 1, onto=ClassicalRegister(2, "b")))
    assert c == expected


@pytest.mark.parametrize(
    ("statements", "match"),
    [
        ("b[0] = measure q[0]; if (b[0]) x q[1];", "depends on a measurement"),
        ("b[0] = measure q[0]; if (b == 1) { x q[1]; }", "depends on a measurement"),
        ("b = measure q; b = 1;", "after measuring into it"),
        ("d = measure q[0];", "Undefined register of bits: d"),
    ],
)
def test_unsupported_uses_of_measured_bits_raise(statements, match):
    qasm = f'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; bit[2] b; {statements}'
    with pytest.raises(ValueError, match=match):
        from_qasm3(qasm)


def test_int_def():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const int N = 5;
            qreg q[N];
        """)
    expected = Circuit(5)
    assert c == expected


def test_float_def():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const float PI = 3.14159;
            qubit[1] q;
            rz(PI) q[0];
        """)
    expected = Circuit(1)
    expected.add(RZ(0, phi=math.pi))
    assert c == expected


def test_bool_def():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const bool FLAG = true;
            qubit[1] q;
            if (FLAG) x q[0];
        """)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_complex_def():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const complex PHASE = 1.0 + 0.5 im;
            qubit[1] q;
            rz(real(PHASE)) q[0];
            rz(imag(PHASE)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RZ(0, phi=1.0))
    expected.add(RZ(0, phi=0.5))
    assert c == expected


def test_bit_def():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const bit FLAG = 1;
            qubit[1] q;
            if (FLAG) x q[0];
        """)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_aliasing():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[5] q;
            let myqubits = q[0:2];
            x myqubits;
        """)
    expected = Circuit(5)
    expected.add(X(0))
    expected.add(X(1))
    assert c == expected


def test_custom_gate():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            gate myrx(theta) a {
                rx(theta) a;
            }
            myrx(1.5) q;
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1.5))
    assert c == expected


def test_custom_gate_indexing():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            gate myrx(theta) a {
                rx(theta) a;
            }
            myrx(1.5) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1.5))
    assert c == expected


def test_custom_gate_on_two_qubits_of_one_register():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            gate bell a, b { h a; cx a, b; }
            qubit[2] q;
            bell q[0], q[1];
        """)
    expected = Circuit(2)
    expected.add(H(0))
    expected.add(CNOT(0, 1))
    assert c == expected


def test_custom_gate_keeps_the_index_of_each_qubit():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            gate bell a, b { h a; cx a, b; }
            qubit[2] x;
            qubit[2] y;
            bell x[1], y[0];
        """)
    expected = Circuit(4)
    expected.add(H(1))
    expected.add(CNOT(1, 2))
    assert c == expected


def test_custom_gate_qubit_named_like_the_register():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            gate g q { h q; }
            qubit[2] q;
            g q[1];
        """)
    expected = Circuit(2)
    expected.add(H(1))
    assert c == expected


def test_custom_gate_qubits_named_like_the_register():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            gate bell q, r { h q; cx q, r; }
            qubit[2] q;
            bell q[0], q[1];
        """)
    expected = Circuit(2)
    expected.add(H(0))
    expected.add(CNOT(0, 1))
    assert c == expected


def test_custom_gate_qubits_named_like_crossed_registers():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            gate g a, b { h a; cx a, b; }
            qubit[2] b;
            qubit[1] a;
            g b[0], a[0];
        """)
    expected = Circuit(3)
    expected.add(H(0))
    expected.add(CNOT(0, 2))
    assert c == expected


def test_custom_gate_with_repeated_argument_values():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            gate rxry(theta, phi) a { rx(theta) a; ry(phi) a; }
            qubit[1] q;
            rxry(0.5, 0.5) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=0.5))
    expected.add(RY(0, theta=0.5))
    assert c == expected


def test_subroutine_int_return_type():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            def add_one(int a) -> int {
                return a + 1;
            }
            qubit[2] q;
            x q[add_one(0)];
        """)
    expected = Circuit(2)
    expected.add(X(1))
    assert c == expected


def test_subroutine_early_return():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            def add_one(int a) -> int {
                return;
                return a + 1;
            }
            qubit[2] q;
            x q[add_one(0)];
        """)
    expected = Circuit(2)
    expected.add(X(0))
    assert c == expected


def test_subroutine_float_return_type():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            def add_half(float a) -> float {
                return a + 0.5;
            }
            qubit[1] q;
            rz(add_half(1.0)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RZ(0, phi=1.5))
    assert c == expected


def test_subroutine_bool_return_type():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            def is_positive(int a) -> bool {
                return a > 0;
            }
            def is_negative(int a) -> bool {
                return a < 0;
            }
            qubit[1] q;
            if (is_positive(1)) x q[0];
            if (is_negative(1)) x q[0];
        """)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_comparisons():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const int A = 2;
            const int B = 3;
            qubit[1] q;
            if (A < B) {
                x q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_logical_operations():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const bool FLAG1 = true;
            const bool FLAG2 = false;
            qubit[1] q;
            if (FLAG1 && !FLAG2) {
                x q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_else_if():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const int A = 2;
            const int B = 3;
            qubit[1] q;
            if (A > B) {
                x q[0];
            } else if (A < B) {
                y q[0];
            } else {
                z q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(Y(0))
    assert c == expected


def test_nested_if():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const int A = 2;
            const int B = 3;
            const int C = 4;
            qubit[1] q;
            if (A < B) {
                if (B < C) {
                    x q[0];
                } else {
                    y q[0];
                }
            } else {
                z q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_switch_case():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const int A = 2;
            qubit[1] q;
            switch (A) {
                case 1 {
                    x q[0];
                }
                case 2 {
                    y q[0];
                }
                case 3 {
                    z q[0];
                }
                default {
                    h q[0];
                }
            }
        """)
    expected = Circuit(1)
    expected.add(Y(0))
    assert c == expected


def test_switch_default_case():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const int A = 4;
            qubit[1] q;
            switch (A) {
                case 1 {
                    x q[0];
                }
                case 2 {
                    y q[0];
                }
                case 3 {
                    z q[0];
                }
                default {
                    h q[0];
                }
            }
        """)
    expected = Circuit(1)
    expected.add(H(0))
    assert c == expected


def test_pi():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rz(pi) q[0];
        """)
    expected = Circuit(1)
    expected.add(RZ(0, phi=math.pi))
    assert c == expected


def test_sin():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(sin(pi / 2)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1.0))
    assert c == expected


def test_cos():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(cos(pi)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=-1.0))
    assert c == expected


def test_tan():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(tan(pi / 4)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1.0))
    assert c == expected


def test_arcsin():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(arcsin(1.0)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=math.asin(1.0)))
    assert c == expected


def test_arccos():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(arccos(0.0)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=math.acos(0.0)))
    assert c == expected


def test_arctan():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(arctan(1.0)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=math.atan(1.0)))
    assert c == expected


def test_rotl():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(rotl(1, 2)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=4))
    assert c == expected


def test_rotr():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(rotr(4, 2)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1))
    assert c == expected


def test_mod_function():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(mod(5, 2)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1.0))
    assert c == expected


def test_floor():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(floor(1.5)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1.0))
    assert c == expected


def test_ceiling():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(ceiling(1.5)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=2.0))
    assert c == expected


def test_log():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(log(euler)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1.0))
    assert c == expected


def test_exp():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(exp(1)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=math.exp(1)))
    assert c == expected


def test_mod():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(5 % 2) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1.0))
    assert c == expected


def test_sqrt():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(sqrt(4)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=2.0))
    assert c == expected


def test_euler():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(euler) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=math.e))
    assert c == expected


def test_tau():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(tau) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=2 * math.pi))
    assert c == expected


def test_subroutine_without_return_type():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            def apply_hadamard(qubit q) {
                h q;
            }
            qubit[1] q;
            apply_hadamard(q[0]);
        """)
    expected = Circuit(1)
    expected.add(H(0))
    assert c == expected


def test_subroutine_with_empty_return():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            def apply_hadamard(qubit q) {
                h q;
                return;
                x q; // This should not be executed
            }
            qubit[1] q;
            apply_hadamard(q[0]);
        """)
    expected = Circuit(1)
    expected.add(H(0))
    assert c == expected


def test_unit_ns():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(1ns) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1e-9))
    assert c == expected


def test_unit_ms():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(1ms) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1e-3))
    assert c == expected


def test_unit_us():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(1us) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1e-6))
    assert c == expected


def test_unit_s():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(1s) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1.0))
    assert c == expected


def test_bad_subroutine_raises_error():
    with pytest.raises(ValueError, match="Unsupported"):
        from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            bad_subroutine();
        """)


def test_variables_that_doesnt_exist_raises_error():
    with pytest.raises(ValueError, match="Undefined variable"):
        from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(UNDEFINED_VARIABLE) q[0];
        """)


def test_operator_addition():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(1.0 + 2.0) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=3.0))
    assert c == expected


def test_operator_subtraction():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(5.0 - 2.0) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=3.0))
    assert c == expected


def test_operator_power():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(2.0 ** 3.0) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=8.0))
    assert c == expected


def test_operator_multiplication():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(2.0 * 3.0) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=6.0))
    assert c == expected


def test_operator_division():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            rx(6.0 / 2.0) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=3.0))
    assert c == expected


def test_operator_bitwise_and():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            bit[4] a = "1010";
            bit[4] b = "0101";
            qubit[1] q;
            rx(a & b) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=0.0))
    assert c == expected


def test_operator_bitwise_or():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            bit[4] a = "1010";
            bit[4] b = "0101";
            qubit[1] q;
            rx(a | b) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=15.0))
    assert c == expected


def test_operator_bitwise_left_shift():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            bit[4] a = "1010";
            qubit[1] q;
            rx(a << 1) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=20.0))
    assert c == expected


def test_operator_bitwise_left_shift_overflow():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            bit[4] a = "1010";
            bit[4] result = a << 1;
            qubit[1] q;
            rx(result) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=4.0))
    assert c == expected


def test_operator_bitwise_right_shift():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            bit[4] a = "1010";
            qubit[1] q;
            rx(a >> 1) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=5.0))
    assert c == expected


def test_operator_equality():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const int A = 2;
            const int B = 3;
            qubit[1] q;
            if (A == B) {
                x q[0];
            } else {
                y q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(Y(0))
    assert c == expected


def test_operator_inequality():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const int A = 2;
            const int B = 3;
            qubit[1] q;
            if (A != B) {
                x q[0];
            } else {
                y q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_operator_less_than():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const int A = 2;
            const int B = 3;
            qubit[1] q;
            if (A < B) {
                x q[0];
            } else {
                y q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_operator_less_than_or_equal():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const int A = 2;
            const int B = 3;
            qubit[1] q;
            if (A <= B) {
                x q[0];
            } else {
                y q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_operator_greater_than():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const int A = 2;
            const int B = 3;
            qubit[1] q;
            if (A > B) {
                x q[0];
            } else {
                y q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(Y(0))
    assert c == expected


def test_operator_greater_than_or_equal():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const int A = 2;
            const int B = 3;
            qubit[1] q;
            if (A >= B) {
                x q[0];
            } else {
                y q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(Y(0))
    assert c == expected


def test_operator_logical_and():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const bool FLAG1 = true;
            const bool FLAG2 = false;
            qubit[1] q;
            if (FLAG1 && FLAG2) {
                x q[0];
            } else {
                y q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(Y(0))
    assert c == expected


def test_operator_logical_or():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const bool FLAG1 = true;
            const bool FLAG2 = false;
            qubit[1] q;
            if (FLAG1 || FLAG2) {
                x q[0];
            } else {
                y q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_operator_logical_not():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            const bool FLAG = true;
            qubit[1] q;
            if (!FLAG) {
                x q[0];
            } else {
                y q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(Y(0))
    assert c == expected


def test_operator_self_negation():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            int a = 5;
            a = -a;
            rx(a) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=-5.0))
    assert c == expected


def test_angle():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            angle theta = pi / 2;
            rx(theta) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=math.pi / 2))
    assert c == expected


def test_stretch():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            stretch theta = pi;
            rx(theta) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=math.pi))
    assert c == expected


def test_duration():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            duration t = 1ms;
            rx(t) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1e-3))
    assert c == expected


def test_uint():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            uint[4] a = 5;
            rx(a) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=5.0))
    assert c == expected


def test_uint_overflow():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            uint[4] a = 16;
            rx(a) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=0.0))
    assert c == expected


def test_array_int():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            array[int[32], 5] arr = {0, 1, 2, 3, 4};
            rx(arr[2]) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=2.0))
    assert c == expected


def test_array_multi_dim():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            array[int[32], 2, 3] arr = {{0, 1, 2}, {3, 4, 5}};
            rx(arr[1, 2]) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=5.0))
    assert c == expected


def test_in_place_addition():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            int a = 1;
            a += 2;
            rx(a) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=3.0))
    assert c == expected


def test_in_place_subtraction():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            int a = 5;
            a -= 2;
            rx(a) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=3.0))
    assert c == expected


def test_modifier_ctrll():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[2] q;
            ctrl @ h q[0], q[1];
        """)
    expected = Circuit(2)
    expected.add(Controlled(0, basic_gate=H(1)))
    assert c == expected


def test_modifier_negctrl():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[2] q;
            negctrl @ h q[0], q[1];
        """)
    expected = Circuit(2)
    expected.add(X(0))
    expected.add(Controlled(0, basic_gate=H(1)))
    expected.add(X(0))
    assert c == expected


def test_modifier_pow():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            pow(2) @ h q[0];
        """)
    expected = Circuit(1)
    expected.add(H(0))
    expected.add(H(0))
    assert c == expected


def test_modifier_pow_neg():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            pow(-1) @ h q[0];
        """)
    expected = Circuit(1)
    expected.add(Adjoint(H(0)))
    assert c == expected


def test_modifier_pow_one():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            pow(1) @ h q[0];
        """)
    expected = Circuit(1)
    expected.add(H(0))
    assert c == expected


def test_modifier_fractional_power_raises_error():
    with pytest.raises(ValueError, match="Invalid value"):
        from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            pow(0.5) @ h q[0];
        """)


def test_modifier_inv():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            inv @ h q[0];
        """)
    expected = Circuit(1)
    expected.add(Adjoint(H(0)))
    assert c == expected


def test_include_raises_on_bad_path():
    with pytest.raises(ValueError, match=r"something.inc"):
        from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            include "something.inc";
        """)


def test_for_range_with_step():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[5] q;
            for int i in [0:2:5] {
                x q[i];
            }
        """)
    expected = Circuit(5)
    expected.add(X(0))
    expected.add(X(2))
    expected.add(X(4))
    assert c == expected


def test_for_in_array():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[5] q;
            array[int[32], 3] indices = {0, 2, 4};
            for int[32] i in indices {
                x q[i];
            }
        """)
    expected = Circuit(5)
    expected.add(X(0))
    expected.add(X(2))
    expected.add(X(4))
    assert c == expected


def test_while_loop():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            int i = 0;
            while (i < 3) {
                x q[0];
                i += 1;
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    expected.add(X(0))
    expected.add(X(0))
    assert c == expected


def test_while_loop_with_break():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            int i = 0;
            while (i < 5) {
                x q[0];
                if (i == 2) {
                    break;
                }
                i += 1;
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    expected.add(X(0))
    expected.add(X(0))
    assert c == expected


def test_while_loop_with_continue():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            int i = 0;
            while (i < 5) {
                i += 1;
                if (i % 2 == 0) {
                    continue;
                }
                x q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    expected.add(X(0))
    expected.add(X(0))
    assert c == expected


def test_for_loop_with_break():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            for int i in [0:5] {
                if (i != 3) {
                } else {
                    break;
                }
                x q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    expected.add(X(0))
    expected.add(X(0))
    assert c == expected


def test_for_loop_with_continue():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            for int i in [0:5] {
                if (i % 2 == 0) {
                    continue;
                }
                x q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    expected.add(X(0))
    assert c == expected


def test_break_inside_switch_inside_for_loop():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            for int i in [0:5] {
                switch (i) {
                    case 2 {
                        break;
                    }
                    default {
                        x q[0];
                    }
                }
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    expected.add(X(0))
    assert c == expected


def test_break_inside_switch_default_case_inside_for_loop():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            for int i in [0:5] {
                switch (i) {
                    case 2 {
                        x q[0];
                    }
                    default {
                        break;
                    }
                }
            }
        """)
    expected = Circuit(1)
    assert c == expected


def test_input_creates_parameter():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            input float theta;
            rx(theta) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=Parameter("theta", 0.0)))
    assert c == expected


def test_simple_circuit_roundtrip():
    original_qasm = """
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
x q[0];
rx(3.0) q[0];
h q[1];
"""
    c = from_qasm3(original_qasm)
    qasm = to_qasm3(c)
    assert qasm.strip() == original_qasm.strip()


def test_circuit_with_measurements_roundtrip():
    qasm = """
    OPENQASM 3.0;
     include "stdgates.inc";
     qubit[2] q;
     h q[0];
     ctrl @ x q[0], q[1];
     measure q[0,1];
    """
    c = from_qasm3(qasm)
    qasm = to_qasm3(c)
    assert qasm.strip() == qasm.strip()


def test_reverse_roundtrip():
    c = Circuit(2)
    c.add(X(0))
    c.add(CNOT(0, 1))
    c.add(CZ(0, 1))
    c.add(M(0, 1))
    qasm = to_qasm3(c)
    circ = from_qasm3(qasm)
    assert circ == c


def test_to_file():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            x q[0];
        """)
    with tempfile.NamedTemporaryFile(delete=True) as tmp:
        to_qasm3_file(c, tmp.name)
        qasm = pathlib.Path(tmp.name).read_text(encoding="utf-8")
    expected_qasm = """OPENQASM 3.0;
include "stdgates.inc";
qubit[1] q;
x q[0];
"""
    assert qasm.strip() == expected_qasm.strip()


def test_from_file():
    qasm = """OPENQASM 3.0;
include "stdgates.inc";
qubit[1] q;
x q[0];
"""
    with tempfile.NamedTemporaryFile(delete=True) as tmp:
        tmp.write(qasm.encode())
        tmp.flush()
        c = from_qasm3_file(tmp.name)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_cast_to_int():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            float a = 1.5;
            int b = int(a);
            rx(b) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=1.0))
    assert c == expected


def test_cast_to_float():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            int a = 2;
            float b = float(a);
            rx(b) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=2.0))
    assert c == expected


def test_cast_to_bit():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            int a = 1;
            bit b = bit(a);
            if (b) {
                x q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_cast_to_bool():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            int a = 1;
            bool b = bool(a);
            if (b) {
                x q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_cast_to_complex():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            float a = 1.0;
            complex c = complex(a);
            rz(real(c)) q[0];
            rz(imag(c)) q[0];
        """)
    expected = Circuit(1)
    expected.add(RZ(0, phi=1.0))
    expected.add(RZ(0, phi=0.0))
    assert c == expected


def test_bad_register():
    with pytest.raises(ValueError, match="Undefined register"):
        from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            x q[0];
        """)


def test_hardware_qubit_index():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            x $0;
        """)
    expected = Circuit(1)
    expected.add(X(0))
    assert c == expected


def test_index_out_of_range():
    with pytest.raises(ValueError, match="out of bounds"):
        from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            x q[1];
        """)


def test_include_file():
    other_file_qasm = """
            OPENQASM 3.0;
            include "stdgates.inc";
            def apply_hadamard(qubit q) {
                h q;
            }
    """
    with tempfile.NamedTemporaryFile(delete=True, suffix=".qasm") as tmp:
        tmp.write(other_file_qasm.encode())
        tmp.flush()
        c = from_qasm3(f"""
            OPENQASM 3.0;
            include "stdgates.inc";
            include "{tmp.name}";
            qubit[1] q;
            apply_hadamard(q[0]);
        """)
    expected = Circuit(1)
    expected.add(H(0))
    assert c == expected


def test_int_with_size():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            int[16] a = 42;
            rx(a) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=42.0))
    assert c == expected


def test_for_loop_inside_subroutine():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            def test() -> int {
                for int i in [0:5] {
                    return 1;
                }
                return 0;
            }
            qubit[test()] q;
            """)
    expected = Circuit(1)
    assert c == expected


def test_while_loop_inside_subroutine():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            def test() -> int {
                int i = 0;
                while (i < 5) {
                    return 1;
                }
                return 0;
            }
            qubit[test()] q;
            """)
    expected = Circuit(1)
    assert c == expected


def test_for_over_discrete_set():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            for int i in {0, 2, 4} {
                x q[0];
            }
        """)
    expected = Circuit(1)
    expected.add(X(0))
    expected.add(X(0))
    expected.add(X(0))
    assert c == expected


def test_init_with_other_variable():
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            int a = 1;
            int b = a + 1;
            rx(b) q[0];
        """)
    expected = Circuit(1)
    expected.add(RX(0, theta=2.0))
    assert c == expected


def test_bad_loop_range():
    with pytest.raises(ValueError, match="Invalid loop setup"):
        from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            for int i in [5:1.0] {
                x q[0];
            }
        """)


def test_not_iterable_loop():
    with pytest.raises(ValueError, match="not iterable"):
        from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            int a = 3;
            for int i in a {
                x q[0];
            }
        """)


# --- Adjoint gates, which must be written out as the "inv @" modifier (SDK-455) ---
@pytest.mark.parametrize(
    ("gate", "expected_line"),
    [
        (Adjoint(S(0)), "inv @ s q[0];"),
        (Adjoint(T(0)), "inv @ t q[0];"),
        (Adjoint(Adjoint(H(0))), "inv @ inv @ h q[0];"),
        (Adjoint(RX(0, theta=0.5)), "inv @ rx(0.5) q[0];"),
        (Adjoint(CNOT(0, 1)), "inv @ ctrl @ x q[0], q[1];"),
        (Controlled(0, basic_gate=Adjoint(S(1))), "ctrl @ inv @ s q[0], q[1];"),
    ],
)
def test_to_qasm3_never_exports_an_adjoint_dagger(gate, expected_line):
    """The unicode dagger of an adjoint gate name is not valid OpenQASM 3.0 and must never be written out."""
    circuit = Circuit(2)
    circuit.add(gate)
    qasm_str = to_qasm3(circuit)
    assert "†" not in qasm_str
    assert qasm_str.splitlines()[-1] == expected_line


@pytest.mark.parametrize(
    "gate",
    [
        Adjoint(S(0)),
        Adjoint(T(0)),
        Adjoint(Adjoint(H(0))),
        Adjoint(RX(0, theta=0.5)),
        Adjoint(CNOT(0, 1)),
        Controlled(0, basic_gate=Adjoint(S(1))),
    ],
)
def test_qasm3_round_trip_preserves_an_adjoint_matrix(gate):
    """An adjoint gate must come back as the same unitary, rather than as the gate it is the adjoint of."""
    circuit = Circuit(2)
    circuit.add(gate)
    reconstructed = from_qasm3(to_qasm3(circuit))
    assert len(reconstructed.gates) == 1
    assert np.allclose(reconstructed.gates[0].matrix.dense(), gate.matrix.dense())


class _UnnamedGate(BasicGate):
    """A gate with a valid identifier for a name that is not a gate of stdgates.inc."""

    def __init__(self, qubit: int) -> None:
        super().__init__((qubit,))

    @property
    def name(self) -> str:
        return "Foo"

    def _generate_matrix(self) -> QTensor:
        return QTensor(np.eye(2, dtype=complex))


@pytest.mark.parametrize("gate", [Exponential(X(0)), _UnnamedGate(0)])
def test_to_qasm3_raises_on_gates_it_cannot_name(gate):
    circuit = Circuit(1)
    circuit.add(gate)
    with pytest.raises(UnsupportedGateError, match="Cannot express"):
        to_qasm3(circuit)


@pytest.mark.parametrize("qasm_name", ["sdg", "tdg"])
def test_from_qasm3_reads_dagger_gate_names(qasm_name):
    c = from_qasm3(f"""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            {qasm_name} q[0];
        """)
    expected = Circuit(1)
    expected.add(Adjoint(S(0)) if qasm_name == "sdg" else Adjoint(T(0)))
    assert c == expected


# --- Gates of our own that could not be re-imported (SDK-455) ---
@pytest.mark.parametrize(
    ("gate", "expected_line"),
    [
        (I(0), "id q[0];"),
        (SWAP(0, 1), "swap q[0], q[1];"),
        (CNOT(0, 1), "ctrl @ x q[0], q[1];"),
        (CZ(0, 1), "ctrl @ z q[0], q[1];"),
        (Controlled(1, basic_gate=Controlled(2, basic_gate=X(0))), "ctrl @ ctrl @ x q[1], q[2], q[0];"),
    ],
)
def test_qasm3_round_trip_of_our_own_gates(gate, expected_line):
    """A controlled gate must not count its controls twice, so that it can be read back in."""
    circuit = Circuit(3)
    circuit.add(gate)
    qasm_str = to_qasm3(circuit)
    assert qasm_str.splitlines()[-1] == expected_line
    reconstructed = from_qasm3(qasm_str)
    assert len(reconstructed.gates) == 1
    assert reconstructed.gates[0].name == gate.name
    assert reconstructed.gates[0].qubits == gate.qubits
    assert np.allclose(reconstructed.gates[0].matrix.dense(), gate.matrix.dense())


@pytest.mark.parametrize("qasm_name", ["ccx", "toffoli"])
def test_from_qasm3_reads_a_toffoli_by_name(qasm_name):
    c = from_qasm3(f"""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[3] q;
            {qasm_name} q[0], q[1], q[2];
        """)
    expected = Circuit(3)
    expected.add(Controlled(0, 1, basic_gate=X(2)))
    assert c == expected


@pytest.mark.parametrize("qasm_name", ["cx", "cnot"])
def test_from_qasm3_reads_a_cnot_by_name(qasm_name):
    c = from_qasm3(f"""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[2] q;
            {qasm_name} q[0], q[1];
        """)
    expected = Circuit(2)
    expected.add(CNOT(0, 1))
    assert c == expected


@pytest.mark.parametrize("qasm_name", ["id", "i"])
def test_from_qasm3_reads_the_identity(qasm_name):
    c = from_qasm3(f"""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[1] q;
            {qasm_name} q[0];
        """)
    expected = Circuit(1)
    expected.add(I(0))
    assert c == expected


def test_from_qasm3_controls_a_two_qubit_gate():
    """A control modifier on a two-qubit gate adds a control, rather than being absorbed by the gate."""
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[3] q;
            ctrl @ cz q[0], q[1], q[2];
            ctrl @ swap q[0], q[1], q[2];
        """)
    expected = Circuit(3)
    expected.add(Controlled(0, basic_gate=CZ(1, 2)))
    expected.add(Controlled(0, basic_gate=SWAP(1, 2)))
    assert c == expected


def test_from_qasm3_control_modifier_after_another_modifier():
    """Control modifiers take the leading qubits in order, wherever they sit among the other modifiers."""
    c = from_qasm3("""
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[2] q;
            inv @ ctrl @ s q[0], q[1];
            pow(2) @ ctrl @ h q[0], q[1];
        """)
    expected = Circuit(2)
    expected.add(Adjoint(Controlled(0, basic_gate=S(1))))
    expected.add(Controlled(0, basic_gate=H(1)))
    expected.add(Controlled(0, basic_gate=H(1)))
    assert c == expected


def test_classical_registers_round_trip_through_qasm3():
    syndrome, flag = ClassicalRegister(2, "syndrome"), ClassicalRegister(1, "flag")
    circuit = Circuit(2)
    circuit.add([M(0, onto=syndrome[1]), M(1, onto=flag), M(0, 1)])
    qasm = to_qasm3(circuit)
    assert qasm.splitlines()[3:] == [
        "bit[2] syndrome;",
        "bit[1] flag;",
        "syndrome[1] = measure q[0];",
        "flag[0] = measure q[1];",
        "measure q[0,1];",
    ]
    assert from_qasm3(qasm) == circuit


def test_default_bits_of_other_qubits_round_trip_through_qasm3():
    circuit = Circuit(2)
    circuit.add([M(0, onto=circuit.get_classical_register("default", 1)), M(0)])
    qasm = to_qasm3(circuit)
    assert qasm.splitlines()[3:] == ["bit[2] c;", "c[1] = measure q[0];", "c[0] = measure q[0];"]
    assert from_qasm3(qasm) == circuit


@pytest.mark.parametrize("name", ["q", "x", "measure"])
def test_to_qasm3_rejects_unusable_register_names(name):
    circuit = Circuit(1)
    circuit.add(M(0, onto=ClassicalRegister(1, name)))
    with pytest.raises(ValueError, match=f"'{name}' can't be named"):
        to_qasm3(circuit)


def test_to_qasm3_rejects_a_register_that_reads_back_as_the_default_one():
    register = ClassicalRegister(2, "c")
    clashing, alone = Circuit(2), Circuit(2)
    clashing.add([M(0), M(1, onto=register[0])])
    with pytest.raises(ValueError, match="'c' can't be named"):
        to_qasm3(clashing)
    alone.add(M(1, onto=register[0]))
    assert "c[0] = measure q[1];" in to_qasm3(alone)


def test_register_named_c_of_another_size_round_trips_through_qasm3():
    circuit = Circuit(2)
    circuit.add([M(0), M(1, onto=ClassicalRegister(1, "c"))])
    assert from_qasm3(to_qasm3(circuit)) == circuit


@pytest.mark.parametrize(("export", "name"), [(to_qasm2, "OpenQASM 2.0"), (to_qasm3, "OpenQASM 3.0")])
def test_exports_warn_when_collapse_is_lost(caplog, export, name):  # ruff: ignore[redefined-while-unused]
    collapsing, final, peeking = Circuit(1), Circuit(1), Circuit(1)
    collapsing.add([H(0), M(0), H(0)])
    final.add([H(0), M(0, collapse=False), Barrier(), M(0)])
    peeking.add([H(0), M(0, collapse=False), M(0), H(0)])
    export(collapsing)
    export(final)
    assert "collapse=False" not in caplog.text
    export(peeking)
    assert f"{name} can't express a measurement with collapse=False" in caplog.text


def test_register_named_c_with_one_bit_per_qubit_is_imported_as_the_default_one():
    circuit = Circuit(2)
    circuit.add(M(0, onto=ClassicalRegister(2, "c")[1]))
    for imported in (from_qasm2(to_qasm2(circuit)), from_qasm3(to_qasm3(circuit))):
        assert imported.classical_registers == (ClassicalRegister(2, "default"),)


def test_default_register_of_another_size_is_imported_as_c():
    # As after a layout onto a larger device, where it can't be recognised as the default one
    circuit = Circuit(3)
    circuit.add(M(2, onto=ClassicalRegister(2, "default")[0]))
    for imported in (from_qasm2(to_qasm2(circuit)), from_qasm3(to_qasm3(circuit))):
        assert imported.gates == [M(2, onto=ClassicalRegister(2, "c")[0])]


@pytest.mark.parametrize(("export", "parse"), [(to_qasm2, from_qasm2), (to_qasm3, from_qasm3)])
def test_measurements_collapse_after_a_round_trip(export, parse):
    circuit = Circuit(1)
    circuit.add(M(0, collapse=False))
    assert parse(export(circuit)).gates == [M(0)]


@pytest.mark.parametrize("export", [to_qasm2, to_qasm3])
def test_conditioned_gates_cannot_be_exported(export):
    circuit = Circuit(1)
    circuit.add(X(0).conditioned_on(ClassicalRegister(1, "flag")))
    with pytest.raises(UnsupportedGateError, match="Classically conditioned gates"):
        export(circuit)
