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

import numpy as np
import pytest
from hypothesis import example, given, strategies
from numpy.testing import assert_allclose
from scipy.linalg import expm

from qilisdk.core.expression import Expression
from qilisdk.core.qtensor import QTensor
from qilisdk.core.variables import Domain, Parameter, Variable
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
    Barrier,
    Circuit,
    ClassicallyConditioned,
    ClassicalRegister,
    H,
    I,
    M,
    Reset,
    S,
    T,
    X,
    Y,
    Z,
)
from qilisdk.digital.exceptions import GateHasNoMatrixError, InvalidParameterNameError, ParametersNotEqualError
from qilisdk.digital.gates import Adjoint, BasicGate, Controlled, Exponential, Gate, GateNotParameterizedError
from qilisdk.settings import get_settings

COMPLEX_DTYPE = get_settings().complex_precision.dtype


# ------------------------------------------------------------------------------
# Helper to compare matrices
# ------------------------------------------------------------------------------
def assert_matrix_equal(actual: QTensor, expected: np.ndarray, rtol=1e-7, atol=1e-7):
    """
    Utility assertion for comparing two complex matrices for approximate equality.
    """
    actual = actual.dense()
    assert actual.shape == expected.shape, f"Shape mismatch: {actual.shape} vs {expected.shape}"
    assert_allclose(actual, expected, rtol=rtol, atol=atol)


# ------------------------------------------------------------------------------
# Non-Parameterized Single-Qubit Gates
# ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("gate_class", "expected_name", "expected_matrix"),
    [
        (I, "I", np.array([[1, 0], [0, 1]], dtype=COMPLEX_DTYPE)),
        (X, "X", np.array([[0, 1], [1, 0]], dtype=COMPLEX_DTYPE)),
        (Y, "Y", np.array([[0, -1j], [1j, 0]], dtype=COMPLEX_DTYPE)),
        (Z, "Z", np.array([[1, 0], [0, -1]], dtype=COMPLEX_DTYPE)),
        (S, "S", np.array([[1, 0], [0, 1j]], dtype=COMPLEX_DTYPE)),
        (T, "T", np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=COMPLEX_DTYPE)),
        (H, "H", (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=COMPLEX_DTYPE)),
    ],
)
def test_non_parameterized_gate(gate_class: type, expected_name: str, expected_matrix: np.ndarray):
    """Check name, matrix shape, and matrix values for single-qubit non-param gates."""
    qubit = 0
    gate = gate_class(qubit)

    # Check gate name
    assert gate.name == expected_name

    # Check that it is indeed a single-qubit gate
    assert gate.nqubits == 1

    # Check that it has no parameters
    assert gate.is_parameterized is False
    assert gate.nparameters == 0
    assert gate.get_parameter_names() == []
    assert gate._parameters == {}

    # Check target qubits
    assert gate.target_qubits == (qubit,)
    # For these gates, there are no control qubits
    assert gate.control_qubits == ()

    # Check the matrix
    assert_matrix_equal(gate.matrix, expected_matrix)


# ------------------------------------------------------------------------------
# Measurement Gate
# ------------------------------------------------------------------------------
def test_measurement_gate():
    """
    Special test for the M (Measurement) gate, which has no matrix representation
    but still shares common structure with Gate.
    """
    qubit = 1
    gate = M(qubit)

    assert gate.name == "M"
    assert gate.nqubits == 1
    assert gate.is_parameterized is False
    assert gate.nparameters == 0
    assert gate.get_parameter_names() == []
    assert gate.get_parameters() == {}
    assert gate.target_qubits == (qubit,)
    assert gate.control_qubits == ()

    # The base Gate sets `_matrix` to an empty array by default (since M has no matrix).
    with pytest.raises(GateHasNoMatrixError):
        gate.matrix


def test_gate_does_not_expose_public_parameters_attribute():
    gate = RX(0, theta=np.pi / 4)

    with pytest.raises(AttributeError):
        _ = gate.parameters

    assert gate.get_parameters() == {"theta": np.pi / 4}


# ------------------------------------------------------------------------------
# Rotation Gates
# ------------------------------------------------------------------------------
@pytest.mark.parametrize("angle", [0.0, np.pi / 4, np.pi / 2, np.pi, 2 * np.pi])
def test_rx_gate(angle: float):
    qubit = 2
    gate = RX(qubit, theta=angle)

    assert gate.name == "RX"
    assert gate.is_parameterized is True
    assert gate.nparameters == 1
    assert gate.get_parameter_names() == ["theta"]
    assert list(gate.get_parameters().keys()) == ["theta"]
    assert list(gate.get_parameters().values()) == [angle]
    assert list(gate.get_parameter_values()) == [angle]

    cos_half = np.cos(angle / 2)
    sin_half = np.sin(angle / 2)
    expected_matrix = np.array([[cos_half, -1j * sin_half], [-1j * sin_half, cos_half]], dtype=COMPLEX_DTYPE)
    assert_matrix_equal(gate.matrix, expected_matrix)
    assert gate.target_qubits == (qubit,)
    assert gate.control_qubits == ()


def test_rx_gate_term():
    """
    Create an RX gate with a Expression object as the angle parameter.
    """
    qubit = 2
    angle = np.pi
    constant = 2.0
    angle_term = constant * Parameter("test_angle", np.pi / constant)
    gate = RX(qubit, theta=angle_term)

    assert gate.name == "RX"
    assert gate.is_parameterized is True
    assert gate.nparameters == 1
    assert gate.target_qubits == (qubit,)
    assert gate.control_qubits == ()
    assert gate.get_parameter_names() == ["test_angle"]
    assert gate.nparameters == 1

    # Check that the parameter value is set correctly
    assert np.isclose(gate.get_parameters()["test_angle"], np.pi / constant)

    expected_matrix = np.array(
        [[np.cos(angle / 2), -1j * np.sin(angle / 2)], [-1j * np.sin(angle / 2), np.cos(angle / 2)]], dtype=complex
    )
    assert_matrix_equal(gate.matrix, expected_matrix)


@pytest.mark.parametrize("angle", [0, np.pi / 4, np.pi / 2, np.pi, 2 * np.pi])
def test_ry_gate(angle: float):
    qubit = 3
    gate = RY(qubit, theta=angle)

    assert gate.name == "RY"
    assert gate.is_parameterized is True
    assert gate.nparameters == 1

    cos_half = np.cos(angle / 2)
    sin_half = np.sin(angle / 2)
    expected_matrix = np.array([[cos_half, -sin_half], [sin_half, cos_half]], dtype=COMPLEX_DTYPE)
    assert_matrix_equal(gate.matrix, expected_matrix)


def test_ry_gate_term():
    """
    Create an RY gate with a Expression object as the angle parameter.
    """
    qubit = 3
    angle = np.pi
    constant = 2.0
    angle_term = constant * Parameter("test_angle", np.pi / constant)
    gate = RY(qubit, theta=angle_term)

    assert gate.name == "RY"
    assert gate.is_parameterized is True
    assert gate.nparameters == 1
    assert gate.target_qubits == (qubit,)
    assert gate.control_qubits == ()
    assert gate.get_parameter_names() == ["test_angle"]
    assert gate.nparameters == 1

    expected_matrix = np.array(
        [[np.cos(angle / 2), -np.sin(angle / 2)], [np.sin(angle / 2), np.cos(angle / 2)]], dtype=complex
    )
    assert_matrix_equal(gate.matrix, expected_matrix)


@pytest.mark.parametrize("angle", [0.0, np.pi / 4, np.pi / 2, np.pi, 2 * np.pi])
def test_rz_gate(angle: float):
    qubit = 4
    gate = RZ(qubit, phi=angle)

    assert gate.name == "RZ"
    assert gate.is_parameterized is True
    assert gate.nparameters == 1

    # The file's RZ uses the same form as RY in the code.
    # That might be a placeholder, but let's test correctness.
    expected_matrix = np.array([[np.exp(-0.5j * angle), 0.0], [0.0, np.exp(0.5j * angle)]], dtype=COMPLEX_DTYPE)
    assert_matrix_equal(gate.matrix, expected_matrix)


def test_rz_gate_term():
    """
    Create an RZ gate with a Expression object as the angle parameter.
    """
    qubit = 3
    angle = np.pi
    constant = 2.0
    angle_term = constant * Parameter("test_angle", np.pi / constant)
    gate = RZ(qubit, phi=angle_term)

    assert gate.name == "RZ"
    assert gate.is_parameterized is True
    assert gate.target_qubits == (qubit,)
    assert gate.control_qubits == ()
    assert gate.get_parameter_names() == ["test_angle"]
    assert gate.nparameters == 1

    # Check that the parameter value is set correctly
    assert np.isclose(gate.get_parameters()["test_angle"], np.pi / constant)

    expected_matrix = np.array([[np.exp(-0.5j * angle), 0.0], [0.0, np.exp(0.5j * angle)]], dtype=complex)
    assert_matrix_equal(gate.matrix, expected_matrix)


# ------------------------------------------------------------------------------
# U1 Gate Tests
# ------------------------------------------------------------------------------
@pytest.mark.parametrize("angle", [0.0, np.pi / 4, np.pi / 2, np.pi, 2 * np.pi])
def test_u1_gate(angle: float):
    qubit = 5
    gate = U1(qubit, phi=angle)

    assert gate.name == "U1"
    assert gate.is_parameterized is True
    assert gate.nparameters == 1

    expected_matrix = np.array([[1, 0], [0, np.exp(1j * angle)]], dtype=COMPLEX_DTYPE)
    assert_matrix_equal(gate.matrix, expected_matrix)


def test_u1_gate_term():
    """
    Create a U1 gate with a Expression object as the angle parameter.
    """
    qubit = 5
    angle = np.pi
    constant = 3.0
    angle_term = constant * Parameter("test_angle", np.pi / constant)
    gate = U1(qubit, phi=angle_term)

    assert gate.name == "U1"
    assert gate.is_parameterized is True
    assert gate.get_parameter_names() == ["test_angle"]
    assert gate.nparameters == 1
    assert gate.target_qubits == (qubit,)
    assert gate.control_qubits == ()

    # Check that the parameter value is set correctly
    assert np.isclose(gate.get_parameters()["test_angle"], np.pi / constant)

    expected_matrix = np.array([[1, 0], [0, np.exp(1j * angle)]], dtype=complex)
    assert_matrix_equal(gate.matrix, expected_matrix)


# ------------------------------------------------------------------------------
# U2 Gate Tests
# ------------------------------------------------------------------------------
@given(phi=strategies.floats(-1e3, 1e3), gamma=strategies.floats(-1e3, 1e3))
@example(phi=0.0, gamma=0.0)
@example(phi=np.pi / 4, gamma=np.pi / 4)
@example(phi=np.pi / 2, gamma=-np.pi / 2)
@example(phi=np.pi, gamma=2 * np.pi)
def test_u2_gate(phi, gamma):
    """
    Parametrized test for the U2 gate.

    Based on the docstring and the code:
        U2(phi, gamma) = 1/sqrt(2) * [[ 1,    - e^{-i*gamma} ],
                                    [ e^{i*phi},      e^{i*(phi+gamma)}   ]]
    """
    qubit = 7
    gate = U2(qubit, phi=phi, gamma=gamma)

    # Basic checks
    assert gate.name == "U2"
    assert gate.nqubits == 1
    assert gate.is_parameterized is True
    assert gate.nparameters == 2
    assert gate.get_parameter_names() == ["phi", "gamma"]
    assert gate.target_qubits == (qubit,)
    assert gate.control_qubits == ()

    # Check parameter values
    assert np.isclose(gate.get_parameters()["phi"], phi)
    assert np.isclose(gate.get_parameters()["gamma"], gamma)

    # Reconstruct the expected matrix
    factor = 1 / np.sqrt(2)
    a = 1
    b = -np.exp(1j * gamma)
    c = np.exp(1j * phi)
    d = np.exp(1j * (phi + gamma))

    expected_matrix = factor * np.array([[a, b], [c, d]], dtype=complex)
    assert_matrix_equal(gate.matrix, expected_matrix)


def test_u2_gate_term():
    """
    Create a U2 gate with Expression objects as the angle parameters.
    """
    qubit = 7
    phi = np.pi / 2
    gamma = np.pi / 3
    constant_phi = 2.0
    constant_gamma = 3.0
    phi_term = constant_phi * Parameter("test_phi", phi / constant_phi)
    gamma_term = constant_gamma * Parameter("test_gamma", gamma / constant_gamma)
    gate = U2(qubit, phi=phi_term, gamma=gamma_term)

    # Basic checks
    assert gate.name == "U2"
    assert gate.nqubits == 1
    assert gate.is_parameterized is True
    assert gate.nparameters == 2
    assert gate.get_parameter_names() == ["test_phi", "test_gamma"]
    assert gate.target_qubits == (qubit,)
    assert gate.control_qubits == ()

    # Check parameter values
    assert np.isclose(gate.get_parameters()["test_phi"], phi / constant_phi)
    assert np.isclose(gate.get_parameters()["test_gamma"], gamma / constant_gamma)

    # Reconstruct the expected matrix
    factor = 1 / np.sqrt(2)
    a = 1
    b = -np.exp(1j * gamma)
    c = np.exp(1j * phi)
    d = np.exp(1j * (phi + gamma))

    expected_matrix = factor * np.array([[a, b], [c, d]], dtype=COMPLEX_DTYPE)
    assert_matrix_equal(gate.matrix, expected_matrix)


# ------------------------------------------------------------------------------
# U3 Gate Tests
# ------------------------------------------------------------------------------
@given(theta=strategies.floats(-1e3, 1e3), phi=strategies.floats(-1e3, 1e3), gamma=strategies.floats(-1e3, 1e3))
@example(theta=0.0, phi=0.0, gamma=0.0)
@example(theta=np.pi / 4, phi=np.pi / 4, gamma=np.pi / 4)
@example(theta=np.pi / 2, phi=0, gamma=np.pi)
@example(theta=-np.pi, phi=np.e, gamma=-1.11)
def test_u3_gate(theta, phi, gamma):
    """
    Parametrized test for the U3 gate.

    Based on the docstring and the code:
        U2(phi, gamma) = [[cos(theta/2), -exp(i*gamma)*sin(theta/2)],
                                    [exp(i*phi)*sin(theta/2),    exp(i*(phi+gamma))*cos(theta/2)]]
    """
    qubit = 8
    gate = U3(qubit, theta=theta, phi=phi, gamma=gamma)

    # Basic checks
    assert gate.name == "U3"
    assert gate.nqubits == 1
    assert gate.is_parameterized is True
    assert gate.nparameters == 3
    assert gate.get_parameter_names() == ["theta", "phi", "gamma"]
    assert gate.target_qubits == (qubit,)
    assert gate.control_qubits == ()

    # Check parameter values
    assert np.isclose(gate.get_parameters()["theta"], theta)
    assert np.isclose(gate.get_parameters()["phi"], phi)
    assert np.isclose(gate.get_parameters()["gamma"], gamma)

    # Reconstruct the expected matrix.
    a = np.cos(theta / 2)
    b = -np.exp(1j * gamma) * np.sin(theta / 2)
    c = np.exp(1j * phi) * np.sin(theta / 2)
    d = np.exp(1j * (phi + gamma)) * np.cos(theta / 2)

    expected_matrix = np.array([[a, b], [c, d]], dtype=complex)

    assert_matrix_equal(gate.matrix, expected_matrix)


def test_u3_gate_term():
    """
    Create a U3 gate with Expression objects as the angle parameters.
    """
    qubit = 8
    theta = np.pi / 2
    phi = np.pi / 3
    gamma = np.pi / 4
    constant_theta = 2.0
    constant_phi = 3.0
    constant_gamma = 4.0
    theta_term = constant_theta * Parameter("test_theta", theta / constant_theta)
    phi_term = constant_phi * Parameter("test_phi", phi / constant_phi)
    gamma_term = constant_gamma * Parameter("test_gamma", gamma / constant_gamma)
    gate = U3(qubit, theta=theta_term, phi=phi_term, gamma=gamma_term)

    # Basic checks
    assert gate.name == "U3"
    assert gate.nqubits == 1
    assert gate.is_parameterized is True
    assert gate.nparameters == 3
    assert gate.get_parameter_names() == ["test_theta", "test_phi", "test_gamma"]
    assert gate.target_qubits == (qubit,)
    assert gate.control_qubits == ()

    # Check parameter values
    assert np.isclose(gate.get_parameters()["test_theta"], theta / constant_theta)
    assert np.isclose(gate.get_parameters()["test_phi"], phi / constant_phi)
    assert np.isclose(gate.get_parameters()["test_gamma"], gamma / constant_gamma)

    # Reconstruct the expected matrix.
    a = np.cos(theta / 2)
    b = -np.exp(1j * gamma) * np.sin(theta / 2)
    c = np.exp(1j * phi) * np.sin(theta / 2)
    d = np.exp(1j * (phi + gamma)) * np.cos(theta / 2)

    expected_matrix = np.array([[a, b], [c, d]], dtype=COMPLEX_DTYPE)

    assert_matrix_equal(gate.matrix, expected_matrix)


# ------------------------------------------------------------------------------
# CNOT Gate Tests
# ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("control", "target"),
    [
        (0, 1),
        (1, 0),
        (3, 5),
        (5, 3),
    ],
)
def test_cnot_gate(control: int, target: int):
    """
    Basic tests for the 2-qubit CNOT gate.
    The matrix is:
      [[1, 0, 0, 0],
       [0, 1, 0, 0],
       [0, 0, 0, 1],
       [0, 0, 1, 0]]
    irrespective of qubit indices, but we check that the
    control_qubits and target_qubits properties are set properly.
    """
    gate = CNOT(control, target)

    # Check class hierarchy and generics
    assert isinstance(gate, Controlled)
    assert gate.is_modified_from(X)

    # Check name, nqubits, parameters
    assert gate.name == "CNOT"
    assert gate.nqubits == 2
    assert gate.is_parameterized is False
    assert gate.nparameters == 0
    assert gate.get_parameter_names() == []
    assert gate.get_parameters() == {}

    # Check qubits
    assert gate.control_qubits == (control,)
    assert gate.target_qubits == (target,)
    assert gate.qubits == (control, target)

    # Check matrix
    expected_matrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=COMPLEX_DTYPE)
    assert_matrix_equal(gate.matrix, expected_matrix)


# ------------------------------------------------------------------------------
# CZ Gate Tests
# ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("control", "target"),
    [
        (0, 1),
        (1, 0),
        (2, 3),
        (4, 7),
    ],
)
def test_cz_gate(control, target):
    """
    Basic tests for the 2-qubit CZ gate.
    The code and docstring currently show a matrix identical to CNOT's,
    but let's just confirm it matches what's in the code:
      [[1, 0, 0, 0],
       [0, 1, 0, 0],
       [0, 0, 0, 1],
       [0, 0, 1, 0]]
    """
    gate = CZ(control, target)

    assert gate.name == "CZ"
    assert gate.nqubits == 2
    assert gate.is_parameterized is False
    assert gate.nparameters == 0

    # Check qubits
    assert gate.control_qubits == (control,)
    assert gate.target_qubits == (target,)
    assert gate.qubits == (control, target)

    # Check matrix
    # This is as coded, though it's unusual for a CZ gate:
    expected_matrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]], dtype=COMPLEX_DTYPE)
    assert_matrix_equal(gate.matrix, expected_matrix)


# ------------------------------------------------------------------------------
# SWAP Gate Tests
# ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("qubit_a", "qubit_b"),
    [
        (0, 1),
        (1, 0),
        (2, 3),
        (4, 7),
    ],
)
def test_swap_gate(qubit_a, qubit_b):
    """
    Basic tests for the 2-qubit SWAP gate.
      [[1, 0, 0, 0],
       [0, 0, 1, 0],
       [0, 1, 0, 0],
       [0, 0, 0, 1]]
    """
    gate = SWAP(qubit_a, qubit_b)

    assert gate.name == "SWAP"
    assert gate.nqubits == 2
    assert gate.is_parameterized is False
    assert gate.nparameters == 0

    # Check qubits
    assert gate.control_qubits == ()
    assert gate.target_qubits == (qubit_a, qubit_b)
    assert gate.qubits == (qubit_a, qubit_b)

    # Check matrix
    expected_matrix = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=COMPLEX_DTYPE)
    assert_matrix_equal(gate.matrix, expected_matrix)


# ------------------------------------------------------------------------------
# Tests for set_parameters() and set_parameter_values()
# ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("gate_class", "ctor_kwargs", "valid_dict", "invalid_dict", "valid_list", "invalid_list"),
    [
        # Single-parameter gates
        (RX, {"theta": 0.0}, {"theta": np.pi}, {"phi": np.e}, [1.23], [1.23, 2.34]),
        (RY, {"theta": 0.0}, {"theta": 1.11}, {"gamma": 3.33}, [2.22], []),
        (RZ, {"phi": 0.0}, {"phi": -0.99}, {"theta": 0.77}, [1.11], [1.11, 2.22]),
        (U1, {"phi": 0.0}, {"phi": 4.56}, {"theta": 1.23}, [5.67], []),
        # Two-parameter gate (U2 => phi, gamma)
        (
            U2,
            {"phi": 0.0, "gamma": 0.0},
            {"phi": 1.23, "gamma": 2.34},  # valid dict
            {"theta": 3.45},  # invalid dict -> "theta" not recognized
            [4.56, 5.67],  # valid list, matching 2 parameters
            [1.23],
        ),  # invalid list (only 1 param)
        # Three-parameter gate (U3 => theta, phi, gamma)
        (
            U3,
            {"theta": 0.0, "phi": 0.0, "gamma": 0.0},
            {"theta": 1.11, "phi": 2.22, "gamma": 3.33},  # valid dict
            {"junk": 9.99},  # invalid dict
            [4.44, 5.55, 6.66],  # valid list
            [7.77, 8.88],
        ),  # invalid list (2 instead of 3)
    ],
)
def test_gate_parameter_methods(gate_class, ctor_kwargs, valid_dict, invalid_dict, valid_list, invalid_list):
    """
    Tests set_parameters() and set_parameter_values() for different gate classes.
    Checks both correct usage (happy path) and exceptions for invalid inputs.
    """

    # Create the gate, specifying qubit index = 0 (arbitrary)
    gate = gate_class(0, **ctor_kwargs)

    # 1) set_parameters() with valid_dict
    gate.set_parameters(valid_dict)
    # Verify the gate's 'parameters' match the new values
    for param_name, param_value in valid_dict.items():
        assert gate._parameters[param_name].value == param_value, (
            f"Parameter '{param_name}' not updated to {param_value}"
        )

    # 2) set_parameters() with an invalid dict (unknown parameter name)
    with pytest.raises(InvalidParameterNameError):
        gate.set_parameters(invalid_dict)

    # 3) set_parameter_values() with a valid list
    gate.set_parameter_values(valid_list)
    param_names = gate.get_parameter_names()
    for i, val in enumerate(valid_list):
        assert gate._parameters[param_names[i]].value == val, f"Parameter '{param_names[i]}' not updated to {val}"

    # 4) set_parameter_values() with an invalid list (length mismatch)
    with pytest.raises(ParametersNotEqualError):
        gate.set_parameter_values(invalid_list)


# ------------------------------------------------------------------------------
# Controlled() Modification Tests - Hardcoded Expected Matrices
# ------------------------------------------------------------------------------
def test_controlled_gate_single_control():
    """
    Test that a single-controlled gate created from a basic X gate behaves as expected.
    """
    qubit = 1
    base_gate = X(qubit)
    control = 0
    controlled_gate = base_gate.controlled(control)

    # Check class hierarchy and generics
    assert isinstance(controlled_gate, Controlled)
    assert controlled_gate.is_modified_from(X)

    # Check qubit assignments.
    assert controlled_gate.control_qubits == (control,)
    assert controlled_gate.target_qubits == (qubit,)
    assert controlled_gate.qubits == (control, qubit)
    # For a single control, the name should be "C" + base_gate.name (e.g. "CX").
    assert controlled_gate.name == "C" + base_gate.name
    # Total qubits should be 1 control + 1 target = 2.
    assert controlled_gate.nqubits == 2

    # Hardcoded expected matrix for a single-controlled X gate (CNOT).
    # It is given by I₄ + kron(P, (X - I₂)), where
    # P = [[0, 0],
    #      [0, 1]] and I₂ is the 2x2 identity.
    # This results in:
    expected_matrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=COMPLEX_DTYPE)

    assert_matrix_equal(controlled_gate.matrix, expected_matrix)


def test_controlled_gate_multiple_controls():
    """
    Test that a controlled gate with two control qubits created from a basic H gate
    sets the properties and computes the expected matrix correctly.
    """
    qubit = 2
    base_gate = H(qubit)
    controls = (0, 1)
    controlled_gate = base_gate.controlled(*controls)

    # Check class hierarchy and generics
    assert isinstance(controlled_gate, Controlled)
    assert controlled_gate.is_modified_from(H)

    # Check qubit assignments.
    assert controlled_gate.control_qubits == controls
    assert controlled_gate.target_qubits == (qubit,)
    assert controlled_gate.qubits == (*controls, qubit)
    # For 2 controls, the name should be "CC" + base_gate.name (e.g. "CCH").
    assert controlled_gate.name == "CC" + base_gate.name
    # Total qubits should be 2 controls + 1 target = 3.
    assert controlled_gate.nqubits == 3

    # Hardcoded expected matrix for a two-controlled H gate.
    # The overall dimension is 2^(2+1)=8. The controlled gate matrix is:
    # I₈ + kron(P, (H - I₂)) where P = kron([[0,0],[0,1]], [[0,0],[0,1]])
    # For two controls, P is a 4x4 matrix that is all zeros except for a 1 in the bottom-right position.
    # Thus, the lower-right 2x2 block of I₈ is replaced with H.
    expected_matrix = np.eye(8, dtype=COMPLEX_DTYPE)
    h_matrix = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=COMPLEX_DTYPE)
    # The block corresponding to the control state |11> is at indices 6 and 7.
    expected_matrix[6:8, 6:8] = h_matrix
    assert_matrix_equal(controlled_gate.matrix, expected_matrix)


def test_controlled_gate_parameter_update():
    """
    Test that updating the parameters through the controlled gate correctly propagates
    to the underlying unitary gate and updates the overall matrix.
    """
    qubit = 1
    base_gate = RX(qubit, theta=0.0)
    controlled_gate = base_gate.controlled(0)

    # Check class hierarchy and generics
    assert isinstance(controlled_gate, Controlled)
    assert controlled_gate.is_modified_from(RX)

    new_theta = np.pi / 2
    controlled_gate.set_parameters({"theta": new_theta})
    # Underlying gate parameters should be updated.
    assert controlled_gate.get_parameters()["theta"] == new_theta

    # Compute the updated RX matrix.
    cos_half = np.cos(new_theta / 2)
    sin_half = np.sin(new_theta / 2)
    rx_matrix = np.array([[cos_half, -1j * sin_half], [-1j * sin_half, cos_half]], dtype=COMPLEX_DTYPE)

    # For a single control, the expected controlled matrix is:
    # I₄ with the lower-right 2x2 block replaced by the updated RX matrix.
    expected_matrix = np.eye(4, dtype=COMPLEX_DTYPE)
    expected_matrix[2:4, 2:4] = rx_matrix
    assert_matrix_equal(controlled_gate.matrix, expected_matrix)


# ------------------------------------------------------------------------------
# Adjoint() Modification Tests
# ------------------------------------------------------------------------------
def test_adjoint_gate():
    """
    Test that the adjoint gate returns the conjugate transpose of the original gate's matrix
    and that its name is suffixed with the adjoint symbol (†).
    """
    qubit = 3
    theta = np.pi / 3
    base_gate = RX(qubit, theta=theta)
    adj_gate = base_gate.adjoint()

    # Check class hierarchy and generics
    assert isinstance(adj_gate, Adjoint)
    assert adj_gate.is_modified_from(RX)

    # The adjoint gate name should be the original name with a '†' appended.
    assert adj_gate.name == base_gate.name + "†"
    # The target qubits should remain unchanged.
    assert adj_gate.target_qubits == base_gate.target_qubits

    # The matrix should be the conjugate transpose of the base matrix.
    expected_matrix = base_gate.matrix.dense().conj().T
    assert_matrix_equal(adj_gate.matrix, expected_matrix)


def test_adjoint_gate_parameter_update():
    """
    Test that updating parameters via the adjoint gate propagates correctly and updates its matrix.
    """
    qubit = 2
    base_gate = RX(qubit, theta=0.0)
    adj_gate = base_gate.adjoint()

    # Check class hierarchy and generics
    assert isinstance(adj_gate, Adjoint)
    assert adj_gate.is_modified_from(RX)

    new_theta = np.pi / 4
    adj_gate.set_parameters({"theta": new_theta})
    # Underlying gate parameters should be updated.
    assert adj_gate.get_parameters()["theta"] == new_theta
    # The adjoint matrix should update to be the conjugate transpose of the new base matrix.
    expected_matrix = base_gate.matrix.dense().conj().T
    assert_matrix_equal(adj_gate.matrix, expected_matrix)


# ------------------------------------------------------------------------------
# Exponential() Modification Tests
# ------------------------------------------------------------------------------
def test_exponential_gate():
    """
    Test that the exponential gate computes the matrix exponential of the original gate's matrix
    and that its name is prefixed with 'e^'.
    """
    qubit = 4
    theta = np.pi / 4
    base_gate = RY(qubit, theta=theta)
    exp_gate = base_gate.exponential()

    # Check class hierarchy and generics
    assert isinstance(exp_gate, Exponential)
    assert exp_gate.is_modified_from(RY)

    # Check that the name is "e^" followed by the base gate's name.
    assert exp_gate.name == f"e^{base_gate.name}"
    # The target qubits should remain unchanged.
    assert exp_gate.target_qubits == base_gate.target_qubits

    # Verify that the matrix is the exponential of the base matrix.
    expected_matrix = expm(base_gate.matrix.dense())
    assert_matrix_equal(exp_gate.matrix, expected_matrix)


def test_exponential_gate_parameter_update():
    """
    Test that updating parameters via the exponential gate propagates correctly and updates its matrix.
    """
    qubit = 3
    base_gate = RY(qubit, theta=0.0)
    exp_gate = base_gate.exponential()

    # Check class hierarchy and generics
    assert isinstance(exp_gate, Exponential)
    assert exp_gate.is_modified_from(RY)

    new_theta = np.pi / 6
    exp_gate.set_parameters({"theta": new_theta})
    # Underlying gate parameters should be updated.
    assert exp_gate.get_parameters()["theta"] == new_theta
    # The matrix should update to the exponential of the new base matrix.
    expected_matrix = expm(base_gate.matrix.dense())
    assert_matrix_equal(exp_gate.matrix, expected_matrix)


def test_adjoint_of_controlled_gate_keeps_control_qubits():
    adjoint_gate = Adjoint(Controlled(2, basic_gate=S(0)))

    assert adjoint_gate.control_qubits == (2,)
    assert adjoint_gate.target_qubits == (0,)

    adjoint_circuit = Circuit(3)
    adjoint_circuit.add(adjoint_gate)
    controlled_circuit = Circuit(3)
    controlled_circuit.add(Controlled(2, basic_gate=S(0)))
    assert_allclose(adjoint_circuit.to_matrix(), controlled_circuit.to_matrix().conj().T)


def test_exponential_of_controlled_gate_targets_all_qubits():
    exponential_gate = Exponential(CNOT(2, 0))

    assert exponential_gate.control_qubits == ()
    assert exponential_gate.target_qubits == (2, 0)

    exponential_circuit = Circuit(3)
    exponential_circuit.add(exponential_gate)
    cnot_circuit = Circuit(3)
    cnot_circuit.add(CNOT(2, 0))
    assert_allclose(exponential_circuit.to_matrix(), expm(cnot_circuit.to_matrix()))


def test_base_gate_class():
    class NewGate(Gate):
        def __init__(self):
            super().__init__()

        @property
        def matrix(self):
            raise NotImplementedError("NewGate has no matrix.")

        @property
        def name(self):
            return "NewGate"

    gate = NewGate()

    assert gate.nqubits == 0
    assert gate.target_qubits == ()
    assert gate.control_qubits == ()
    assert gate._parameters == {}
    assert gate.get_parameter_bounds() == {}
    assert gate.is_parameterized is False
    assert gate.get_parameter_names() == []
    assert gate.get_parameter_values() == []
    assert gate.name == "NewGate"

    with pytest.raises(NotImplementedError, match="NewGate has no matrix"):
        _ = gate.matrix

    with pytest.raises(GateNotParameterizedError):
        gate.set_parameters({"param": 1.0})
    with pytest.raises(GateNotParameterizedError):
        gate.set_parameter_values([1.0])
    with pytest.raises(GateNotParameterizedError):
        gate.set_parameter_bounds({"param": (0.0, 1.0)})

    assert "NewGate" in repr(gate)


class CustomGate(BasicGate):
    def __init__(
        self,
        target_qubits: tuple[int, ...],
        parameter_transforms: dict[str, Expression] | None = None,
        parameters: dict[str, Parameter] | None = None,
    ):
        super().__init__(target_qubits=target_qubits, parameter_transforms=parameter_transforms, parameters=parameters)

    @property
    def name(self) -> str:
        return "CustomGate"

    def _generate_matrix(self) -> QTensor:
        return QTensor(np.array([[0, 1], [1, 0]], dtype=complex))


def test_basic_gate():
    qubit = 0
    gate = CustomGate((qubit,))

    assert gate.name == "CustomGate"
    assert gate.nqubits == 1
    assert gate.target_qubits == (qubit,)
    assert gate.control_qubits == ()
    assert gate.is_parameterized is False
    assert gate.nparameters == 0
    assert gate.get_parameter_names() == []
    assert gate.get_parameters() == {}
    assert gate.get_parameter_values() == []
    assert gate.get_parameter_bounds() == {}

    expected_matrix = np.array([[0, 1], [1, 0]], dtype=complex)
    assert_matrix_equal(gate.matrix, expected_matrix)

    with pytest.raises(ValueError, match="Duplicate target qubits"):
        CustomGate(
            target_qubits=(
                0,
                0,
            )
        )

    var = Variable("test_var", Domain.REAL)
    param = Parameter("param", 1.0)
    term_var = var * 2.0 + 1
    term_param = param * 2.0 + 1
    with pytest.raises(ValueError, match="must be a parameterized"):
        CustomGate(target_qubits=(0,), parameter_transforms={"param": term_var})
    with pytest.raises(InvalidParameterNameError):
        CustomGate(target_qubits=(0,), parameter_transforms={"param": term_param})


def test_parameterized_custom_gate():
    qubit = 0
    param = Parameter("param", np.pi / 2)
    term = param * 2.0
    gate = CustomGate(target_qubits=(qubit,), parameters={"param": param}, parameter_transforms={"param": term})
    assert gate.name == "CustomGate"
    assert gate.nqubits == 1
    assert gate.target_qubits == (qubit,)
    assert gate.control_qubits == ()
    assert gate.is_parameterized is True
    assert gate.nparameters == 1
    assert gate.get_parameter_names() == ["param"]
    assert gate.get_parameters() == {"param": np.pi / 2}
    assert gate.get_parameter_values() == [np.pi / 2]

    gate.set_parameters({"param": np.pi})
    assert gate.get_parameters() == {"param": np.pi}

    gate.set_parameter_bounds({"param": (0.0, 2 * np.pi)})
    assert gate.get_parameter_bounds() == {"param": (0.0, 2 * np.pi)}

    with pytest.raises(
        ValueError,
        match=r"The provided parameter label unknown_param is not defined in the list of parameters in this object.",
    ):
        gate.set_parameter_bounds({"unknown_param": (0.0, 1.0)})


def test_modified_parameterized_gate():
    qubit = 0
    param = Parameter("param", np.pi / 2)
    basic_gate = RX(qubit, theta=param)

    control_qubit = 1
    gate_mod = Controlled(control_qubit, basic_gate=basic_gate)
    assert gate_mod.name == "CRX"
    assert gate_mod.nqubits == 2
    assert gate_mod.target_qubits == (qubit,)
    assert gate_mod.control_qubits == (control_qubit,)
    assert gate_mod.is_parameterized is True
    assert gate_mod.nparameters == 1
    assert gate_mod.basic_gate._parameters == {"theta": np.pi / 2}
    assert gate_mod.get_parameter_names() == ["theta"]
    assert gate_mod.get_parameters() == {"theta": np.pi / 2}
    assert gate_mod.get_parameter_values() == [np.pi / 2]
    gate_mod.set_parameters({"theta": np.pi})
    assert gate_mod.get_parameters() == {"theta": np.pi}
    gate_mod.set_parameter_values([np.pi / 4])
    assert gate_mod.get_parameters() == {"theta": np.pi / 4}
    gate_mod.set_parameter_bounds({"theta": (0.0, 2 * np.pi)})
    assert gate_mod.get_parameter_bounds() == {"theta": (0.0, 2 * np.pi)}


def test_bad_control_init():
    qubit = 0
    basic_gate = RX(qubit, theta=np.pi / 2)

    with pytest.raises(ValueError, match="Duplicate control qubits"):
        Controlled(0, 0, basic_gate=basic_gate)
    with pytest.raises(ValueError, match="Some control qubits are the same"):
        Controlled(0, basic_gate=basic_gate)
    with pytest.raises(ValueError, match="At least one control qubit"):
        Controlled(basic_gate=basic_gate)


def test_param_gate_given_variable():
    qubit = 0
    var = Variable("theta", Domain.REAL, (0.0, 1.0))
    term = var * 2.0 + 1
    with pytest.raises(ValueError, match="must contain only Parameters"):
        RX(qubit, theta=term)


def test_complex_transform():
    qubit = 0
    param = Parameter("theta", np.pi / 2)
    term = param * 1j

    rx = RX(qubit, theta=term)
    assert abs(rx.theta) < 1e-5

    ry = RY(qubit, theta=term)
    assert abs(ry.theta) < 1e-5

    rz = RZ(qubit, phi=term)
    assert abs(rz.phi) < 1e-5

    u1 = U1(qubit, phi=term)
    assert abs(u1.phi) < 1e-5

    u2 = U2(qubit, phi=term, gamma=term)
    assert abs(u2.phi) < 1e-5
    assert abs(u2.gamma) < 1e-5

    u3 = U3(qubit, theta=term, phi=term, gamma=term)
    assert abs(u3.theta) < 1e-5
    assert abs(u3.phi) < 1e-5
    assert abs(u3.gamma) < 1e-5


def test_repr_basic_gate():
    qubit = 0
    gate = H(qubit)
    repr_str = repr(gate)
    assert "H" in repr_str
    assert str(qubit) in repr_str


def test_repr_parameterized_gate():
    qubit = 0
    gate = RX(qubit, theta=np.pi / 2)
    repr_str = repr(gate)
    assert "RX" in repr_str
    assert "1.57" in repr_str
    assert str(np.pi / 2) in repr_str


def test_gate_equals_gate():
    qubit = 0
    gate1 = RX(qubit, theta=np.pi / 2)
    gate2 = RX(qubit, theta=np.pi / 2)
    assert gate1 == gate2


def test_gate_not_equals_circuit():
    qubit = 0
    gate = RX(qubit, theta=np.pi / 2)
    circuit = Circuit(1)
    assert gate != circuit


# ------------------------------------------------------------------------------
# Hashing
# ------------------------------------------------------------------------------
def test_hash_gate_without_matrix():
    """Gates that have no matrix (e.g. M) must still be hashable."""
    with pytest.raises(GateHasNoMatrixError):
        _ = M(0).matrix
    assert isinstance(hash(M(0)), int)


def test_hash_circuit_containing_measurement():
    """Regression: hashing a circuit with a measurement used to raise GateHasNoMatrixError."""
    circuit = Circuit(1)
    circuit.add([H(0), M(0)])
    assert isinstance(hash(circuit), int)


@pytest.mark.parametrize(
    ("gate1", "gate2"),
    [
        (RX(0, theta=np.pi / 2), RX(0, theta=np.pi / 2)),
        (H(0), H(0)),
        (M(0), M(0)),
    ],
)
def test_equal_gates_hash_equal(gate1: Gate, gate2: Gate):
    assert gate1 == gate2
    assert hash(gate1) == hash(gate2)


@pytest.mark.parametrize(
    ("gate1", "gate2"),
    [
        (RX(0, theta=0.1), RX(0, theta=0.2)),  # same gate and qubit, different parameter value
        (RX(0, theta=0.1), RX(1, theta=0.1)),  # same gate and parameter value, different qubit
        (RX(0, theta=0.1), RY(0, theta=0.1)),  # same qubit and parameter value, different gate
        (H(0), M(0)),  # different gates, neither parameterized
    ],
)
def test_different_gates_hash_differently(gate1: Gate, gate2: Gate):
    assert gate1 != gate2
    assert hash(gate1) != hash(gate2)


def test_hash_distinguishes_parameter_values_not_names():
    """Two U2 gates whose parameter values are swapped must not collide."""
    gate1 = U2(0, phi=0.1, gamma=0.2)
    gate2 = U2(0, phi=0.2, gamma=0.1)
    assert gate1 != gate2
    assert hash(gate1) != hash(gate2)


@pytest.mark.parametrize(
    ("atol", "expected_equal"),
    [
        (1e-2, True),  # difference of 1e-3 is within tolerance
        (1e-10, False),  # difference of 1e-3 is far outside tolerance
    ],
)
def test_atol_affects_equality_and_hash(monkeypatch, atol: float, expected_equal: bool):
    """``atol`` drives both ``__eq__`` and ``__hash__``, so the two stay consistent."""
    monkeypatch.setattr(get_settings(), "atol", atol)
    gate1 = RX(0, theta=0.0)
    gate2 = RX(0, theta=1e-3)
    assert (gate1 == gate2) is expected_equal
    assert (hash(gate1) == hash(gate2)) is expected_equal


def test_loosening_atol_merges_previously_distinct_hashes(monkeypatch):
    """Widening the tolerance makes nearby gates compare — and therefore hash — as one."""
    gate1 = RX(0, theta=0.0)
    gate2 = RX(0, theta=1e-6)

    monkeypatch.setattr(get_settings(), "atol", 1e-10)
    assert gate1 != gate2
    assert hash(gate1) != hash(gate2)

    monkeypatch.setattr(get_settings(), "atol", 1e-4)
    assert gate1 == gate2
    assert hash(gate1) == hash(gate2)


def test_measurement_bits():
    register = ClassicalRegister(2, "data")
    assert M(0, 1).bits == ()
    assert M(0, 1, onto=register).bits == (register[0], register[1])
    assert M(0, onto=register[1]).bits == (register[1],)
    assert M(0, 1, onto=[register[1], register[0]]).bits == (register[1], register[0])


def test_measurement_needs_one_bit_per_qubit():
    register = ClassicalRegister(3, "data")
    with pytest.raises(ValueError, match="one classical bit per measured qubit"):
        M(0, 1, onto=register)


@pytest.mark.parametrize("onto", [0, [0]])
def test_measurement_rejects_integer_bits(onto):
    with pytest.raises(TypeError, match="onto a ClassicalRegister or its bits"):
        M(0, onto=onto)


def test_measurement_equality_and_hash_include_bits():
    register, default = ClassicalRegister(2, "data"), ClassicalRegister(4, "default")
    measurement, same_measurement = M(0, onto=register[1]), M(0, onto=ClassicalRegister(2, "data")[1])
    assert measurement == same_measurement
    assert hash(measurement) == hash(same_measurement)
    assert measurement != M(0, onto=register[0])
    assert measurement != M(0, onto=ClassicalRegister(3, "data")[1])
    assert measurement != M(0)
    assert hash(measurement) != hash(M(0))
    assert M(0) == M(0, onto=default[0])
    assert hash(M(0)) == hash(M(0, onto=default[0]))
    assert M(0) != M(0, onto=default[1])
    assert M(0) != X(0)


def test_measurement_repr_shows_bits():
    register = ClassicalRegister(2, "data")
    assert repr(M(0)) == "M(0)"
    assert repr(M(0, onto=ClassicalRegister(1, "default"))) == "M(0)"
    assert repr(M(0, 2, onto=register)) == "M(0, 2, onto=data)"
    assert repr(M(0, onto=register[1])) == "M(0, onto=data[1])"
    assert repr(M(0, 2, onto=[register[1], register[0]])) == "M(0, 2, onto=[data[1], data[0]])"


def test_measurement_collapse():
    assert M(0).collapse
    assert not M(0, collapse=False).collapse
    assert M(0) != M(0, collapse=False)
    assert hash(M(0)) != hash(M(0, collapse=False))
    assert repr(M(0, collapse=False)) == "M(0, collapse=False)"
    register = ClassicalRegister(1, "flag")
    assert repr(M(0, onto=register, collapse=False)) == "M(0, onto=flag, collapse=False)"


def test_conditioned_gate_properties():
    register = ClassicalRegister(2, "data")
    on_bit = X(0).conditioned_on(register[1])
    assert isinstance(on_bit, ClassicallyConditioned)
    assert on_bit.gate == X(0)
    assert on_bit.bits == (register[1],)
    assert on_bit.value == 1
    on_register = CNOT(0, 1).conditioned_on(register, value=2)
    assert on_register.bits == (register[0], register[1])
    assert on_register.value == 2
    assert on_register.name == "CNOT"
    assert on_register.qubits == (0, 1)
    assert on_register.control_qubits == (0,)
    assert on_register.target_qubits == (1,)
    assert X(0).conditioned_on(register, value=0).value == 0


def test_conditioned_gate_has_no_matrix():
    gate = X(0).conditioned_on(ClassicalRegister(1, "flag"))
    with pytest.raises(GateHasNoMatrixError):
        _ = gate.matrix


@pytest.mark.parametrize("gate", [M(0), Barrier(0), Reset(0), X(0).conditioned_on(ClassicalRegister(1, "flag"))])
def test_conditioned_gate_rejects_non_unitary_or_conditioned_gates(gate):
    flag = ClassicalRegister(1, "flag")
    with pytest.raises(TypeError, match="classically conditioned"):
        ClassicallyConditioned(gate, flag)


@pytest.mark.parametrize("condition", [0, [ClassicalRegister(1, "flag")[0]]])
def test_conditioned_gate_rejects_other_conditions(condition):
    gate = X(0)
    with pytest.raises(TypeError, match="ClassicalRegister or one of its bits"):
        gate.conditioned_on(condition)


@pytest.mark.parametrize(
    ("nbits", "value", "match"), [(1, 2, "1 classical bit[.]"), (2, 4, "2 classical bits"), (2, -1, "-1")]
)
def test_conditioned_gate_rejects_values_its_bits_cannot_hold(nbits, value, match):
    gate, register = X(0), ClassicalRegister(nbits, "data")
    with pytest.raises(ValueError, match=match):
        gate.conditioned_on(register, value=value)


def test_conditioned_gate_rejects_non_integer_values():
    gate, register = X(0), ClassicalRegister(1, "data")
    with pytest.raises(TypeError):
        gate.conditioned_on(register, value=1.0)


def test_conditioned_gate_equality_and_hash():
    register = ClassicalRegister(2, "data")
    gate = X(0).conditioned_on(register[1])
    same = X(0).conditioned_on(ClassicalRegister(2, "data")[1])
    assert gate == same
    assert hash(gate) == hash(same)
    assert gate != X(0)
    assert X(0) != gate
    assert gate != X(0).conditioned_on(register[0])
    assert gate != X(0).conditioned_on(register[1], value=0)
    assert gate != X(0).conditioned_on(ClassicalRegister(3, "data")[1])
    assert gate != Y(0).conditioned_on(register[1])
    assert gate != "X"
    assert X(0).conditioned_on(ClassicalRegister(1, "default")[0]) == X(0).conditioned_on(
        ClassicalRegister(3, "default")[0]
    )


def test_conditioned_gate_repr():
    register = ClassicalRegister(2, "data")
    assert repr(X(0).conditioned_on(register[1])) == "X(0).conditioned_on(data[1])"
    assert repr(X(0).conditioned_on(register, value=2)) == "X(0).conditioned_on(data, value=2)"
    circuit = Circuit(3)
    circuit.add([X(0).conditioned_on(ClassicalRegister(2, "default"), value=3), M(2)])
    assert repr(circuit.gates[0]) == "X(0).conditioned_on([default[0], default[1]], value=3)"


def test_conditioned_gate_forwards_parameters():
    gate = RX(0, theta=0.5).conditioned_on(ClassicalRegister(1, "flag"))
    assert gate.is_parameterized
    assert gate.nparameters == 1
    assert gate.get_parameters() == {"theta": 0.5}
    assert gate.get_parameter_names() == ["theta"]
    assert gate.get_parameter_values() == [0.5]
    gate.set_parameters({"theta": 0.7})
    assert gate.gate.get_parameter_values() == [0.7]
    gate.set_parameter_values([0.9])
    assert gate.gate.theta == 0.9
    gate.set_parameter_bounds({"theta": (0.0, 1.0)})
    assert gate.get_parameter_bounds() == {"theta": (0.0, 1.0)}
    assert not X(0).conditioned_on(ClassicalRegister(1, "flag")).is_parameterized


def test_conditioned_gate_with_another_gate_keeps_the_condition():
    register = ClassicalRegister(2, "data")
    gate = X(0).conditioned_on(register, value=2)
    other = gate.with_gate(Y(1))
    assert other == Y(1).conditioned_on(register, value=2)
