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
import operator
import re
from itertools import pairwise
from typing import ClassVar

import numpy as np
import pytest

from qilisdk.analog.exceptions import InvalidHamiltonianOperation, NotAHamiltonianError
from qilisdk.analog.hamiltonian import (
    Hamiltonian,
    I,
    PauliI,
    PauliOperator,
    PauliX,
    PauliY,
    PauliZ,
    X,
    Y,
    Z,
)
from qilisdk.core import Domain, Parameter, QTensor, Variable
from qilisdk.core.variables import BinaryVariable
from qilisdk.digital import X as digital_X
from qilisdk.settings import Precision, get_settings

COMPLEX_DTYPE = get_settings().complex_precision.dtype


# Helper function to convert sparse matrix to dense NumPy array.
def dense(ham: Hamiltonian) -> np.ndarray:
    return ham.to_matrix().toarray()


def test_pauli_matrix_dtype_updates_with_settings_change():
    settings = get_settings()
    original_precision = settings.complex_precision
    try:
        settings.complex_precision = Precision.COMPLEX_128
        assert PauliX(0).matrix.dtype == np.dtype(np.complex128)
        settings.complex_precision = Precision.COMPLEX_64
        assert PauliX(0).matrix.dtype == np.dtype(np.complex64)
    finally:
        settings.complex_precision = original_precision


def test_hamiltonian_matrix_dtype_updates_with_settings_change():
    settings = get_settings()
    original_precision = settings.complex_precision
    settings.complex_precision = Precision.COMPLEX_128
    assert Z(0).to_matrix().dtype == np.dtype(np.complex128)
    settings.complex_precision = Precision.COMPLEX_64
    assert Z(0).to_matrix().dtype == np.dtype(np.complex64)
    settings.complex_precision = original_precision


def test_parameters():
    x = BinaryVariable("x")
    terms_with_variable = {(PauliX(0),): x, (PauliX(1),): 1}
    terms_with_term = {(PauliX(0),): x + 1, (PauliX(1),): 1}

    with pytest.raises(
        ValueError, match=r"Only Parameters are allowed to be used in hamiltonians. Generic Variables are not supported"
    ):
        Hamiltonian(terms_with_variable)
    with pytest.raises(
        ValueError, match=r"Only Parameters are allowed to be used in hamiltonians. Generic Variables are not supported"
    ):
        Hamiltonian(terms_with_term)

    y = Parameter("y", 1.5)
    H = Hamiltonian({(PauliX(0),): y + 1, (PauliX(1),): 1})
    assert H.get_parameters() == {"y": 1.5}

    z = Parameter("z", 1.5)
    H = Hamiltonian({(PauliX(0),): z, (PauliX(1),): 1})
    assert H.get_parameters() == {"z": 1.5}


def test_hamiltonian_does_not_expose_public_parameters_attribute():
    hamiltonian = Parameter("theta", 0.4) * Z(0)

    with pytest.raises(AttributeError):
        _ = hamiltonian.parameters

    assert hamiltonian.get_parameters() == {"theta": 0.4}


# -----------------------------
#  ADDITION TESTS
# -----------------------------
@pytest.mark.parametrize(
    ("hamiltonian", "expected_hamiltonian"),
    [
        (Z(0) + Z(1), Z(0) + Z(1)),
        (Z(0) + Z(0), 2 * Z(0)),
        (Z(0) + Z(1) + Z(0), 2 * Z(0) + Z(1)),
        (Z(0) + Z(1) + Z(0) + 1, 1 + 2 * Z(0) + Z(1)),
        (X(0) + X(1), X(0) + X(1)),
        (X(0) + X(0), 2 * X(0)),
        (X(0) + X(1) + X(0), 2 * X(0) + X(1)),
        (X(0) + X(1) + X(0) + 1, 1 + 2 * X(0) + X(1)),
        (Y(0) + Y(1), Y(0) + Y(1)),
        (Y(0) + Y(0), 2 * Y(0)),
        (Y(0) + Y(1) + Y(0), 2 * Y(0) + Y(1)),
        (Y(0) + Y(1) + Y(0) + 1, 1 + 2 * Y(0) + Y(1)),
        (1 + Z(0) + Z(1) + Z(0), 1 + 2 * Z(0) + Z(1)),
        (1 + Z(0) + 3 + Z(1) + Z(0) + 2j, (4 + 2j) + 2 * Z(0) + Z(1)),
        ((Z(0)) + (Z(0) - Z(0)), Z(0)),
        ((Z(0) + Z(2) + 0), Z(0) + Z(2)),
    ],
)
def test_addition(hamiltonian: Hamiltonian, expected_hamiltonian: Hamiltonian):
    assert hamiltonian == expected_hamiltonian


def test_sum_matches_chained_addition():
    p = Parameter("p", 1.0)
    terms = [Z(0) * Z(1), 2 * X(0), 3, Z(0), p * Y(1), Z(0) * Z(1)]
    total = Hamiltonian.sum(terms)
    assert total == Z(0) * Z(1) + 2 * X(0) + 3 + Z(0) + p * Y(1) + Z(0) * Z(1)
    assert total.get_parameter_names() == ["p"]
    assert Hamiltonian.sum([]) == Hamiltonian()


def test_invalid_addition_operation():
    hamiltonian = Z(0) + Z(2)
    with pytest.raises(InvalidHamiltonianOperation, match=r"Invalid addition between Hamiltonian and str"):
        _ = hamiltonian + "Z"


# -----------------------------
#  SUBTRACTION TESTS
# -----------------------------
@pytest.mark.parametrize(
    ("hamiltonian", "expected_hamiltonian"),
    [
        (Z(0) - Z(1), Z(0) - Z(1)),
        (Z(0) - Z(0), 0),  # i.e. 0
        ((Z(0) + 2) - 1, Z(0) + 1),
        (5 - X(0), 5 + (-1 * X(0))),
        ((Z(0) + Z(1)) - Z(1), Z(0)),
        ((Z(0) + 3) - 3, Z(0)),
        (Z(0) - Z(1) + Z(0), 2 * Z(0) - Z(1)),
        (1 - Z(0) + Z(1) + Z(0), 1 + Z(1)),
        (1 + Z(0) - 3 + Z(1) + Z(0) - 2j, (-2 - 2j) + 2 * Z(0) + Z(1)),
        ((Z(0) + Z(2) - 0), Z(0) + Z(2)),
    ],
)
def test_subtraction(hamiltonian: Hamiltonian, expected_hamiltonian: Hamiltonian):
    assert hamiltonian == expected_hamiltonian


def test_invalid_subtraction_operation():
    hamiltonian = Z(0) + Z(2)
    with pytest.raises(InvalidHamiltonianOperation, match=r"Invalid subtraction between Hamiltonian and str"):
        _ = hamiltonian - "Z"


# -----------------------------
#  MULTIPLICATION TESTS
# -----------------------------
@pytest.mark.parametrize(
    ("hamiltonian", "expected_hamiltonian"),
    [
        (Z(0) * Z(0), Hamiltonian({(PauliI(0),): 1})),
        (Z(0) * X(0), 1j * Y(0)),
        (X(0) * Z(0), -1j * Y(0)),
        (Z(0) * Z(1), Z(0) * Z(1)),
        (X(0) * Z(1), X(0) * Z(1)),
        (2 * Z(0), 2 * Z(0)),
        ((2 + Z(0)) * ((2 + Z(0)) * 0), 0),
        ((2 + Z(0)) * 3 * I(0), 6 + 3 * Z(0)),
        (Z(0) * 3, 3 * Z(0)),
        ((Z(0) + Z(1)) * 2, 2 * Z(0) + 2 * Z(1)),
        ((Z(0) + X(1)) * (Z(0) + X(1)), 2 + 2 * (Z(0) * X(1))),
        ((Z(0) + X(1)) * (Z(1) + X(0)), (Z(0) * Z(1)) + 1j * Y(0) + (-1j) * Y(1) + (X(0) * X(1))),
        ((Z(0) + X(0)) * (Z(0) - X(0)), -2j * Y(0)),
        (
            (Z(0) + 1) * (1j * X(0) * X(1) + 1),
            (Z(0) + 1) * (1j * X(0) * X(1) + 1),
        ),
        (
            1 + Z(0) * Z(0) + Z(0) * X(1) + Z(0) * X(1) + X(1) * X(1) + X(1) * Z(1) + Y(1) * Z(1),
            3 + 2 * (Z(0) * X(1)) - 1j * Y(1) + 1j * X(1),
        ),
        ((Z(0) + 1) * (1j * X(0) * X(1) + 1), 1 - Y(0) * X(1) + Z(0) + 1j * X(0) * X(1)),
    ],
)
def test_multiplication(hamiltonian: Hamiltonian, expected_hamiltonian: Hamiltonian):
    assert hamiltonian == expected_hamiltonian


def test_invalid_multiplication_operation():
    hamiltonian = Z(0) + Z(2)
    with pytest.raises(InvalidHamiltonianOperation, match=r"Invalid multiplication between Hamiltonian and str"):
        _ = hamiltonian * "Z"


@pytest.mark.parametrize(
    ("hamiltonian_rhs", "hamiltonian_lhs", "expected_hamiltonian"),
    [
        (Z(0) + 1, Z(0) + 1, 2 + 2 * Z(0)),
        (Z(0) * Z(1), X(0) * X(1), -1 * Y(0) * Y(1)),
    ],
)
def test_hamiltonian_rmul(hamiltonian_rhs, hamiltonian_lhs, expected_hamiltonian):
    assert hamiltonian_lhs.__rmul__(hamiltonian_rhs) == expected_hamiltonian  # ruff: ignore[unnecessary-dunder-call]


class MockPauli(PauliOperator):
    _NAME: ClassVar[str] = "M"
    _MATRIX: ClassVar[np.ndarray] = np.array([[1, 0], [0, 1]], dtype=COMPLEX_DTYPE)

    def __init__(self, qubit: int):
        super().__init__(qubit)


def test_multiply_pauli_errors():
    z0 = PauliZ(0)
    z1 = PauliZ(1)
    mock0 = MockPauli(0)
    with pytest.raises(ValueError, match=r"Operators must act on the same qubit for multiplication."):
        Hamiltonian._multiply_pauli(z0, z1)

    with pytest.raises(InvalidHamiltonianOperation, match=r"Multiplying Z\(0\) and M\(0\) not supported."):
        Hamiltonian._multiply_pauli(z0, mock0)


# -----------------------------
#  DIVISION TESTS
# -----------------------------
@pytest.mark.parametrize(
    ("hamiltonian", "expected_hamiltonian"),
    [
        (Z(0) / 2, 0.5 * Z(0)),
        ((Z(0) + Z(1)) / 2, 0.5 * Z(0) + 0.5 * Z(1)),
        ((Z(0) + 3) / 2, 1.5 + 0.5 * Z(0)),
        (5 / 2, Hamiltonian({(PauliI(0),): 2.5})),
        ((Z(0) + X(1)) / 1j, -1j * Z(0) + -1j * X(1)),
    ],
)
def test_division(hamiltonian: Hamiltonian, expected_hamiltonian: Hamiltonian):
    assert hamiltonian == expected_hamiltonian


def test_truediv_raises_not_supported():
    with pytest.raises(InvalidHamiltonianOperation, match="Division by operators is not supported"):
        _ = 2 / Z(0)


def test_equality():
    pauli1 = PauliZ(0)
    assert pauli1 == PauliZ(0)
    assert pauli1 != PauliZ(1)
    assert pauli1 != 1


def test_pauli_hash_consistency():
    pauli1 = PauliZ(2)
    pauli2 = PauliZ(2)
    pauli3 = PauliX(2)

    assert pauli1 == pauli2
    assert hash(pauli1) == hash(pauli2)
    assert pauli1 != pauli3
    assert hash(pauli1) != hash(pauli3)


def test_hamiltonian_hash_order_independent():
    h1 = 2 * Z(0) + 3 * X(1) + 1j * Y(0)
    h2 = 1j * Y(0) + 3 * X(1) + 2 * Z(0)

    assert h1 == h2
    assert hash(h1) == hash(h2)


def test_dict_constructor_canonicalises_keys():
    h1 = Hamiltonian({(PauliX(1), PauliZ(0)): 1.0})
    h2 = Hamiltonian({(PauliZ(0), PauliX(1)): 1.0})

    assert h1 == Z(0) * X(1)
    assert hash(h1) == hash(h2)
    assert h1 + h2 == 2 * Z(0) * X(1)


@pytest.mark.parametrize(
    ("elements", "expected_hamiltonian"),
    [
        ({(PauliZ(0), PauliZ(0)): 1.0}, I(0)),
        ({(PauliX(0), PauliY(0)): 2.0}, 2j * Z(0)),
        ({(PauliX(0), PauliX(0), PauliZ(1)): 1.0, (PauliZ(1),): 1.0}, 2 * Z(1)),
        ({(PauliI(0), PauliZ(1)): 1.0}, Z(1)),
        ({(PauliZ(1), PauliI(0)): 1.0}, Z(1)),
        ({(PauliX(0), PauliY(0)): 1.0, (PauliY(0), PauliX(0)): 1.0}, Hamiltonian()),
        ({(PauliX(0), PauliY(1)): 1.0, (PauliY(1), PauliX(0)): -1.0}, Hamiltonian()),
        ({(): 2.0}, 2 * I(0)),
        ({(PauliI(3),): 2.0}, 2 * I(0)),
    ],
)
def test_dict_constructor_collapses_repeated_qubits(elements, expected_hamiltonian):
    assert Hamiltonian(elements) == expected_hamiltonian


@pytest.mark.parametrize("identity_key", [(), (PauliI(0),), (PauliI(3),), (PauliZ(1), PauliZ(1))])
def test_dict_constructor_identity_keys_merge_with_scalars(identity_key):
    hamiltonian = Hamiltonian({identity_key: 2.0}) + 1

    assert hamiltonian == 3 * I(0)
    assert str(hamiltonian) == "3"


def test_dict_constructor_folds_phase_into_parameter_coefficient():
    theta = Parameter("theta", 0.5)
    hamiltonian = Hamiltonian({(PauliX(0), PauliY(0)): theta})

    assert hamiltonian.get_parameters() == {"theta": 0.5}
    assert hamiltonian.elements == {(PauliZ(0),): 0.5j}


_RANDOM_NQUBITS = 4
_PAULI_CLASSES = (PauliI, PauliX, PauliY, PauliZ)


def _random_key(rng: np.random.Generator, max_length: int = 6) -> tuple[PauliOperator, ...]:
    length = int(rng.integers(0, max_length + 1))
    return tuple(
        _PAULI_CLASSES[int(rng.integers(len(_PAULI_CLASSES)))](int(rng.integers(_RANDOM_NQUBITS)))
        for _ in range(length)
    )


def _random_elements(rng: np.random.Generator) -> dict[tuple[PauliOperator, ...], complex]:
    nterms = int(rng.integers(1, 6))
    return {_random_key(rng): complex(rng.normal(), rng.normal()) for _ in range(nterms)}


def _reference_matrix(elements: dict[tuple[PauliOperator, ...], complex], nqubits: int) -> np.ndarray:
    """Build the dense matrix of a Hamiltonian by multiplying the key operators in order, without using Hamiltonian."""
    dim = 2**nqubits
    total = np.zeros((dim, dim), dtype=complex)
    for key, coeff in elements.items():
        term = np.eye(dim, dtype=complex)
        for op in key:
            factors = [op.matrix if qubit == op.qubit else np.eye(2) for qubit in range(nqubits)]
            embedded = factors[0]
            for factor in factors[1:]:
                embedded = np.kron(embedded, factor)
            term = term @ embedded
        total += coeff * term
    return total


def _is_canonical_key(key: tuple[PauliOperator, ...]) -> bool:
    if key == (PauliI(0),):
        return True
    return len(key) > 0 and all(op.name != "I" for op in key) and all(a.qubit < b.qubit for a, b in pairwise(key))


@pytest.mark.parametrize("seed", range(50))
def test_dict_constructor_matches_dense_reference(seed: int):
    rng = np.random.default_rng(seed)
    elements = _random_elements(rng)
    hamiltonian = Hamiltonian(elements)

    np.testing.assert_allclose(
        hamiltonian.to_qtensor(total_nqubits=_RANDOM_NQUBITS).dense(),
        _reference_matrix(elements, _RANDOM_NQUBITS),
        atol=1e-10,
    )


@pytest.mark.parametrize("seed", range(50))
def test_dict_constructor_matches_operator_multiplication(seed: int):
    rng = np.random.default_rng(seed)
    elements = _random_elements(rng)
    expected = Hamiltonian()
    for key, coeff in elements.items():
        term = coeff * I(0)
        for op in key:
            term *= op
        expected += term

    assert Hamiltonian(elements) == expected


@pytest.mark.parametrize("seed", range(50))
def test_dict_constructor_produces_canonical_keys(seed: int):
    rng = np.random.default_rng(seed)
    hamiltonian = Hamiltonian(_random_elements(rng))

    assert all(_is_canonical_key(key) for key in hamiltonian.elements)


@pytest.mark.parametrize("seed", range(50))
def test_dict_constructor_is_idempotent(seed: int):
    rng = np.random.default_rng(seed)
    hamiltonian = Hamiltonian(_random_elements(rng))
    rebuilt = Hamiltonian(hamiltonian.elements)

    assert rebuilt == hamiltonian
    assert hash(rebuilt) == hash(hamiltonian)
    assert list(rebuilt.elements) == list(hamiltonian.elements)


@pytest.mark.parametrize("seed", range(50))
def test_dict_constructor_ignores_order_of_operators_on_distinct_qubits(seed: int):
    rng = np.random.default_rng(seed)
    nops = int(rng.integers(1, _RANDOM_NQUBITS + 1))
    qubits = rng.choice(_RANDOM_NQUBITS, size=nops, replace=False)
    key = tuple(_PAULI_CLASSES[int(rng.integers(1, 4))](int(qubit)) for qubit in qubits)
    shuffled = tuple(key[i] for i in rng.permutation(nops))
    hamiltonian = Hamiltonian({key: 1.5})
    shuffled_hamiltonian = Hamiltonian({shuffled: 1.5})

    assert shuffled_hamiltonian == hamiltonian
    assert hash(shuffled_hamiltonian) == hash(hamiltonian)
    assert list(hamiltonian.elements) == [tuple(sorted(key, key=lambda op: op.qubit))]


@pytest.mark.parametrize("seed", range(50))
def test_str_parse_round_trip(seed: int):
    rng = np.random.default_rng(seed)
    hamiltonian = Hamiltonian({key: complex(rng.integers(-3, 4), rng.integers(-3, 4)) for key in _random_elements(rng)})

    assert Hamiltonian.parse(str(hamiltonian)) == hamiltonian


@pytest.mark.parametrize(
    ("elements", "expected_hamiltonian"),
    [
        ({(PauliX(0),): 1.0}, X(0)),
        ({(PauliX(5),): 1.0}, X(5)),
        ({(PauliI(0),): 1.0}, I(0)),
        ({(PauliX(0), PauliZ(5)): 1.0}, X(0) * Z(5)),
        ({(PauliZ(5), PauliX(0)): 1.0}, X(0) * Z(5)),
        ({(PauliX(0), PauliZ(1), PauliX(0)): 1.0}, Z(1)),
        ({(PauliX(0), PauliZ(1), PauliY(0)): 1.0}, 1j * Z(0) * Z(1)),
        ({(PauliY(0), PauliZ(1), PauliX(0)): 1.0}, -1j * Z(0) * Z(1)),
        ({(PauliX(0), PauliY(0), PauliZ(0)): 1.0}, 1j * I(0)),
        ({(PauliZ(0), PauliY(0), PauliX(0)): 1.0}, -1j * I(0)),
        ({(PauliX(0), PauliI(1), PauliX(2)): 1.0}, X(0) * X(2)),
        ({(PauliI(0), PauliI(1)): 2.0}, 2 * I(0)),
        ({(PauliI(2), PauliX(0)): 1.0}, X(0)),
        ({(PauliX(1), PauliX(1), PauliX(1)): 1.0}, X(1)),
        ({(PauliX(1), PauliY(1), PauliX(1), PauliY(1)): 1.0}, -1 * I(0)),
        ({(PauliX(0), PauliX(0)): 0.0}, Hamiltonian()),
        ({(PauliX(0), PauliY(0)): 1e-15}, Hamiltonian()),
        ({(PauliZ(0), PauliZ(0)): 1.0, (): -1.0}, Hamiltonian()),
        ({(PauliX(1), PauliZ(0)): 1.0, (PauliZ(0), PauliX(1)): -1.0}, Hamiltonian()),
        ({(PauliX(0), PauliY(0)): 1.0, (PauliZ(0),): -1j}, Hamiltonian()),
        ({(PauliX(0), PauliY(0)): 1.0, (PauliZ(0),): 1j}, 2j * Z(0)),
    ],
)
def test_dict_constructor_edge_cases(elements, expected_hamiltonian):
    hamiltonian = Hamiltonian(elements)

    assert hamiltonian == expected_hamiltonian
    assert hash(hamiltonian) == hash(expected_hamiltonian)


def test_dict_constructor_does_not_mutate_input():
    key = (PauliY(1), PauliX(0), PauliX(0))
    elements = {key: 2.0}
    Hamiltonian(elements)

    assert elements == {key: 2.0}
    assert list(elements) == [key]


def test_dict_constructor_folds_phase_into_parameter_expression():
    theta = Parameter("theta", 0.5)
    hamiltonian = Hamiltonian({(PauliY(0), PauliX(0)): 2 * theta + 1})

    assert hamiltonian.get_parameters() == {"theta": 0.5}
    assert hamiltonian.elements == {(PauliZ(0),): -2j}
    hamiltonian.set_parameters({"theta": 1.0})
    assert hamiltonian.elements == {(PauliZ(0),): -3j}


def test_dict_constructor_merges_parameter_and_numeric_coefficients():
    theta = Parameter("theta", 0.5)
    hamiltonian = Hamiltonian({(PauliX(0), PauliY(0)): theta, (PauliZ(0),): 1.0, (PauliX(1), PauliZ(0)): theta})

    assert hamiltonian.get_parameters() == {"theta": 0.5}
    assert hamiltonian.elements == {(PauliZ(0),): 1 + 0.5j, (PauliZ(0), PauliX(1)): 0.5}


@pytest.mark.parametrize("identity_key", [(), (PauliI(3),), (PauliZ(1), PauliZ(1)), (PauliX(2), PauliI(0), PauliX(2))])
def test_dict_constructor_parameter_on_identity_key(identity_key):
    theta = Parameter("theta", 0.5)
    hamiltonian = Hamiltonian({identity_key: theta}) + 1

    assert hamiltonian.get_parameters() == {"theta": 0.5}
    assert hamiltonian.elements == {(PauliI(0),): 1.5}


def test_dict_constructor_cancelling_parameter_coefficients_evaluate_to_zero():
    theta = Parameter("theta", 0.5)
    hamiltonian = Hamiltonian({(PauliX(0), PauliY(0)): theta, (PauliY(0), PauliX(0)): theta})

    assert all(abs(value) < 1e-12 for value in hamiltonian.elements.values())


def test_dict_constructor_matches_chained_parameterized_multiplication():
    theta = Parameter("theta", 0.5)
    phi = Parameter("phi", -2.0)
    hamiltonian = Hamiltonian({(PauliZ(1), PauliY(0), PauliX(0)): theta, (PauliX(2), PauliY(2)): phi})
    expected = theta * Z(1) * Y(0) * X(0) + phi * X(2) * Y(2)

    assert hamiltonian.elements == expected.elements
    hamiltonian.set_parameters({"theta": 3.0, "phi": 1.0})
    expected.set_parameters({"theta": 3.0, "phi": 1.0})
    assert hamiltonian.elements == expected.elements


def test_copy_preserves_canonical_terms_and_parameters():
    theta = Parameter("theta", 0.5)
    hamiltonian = Hamiltonian({(PauliX(1), PauliZ(0)): theta, (): 2.0})
    copied = copy.copy(hamiltonian)

    assert copied == hamiltonian
    assert copied.get_parameters() == hamiltonian.get_parameters()
    copied += X(3)
    assert hamiltonian.elements == {(PauliZ(0), PauliX(1)): 0.5, (PauliI(0),): 2}


def test_arithmetic_on_constructed_hamiltonians_matches_dense_reference():
    elements_a = {(PauliX(1), PauliZ(0)): 1.0, (PauliY(2), PauliY(2)): 2.0, (): 0.5j}
    elements_b = {(PauliY(0), PauliX(0), PauliZ(3)): -1.0, (PauliZ(1),): 3.0}
    a = Hamiltonian(elements_a)
    b = Hamiltonian(elements_b)
    dense_a = _reference_matrix(elements_a, _RANDOM_NQUBITS)
    dense_b = _reference_matrix(elements_b, _RANDOM_NQUBITS)

    for result, expected in [
        (a + b, dense_a + dense_b),
        (a - b, dense_a - dense_b),
        (a * b, dense_a @ dense_b),
        (b * a, dense_b @ dense_a),
        (a.commutator(b), dense_a @ dense_b - dense_b @ dense_a),
    ]:
        np.testing.assert_allclose(result.to_qtensor(total_nqubits=_RANDOM_NQUBITS).dense(), expected, atol=1e-10)


def test_hamiltonian_hash_changes_when_coefficients_change():
    h1 = Z(0) + X(1)
    h2 = Z(0) + 2 * X(1)

    assert h1 != h2
    assert hash(h1) != hash(h2)


@pytest.mark.parametrize(
    ("pauli", "expected_output"),
    [
        (PauliZ(0), "Z(0)"),
        (PauliZ(9), "Z(9)"),
        (PauliX(0), "X(0)"),
        (PauliX(9), "X(9)"),
        (PauliY(0), "Y(0)"),
        (PauliY(3), "Y(3)"),
        (PauliI(0), "I(0)"),
        (PauliI(5), "I(5)"),
    ],
)
def test_str_and_repr(pauli: PauliOperator, expected_output: str):
    assert str(pauli) == expected_output
    assert repr(pauli) == expected_output


def test_hamiltonian_division_errors():
    H = 1 + 2 * Z(0) + Z(0) * Z(1)
    with pytest.raises(InvalidHamiltonianOperation, match=r"Division by operators is not supported"):
        _ = 2 / H

    with pytest.raises(InvalidHamiltonianOperation, match=r"Division by operators is not supported"):
        _ = H / Z(0)

    with pytest.raises(ZeroDivisionError, match=r"Cannot divide by zero."):
        _ = H / 0


# -----------------------------
#  __STR__
# -----------------------------
@pytest.mark.parametrize(
    ("hamiltonian", "expected_str"),
    [
        (Z(0) / 2, "0.5 Z(0)"),
        (Z(0) + Z(1), "Z(0) + Z(1)"),
        (Z(0) + 2, "2 + Z(0)"),
        (Z(0) + 2j, "2j + Z(0)"),
        (Z(0) - 2, "-2 + Z(0)"),
        (Z(0) - 2j, "-2j + Z(0)"),
        (Z(0) - 3 + 2j, "(-3+2j) + Z(0)"),
        (Z(0) - Z(0), "0"),
        (Z(0) - 3 + 2j - 2 * Z(0), "(-3+2j) - Z(0)"),
        (-1 * Z(1) - 2 * Z(0), "- Z(1) - 2 Z(0)"),
        (-1j * Z(1) - 2.5j * Z(0), "-1j Z(1) - 2.5j Z(0)"),
        (Z(0) - 3 + 2.5j - 2 * Z(0), "(-3+2.5j) - Z(0)"),
        (1 + Z(0) - 3 * Z(1) + Z(1) + Z(0) - 2j * Z(1), "1 + 2 Z(0) + (-2-2j) Z(1)"),
    ],
)
def test_str(hamiltonian: Hamiltonian, expected_str: str):
    assert str(hamiltonian) == expected_str
    assert repr(hamiltonian) == expected_str


@pytest.mark.parametrize(
    ("hamiltonian_str", "expected_hamiltonian"),
    [
        ("0", Hamiltonian()),
        ("Z(0)", Z(0)),
        ("X(0)", X(0)),
        ("Y(0)", Y(0)),
        ("- Y(0)", -1 * Y(0)),
        ("Z(0) + 2", 2 + Z(0)),
        ("Z(0) + 2j", 2j + Z(0)),
        ("Z(0) - 2j", -2j + Z(0)),
        ("Z(0) - 2j + 3", (3 - 2j) + Z(0)),
        ("Z(0) - 2j + 3 + 2 Z(0)", (3 - 2j) + 3 * Z(0)),
        ("(2.5+3j) Y(0)", (2.5 + 3j) * Y(0)),
        ("(2.5 + 3j) Y(0)", (2.5 + 3j) * Y(0)),
        ("(2.5+3j)Y(0)", (2.5 + 3j) * Y(0)),
        ("(2.5   +   3j   )    Y(0)   ", (2.5 + 3j) * Y(0)),
        ("  1  Z(0) + X(0)", Z(0) + X(0)),
        ("      ", 1),
        ("   +      Z(0)  ", Z(0)),
        ("X(1) Z(0)", Z(0) * X(1)),
        ("X(1) Z(0) + Z(0) X(1)", 2 * Z(0) * X(1)),
        ("X(0) Y(0)", 1j * Z(0)),
        ("Y(0) X(0)", -1j * Z(0)),
        ("X(0) Y(0) + Y(0) X(0)", Hamiltonian()),
        ("Z(2) X(0) Y(1)", X(0) * Y(1) * Z(2)),
    ],
)
def test_parse(hamiltonian_str: str, expected_hamiltonian: Hamiltonian):
    hamiltonian = Hamiltonian.parse(hamiltonian_str)
    assert hamiltonian == expected_hamiltonian


def test_parse_value_error():
    hamiltonian_str = "2 Z(1) + W(0)"
    with pytest.raises(ValueError, match=r"Unrecognized operator format: 'W\(0\)'"):
        Hamiltonian.parse(hamiltonian_str)


@pytest.mark.parametrize(
    ("hamiltonian", "expected"),
    [
        # Identity Hamiltonian on qubit 0.
        (PauliI(0).to_hamiltonian(), np.eye(2, dtype=COMPLEX_DTYPE)),
        # 2 * Z operator: 2*[[1, 0],[0, -1]]
        (2 * PauliZ(0).to_hamiltonian(), 2 * np.array([[1, 0], [0, -1]], dtype=COMPLEX_DTYPE)),
        # Sum of 0.5*Z and 1*X: 0.5*[[1, 0],[0, -1]] + [[0, 1],[1, 0]]
        (
            0.5 * Z(0) + X(0),
            0.5 * np.array([[1, 0], [0, -1]], dtype=COMPLEX_DTYPE) + np.array([[0, 1], [1, 0]], dtype=COMPLEX_DTYPE),
        ),
    ],
)
def test_to_matrix_single_qubit(hamiltonian: Hamiltonian, expected: np.ndarray):
    np.testing.assert_allclose(dense(hamiltonian), expected, atol=1e-8)


def test_to_matrix_zero_hamiltonian():
    """An empty Hamiltonian should produce a zero matrix."""
    H = Hamiltonian()
    expected = np.zeros((1, 1), dtype=COMPLEX_DTYPE)
    np.testing.assert_allclose(dense(H), expected, atol=1e-8)


# --- Two-Qubit Tests ---


def test_to_matrix_two_qubit_single_term():
    """
    A two-qubit Hamiltonian with a single term (e.g. 2 * (Z(0) ⊗ X(1)))
    should return the correct Kronecker product.
    """
    H = Hamiltonian({(PauliZ(0), PauliX(1)): 2})
    z_matrix = np.array([[1, 0], [0, -1]], dtype=COMPLEX_DTYPE)
    x_matrix = np.array([[0, 1], [1, 0]], dtype=COMPLEX_DTYPE)
    expected = 2 * np.kron(z_matrix, x_matrix)
    np.testing.assert_allclose(dense(H), expected, atol=1e-8)


def test_to_matrix_two_qubit_multiple_terms():
    """
    For a Hamiltonian defined as 0.5 * (Z(0) ⊗ I) + 1.5 * (I ⊗ X(1)),
    the matrix representation should be the sum of the two Kronecker products.
    """
    H = 0.5 * PauliZ(0).to_hamiltonian() + 1.5 * PauliX(1).to_hamiltonian()
    z_matrix = np.array([[1, 0], [0, -1]], dtype=COMPLEX_DTYPE)
    i_matrix = np.eye(2, dtype=COMPLEX_DTYPE)
    x_matrix = np.array([[0, 1], [1, 0]], dtype=COMPLEX_DTYPE)
    expected = 0.5 * np.kron(z_matrix, i_matrix) + 1.5 * np.kron(i_matrix, x_matrix)
    np.testing.assert_allclose(dense(H), expected, atol=1e-8)


# --- Three-Qubit Test ---


def test_to_matrix_three_qubit():
    """
    Test a Hamiltonian acting on three qubits.
    For example, a term 3*(Z(1) ⊗ X(2)) acting on qubits 1 and 2.
    The full Hamiltonian should be embedded as I ⊗ Z ⊗ X.
    """
    H = Hamiltonian({(PauliZ(1), PauliX(2)): 3})
    I2 = np.eye(2, dtype=COMPLEX_DTYPE)
    z_matrix = np.array([[1, 0], [0, -1]], dtype=COMPLEX_DTYPE)
    x_matrix = np.array([[0, 1], [1, 0]], dtype=COMPLEX_DTYPE)
    expected = 3 * np.kron(I2, np.kron(z_matrix, x_matrix))
    np.testing.assert_allclose(dense(H), expected, atol=1e-8)


# --- QTensor Tests ---


def test_to_qtensor_matches_to_matrix():
    H = 0.75 * Z(0) + (1.25 - 0.5j) * (X(1) * Y(2))
    tensor = H.to_qtensor()

    np.testing.assert_allclose(tensor.dense(), dense(H), atol=1e-8)
    assert tensor.nqubits == H.nqubits


def test_to_qtensor_with_padding():
    H = Hamiltonian({(PauliZ(1), PauliX(2)): 3})
    tensor = H.to_qtensor(total_nqubits=4)

    I2 = np.eye(2, dtype=COMPLEX_DTYPE)
    z_matrix = np.array([[1, 0], [0, -1]], dtype=COMPLEX_DTYPE)
    x_matrix = np.array([[0, 1], [1, 0]], dtype=COMPLEX_DTYPE)
    expected = 3 * np.kron(np.kron(np.kron(I2, z_matrix), x_matrix), I2)

    np.testing.assert_allclose(tensor.dense(), expected, atol=1e-8)
    assert tensor.nqubits == 4


def test_apply_operator():
    h = Hamiltonian({(PauliZ(0),): 1})
    duplicate_terms = [PauliZ(1), PauliZ(1)]
    with pytest.raises(ValueError, match=r"The list should not contain multiple operators acting on the same qubit."):
        h._apply_operator_on_qubit(terms=duplicate_terms)
    h_empty = Hamiltonian()
    empty_result = h_empty._apply_operator_on_qubit(terms=[])
    assert empty_result.shape == (1, 1)


def test_to_qtensor_raises_when_total_qubits_smaller():
    H = Hamiltonian({(PauliZ(1),): 1})

    with pytest.raises(ValueError, match=r"total number of qubits can't be less than the number"):
        H.to_qtensor(total_nqubits=1)


# ------ Hamiltonian Simplification Test -------


@pytest.mark.parametrize(
    ("hamiltonian", "expected_hamiltonian"),
    [(Z(0) + I(0) + I(1), Z(0) + 2 * I(0)), (0 * (Z(0) + 2 * Z(3)) + Z(1), Z(1))],
)
def test_simplify_hamiltonian(hamiltonian: Hamiltonian, expected_hamiltonian: Hamiltonian):
    assert hamiltonian == expected_hamiltonian


# ---- Equality Tests -----


@pytest.mark.parametrize(
    ("hamiltonian", "expected_hamiltonian"),
    [
        (1 * I(0) + 2 * I(1), 3),
        (0 * (Z(0) + 2 * Z(3)), 0),
        (0.5j * I(0), 0.5j),
        (2 * Z(0) - Z(0), Z(0)),
        (2 * Z(0) - Z(1), 2 * Z(0) - Z(1)),
    ],
)
def test_eq_hamiltonian(hamiltonian: Hamiltonian, expected_hamiltonian: Hamiltonian):
    assert hamiltonian == expected_hamiltonian


@pytest.mark.parametrize(
    ("hamiltonian", "expected_hamiltonian"),
    [
        (1 * I(0) + 2 * I(1), "I(0)"),
        (2 * Z(0) - Z(1), Z(1)),
    ],
)
def test_neq_hamiltonian(hamiltonian: Hamiltonian, expected_hamiltonian: Hamiltonian):
    assert hamiltonian != expected_hamiltonian


# ---- Commuting Partition Tests -----


def test_get_commuting_partitions():
    """
    Test the get_commuting_partitions method of the Hamiltonian class.
    This test creates a Hamiltonian with multiple terms and verifies that the
    returned partitions contain only mutually commuting terms.
    """
    H = Z(0) * Z(1) + X(0) * X(1) + Z(2) + X(2) + X(2) * Y(3)
    partitions = H.get_commuting_partitions()
    for partition in partitions:
        hamiltonians = [Hamiltonian({key: value}) for key, value in partition.items()]
        as_tensors = [part.to_qtensor(4) for part in hamiltonians]
        for i in range(len(as_tensors)):
            for j in range(i + 1, len(as_tensors)):
                commutator = as_tensors[i] @ as_tensors[j] - as_tensors[j] @ as_tensors[i]
                np.testing.assert_allclose(commutator.dense(), np.zeros_like(commutator.dense()), atol=1e-8)


def test_pauli_with_numbers():
    H = PauliX(0)

    # Addition
    assert H + 2 == 2 + H == Hamiltonian({(PauliX(0),): 1, (PauliI(0),): 2})

    # Subtraction
    assert Hamiltonian({(PauliX(0),): 1, (PauliI(0),): -2}) == H - 2
    assert Hamiltonian({(PauliI(0),): 2, (PauliX(0),): -1}) == 2 - H

    # Multiplication
    assert H * 3 == 3 * H == Hamiltonian({(PauliX(0),): 3})
    assert H * 1j == 1j * H == Hamiltonian({(PauliX(0),): 1j})

    # Division
    assert Hamiltonian({(PauliX(0),): 0.5}) == H / 2
    assert Hamiltonian({(PauliX(0),): -1j}) == H / 1j


def test_bad_pauli_division():
    with pytest.raises(InvalidHamiltonianOperation, match="Division by operators is not supported"):
        _ = 3 / PauliZ(0)


def test_to_qtensor_not_enough_qubits():
    H = Z(0) + X(1)

    with pytest.raises(ValueError, match="can't be less than"):
        H.to_qtensor(1)


def test_get_static_hamiltonian():
    x = Parameter("x", 1.5)
    H = PauliZ(0) * PauliZ(1) + 2 * PauliX(0) + x
    h_static = H.get_static_hamiltonian()

    assert h_static == (PauliZ(0) * PauliZ(1) + 2 * PauliX(0) + 1.5)
    assert h_static.get_parameters() == {}


def test_hamiltonian_equal_pauli_operator():
    H = Hamiltonian({(PauliZ(0),): 1})

    assert PauliZ(0) == H
    assert PauliZ(0) == H


def test_dict_with_hamiltonian_key():
    H1 = Hamiltonian({(PauliZ(0),): 1})
    H2 = Hamiltonian({(PauliZ(0),): 1})

    d = {H1: "test"}

    assert d[H2] == "test"


def test_from_qtensor(monkeypatch):
    tensor = QTensor(np.array([[1, 0], [0, -1]], dtype=complex))
    H = Hamiltonian.from_qtensor(tensor)

    assert tensor == H

    non_hermitian_tensor = QTensor(np.array([[1, 1], [0, -1]], dtype=complex))
    with pytest.raises(ValueError, match="not Hermitian"):
        Hamiltonian.from_qtensor(non_hermitian_tensor)

    # rewrite np.trace to give big value so the coversion goes wrong
    def bad_trace(self):
        return 10.0

    monkeypatch.setattr(np, "trace", bad_trace)
    with pytest.raises(ValueError, match="Pauli expansion failed"):
        Hamiltonian.from_qtensor(tensor)


def test_commutator():
    H1 = Z(0) * Z(1) + X(0)
    H2 = X(1) + Y(0) * Y(1)

    assert H1.commutator(H2) == H1 * H2 - H2 * H1
    assert H1.anticommutator(H2) == H1 * H2 + H2 * H1


@pytest.mark.parametrize(
    ("ops1", "ops2", "expected"),
    [
        # Identical single-qubit Paulis commute.
        ((PauliZ(0),), (PauliZ(0),), True),
        # Distinct non-identity Paulis on the same qubit anticommute.
        ((PauliX(0),), (PauliZ(0),), False),
        ((PauliX(0),), (PauliY(0),), False),
        # Operators on disjoint qubits always commute.
        ((PauliZ(0),), (PauliZ(1),), True),
        ((PauliX(0),), (PauliZ(1),), True),
        # Identity commutes with everything.
        ((PauliI(0),), (PauliX(0),), True),
        ((PauliX(0),), (PauliI(0),), True),
        ((PauliI(0),), (PauliI(0),), True),
        # Two disagreements (even parity) => commute, e.g. XX vs ZZ.
        ((PauliX(0), PauliX(1)), (PauliZ(0), PauliZ(1)), True),
        # One disagreement (odd parity) => anticommute, e.g. XX vs ZI.
        ((PauliX(0), PauliX(1)), (PauliZ(0),), False),
        # Agreement on one qubit, disagreement on another => odd => anticommute.
        ((PauliX(0), PauliX(1)), (PauliX(0), PauliZ(1)), False),
        # Three disagreements (odd parity) => anticommute.
        ((PauliX(0), PauliX(1), PauliX(2)), (PauliZ(0), PauliZ(1), PauliZ(2)), False),
        # Empty string (scalar) commutes with anything.
        ((), (PauliX(0),), True),
        # Identity-only strings commute with anything.
        ((PauliI(0), PauliI(1)), (PauliX(0), PauliY(1)), True),
    ],
)
def test_pauli_strings_commute(ops1, ops2, expected):
    assert Hamiltonian._pauli_strings_commute(ops1, ops2) is expected
    # The relation is symmetric.
    assert Hamiltonian._pauli_strings_commute(ops2, ops1) is expected


@pytest.mark.parametrize(
    ("h1", "h2", "expected"),
    [
        # Single Pauli strings.
        (Z(0), Z(1), True),
        (X(0), Z(0), False),
        (X(0) * X(1), Z(0) * Z(1), True),
        (X(0) * X(1), Z(0), False),
        # Identity / scalars commute with everything.
        (X(0), I(0), True),
        (X(0), 3 * I(0), True),
        # Empty (zero) Hamiltonian commutes with everything.
        (Hamiltonian(), Z(0), True),
        # A Hamiltonian commutes with itself.
        (Z(0) * Z(1) + X(0), Z(0) * Z(1) + X(0), True),
        # Sums where individual anticommuting pairs cancel out => commute.
        (X(0) * Y(1), Y(0) * X(1), True),
        # Sums that genuinely do not commute.
        (Z(0) + X(1), X(0) + Z(1), False),
        (2 * X(0) * X(1) + Z(2), Z(0) * Z(1) + X(2), False),
        # Complex coefficients should not affect commutation.
        (1j * X(0), Z(0), False),
        (1j * Z(0), Z(1), True),
    ],
)
def test_commutes_with(h1, h2, expected):
    assert h1.commutes_with(h2) is expected
    # Commutation is symmetric.
    assert h2.commutes_with(h1) is expected
    # Must agree with the explicit commutator computation.
    assert (h1.commutator(h2) == Hamiltonian.ZERO) is expected


def test_commutes_with_matches_commutator_random():
    """Fuzz check: commutes_with must agree with the full commutator on random Hamiltonians."""
    rng = np.random.default_rng(0)
    factories = {"X": X, "Y": Y, "Z": Z}
    coeffs = [1, 2, -1, 1j]
    for _ in range(500):
        nqubits = int(rng.integers(1, 5))

        def random_hamiltonian():
            h = Hamiltonian()
            for _ in range(int(rng.integers(1, 5))):
                term = None
                for qubit in range(nqubits):
                    if rng.random() < 0.6:
                        pauli = factories[rng.choice(["X", "Y", "Z"])](qubit)
                        term = pauli if term is None else term * pauli
                if term is not None:
                    h = h + coeffs[int(rng.integers(0, len(coeffs)))] * term
            return h

        h1, h2 = random_hamiltonian(), random_hamiltonian()
        assert h1.commutes_with(h2) == (h1.commutator(h2) == Hamiltonian.ZERO)


def test_commutes_with_parametrized_coefficients():
    """commutes_with should handle symbolic (Parameter) coefficients."""
    x = Parameter("x", 1.5)
    # Commuting terms remain commuting regardless of the symbolic coefficient.
    assert (x * Z(0)).commutes_with(Z(1)) is True
    # Anticommuting terms do not commute even with a symbolic coefficient.
    assert (x * X(0)).commutes_with(Z(0)) is False


def test_norms():
    H = Z(0) + 2 * X(1) + 3j * Y(2)

    assert np.isclose(H.vector_norm(), np.sqrt(1**2 + 2**2 + 3**2))
    assert np.isclose(H.frobenius_norm(), np.sqrt(14 * 8))  # sqrt(sum |c_i|^2 * 2^n) where n=3 qubits


def test_trace():
    dim = 8

    H = Z(0) + 2 * X(1) + 3j * Y(2) + 1 * I(0)
    assert np.isclose(H.trace(), dim)

    x = Parameter("x", 2.0)
    H = X(1) + Z(2)
    H._elements[PauliI(0),] = x  # to force it to be a parameter not a term
    assert np.isclose(H.trace(), 2.0 * dim)

    x = Parameter("x", 2.0)
    H = (x + 1) * I(0) + X(1) + Z(2)
    assert np.isclose(H.trace(), 3.0 * dim)


def test_hamiltonian_term_arithmetic():
    var = Variable("v", Domain.REAL)
    term = 2 * var

    H = X(0) + Y(1)

    with pytest.raises(ValueError, match="Expression provided contains generic variables"):
        _ = H + term

    with pytest.raises(ValueError, match="Expression provided contains generic variables"):
        _ = term + H

    with pytest.raises(ValueError, match="Expression provided contains generic variables"):
        _ = H - term

    with pytest.raises(ValueError, match="Expression provided contains generic variables"):
        _ = term - H

    with pytest.raises(ValueError, match="Expression provided contains generic variables"):
        _ = H * term

    with pytest.raises(ValueError, match="Expression provided contains generic variables"):
        _ = term * H


def test_hamiltonian_in_place_addition():
    H = X(0) + Y(1)
    var = Variable("v", Domain.REAL)
    term = 2 * var

    param = Parameter("p", 1.0)
    safe_term = param * 2
    H += safe_term
    assert (X(0) + Y(1) + 2.0 * param) == H

    with pytest.raises(ValueError, match="Only Parameters are allowed"):
        H._add_inplace(term)

    H += Z(2)
    assert (X(0) + Y(1) + 2.0 * param + Z(2)) == H

    H += PauliZ(0)
    assert (X(0) + Y(1) + 2.0 * param + Z(2) + Z(0)) == H


def test_hamiltonian_in_place_subtraction():
    H = X(0) + Y(1)
    var = Variable("v", Domain.REAL)
    term = 2 * var

    param = Parameter("p", 1.0)
    safe_term = param * 2
    H -= safe_term
    assert (X(0) + Y(1) - 2.0 * param) == H

    with pytest.raises(ValueError, match="Only Parameters are allowed"):
        H._sub_inplace(term)

    H -= Z(2)
    assert (X(0) + Y(1) - 2.0 * param - Z(2)) == H

    H -= PauliZ(0)
    assert (X(0) + Y(1) - 2.0 * param - Z(2) - Z(0)) == H

    H -= param
    assert (X(0) + Y(1) - 3.0 * param - Z(2) - Z(0)) == H


def test_hamiltonian_in_place_multiplication():
    H: Hamiltonian = X(0) + Y(1)
    var = Variable("v", Domain.REAL)
    term = 2 * var

    param = Parameter("p", 1.0)
    safe_term = param * 2
    H *= safe_term
    assert ((X(0) + Y(1)) * 2.0 * param) == H

    with pytest.raises(ValueError, match="Only Parameters are allowed"):
        H._mul_inplace(term)

    H *= Z(2)
    assert ((X(0) + Y(1)) * 2.0 * param * Z(2)) == H

    H *= PauliZ(0)
    assert ((X(0) + Y(1)) * 2.0 * param * Z(2) * Z(0)) == H

    H *= param
    assert ((X(0) + Y(1)) * 2.0 * param**2 * Z(2) * Z(0)) == H


def test_negation():
    H = Z(0) + 2 * X(1) + 3j * Y(2)

    assert -H == (-1) * H


def test_pauli_operator_rejects_negative_qubit():
    """QSDK-05: a Pauli operator must reject a negative qubit at construction."""
    with pytest.raises(ValueError, match="non-negative"):
        PauliX(-1)


@pytest.mark.parametrize(
    ("built", "expected"),
    [
        # Transverse / longitudinal fields put a single-qubit term on every qubit.
        (Hamiltonian.transverse_field(nqubits=2, x_coefficient=1.3), 1.3 * X(0) + 1.3 * X(1)),
        (Hamiltonian.transverse_field(nqubits=1), X(0)),
        (Hamiltonian.longitudinal_field(nqubits=2, z_coefficient=1.3), 1.3 * Z(0) + 1.3 * Z(1)),
        (Hamiltonian.longitudinal_field(nqubits=1), Z(0)),
        # Ising couples every pair i < j, with an optional longitudinal field.
        (Hamiltonian.ising(nqubits=2, zz_coefficient=2.0), 2.0 * Z(0) * Z(1)),
        (
            Hamiltonian.ising(nqubits=3, zz_coefficient=2.0),
            2.0 * (Z(0) * Z(1) + Z(0) * Z(2) + Z(1) * Z(2)),
        ),
        (
            Hamiltonian.ising(nqubits=2, zz_coefficient=2.0, z_coefficient=0.5),
            2.0 * Z(0) * Z(1) + 0.5 * Z(0) + 0.5 * Z(1),
        ),
        # The default z_coefficient of 0 leaves the field out entirely.
        (
            Hamiltonian.ising(nqubits=2, zz_coefficient=2.0),
            Hamiltonian.ising(nqubits=2, zz_coefficient=2.0, z_coefficient=0.0),
        ),
        # Transverse-field Ising is the sum of the two.
        (
            Hamiltonian.transverse_field_ising(nqubits=2, x_coefficient=1.3, zz_coefficient=-2),
            1.3 * X(0) + 1.3 * X(1) - 2 * Z(0) * Z(1),
        ),
        (
            Hamiltonian.transverse_field_ising(nqubits=2, x_coefficient=1.3, zz_coefficient=-2),
            Hamiltonian.transverse_field(nqubits=2, x_coefficient=1.3)
            + Hamiltonian.ising(nqubits=2, zz_coefficient=-2),
        ),
        (
            Hamiltonian.transverse_field_ising(nqubits=2, x_coefficient=1.0, zz_coefficient=1.0, z_coefficient=0.5),
            X(0) + X(1) + Z(0) * Z(1) + 0.5 * Z(0) + 0.5 * Z(1),
        ),
        # Heisenberg XXX: both other couplings default to xx_coefficient.
        (
            Hamiltonian.heisenberg(nqubits=2, xx_coefficient=0.5),
            0.5 * X(0) * X(1) + 0.5 * Y(0) * Y(1) + 0.5 * Z(0) * Z(1),
        ),
        # Heisenberg XXZ: only the ZZ coupling is anisotropic.
        (
            Hamiltonian.heisenberg(nqubits=2, xx_coefficient=1.0, zz_coefficient=0.3),
            X(0) * X(1) + Y(0) * Y(1) + 0.3 * Z(0) * Z(1),
        ),
        # Heisenberg XYZ with a longitudinal field.
        (
            Hamiltonian.heisenberg(nqubits=2, xx_coefficient=1, yy_coefficient=2, zz_coefficient=3, z_coefficient=0.5),
            X(0) * X(1) + 2 * Y(0) * Y(1) + 3 * Z(0) * Z(1) + 0.5 * Z(0) + 0.5 * Z(1),
        ),
        # The XX and YY couplings of the isotropic model, plus an Ising ZZ coupling.
        (
            Hamiltonian.heisenberg(nqubits=3, xx_coefficient=1.0),
            sum(
                (X(i) * X(j) + Y(i) * Y(j) for i, j in [(0, 1), (0, 2), (1, 2)]),
                Hamiltonian.ising(nqubits=3, zz_coefficient=1.0),
            ),
        ),
    ],
)
def test_named_hamiltonian_constructors(built: Hamiltonian, expected: Hamiltonian):
    assert built == expected


@pytest.mark.parametrize(
    ("built", "expected"),
    [
        # A chain couples adjacent qubits only.
        (Hamiltonian.ising_chain(nqubits=3, zz_coefficient=2.0), 2.0 * Z(0) * Z(1) + 2.0 * Z(1) * Z(2)),
        (
            Hamiltonian.ising_chain(nqubits=4),
            Z(0) * Z(1) + Z(1) * Z(2) + Z(2) * Z(3),
        ),
        # Two qubits give a single bond, matching the all-to-all Ising model.
        (Hamiltonian.ising_chain(nqubits=2), Hamiltonian.ising(nqubits=2)),
        # Closing the ring adds the bond between the two ends.
        (
            Hamiltonian.ising_chain(nqubits=4, periodic=True),
            Z(0) * Z(1) + Z(1) * Z(2) + Z(2) * Z(3) + Z(0) * Z(3),
        ),
        # On three qubits the ring is the complete graph, i.e. the all-to-all model.
        (Hamiltonian.ising_chain(nqubits=3, periodic=True), Hamiltonian.ising(nqubits=3)),
        # Wrapping is skipped on two qubits, where it would double the only bond.
        (Hamiltonian.ising_chain(nqubits=2, periodic=True), Hamiltonian.ising_chain(nqubits=2)),
        # The optional longitudinal field lands on every qubit.
        (
            Hamiltonian.ising_chain(nqubits=3, z_coefficient=0.5),
            Z(0) * Z(1) + Z(1) * Z(2) + 0.5 * Z(0) + 0.5 * Z(1) + 0.5 * Z(2),
        ),
    ],
)
def test_ising_chain(built: Hamiltonian, expected: Hamiltonian):
    assert built == expected


@pytest.mark.parametrize(
    ("built", "expected"),
    [
        # 2x2: qubits 0 1 on the top row, 2 3 on the bottom.
        (
            Hamiltonian.ising_grid(rows=2, columns=2),
            Z(0) * Z(1) + Z(2) * Z(3) + Z(0) * Z(2) + Z(1) * Z(3),
        ),
        # A single row or column degenerates to a chain.
        (Hamiltonian.ising_grid(rows=1, columns=3), Hamiltonian.ising_chain(nqubits=3)),
        (Hamiltonian.ising_grid(rows=3, columns=1), Hamiltonian.ising_chain(nqubits=3)),
        # 2x3, row-major indexing: 0 1 2 / 3 4 5.
        (
            Hamiltonian.ising_grid(rows=2, columns=3, zz_coefficient=2.0),
            2.0
            * (
                Z(0) * Z(1)
                + Z(1) * Z(2)  # top row
                + Z(3) * Z(4)
                + Z(4) * Z(5)  # bottom row
                + Z(0) * Z(3)
                + Z(1) * Z(4)
                + Z(2) * Z(5)  # columns
            ),
        ),
        # Wrapping a 3-wide row adds the bond between its two ends.
        (
            Hamiltonian.ising_grid(rows=1, columns=3, periodic=True),
            Hamiltonian.ising_chain(nqubits=3, periodic=True),
        ),
        # A 2x2 torus would duplicate every bond, so wrapping is skipped in both directions.
        (Hamiltonian.ising_grid(rows=2, columns=2, periodic=True), Hamiltonian.ising_grid(rows=2, columns=2)),
        # The optional longitudinal field lands on every site.
        (
            Hamiltonian.ising_grid(rows=1, columns=2, z_coefficient=0.5),
            Z(0) * Z(1) + 0.5 * Z(0) + 0.5 * Z(1),
        ),
    ],
)
def test_ising_grid(built: Hamiltonian, expected: Hamiltonian):
    assert built == expected


def test_ising_grid_dimensions():
    H = Hamiltonian.ising_grid(rows=3, columns=4)

    assert H.nqubits == 12
    # A rows x columns open lattice has rows*(columns-1) horizontal and (rows-1)*columns vertical bonds.
    assert len(H.elements) == 3 * 3 + 2 * 4


def test_ising_grid_torus_has_two_bonds_per_site():
    H = Hamiltonian.ising_grid(rows=3, columns=3, periodic=True)

    assert H.nqubits == 9
    assert len(H.elements) == 2 * 9


@pytest.mark.parametrize(
    "constructor",
    [
        Hamiltonian.ising,
        Hamiltonian.ising_chain,
        Hamiltonian.transverse_field_ising,
        Hamiltonian.heisenberg,
    ],
)
def test_two_body_constructors_need_at_least_two_qubits(constructor):
    with pytest.raises(ValueError, match="Hamiltonians need at least 2 qubits, got 1"):
        constructor(nqubits=1)


@pytest.mark.parametrize(
    "constructor",
    [
        Hamiltonian.transverse_field,
        Hamiltonian.longitudinal_field,
        Hamiltonian.ising,
        Hamiltonian.ising_chain,
        Hamiltonian.transverse_field_ising,
        Hamiltonian.heisenberg,
    ],
)
def test_named_constructors_reject_non_positive_nqubits(constructor):
    with pytest.raises(ValueError, match="nqubits must be greater than zero"):
        constructor(nqubits=0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"rows": 0, "columns": 2}, "rows must be greater than zero"),
        ({"rows": -1, "columns": 2}, "rows must be greater than zero"),
        ({"rows": 2, "columns": 0}, "columns must be greater than zero"),
        ({"rows": 1, "columns": 1}, "Ising grid Hamiltonians need at least 2 qubits, got 1"),
    ],
)
def test_ising_grid_rejects_invalid_dimensions(kwargs: dict, match: str):
    with pytest.raises(ValueError, match=match):
        Hamiltonian.ising_grid(**kwargs)


@pytest.mark.parametrize(
    ("built", "expected"),
    [
        # Two sites: qubits 0 1 hold spin up, qubits 2 3 hold spin down.
        (
            Hamiltonian.fermi_hubbard(nsites=2, hopping=1.0, interaction=4.0),
            -0.5 * (X(0) * X(1) + Y(0) * Y(1) + X(2) * X(3) + Y(2) * Y(3))
            + Z(0) * Z(2)
            + Z(1) * Z(3)
            - Z(0)
            - Z(1)
            - Z(2)
            - Z(3)
            + 2,
        ),
        # A single site has no bonds, leaving only the interaction.
        (
            Hamiltonian.fermi_hubbard(nsites=1, interaction=4.0),
            Z(0) * Z(1) - Z(0) - Z(1) + 1,
        ),
        # The chemical potential shifts every mode by mu * n = mu * (I - Z) / 2.
        (
            Hamiltonian.fermi_hubbard(nsites=1, interaction=0.0, chemical_potential=2.0),
            Z(0) + Z(1) - 2,
        ),
        # Per-bond hopping and per-site interaction, the same hopping on both spin species.
        (
            Hamiltonian.fermi_hubbard(nsites=3, hopping=[2.0, 4.0], interaction=[4.0, 0.0, 0.0]),
            -(X(0) * X(1) + Y(0) * Y(1) + X(3) * X(4) + Y(3) * Y(4))
            - 2 * (X(1) * X(2) + Y(1) * Y(2) + X(4) * X(5) + Y(4) * Y(5))
            + Z(0) * Z(3)
            - Z(0)
            - Z(3)
            + 1,
        ),
        # The wrap-around hop carries the Jordan-Wigner string over the sites in between.
        (
            Hamiltonian.fermi_hubbard(nsites=3, hopping=[0.0, 0.0, 2.0], interaction=0.0, periodic=True),
            -(X(0) * Z(1) * X(2) + Y(0) * Z(1) * Y(2) + X(3) * Z(4) * X(5) + Y(3) * Z(4) * Y(5)),
        ),
        # Wrapping is skipped on two sites, where it would double the only bond.
        (
            Hamiltonian.fermi_hubbard(nsites=2, periodic=True),
            Hamiltonian.fermi_hubbard(nsites=2),
        ),
    ],
)
def test_fermi_hubbard(built: Hamiltonian, expected: Hamiltonian):
    assert built == expected


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("nsites", [1, 2, 3, 4])
def test_fermi_hubbard_matches_fermionic_operators(nsites: int, periodic: bool):
    # Build the model from explicit Jordan-Wigner fermion matrices, with |1> as the occupied state.
    nqubits = 2 * nsites
    annihilate = np.array([[0, 1], [0, 0]])

    def c(mode: int) -> np.ndarray:
        factors = [np.diag([1, -1])] * mode + [annihilate] + [np.eye(2)] * (nqubits - mode - 1)
        result = np.ones((1, 1))
        for factor in factors:
            result = np.kron(result, factor)
        return result

    bonds = [(site, site + 1) for site in range(nsites - 1)]
    if periodic and nsites >= 3:
        bonds.append((0, nsites - 1))
    rng = np.random.default_rng(nsites)
    hopping = rng.normal(size=len(bonds)).tolist()
    interaction = rng.normal(size=nsites).tolist()
    chemical_potential = rng.normal(size=nsites).tolist()

    expected = np.zeros((2**nqubits, 2**nqubits))
    for (first, second), t in zip(bonds, hopping, strict=True):
        for offset in (0, nsites):
            hop = c(offset + first).T @ c(offset + second)
            expected -= t * (hop + hop.T)
    for site in range(nsites):
        up = c(site).T @ c(site)
        down = c(nsites + site).T @ c(nsites + site)
        expected += interaction[site] * up @ down - chemical_potential[site] * (up + down)

    H = Hamiltonian.fermi_hubbard(
        nsites=nsites,
        hopping=hopping,
        interaction=interaction,
        chemical_potential=chemical_potential,
        periodic=periodic,
    )

    assert H.nqubits == nqubits
    np.testing.assert_allclose(H.to_matrix().toarray(), expected, atol=1e-12)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"nsites": 0}, "nsites must be greater than zero, got 0."),
        ({"nsites": 3, "hopping": [1.0]}, "hopping must hold one coefficient per term, got 1 for 2 terms."),
        (
            {"nsites": 3, "hopping": [1.0, 2.0], "periodic": True},
            "hopping must hold one coefficient per term, got 2 for 3 terms.",
        ),
        ({"nsites": 2, "interaction": [1.0]}, "interaction must hold one coefficient per term, got 1 for 2 terms."),
        (
            {"nsites": 2, "chemical_potential": [1.0]},
            "chemical_potential must hold one coefficient per term, got 1 for 2 terms.",
        ),
        ({"nsites": 2, "hopping": 1j}, "hopping must be real"),
        ({"nsites": 2, "interaction": [1.0, 1 + 1j]}, "interaction must be real"),
        ({"nsites": 2, "chemical_potential": 2j}, "chemical_potential must be real"),
    ],
)
def test_fermi_hubbard_rejects_invalid_arguments(kwargs: dict, match: str):
    with pytest.raises(ValueError, match=re.escape(match)):
        Hamiltonian.fermi_hubbard(**kwargs)


###############################################################################
# Per-term coefficients, requested by passing a list instead of a single value
###############################################################################


@pytest.mark.parametrize(
    ("built", "expected"),
    [
        # A list gives each term its own coefficient, in the order the terms are generated.
        (Hamiltonian.transverse_field(nqubits=3, x_coefficient=[1.0, 2.0, 3.0]), X(0) + 2 * X(1) + 3 * X(2)),
        (Hamiltonian.longitudinal_field(nqubits=3, z_coefficient=[1.0, 2.0, 3.0]), Z(0) + 2 * Z(1) + 3 * Z(2)),
        # Ising couplings are ordered (0, 1), (0, 2), (1, 2).
        (
            Hamiltonian.ising(nqubits=3, zz_coefficient=[1.0, 2.0, 3.0]),
            Z(0) * Z(1) + 2 * Z(0) * Z(2) + 3 * Z(1) * Z(2),
        ),
        (
            Hamiltonian.ising(nqubits=2, zz_coefficient=[2.0], z_coefficient=[0.5, 1.5]),
            2 * Z(0) * Z(1) + 0.5 * Z(0) + 1.5 * Z(1),
        ),
        # Chain couplings are ordered along the chain, the wrap-around bond coming last.
        (
            Hamiltonian.ising_chain(nqubits=4, zz_coefficient=[1.0, 2.0, 3.0]),
            Z(0) * Z(1) + 2 * Z(1) * Z(2) + 3 * Z(2) * Z(3),
        ),
        (
            Hamiltonian.ising_chain(nqubits=4, zz_coefficient=[1.0, 2.0, 3.0, 4.0], periodic=True),
            Z(0) * Z(1) + 2 * Z(1) * Z(2) + 3 * Z(2) * Z(3) + 4 * Z(0) * Z(3),
        ),
        # Grid couplings are ordered by starting site, horizontal bond before vertical one.
        (
            Hamiltonian.ising_grid(rows=2, columns=2, zz_coefficient=[1.0, 2.0, 3.0, 4.0]),
            Z(0) * Z(1) + 2 * Z(0) * Z(2) + 3 * Z(1) * Z(3) + 4 * Z(2) * Z(3),
        ),
        (
            Hamiltonian.ising_grid(rows=1, columns=2, zz_coefficient=[2.0], z_coefficient=[0.5, 1.5]),
            2 * Z(0) * Z(1) + 0.5 * Z(0) + 1.5 * Z(1),
        ),
        # Every argument of a constructor can be given per term, independently of the others.
        (
            Hamiltonian.transverse_field_ising(nqubits=3, x_coefficient=[1.0, 2.0, 3.0], zz_coefficient=1.0),
            X(0) + 2 * X(1) + 3 * X(2) + Z(0) * Z(1) + Z(0) * Z(2) + Z(1) * Z(2),
        ),
        (
            Hamiltonian.transverse_field_ising(
                nqubits=2, x_coefficient=[1.0, 2.0], zz_coefficient=[3.0], z_coefficient=[4.0, 5.0]
            ),
            X(0) + 2 * X(1) + 3 * Z(0) * Z(1) + 4 * Z(0) + 5 * Z(1),
        ),
        (
            Hamiltonian.heisenberg(
                nqubits=2,
                xx_coefficient=[1.0],
                yy_coefficient=[2.0],
                zz_coefficient=[3.0],
                z_coefficient=[4.0, 5.0],
            ),
            X(0) * X(1) + 2 * Y(0) * Y(1) + 3 * Z(0) * Z(1) + 4 * Z(0) + 5 * Z(1),
        ),
        # A list of equal values is the same model as the single value it repeats.
        (
            Hamiltonian.ising(nqubits=3, zz_coefficient=[2.0, 2.0, 2.0]),
            Hamiltonian.ising(nqubits=3, zz_coefficient=2.0),
        ),
        (
            Hamiltonian.heisenberg(nqubits=3, xx_coefficient=[0.5] * 3),
            Hamiltonian.heisenberg(nqubits=3, xx_coefficient=0.5),
        ),
    ],
)
def test_per_term_coefficients(built: Hamiltonian, expected: Hamiltonian):
    assert built == expected


def test_heisenberg_reuses_a_list_across_the_axes_left_at_their_default():
    # yy_coefficient and zz_coefficient default to xx_coefficient, list or not.
    H = Hamiltonian.heisenberg(nqubits=3, xx_coefficient=[1.0, 2.0, 3.0])

    pairs = [(0, 1), (0, 2), (1, 2)]
    for axis, pauli in (("X", PauliX), ("Y", PauliY), ("Z", PauliZ)):
        couplings = [H.elements[pauli(first), pauli(second)] for first, second in pairs]
        assert couplings == [1.0, 2.0, 3.0], f"the {axis}{axis} couplings should follow xx_coefficient"


@pytest.mark.parametrize(
    ("constructor", "kwargs", "message"),
    [
        (
            Hamiltonian.transverse_field,
            {"nqubits": 3, "x_coefficient": [1.0, 2.0]},
            "x_coefficient must hold one coefficient per term, got 2 for 3 terms.",
        ),
        (
            Hamiltonian.longitudinal_field,
            {"nqubits": 3, "z_coefficient": [1.0, 2.0, 3.0, 4.0]},
            "z_coefficient must hold one coefficient per term, got 4 for 3 terms.",
        ),
        (
            Hamiltonian.ising,
            {"nqubits": 3, "zz_coefficient": [1.0, 2.0]},
            "zz_coefficient must hold one coefficient per term, got 2 for 3 terms.",
        ),
        (
            Hamiltonian.ising,
            {"nqubits": 3, "z_coefficient": [1.0, 2.0]},
            "z_coefficient must hold one coefficient per term, got 2 for 3 terms.",
        ),
        (
            Hamiltonian.ising_chain,
            {"nqubits": 4, "zz_coefficient": [1.0, 2.0, 3.0, 4.0]},
            "zz_coefficient must hold one coefficient per term, got 4 for 3 terms.",
        ),
        (
            # Closing the ring adds a bond, and so asks for one more coupling.
            Hamiltonian.ising_chain,
            {"nqubits": 4, "zz_coefficient": [1.0, 2.0, 3.0], "periodic": True},
            "zz_coefficient must hold one coefficient per term, got 3 for 4 terms.",
        ),
        (
            Hamiltonian.ising_grid,
            {"rows": 2, "columns": 2, "zz_coefficient": [1.0, 2.0]},
            "zz_coefficient must hold one coefficient per term, got 2 for 4 terms.",
        ),
        (
            Hamiltonian.ising_grid,
            {"rows": 2, "columns": 2, "z_coefficient": [1.0, 2.0]},
            "z_coefficient must hold one coefficient per term, got 2 for 4 terms.",
        ),
        (
            Hamiltonian.transverse_field_ising,
            {"nqubits": 3, "x_coefficient": [1.0, 2.0]},
            "x_coefficient must hold one coefficient per term, got 2 for 3 terms.",
        ),
        (
            Hamiltonian.transverse_field_ising,
            {"nqubits": 4, "zz_coefficient": [1.0, 2.0]},
            "zz_coefficient must hold one coefficient per term, got 2 for 6 terms.",
        ),
        (
            Hamiltonian.transverse_field_ising,
            {"nqubits": 3, "z_coefficient": [1.0, 2.0]},
            "z_coefficient must hold one coefficient per term, got 2 for 3 terms.",
        ),
        (
            Hamiltonian.heisenberg,
            {"nqubits": 4, "xx_coefficient": [1.0, 2.0]},
            "xx_coefficient must hold one coefficient per term, got 2 for 6 terms.",
        ),
        (
            Hamiltonian.heisenberg,
            {"nqubits": 4, "yy_coefficient": [1.0, 2.0]},
            "yy_coefficient must hold one coefficient per term, got 2 for 6 terms.",
        ),
        (
            Hamiltonian.heisenberg,
            {"nqubits": 4, "zz_coefficient": [1.0, 2.0]},
            "zz_coefficient must hold one coefficient per term, got 2 for 6 terms.",
        ),
        (
            Hamiltonian.heisenberg,
            {"nqubits": 3, "z_coefficient": [1.0, 2.0]},
            "z_coefficient must hold one coefficient per term, got 2 for 3 terms.",
        ),
        (
            Hamiltonian.ising,
            {"nqubits": 3, "zz_coefficient": []},
            "zz_coefficient must hold one coefficient per term, got 0 for 3 terms.",
        ),
    ],
)
def test_mismatched_coefficient_lists_are_rejected(constructor, kwargs: dict, message: str):
    with pytest.raises(ValueError, match=re.escape(message)):
        constructor(**kwargs)


def test_a_hamiltonian_with_per_term_coefficients_is_still_usable():
    H = Hamiltonian.ising_chain(nqubits=3, zz_coefficient=[-0.5, 1.5])

    assert H.to_matrix().shape == (8, 8)
    assert H.to_qtensor().is_hermitian()


def test_hamiltonian_draw(monkeypatch):
    calls = []

    class DummyRenderer:
        def __init__(self, *a, **kw):
            calls.append("init")

        def plot(self, *a, **kw):
            calls.append("plot")

        def save(self, *a, **kw):
            calls.append("save")

        def show(self):
            calls.append("show")

    monkeypatch.setattr(
        "qilisdk.utils.visualization.hamiltonian_renderers.MatplotlibHamiltonianRenderer", DummyRenderer
    )

    H = X(0) + Z(0) * Z(1)
    H.draw()
    assert calls == ["init", "plot", "show"]

    calls.clear()
    H.draw(filepath="dummy_path.png")
    assert calls == ["init", "plot", "save"]


def test_hamiltonian_plus_digital_gate_raises_helpful_error():
    """Adding a digital gate to a Hamiltonian points at the analog/digital import mixup."""
    hamiltonian = X(0)
    gate = digital_X(0)
    with pytest.raises(NotAHamiltonianError, match="did you mean to import X, Y, Z or I from qilisdk"):
        _ = hamiltonian + gate


def test_hamiltonian_minus_digital_gate_raises_helpful_error():
    """Subtracting a digital gate from a Hamiltonian gives the same guidance."""
    hamiltonian = X(0)
    gate = digital_X(0)
    with pytest.raises(NotAHamiltonianError, match="did you mean to import X, Y, Z or I from qilisdk"):
        _ = hamiltonian - gate


def test_pauli_operator_plus_digital_gate_raises_helpful_error():
    """Adding a digital gate to a bare Pauli operator gives the same guidance."""
    pauli = PauliX(0)
    gate = digital_X(0)
    with pytest.raises(NotAHamiltonianError, match="did you mean to import X, Y, Z or I from qilisdk"):
        _ = pauli + gate


@pytest.mark.parametrize("make_analog", [lambda: X(0), lambda: PauliX(0)], ids=["hamiltonian", "pauli"])
@pytest.mark.parametrize(
    "operation",
    [
        operator.mul,
        lambda a, b: operator.mul(b, a),
        operator.truediv,
        lambda a, b: operator.truediv(b, a),
        operator.imul,
        operator.itruediv,
    ],
    ids=["analog*gate", "gate*analog", "analog/gate", "gate/analog", "analog*=gate", "analog/=gate"],
)
def test_multiplying_or_dividing_analog_by_digital_gate_raises_helpful_error(make_analog, operation):
    """Multiplication and division with a digital gate, in either order, give the same guidance as addition."""
    analog = make_analog()
    gate = digital_X(0)
    with pytest.raises(NotAHamiltonianError, match="did you mean to import X, Y, Z or I from qilisdk"):
        operation(analog, gate)


# --- OTOC ---


def _otoc_states(nqubits):
    rng = np.random.default_rng(7)
    psi = rng.normal(size=(2**nqubits, 1)) + 1j * rng.normal(size=(2**nqubits, 1))
    psi /= np.linalg.norm(psi)
    return {"infinite_temperature": None, "ket": QTensor(psi), "density_matrix": QTensor(psi @ psi.conj().T)}


@pytest.mark.parametrize("state_kind", ["infinite_temperature", "ket", "density_matrix"])
def test_otoc_matches_explicit_time_evolution(state_kind):
    """The eigenbasis phase shortcut must agree with building U(t) = exp(-iHt) explicitly."""
    hamiltonian = Hamiltonian.transverse_field_ising(nqubits=3, z_coefficient=0.3)
    state = _otoc_states(3)[state_kind]
    times = np.array([0.0, 0.4, 1.3])

    curve = hamiltonian.otoc(Z(0), Z(2), times, state)

    expected = [(-1j * time * hamiltonian.to_qtensor()).expm().otoc(Z(0), Z(2), state) for time in times]
    assert np.allclose(curve, expected)


def test_otoc_scalar_time_returns_complex():
    hamiltonian = Hamiltonian.transverse_field_ising(nqubits=2)
    value = hamiltonian.otoc(Z(0), Z(1), 0.5)
    assert isinstance(value, complex)
    assert np.isclose(value, hamiltonian.otoc(Z(0), Z(1), [0.5])[0])


def test_otoc_preserves_time_array_shape():
    hamiltonian = Hamiltonian.transverse_field_ising(nqubits=2)
    assert hamiltonian.otoc(Z(0), Z(1), np.zeros((2, 3))).shape == (2, 3)


def test_otoc_starts_at_one_and_decays_for_scrambling_dynamics():
    hamiltonian = Hamiltonian.transverse_field_ising(nqubits=3)
    curve = hamiltonian.otoc(Z(0), Z(2), np.linspace(0, 2, 5))
    assert np.isclose(curve[0], 1.0)
    assert curve[-1].real < 0.99


def test_otoc_expands_to_qubits_outside_the_hamiltonian():
    """V on a qubit the Hamiltonian never touches commutes with W(t) forever."""
    hamiltonian = Hamiltonian.transverse_field_ising(nqubits=2)
    assert np.allclose(hamiltonian.otoc(Z(0), X(2), np.linspace(0, 3, 4)), 1.0)


def test_otoc_rejects_non_hermitian_hamiltonian():
    hamiltonian = 1j * Z(0) + X(0)
    w, v = Z(0), X(0)
    with pytest.raises(ValueError, match="requires a Hermitian Hamiltonian"):
        hamiltonian.otoc(w, v, 1.0)


def test_otoc_single_qubit_rabi_matches_closed_form():
    """Under H = X, Z(t) = cos(2t) Z + sin(2t) Y, so the infinite-temperature OTOC with V = Z is cos(4t)."""
    times = np.linspace(0, 3, 13)
    curve = X(0).otoc(Z(0), Z(0), times)
    assert np.allclose(curve, np.cos(4 * times))


def test_otoc_is_constant_when_w_commutes_with_the_hamiltonian():
    """A classical Ising Hamiltonian commutes with Z(0), so W(t) = Z(0) always anticommutes with V = X(0)."""
    hamiltonian = Z(0) * Z(1) + 0.7 * Z(1) * Z(2)
    curve = hamiltonian.otoc(Z(0), X(0), np.linspace(0, 4, 9))
    assert np.allclose(curve, -1.0)


def test_otoc_accepts_non_hermitian_qtensor_operators():
    """Random non-Hermitian operators make sure every dagger in the eigenbasis shortcut is in the right place."""
    rng = np.random.default_rng(11)
    nqubits = 2
    dim = 2**nqubits
    w = QTensor(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    v = QTensor(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    hamiltonian = Hamiltonian.transverse_field_ising(nqubits=nqubits, z_coefficient=0.6)
    state = _otoc_states(nqubits)["density_matrix"]
    times = np.array([0.0, 0.8, 2.1])

    curve = hamiltonian.otoc(w, v, times, state)

    expected = [(-1j * time * hamiltonian.to_qtensor()).expm().otoc(w, v, state) for time in times]
    assert np.allclose(curve, expected)


def test_otoc_identity_probe_gives_one_at_infinite_temperature():
    """With V = I the correlator is tr(W(t)† W(t)) / 2^n = 1 for any unitary W."""
    hamiltonian = Hamiltonian.transverse_field_ising(nqubits=3)
    curve = hamiltonian.otoc(X(1), I(2), np.linspace(0, 2, 5))
    assert np.allclose(curve, 1.0)


def test_otoc_rejects_qtensor_operator_smaller_than_the_state():
    """A larger state widens the evolution, so a fixed-size QTensor operator no longer fits."""
    hamiltonian = Hamiltonian.transverse_field_ising(nqubits=2)
    wrong_state = QTensor.ket(0, 0, 0)
    w, v = Z(0).to_qtensor(2), Z(1)
    with pytest.raises(ValueError, match="w must be a 8x8 operator on 3 qubits"):
        hamiltonian.otoc(w, v, 1.0, wrong_state)


def test_otoc_rejects_qtensor_operator_on_wrong_number_of_qubits():
    hamiltonian = Hamiltonian.transverse_field_ising(nqubits=3)
    too_small = Z(0).to_qtensor(2)
    w = Z(0)
    with pytest.raises(ValueError, match="v must be a 8x8 operator on 3 qubits"):
        hamiltonian.otoc(w, too_small, 1.0)
