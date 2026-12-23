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


import itertools

import numpy as np
import pytest
from scipy.linalg import expm, logm, sqrtm
from scipy.sparse import coo_matrix, csc_array, issparse
from scipy.sparse.linalg import norm as scipy_norm

from qilisdk.analog import X, Z
from qilisdk.core.qtensor import (
    InitialState,
    QTensor,
    basis_state,
    bra,
    expect_val,
    ghz,
    identity,
    ket,
    reset_qubits,
    tensor_prod,
    zero,
)

# --- Constructor Tests ---


def test_constructor_valid_ndarray():
    """QTensor should accept a valid NumPy array and convert it to sparse."""
    arr = np.array([[1, 0], [0, 1]])
    qobj = QTensor(arr)
    assert issparse(qobj.data)


@pytest.mark.parametrize("source", ["ndarray", "list", "scipy"])
def test_constructor_preserves_non_finite_values(source):
    """Regression (SDK-359): the sparse-construction paths threshold on ``abs(val) > atol``,
    and ``abs(nan) > atol`` is False — so NaN/Inf entries used to be silently dropped, turning a
    diverged (NaN) state into a valid-looking all-zero matrix. Non-finite values must survive
    construction from every supported input type, in both the dense and scipy-sparse views."""
    arr = np.array([[np.nan, 0.0], [0.0, np.inf]], dtype=complex)
    if source == "ndarray":
        qobj = QTensor(arr)
    elif source == "list":
        qobj = QTensor([[complex(np.nan), 0.0], [0.0, complex(np.inf)]])
    else:  # scipy sparse
        qobj = QTensor(coo_matrix(arr))

    dense = np.asarray(qobj.dense())
    assert np.isnan(dense[0, 0])
    assert np.isinf(dense[1, 1])

    # The scipy-sparse view (``.data``) must not hide the non-finite entries either.
    data_dense = np.asarray(qobj.data.todense())
    assert np.isnan(data_dense[0, 0])
    assert np.isinf(data_dense[1, 1])


def test_from_numpy_coerces_mismatched_dtype_and_strides():
    """QSDK-04: ``from_numpy`` must coerce a non-complex128 or non-contiguous
    input to a contiguous complex128 buffer instead of reinterpreting the raw
    bytes (which strides 16 B/element over a smaller/mismatched allocation and
    reads out of bounds). Exercised via the uncoerced ``QTensorCpp`` path."""
    from qtensor_module import QTensorCpp  # ruff: ignore[import-outside-top-level]

    expected = np.eye(4)
    for dtype in (np.complex64, np.float64, np.float32, np.complex128):
        result = np.asarray(QTensorCpp(np.eye(4, dtype=dtype)).as_numpy())
        assert np.allclose(result, expected), f"dtype {np.dtype(dtype).name} mismatched"

    # Non-contiguous complex128 view: strides must be honoured, not ignored.
    base = np.arange(64, dtype=np.complex128).reshape(8, 8)
    view = base[::2, ::2]
    assert not view.flags["C_CONTIGUOUS"]
    result = np.asarray(QTensorCpp(view).as_numpy())
    assert np.allclose(result, np.ascontiguousarray(view))


def test_from_numpy_raises_when_array_is_not_convertible_to_complex128():
    from qtensor_module import QTensorCpp  # ruff: ignore[import-outside-top-level]

    bad = np.array([["not-a-number"]], dtype=object)
    with pytest.raises(ValueError, match=r"Input array must be convertible to a 2D complex128 array\."):
        QTensorCpp(bad)


def test_constructor_valid_sparse():
    """QTensor should accept a valid SciPy sparse matrix."""
    sparse_mat = csc_array([[1, 0], [0, 1]])
    qobj = QTensor(sparse_mat)
    # .data always exposes the contents as CSR, regardless of the internal storage backend.
    assert qobj.data.format == "csr"


@pytest.mark.parametrize("invalid_input", [1, "string", [1, 2, 3]])
def test_constructor_invalid_input(invalid_input):
    """QTensor should raise ValueError for inputs that are not arrays or sparse matrices."""
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        QTensor(invalid_input)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 3),  # Row vector with 3 columns (3 is odd and !=1)
        (3, 1),  # Column vector with 3 rows (3 is odd and !=1)
        (3, 3),  # Square matrix of odd size > 1
        (2, 3),  # Non-square matrix (neither row nor column vector)
        (3, 2),  # Non-square matrix (neither row nor column vector)
    ],
)
def test_constructor_invalid_shape(shape):
    """QTensor should raise ValueError for arrays with invalid shapes."""
    arr = np.zeros(shape)
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        QTensor(arr)


# --- Property Tests ---


@pytest.mark.parametrize(
    ("array", "expected_nqubits"),
    [
        (np.eye(1), 0),  # 1x1 matrix -> scalar (log2(1)==0)
        (np.eye(2), 1),  # 2x2 matrix -> 1 qubit
        (np.eye(4), 2),  # 4x4 matrix -> 2 qubits
        (np.array([[1, 0]]), 1),  # Row vector: (1,2) -> 1 qubit
        (np.array([[1], [0]]), 1),  # Column vector: (2,1) -> 1 qubit
    ],
)
def test_nqubits(array, expected_nqubits):
    """Test the nqubits property for various valid input shapes."""
    qobj = QTensor(array)
    assert qobj.nqubits == expected_nqubits


def test_dense_method():
    """The dense method should return a NumPy array equivalent to the original data."""
    arr = np.array([[1, 2], [3, 4]])
    qobj = QTensor(arr)
    np.testing.assert_array_equal(qobj.dense(), arr)


# --- Method Tests ---


def test_dag():
    """Test that the dagger (adjoint) method returns the conjugate transpose."""
    arr = np.array([[1 + 2j, 2], [3, 4 + 5j]])
    qobj = QTensor(arr)
    dagger_qobj = qobj.adjoint()
    np.testing.assert_array_equal(dagger_qobj.dense(), arr.conj().T)


def test_ptrace_valid():
    """Test partial trace on a valid 4-qubit density matrices."""
    qket = ket(0, 1, 1, 0)
    rho = qket.to_density_matrix()

    # Different combinations of partial traces.
    reduced_single_qubit_ground = rho.ptrace(keep=[0])
    reduced_single_qubit_excited = rho.ptrace(keep=[1])
    reduced_double_qubit_2 = rho.ptrace(keep=[2, 3])
    reduced_double_qubit_3 = rho.ptrace(keep=[3, 2])

    reduced_ket_qubit_1 = qket.ptrace(keep=[1])
    reduced_ket_qubit_0 = qket.ptrace(keep=[0])

    qket = ket(0, 1, 0, *[0 for _ in range(5)])
    reduced_ket_qubit_1_big = qket.ptrace(keep=[1])
    reduced_ket_qubit_0_big = qket.ptrace(keep=[0])

    qket = bra(0, 1, 0, *[0 for _ in range(5)])
    reduced_ket_qubit_1_big_bra = qket.ptrace(keep=[1])
    reduced_ket_qubit_0_big_bra = qket.ptrace(keep=[0])

    # Expected reduced density matrices:
    expected_single_qubit_ground = ket(0).to_density_matrix()
    expected_single_qubit_excited = ket(1).to_density_matrix()
    expected_double_qubit = ket(1, 0).to_density_matrix()

    # Checks:
    np.testing.assert_allclose(reduced_single_qubit_ground.dense(), expected_single_qubit_ground.dense(), atol=1e-8)
    np.testing.assert_allclose(reduced_single_qubit_excited.dense(), expected_single_qubit_excited.dense(), atol=1e-8)
    np.testing.assert_allclose(reduced_double_qubit_2.dense(), expected_double_qubit.dense(), atol=1e-8)
    np.testing.assert_allclose(reduced_double_qubit_3.dense(), expected_double_qubit.dense(), atol=1e-8)
    np.testing.assert_allclose(reduced_ket_qubit_1.dense(), expected_single_qubit_excited.dense(), atol=1e-8)
    np.testing.assert_allclose(reduced_ket_qubit_0.dense(), expected_single_qubit_ground.dense(), atol=1e-8)
    np.testing.assert_allclose(reduced_ket_qubit_1_big.dense(), expected_single_qubit_excited.dense(), atol=1e-8)
    np.testing.assert_allclose(reduced_ket_qubit_0_big.dense(), expected_single_qubit_ground.dense(), atol=1e-8)
    np.testing.assert_allclose(reduced_ket_qubit_1_big_bra.dense(), expected_single_qubit_excited.dense(), atol=1e-8)
    np.testing.assert_allclose(reduced_ket_qubit_0_big_bra.dense(), expected_single_qubit_ground.dense(), atol=1e-8)


def test_ptrace_valid_keep_with_automatic_dims_and_density_matrix():
    qket = ket(0, 0, 1, 0)
    reduced_single_qubit = qket.ptrace(keep=[2, 3])
    expected_single_qubit = ket(1, 0).to_density_matrix()
    np.testing.assert_allclose(reduced_single_qubit.dense(), expected_single_qubit.dense(), atol=1e-8)


def test_ptrace_works_for_operators_which_are_not_density_matrices():
    # Build a “diagonal” density matrix whose diagonal entries are 0…7. That way each composite basis |i0,i1,i2⟩ ↦
    # flat index i = 4*i0 + 2*i1 + i2 carries a unique number. And the trace != 1, so not a density operator
    dims = [2, 2, 2]
    full_dim = np.prod(dims)
    rho = np.diag(np.arange(full_dim, dtype=float))
    q_obj = QTensor(rho)

    # Pick an out of order keep list:
    keep = [0, 2]  # subspace 2 *then* subspace 0
    expected_result = np.array([[2, 0, 0, 0], [0, 4, 0, 0], [0, 0, 10, 0], [0, 0, 0, 12]])
    np.testing.assert_allclose(q_obj.ptrace(keep).dense(), expected_result, atol=1e-8)


def test_ptrace_invalid_keep():
    """Partial trace should raise ValueError if keep indices are out of bounds."""
    arr = np.eye(2)
    qobj = QTensor(arr)
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        qobj.ptrace(keep=[1])
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        qobj.ptrace(keep=[2])  # out of bounds index
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        qobj.ptrace(keep=[0, 1])  # too many indices


# --- Arithmetic Operator Tests ---


@pytest.mark.parametrize("other", [0, 0 + 0j])
def test_add_scalar_zero(other):
    """Adding zero (of complex/int type) should return the same QTensor."""
    arr = np.array([[1, 0], [0, 1]])
    qobj = QTensor(arr)
    result = qobj + other
    np.testing.assert_array_equal(result.dense(), qobj.dense())


def test_add_QTensor():
    """Test addition between two QTensors."""
    arr = np.array([[1, 0], [0, 1]])
    q1 = QTensor(arr)
    q2 = QTensor(arr)
    result = q1 + q2
    np.testing.assert_array_equal(result.dense(), arr + arr)
    result2 = q1.__radd__(q2)  # ruff: ignore[unnecessary-dunder-call]
    np.testing.assert_array_equal(result2.dense(), arr + arr)


def test_add_invalid_type():
    """Adding an unsupported type should raise a TypeError."""
    arr = np.array([[1, 0], [0, 1]])
    qobj = QTensor(arr)
    with pytest.raises(TypeError):
        _ = qobj + "invalid"


def test_sub_QTensor():
    """Test subtraction between two QTensors."""
    arr1 = np.array([[2, 0], [0, 2]])
    arr2 = np.eye(2)
    q1 = QTensor(arr1)
    q2 = QTensor(arr2)
    result = q1 - q2
    np.testing.assert_array_equal(result.dense(), arr1 - arr2)


def test_sub_invalid_type():
    """Subtracting an unsupported type should raise a TypeError."""
    arr = np.array([[1, 0], [0, 1]])
    qobj = QTensor(arr)
    with pytest.raises(TypeError):
        _ = qobj - 1


@pytest.mark.parametrize("scalar", [2, 2.5, 1 + 1j])
def test_mul_scalar(scalar):
    """Test multiplication with scalars."""
    arr = np.array([[1, 0], [0, 1]])
    qobj = QTensor(arr)
    result = qobj * scalar
    np.testing.assert_array_equal(result.dense(), arr * scalar)


def test_mul_QTensor():
    """Test multiplication between two QTensors (elementwise multiplication)."""
    arr1 = np.array([[2, 0], [0, 2]])
    arr2 = np.eye(2)
    q1 = QTensor(arr1)
    q2 = QTensor(arr2)
    result = q1 * q2
    np.testing.assert_array_equal(result.dense(), arr1 * arr2)


def test_mul_invalid_type():
    """Multiplication with an unsupported type should raise a TypeError."""
    arr = np.array([[1, 0], [0, 1]])
    qobj = QTensor(arr)
    with pytest.raises(TypeError):
        _ = qobj * "invalid"


def test_rmul():
    """Test right multiplication (scalar * QTensor)."""
    arr = np.array([[1, 0], [0, 1]])
    qobj = QTensor(arr)
    result = 3 * qobj
    np.testing.assert_array_equal(result.dense(), arr * 3)


def test_matmul():
    """Test matrix multiplication using the @ operator between QTensors."""
    arr = np.array([[1, 2], [3, 4]])
    q1 = QTensor(arr)
    q2 = QTensor(np.eye(2))
    result = q1 @ q2
    np.testing.assert_array_equal(result.dense(), arr @ np.eye(2))


def test_matmul_invalid_type():
    """Matrix multiplication with an unsupported type should raise a TypeError."""
    arr = np.array([[1, 2], [3, 4]])
    qobj = QTensor(arr)
    with pytest.raises(TypeError):
        _ = qobj @ 3


# --- Norm and Unit Tests ---


def test_norm_scalar():
    """For a scalar QTensor, norm should return the single element."""
    qobj = QTensor(np.array([[5]]))
    assert qobj.norm() == 5


def test_norm_density_matrix():
    """Test norm calculation on a density matrix.

    When order is 'tr', the norm should be the trace.
    """
    qdm = ket(0).to_density_matrix()  # density matrix for |0>
    assert np.isclose(qdm.norm(order="tr"), 1)
    # Also test norm with an integer order via scipy_norm.
    expected_norm = scipy_norm(qdm.data, ord=1)
    assert np.isclose(qdm.norm(order=1), expected_norm)

    s = ket(0) + ket(1)
    qdm = s @ s.adjoint()

    assert np.isclose(qdm.norm("tr"), 2)


def test_norm_ket():
    """Test norm for a ket state (should be 1 for a basis vector)."""
    qket = ket(1)
    assert np.isclose(qket.norm(), 1)


def test_unit_normalizes():
    """Test that unit() correctly normalizes a non-unit vector."""
    qket = ket(1)
    non_normalized = 3 * qket
    normalized = non_normalized.unit()
    assert np.isclose(normalized.norm(), 1)


def test_unit_zero_norm():
    """Normalization of a zero-norm QTensor should raise a ValueError."""
    zero_vector = np.zeros((2, 1))
    qobj = QTensor(zero_vector)
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        qobj.unit()


# --- Exponential and Type Checks ---


def test_expm():
    """Test the matrix exponential of a simple diagonal matrix."""
    arr = np.array([[0, 0], [0, np.log(2)]])
    qobj = QTensor(arr)
    result = qobj.expm()
    expected = np.array([[1, 0], [0, 2]])
    np.testing.assert_allclose(result.dense(), expected, atol=1e-8)


def test_is_ket():
    """Test is_ket: should be True for a valid ket state and False for a density matrix."""
    qket = ket(0)
    assert qket.is_ket()
    qdm = ket(0).to_density_matrix()
    assert not qdm.is_ket()


def test_is_bra():
    """Test is_bra: should be True for a valid bra state and False for a density matrix."""
    qbra = bra(0)
    assert qbra.is_bra()
    qdm = ket(0).to_density_matrix()
    assert not qdm.is_bra()


def test_is_scalar():
    """Test is_scalar for scalar vs non-scalar QTensors."""
    qscalar = QTensor(np.array([[42]]))
    assert qscalar.is_scalar()
    qket_obj = ket(0)
    assert not qket_obj.is_scalar()


def test_is_dm():
    """Test is_dm: density matrices (from ket) should pass, while non-dm matrices should not."""
    qdm = ket(0).to_density_matrix()
    assert qdm.is_density_matrix()
    non_dm = QTensor(np.array([[1, 2], [3, 4]]))
    assert not non_dm.is_density_matrix()


def test_is_herm():
    """Test is_herm for Hermitian and non-Hermitian matrices."""
    herm_matrix = np.array([[1, 2 + 1j], [2 - 1j, 3]])
    qherm = QTensor(herm_matrix)
    assert qherm.is_hermitian()
    non_herm = np.array([[1, 2], [3, 4]])
    qnonherm = QTensor(non_herm)
    assert not qnonherm.is_hermitian()


def test_to_dm_from_dm():
    """to_dm() called on a density matrix should return a valid density matrix."""
    qdm = ket(0).to_density_matrix()
    dm2 = qdm.to_density_matrix()
    np.testing.assert_allclose(dm2.dense(), qdm.dense(), atol=1e-8)


def test_to_dm_from_ket():
    """to_dm() should convert a ket state to a density matrix with trace 1."""
    qket_obj = ket(0)
    qdm = qket_obj.to_density_matrix()
    assert np.isclose(qdm.data.trace(), 1)


def test_to_dm_from_scalar():
    """Attempting to call to_dm() on a scalar should raise a ValueError."""
    qscalar = QTensor(np.array([[1]]))
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        qscalar.to_density_matrix()


def test_repair_density_matrix_from_ket():
    qket_obj = ket(0)
    repaired = qket_obj.to_density_matrix()
    expected = ket(0).to_density_matrix()
    np.testing.assert_allclose(repaired.dense(), expected.dense(), atol=1e-8)
    assert repaired.is_density_matrix()


def test_repair_density_matrix_operator():
    qobj = QTensor(np.array([[2.0, 0.0], [0.0, 0.0]], dtype=np.complex128))
    repaired = qobj.to_density_matrix(0.5)
    expected = ket(0).to_density_matrix()
    np.testing.assert_allclose(repaired.dense(), expected.dense(), atol=1e-8)
    assert repaired.is_density_matrix()


def test_repair_density_matrix_large_correction_raises():
    qobj = QTensor(np.array([[2.0, 0.0], [0.0, 0.0]], dtype=np.complex128))
    with pytest.raises(ValueError, match="large correction"):
        qobj.to_density_matrix(max_relative_correction=0.1)


def test_repair_density_matrix_invalid_threshold_raises():
    qobj = QTensor(np.array([[2.0, 0.0], [0.0, 0.0]], dtype=np.complex128))
    with pytest.raises(ValueError, match="large correction"):
        qobj.to_density_matrix(max_relative_correction=0.1)


# --- Helper Function Tests ---


def test_basis():
    """Test that the basis function returns a vector with a 1 in the correct position."""
    N = 4
    n = 2
    qbasis = basis_state(n, N)
    assert qbasis.shape == (N, 1)
    dense = qbasis.dense().flatten()
    expected = np.zeros(N)
    expected[n] = 1
    np.testing.assert_array_equal(dense, expected)

    with pytest.raises(ValueError, match="must be in"):
        basis_state(5, 4)  # n >= N should raise error


@pytest.mark.parametrize("state", [(0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1)])
def test_ket_valid(state):
    """Test that ket returns a valid quantum state for valid bit strings."""
    qket_obj = ket(*state)
    expected_dim = 2 ** len(state)
    assert qket_obj.shape == (expected_dim, 1)


@pytest.mark.parametrize("state", [(), (2,), (-1,), (0, 2), (1, 3)])
def test_ket_invalid(state):
    """ket should raise ValueError if any qubit state is not 0 or 1."""
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        ket(*state)


@pytest.mark.parametrize("state", [(0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1)])
def test_bra_valid(state):
    """Test that bra returns a valid bra state for valid bit strings."""
    qbra_obj = bra(*state)
    expected_dim = 2 ** len(state)
    assert qbra_obj.shape == (1, expected_dim)


@pytest.mark.parametrize("state", [(2,), (-1,), (0, 2), (1, 3)])
def test_bra_invalid(state):
    """bra should raise ValueError if any qubit state is not 0 or 1."""
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        bra(*state)


def test_tensor():
    """Test the tensor product function on a list of QTensors."""
    q1 = ket(0)
    q2 = ket(1)
    qt = tensor_prod([q1, q2])
    np.testing.assert_array_equal(qt.dense().shape, (4, 1))


def test_bad_tensor_prod():
    with pytest.raises(ValueError, match="at least one"):
        tensor_prod([])


def test_expect_density():
    """Test the expectation value for a density matrix using the identity operator."""
    qdm = ket(0).to_density_matrix()
    identity = QTensor(np.eye(2))
    exp_val = expect_val(identity, qdm)
    # For a valid density matrix, trace(identity * rho) should be 1.
    assert np.isclose(exp_val, 1)


def test_expect_ket():
    """Test the expectation value for a ket state using the identity operator."""
    qket_obj = ket(0)
    identity = QTensor(np.eye(2))
    exp_val = expect_val(identity, qket_obj)
    # For a normalized ket, ⟨ψ|I|ψ⟩ should equal 1.
    assert np.isclose(exp_val, 1)


def test_expect_bra():
    """Test the expectation value for a bra state using the identity operator."""
    qbra_obj = bra(0)
    identity = QTensor(np.eye(2))
    exp_val = expect_val(identity, qbra_obj)
    # For a normalized bra, ⟨ψ|I|ψ⟩ should equal 1.
    assert np.isclose(exp_val, 1)


def test_expect_hamiltonian_sampled():
    """Test that sampling a Hamiltonian observable converges towards the exact expectation value."""
    state = QTensor.uniform(2)
    observable = 0.5 * X(0) + 2 * Z(1) + 3

    # X(0) has no variance on the uniform state, so any number of shots gives the exact value
    assert np.isclose(state.expectation_value(X(0), nshots=10), 1)

    # Z(1) is maximally uncertain on the uniform state, so the estimates fluctuate around zero
    samples = [state.expectation_value(Z(1), nshots=1).real for _ in range(100)]
    assert set(samples) == {-1.0, 1.0}

    # More shots reduce the shot noise, the standard error scales as 1 / sqrt(nshots)
    estimates = [state.expectation_value(observable, nshots=10000).real for _ in range(10)]
    assert np.allclose(estimates, 3.5, atol=0.2)
    assert not np.allclose(estimates, 3.5, atol=1e-10)


def test_expect_qtensor_sampled():
    """Test that sampling a QTensor observable does not require a precomputed eigendecomposition."""
    observable = (0.7 * Z(0) + 2 * X(1) + 1.5).to_qtensor(2)
    state = QTensor.uniform(2)

    exact = state.expectation_value(observable)
    estimates = [state.expectation_value(observable, nshots=100000).real for _ in range(5)]
    assert np.allclose(estimates, exact.real, atol=0.05)
    assert not np.allclose(estimates, exact.real, atol=1e-10)

    # The eigendecomposition is cached on the observable, not on the state
    assert len(observable.eigenvalues) == 4


def test_expect_sampled_seed():
    """Test that a fixed seed makes sampled expectation values reproducible."""
    state = QTensor.uniform(2)
    for observable in [Z(0) + X(1) * Z(0), (Z(0) + 0.5 * Z(1)).to_qtensor(2)]:
        first = state.expectation_value(observable, nshots=100, seed=42)
        second = state.expectation_value(observable, nshots=100, seed=42)
        other = [state.expectation_value(observable, nshots=100, seed=seed) for seed in range(10)]
        unseeded = [state.expectation_value(observable, nshots=100) for _ in range(10)]
        assert first == second
        assert len(set(other)) > 1
        assert len(set(unseeded)) > 1

        # Seeds outside the 32-bit range are reduced into it rather than rejected
        assert state.expectation_value(observable, nshots=100, seed=2**32 + 42) == first
        negative = state.expectation_value(observable, nshots=100, seed=-1)
        assert negative == state.expectation_value(observable, nshots=100, seed=2**32 - 1)


def test_expect_hamiltonian_sampled_shapes():
    """Test that sampling a Hamiltonian observable works for kets, bras and density matrices."""
    for state in [ket(0, 1), bra(0, 1), ket(0, 1).to_density_matrix()]:
        assert np.isclose(state.expectation_value(Z(0), nshots=100), 1)
        assert np.isclose(state.expectation_value(Z(1), nshots=100), -1)


def test_to_density_matrix():
    s = ket(0) + ket(1)
    qdm = s @ s.adjoint()

    with pytest.raises(
        ValueError,
        match=r"Repairing the density matrix required a large correction",
    ):
        qdm.to_density_matrix()

    s = ket(0)
    qdm = s.to_density_matrix()
    np.testing.assert_allclose(qdm.dense(), np.array([[1, 0], [0, 0]]), atol=1e-8)

    s = bra(0)
    qdm = s.to_density_matrix()
    np.testing.assert_allclose(qdm.dense(), np.array([[1, 0], [0, 0]]), atol=1e-8)


def test_3d_init():
    """QTensor should raise ValueError for 3D arrays."""
    arr = np.zeros((2, 2, 2))
    with pytest.raises(ValueError, match="Input array must be 2D"):
        QTensor(arr)


def test_bad_partial_trace():
    """Partial trace should raise ValueError for invalid keep indices."""

    qket = ket(0, 1)
    rho = qket.to_density_matrix()

    with pytest.raises(ValueError, match="Duplicate indices in keep"):
        rho.ptrace(keep=[0, 0])

    nothing = rho.ptrace(keep=[])
    assert nothing.shape == (1, 1)

    everything = rho.ptrace(keep=[0, 1])
    np.testing.assert_allclose(everything.dense(), rho.dense(), atol=1e-8)


def test_reset_qubits_resets_each_requested_qubit():
    state = ket(1, 1).to_density_matrix()
    reset_state = reset_qubits(state, [1, 0])
    expected = ket(0, 0).to_density_matrix()
    np.testing.assert_allclose(reset_state.dense(), expected.dense(), atol=1e-8)


def test_reset_qubits_preserves_rest_qubits_coherence_and_order():
    state = (ket(0, 1, 0) + ket(1, 1, 1)) * (1 / np.sqrt(2))
    state = state.to_density_matrix()

    reset_state = reset_qubits(state, [1])
    expected = ((ket(0, 0, 0) + ket(1, 0, 1)) * (1 / np.sqrt(2))).to_density_matrix()

    np.testing.assert_allclose(reset_state.dense(), expected.dense(), atol=1e-8)


@pytest.mark.parametrize("nqubits", [3, 4])
def test_reset_qubits_clears_only_the_requested_bits(nqubits: int):
    for to_reset in [{0}, {nqubits - 1}, {0, 1}, {1, nqubits - 1}]:
        mask = sum(1 << (nqubits - 1 - q) for q in to_reset)
        for basis in range(2**nqubits):
            bits = [(basis >> (nqubits - 1 - q)) & 1 for q in range(nqubits)]
            reset_state = reset_qubits(ket(*bits).to_density_matrix(), sorted(to_reset))
            expected = np.zeros((2**nqubits, 2**nqubits))
            expected[basis & ~mask, basis & ~mask] = 1
            np.testing.assert_allclose(reset_state.dense(), expected, atol=1e-8)


def test_reset_qubits_preserves_coherence_of_outer_qubits():
    state = ((ket(1, 1, 0) + ket(1, 0, 1)) * (1 / np.sqrt(2))).to_density_matrix()
    reset_state = reset_qubits(state, [0])
    expected = ((ket(0, 1, 0) + ket(0, 0, 1)) * (1 / np.sqrt(2))).to_density_matrix()
    np.testing.assert_allclose(reset_state.dense(), expected.dense(), atol=1e-8)


def test_reset_qubits_invalid_indices_raise():
    state = ket(1, 0).to_density_matrix()
    with pytest.raises(ValueError, match="Invalid qubit indices"):
        reset_qubits(state, [2])
    with pytest.raises(ValueError, match="Invalid qubit indices"):
        reset_qubits(state, [-1])


def test_reset_qubits_requires_density_matrix():
    with pytest.raises(ValueError, match="requires a density matrix"):
        reset_qubits(ket(0), [0])


def _permute_reference(matrix: np.ndarray, order: list[int]) -> np.ndarray:
    n = len(order)
    tensor = matrix.reshape([2] * (2 * n))
    return tensor.transpose(order + [n + q for q in order]).reshape(matrix.shape)


def _random_operator(nqubits: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dim = 2**nqubits
    return rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_permute_operator_matches_reference(order):
    matrix = _random_operator(3, seed=7)
    permuted = QTensor(matrix).permute(list(order))
    np.testing.assert_allclose(permuted.dense(), _permute_reference(matrix, list(order)), atol=1e-12)


def test_permute_ket_and_bra():
    np.testing.assert_allclose(ket(0, 1, 1).permute([2, 0, 1]).dense(), ket(1, 0, 1).dense())
    np.testing.assert_allclose(bra(0, 0, 1).permute([2, 1, 0]).dense(), bra(1, 0, 0).dense())


def test_permute_identity_order_is_noop():
    matrix = _random_operator(2, seed=3)
    np.testing.assert_allclose(QTensor(matrix).permute([0, 1]).dense(), matrix)


@pytest.mark.parametrize("order", [[0], [0, 0], [0, 2], [-1, 0], [0, 1, 2]])
def test_permute_invalid_order_raises(order):
    state = ket(0, 1)
    with pytest.raises(ValueError, match="Permutation must contain"):
        state.permute(order)


def test_permute_non_integer_order_raises():
    state = ket(0, 1)
    with pytest.raises(ValueError, match="iterable of integers"):
        state.permute(["a", 0])


def test_tensor_product_with_qubits_places_factors():
    a = _random_operator(1, seed=1)
    b = _random_operator(2, seed=2)
    result = QTensor.tensor_product([QTensor(a), QTensor(b)], qubits=[[1], [0, 2]])
    expected = _permute_reference(np.kron(a, b), [1, 0, 2])
    np.testing.assert_allclose(result.dense(), expected, atol=1e-12)


def test_tensor_product_with_qubits_replaces_traced_out_qubit():
    rho = QTensor(_random_operator(3, seed=5))
    varrho = QTensor(np.array([[0.6, 0.1], [0.1, 0.4]]))
    result = QTensor.tensor_product([varrho, rho.partial_trace({0, 2})], qubits=[[1], [0, 2]])
    swap = QTensor(np.kron(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]), np.eye(2)))
    expected = swap @ tensor_prod([varrho, rho.partial_trace({0, 2})]) @ swap
    np.testing.assert_allclose(result.dense(), expected.dense(), atol=1e-12)


def test_tensor_product_with_qubits_kets():
    result = tensor_prod([ket(1), ket(0, 1)], qubits=[[2], [1, 0]])
    np.testing.assert_allclose(result.dense(), ket(1, 0, 1).dense())


def test_tensor_product_with_qubits_non_involutive_placement():
    result = tensor_prod([ket(1), ket(0, 0)], qubits=[[1], [2, 0]])
    np.testing.assert_allclose(result.dense(), ket(0, 1, 0).dense())


def test_permute_accepts_numpy_integers():
    np.testing.assert_allclose(ket(0, 1).permute(np.array([1, 0])).dense(), ket(1, 0).dense())
    np.testing.assert_allclose(ket(0, 1).permute([np.int64(1), np.int64(0)]).dense(), ket(1, 0).dense())


@pytest.mark.parametrize("order", [[True, False], [2**40, 0], [2**100, 0]])
def test_permute_bool_or_out_of_range_order_raises(order):
    state = ket(0, 1)
    with pytest.raises(ValueError, match=r"iterable of integers|Permutation must contain"):
        state.permute(order)


def test_tensor_product_with_qubits_in_order_matches_default():
    factors = [ket(1), ket(0), ket(1)]
    result = QTensor.tensor_product(factors, qubits=[[0], [1], [2]])
    np.testing.assert_allclose(result.dense(), QTensor.tensor_product(factors).dense())


@pytest.mark.parametrize(
    ("qubits", "match"),
    [
        ([[0]], "Expected 2 lists of qubits"),
        ([[0, 1], [2]], "cannot be placed on 2 qubits"),
        ([[0], [0, 1]], "exactly once"),
        ([[3], [0, 1]], "exactly once"),
    ],
)
def test_tensor_product_with_invalid_qubits_raises(qubits, match):
    factors = [ket(0), ket(0, 1)]
    with pytest.raises(ValueError, match=match):
        QTensor.tensor_product(factors, qubits=qubits)


def test_non_hermitian_trace_norm():
    arr = np.array([[0, 1], [0, 0]])
    qobj = QTensor(arr)
    norm = qobj.norm(order="tr")
    assert np.isclose(norm, 1.0)


def test_trace_norm_ket_bra():
    v_ket = ket(0)
    v_bra = bra(0)
    assert np.isclose(v_ket.norm(order="tr"), 1.0)
    assert np.isclose(v_bra.norm(order="tr"), 1.0)


def test_non_hermitian_is_dm():
    arr = np.array([[0, 1], [0, 1]])
    qobj = QTensor(arr)
    assert not qobj.is_density_matrix()
    assert not qobj.is_hermitian()


def test_arithmetic():
    a = QTensor(np.array([[1, 0], [0, 1]]))
    with pytest.raises(TypeError, match="unsupported operand"):
        _ = a + 3.0


def test_qtensor_output():
    arr = np.array([[1, 0], [0, 1]])
    qobj = QTensor(arr)
    output = repr(qobj)
    assert "QTensor" in output
    assert "shape=2x2" in output
    assert "nnz=2" in output


def test_qtensor_equality():
    arr1 = np.array([[1, 0], [0, 1]])
    arr2 = np.array([[1, 0], [0, 1]])
    arr3 = np.array([[0, 1], [1, 0]])

    q1 = QTensor(arr1)
    q2 = QTensor(arr2)
    q3 = QTensor(arr3)

    assert q1 == q2
    assert q1 != q3


def test_qtensor_hash():
    arr1 = np.array([[1, 0], [0, 1]])
    arr2 = np.array([[1, 0], [0, 1]])
    arr3 = np.array([[0, 1], [1, 0]])

    q1 = QTensor(arr1)
    q2 = QTensor(arr2)
    q3 = QTensor(arr3)

    assert hash(q1) == hash(q2)
    assert hash(q1) != hash(q3)


def test_qtensor_hash_stable_across_calls():
    q = QTensor(np.array([[1, 0], [0, 1]]))
    first = hash(q)
    second = hash(q)
    third = hash(q)

    assert first == second == third


def test_qtensor_hash_independent_of_sparse_input_order():
    rows_a = np.array([1, 0, 1])
    cols_a = np.array([0, 1, 1])
    data_a = np.array([2.0, 3.0, 4.0], dtype=np.complex128)

    rows_b = np.array([1, 1, 0])
    cols_b = np.array([1, 0, 1])
    data_b = np.array([4.0, 2.0, 3.0], dtype=np.complex128)

    q1 = QTensor(coo_matrix((data_a, (rows_a, cols_a)), shape=(2, 2)))
    q2 = QTensor(coo_matrix((data_b, (rows_b, cols_b)), shape=(2, 2)))

    assert q1 == q2
    assert hash(q1) == hash(q2)


def test_qtensor_hash_changes_when_data_changes():
    q1 = QTensor(np.array([[1, 0], [0, 1]]))
    q2 = QTensor(np.array([[1, 0], [0, 2]]))

    assert q1 != q2
    assert hash(q1) != hash(q2)


def test_qtensor_normalized_matrix_is_trace():
    arr = np.array([[0.2, 1.5], [1.5, 0.5]])
    qobj_norm = QTensor(arr).normalized()
    assert np.isclose(qobj_norm.trace(), 1.0)


def test_qtensor_from_qtensor():
    arr = np.array([[1, 0], [0, 1]])
    qobj = QTensor(arr)
    qobj2 = QTensor(qobj)
    assert qobj == qobj2
    assert qobj is not qobj2  # should be a different object in memory


def test_qtensor_conjugate_adjoint_dagger():
    arr = np.array([[1 + 2j, 3], [4, 5 - 1j]])
    qobj = QTensor(arr)
    conj = qobj.conjugate()
    adj = qobj.adjoint()
    dagger = qobj.dagger()
    trans = qobj.transpose()
    np.testing.assert_array_equal(conj.dense(), np.conj(arr))
    np.testing.assert_array_equal(adj.dense(), arr.T.conj())
    np.testing.assert_array_equal(dagger.dense(), np.conj(arr).T)
    np.testing.assert_array_equal(trans.dense(), arr.T)


def test_qtensor_dot():
    arr1 = np.array([[1, 2], [3, 4]])
    arr2 = np.array([[5, 6], [7, 8]])
    arr3 = np.array([[1], [2]])
    q1 = QTensor(arr1)
    q2 = QTensor(arr2)
    q3 = QTensor(arr3)

    expected_q3_dot_q3 = (arr3 * arr3).sum()
    assert np.isclose(q3.dot(q3), expected_q3_dot_q3)

    expected_q1_dot_q2 = (arr1 * arr2).sum()
    assert np.isclose(q1.dot(q2), expected_q1_dot_q2)


def test_norm_with_int_order():
    arr = np.array([[1, 2, 3, 4]])
    qobj = QTensor(arr)
    for order in range(1, 5):
        expected = 0.0
        for i in range(len(arr[0])):
            expected += abs(arr[0, i]) ** order
        expected = expected ** (1 / order)
        assert np.isclose(qobj.norm(order=order), expected)


def test_eigendecomp():
    arr = np.array([[2, 1], [1, 2]])
    qobj = QTensor(arr)
    qobj.eig()
    eigvals = qobj.eigenvalues
    eigvecs = qobj.eigenvectors
    expected_eigvals = np.array([1, 3])
    expected_eigvecs = np.array([[-1 / np.sqrt(2), 1 / np.sqrt(2)], [1 / np.sqrt(2), 1 / np.sqrt(2)]])
    np.testing.assert_allclose(eigvals, expected_eigvals, atol=1e-8)
    for i in range(len(eigvecs)):
        np.testing.assert_allclose(eigvecs[i].dense().flatten(), expected_eigvecs[:, i], atol=1e-8)


def test_qtensor_access():
    arr = np.array([[1, 2], [3, 4]])
    qobj = QTensor(arr)
    assert qobj[0, 0] == 1
    assert qobj[0, 1] == 2
    assert qobj[1, 0] == 3
    assert qobj[1, 1] == 4


def test_qtensor_divide():
    arr = np.array([[2, 4], [6, 8]])
    qobj = QTensor(arr)
    result = qobj / 2
    expected = np.array([[1, 2], [3, 4]])
    np.testing.assert_array_equal(result.dense(), expected)

    with pytest.raises(TypeError, match="unsupported operand"):
        _ = qobj / "invalid"


def test_qtensor_identity():
    qid = QTensor.identity(2)
    qid2 = identity(2)
    expected = np.eye(4)
    np.testing.assert_array_equal(qid.dense(), expected)
    np.testing.assert_array_equal(qid2.dense(), expected)


def test_qtensor_zero():
    qzero = QTensor.zero(2)
    qzero2 = zero(2)
    expected_ket = np.zeros((4, 1))
    expected_ket[0, 0] = 1
    np.testing.assert_array_equal(qzero.dense(), expected_ket)
    np.testing.assert_array_equal(qzero2.dense(), expected_ket)


def test_qtensor_one():
    qone = QTensor.one(2)
    expected_ket = np.zeros((4, 1))
    expected_ket[3, 0] = 1
    np.testing.assert_array_equal(qone.dense(), expected_ket)


def test_qtensor_ghz():
    qghz = QTensor.ghz(3)
    qghz2 = ghz(3)
    expected = (ket(0, 0, 0) + ket(1, 1, 1)) * (1 / np.sqrt(2))
    np.testing.assert_allclose(qghz.dense(), expected.dense(), atol=1e-8)
    np.testing.assert_allclose(qghz2.dense(), expected.dense(), atol=1e-8)


def test_qtensor_uniform():
    qunif = QTensor.uniform(2)
    expected = (ket(0, 0) + ket(0, 1) + ket(1, 0) + ket(1, 1)) * (0.5)
    np.testing.assert_allclose(qunif.dense(), expected.dense(), atol=1e-8)


def test_qtensor_w():
    qw = QTensor.w(3)
    expected = (ket(0, 0, 1) + ket(0, 1, 0) + ket(1, 0, 0)) * (1 / np.sqrt(3))
    np.testing.assert_allclose(qw.dense(), expected.dense(), atol=1e-8)
    np.testing.assert_allclose(QTensor.w(1).dense(), ket(1).dense(), atol=1e-8)


def test_qtensor_w_no_qubits():
    with pytest.raises(ValueError, match="at least one"):
        QTensor.w(0)


def test_qtensor_w_too_many_qubits():
    with pytest.raises(ValueError, match="at most 30"):
        QTensor.w(31)


@pytest.mark.parametrize("nqubits", [1, 3])
def test_qtensor_random(nqubits):
    state = QTensor.random(nqubits, seed=42)
    assert state.is_ket()
    assert state.nqubits == nqubits
    assert np.isclose(state.norm(), 1.0)


def test_qtensor_random_seed():
    state = QTensor.random(3, seed=7)
    same_seed = QTensor.random(3, seed=7)
    other_seed = QTensor.random(3, seed=8)
    unseeded = QTensor.random(3)
    np.testing.assert_array_equal(state.dense(), same_seed.dense())
    assert not np.allclose(state.dense(), other_seed.dense())
    assert np.isclose(unseeded.norm(), 1.0)


def test_qtensor_random_is_haar():
    # For Haar random states the overlap with any fixed state has mean 1/d and second moment 2/(d(d+1))
    nqubits = 2
    dim = 2**nqubits
    overlaps = np.array([abs(QTensor.random(nqubits, seed=seed).dense()[0, 0]) ** 2 for seed in range(4000)])
    assert np.isclose(overlaps.mean(), 1 / dim, atol=0.01)
    assert np.isclose((overlaps**2).mean(), 2 / (dim * (dim + 1)), atol=0.01)


def test_qtensor_random_negative_qubits():
    with pytest.raises(ValueError, match="non-negative"):
        QTensor.random(-1)


def test_qtensor_random_too_many_qubits():
    with pytest.raises(ValueError, match="at most 30"):
        QTensor.random(31)


def test_qtensor_random_same_on_every_platform():
    # The amplitudes come from raw Mersenne Twister output, so they must not depend on the standard library
    state = QTensor.random(1, seed=42)
    expected = np.array([[0.28114396 - 0.9338158j], [0.08985663 + 0.20216802j]])
    np.testing.assert_allclose(state.dense(), expected, atol=1e-7)


def test_qtensor_entropies():
    qket = ket(0, 1)
    qdm = qket.to_density_matrix()
    assert np.isclose(qdm.entropy_von_neumann(), 0)
    assert np.isclose(qdm.entropy_renyi(alpha=0.5), 0)
    with pytest.raises(ValueError, match="Alpha cannot be 1 for Renyi"):
        qdm.entropy_renyi(alpha=1)


def test_qtensor_commutators():
    q1 = QTensor(np.array([[0, 1], [1, 0]]))  # X
    q2 = QTensor(np.array([[0, -1j], [1j, 0]]))  # Y
    q3 = QTensor(np.array([[1, 0], [0, -1]]))  # Z

    commutator_12 = q1.commutator(q2)
    expected_12 = 2j * q3
    np.testing.assert_allclose(commutator_12.dense(), expected_12.dense(), atol=1e-8)

    commutator_23 = q2.commutator(q3)
    expected_23 = 2j * q1
    np.testing.assert_allclose(commutator_23.dense(), expected_23.dense(), atol=1e-8)

    commutator_31 = q3.commutator(q1)
    expected_31 = 2j * q2
    np.testing.assert_allclose(commutator_31.dense(), expected_31.dense(), atol=1e-8)


def test_qtensor_anticommutators():
    q1 = QTensor(np.array([[0, 1], [1, 0]]))  # X
    q2 = QTensor(np.array([[0, -1j], [1j, 0]]))  # Y
    q3 = QTensor(np.array([[1, 0], [0, -1]]))  # Z

    anticommutator_12 = q1.anticommutator(q2)
    expected_12 = np.zeros((2, 2))
    np.testing.assert_allclose(anticommutator_12.dense(), expected_12, atol=1e-8)

    anticommutator_23 = q2.anticommutator(q3)
    expected_23 = np.zeros((2, 2))
    np.testing.assert_allclose(anticommutator_23.dense(), expected_23, atol=1e-8)

    anticommutator_31 = q3.anticommutator(q1)
    expected_31 = np.zeros((2, 2))
    np.testing.assert_allclose(anticommutator_31.dense(), expected_31, atol=1e-8)


def test_qtensor_sqrt():
    arr = np.array([[4, 2.3], [1.3, 9]])
    qobj = QTensor(arr)
    sqrt_qobj = qobj.sqrt()
    expected = sqrtm(arr)
    np.testing.assert_allclose(sqrt_qobj.dense(), expected, atol=1e-8)


def test_qtensor_rank():
    arr = np.array([[1, 0], [0, 0]])
    qobj = QTensor(arr)
    assert qobj.rank() == 1


def test_qtensor_log():
    arr = np.array([[1, 0], [0, np.e]])
    qobj = QTensor(arr)
    log_qobj = qobj.log()
    expected = logm(arr)
    np.testing.assert_allclose(log_qobj.dense(), expected, atol=1e-8)


def test_qtensor_pow():
    arr = np.array([[1, 0.3], [0.2, 2]])
    qobj = QTensor(arr)
    pow_qobj = qobj.pow(2)
    expected = arr @ arr
    np.testing.assert_allclose(pow_qobj.dense(), expected, atol=1e-8)


def test_qtensor_pow_non_integer():
    arr = np.array([[1, 0.3], [0.2, 2]])
    qobj = QTensor(arr)
    pow_qobj = qobj.pow(0.5)
    expected = sqrtm(arr)
    np.testing.assert_allclose(pow_qobj.dense(), expected, atol=1e-8)


def test_qtensor_pow_complex():
    arr = np.array([[1, 0.3], [0.2, 2]])
    qobj = QTensor(arr)
    with pytest.raises(ValueError, match="Exponent must be a real number"):
        _ = qobj.pow(1 + 1j)


def test_qtensor_pow_negative():
    arr = np.array([[1, 0.3], [0.2, 2]])
    qobj = QTensor(arr)
    pow_qobj = qobj.pow(-1)
    expected = np.linalg.inv(arr)
    np.testing.assert_allclose(pow_qobj.dense(), expected, atol=1e-6)


def test_qtensor_pow_zero():
    arr = np.array([[1, 0.3], [0.2, 2]])
    qobj = QTensor(arr)
    pow_qobj = qobj.pow(0)
    expected = np.eye(2)
    np.testing.assert_allclose(pow_qobj.dense(), expected, atol=1e-8)


def test_qtensor_not_symmetric_pow_after_eig():
    arr = np.array([[1, 0.3], [0.2, 2]])
    qobj = QTensor(arr)
    qobj.eig()
    pow_qobj = qobj.pow(2)
    expected = arr @ arr
    np.testing.assert_allclose(pow_qobj.dense(), expected, atol=1e-8)


def test_qtensor_symmetric_pow_after_eig():
    arr = np.array([[1, 0.3], [0.3, 2]])
    qobj = QTensor(arr)
    qobj.eig()
    pow_qobj = qobj.pow(2)
    expected = arr @ arr
    np.testing.assert_allclose(pow_qobj.dense(), expected, atol=1e-8)


def test_qtensor_exp():
    arr = np.array([[1, 0.3], [0.2, 2]])
    qobj = QTensor(arr)
    exp_qobj = qobj.exp()
    expected = expm(arr)
    np.testing.assert_allclose(exp_qobj.dense(), expected, atol=1e-8)


def test_qtensor_not_symmetric_exp_after_eig():
    arr = np.array([[1, 0.3], [0.2, 2]])
    qobj = QTensor(arr)
    qobj.eig()
    exp_qobj = qobj.exp()
    expected = expm(arr)
    np.testing.assert_allclose(exp_qobj.dense(), expected, atol=1e-8)


def test_qtensor_symmetric_exp_after_eig():
    arr = np.array([[1, 0.3], [0.3, 2]])
    qobj = QTensor(arr)
    qobj.eig()
    exp_qobj = qobj.exp()
    expected = expm(arr)
    np.testing.assert_allclose(exp_qobj.dense(), expected, atol=1e-8)


def test_qtensor_inverse():
    arr = np.array([[1, 0.3], [0.2, 2]])
    qobj = QTensor(arr)
    inv_qobj = qobj.inverse()
    expected = np.linalg.inv(arr)
    np.testing.assert_allclose(inv_qobj.dense(), expected, atol=1e-6)


def test_qtensor_not_symmetric_inverse_after_eig():
    arr = np.array([[1, 0.3], [0.2, 2]])
    qobj = QTensor(arr)
    qobj.eig()
    inv_qobj = qobj.inverse()
    expected = np.linalg.inv(arr)
    np.testing.assert_allclose(inv_qobj.dense(), expected, atol=1e-6)


def test_qtensor_symmetric_inverse_after_eig():
    arr = np.array([[1, 0.3], [0.3, 2]])
    qobj = QTensor(arr)
    qobj.eig()
    inv_qobj = qobj.inverse()
    expected = np.linalg.inv(arr)
    np.testing.assert_allclose(inv_qobj.dense(), expected, atol=1e-6)


def test_qtensor_is_unitary():
    q1 = QTensor(np.array([[1, 0], [0, 1]]))  # Identity
    q2 = QTensor(np.array([[0, 1], [1, 0]]))  # X gate
    q3 = QTensor(np.array([[1, 1], [0, 1]]))  # Not unitary

    assert q1.is_unitary()
    assert q2.is_unitary()
    assert not q3.is_unitary()


def test_qtensor_is_symmetric():
    q1 = QTensor(np.array([[1, 2], [2, 1]]))  # Symmetric
    q2 = QTensor(np.array([[1, 0], [2, 1]]))  # Not symmetric

    assert q1.is_symmetric()
    assert not q2.is_symmetric()


def test_qtensor_is_self_adjoint():
    q1 = QTensor(np.array([[1, 2], [2, 1]]))  # Self-adjoint
    q2 = QTensor(np.array([[1, 0], [2, 1]]))  # Not self-adjoint

    assert q1.is_self_adjoint()
    assert not q2.is_self_adjoint()


def test_qtensor_fidelity():
    q1 = ket(0).to_density_matrix()
    q2 = ket(0).to_density_matrix()
    q3 = ket(1).to_density_matrix()
    q4 = QTensor([[1 / np.sqrt(2), 1j / np.sqrt(2)]])
    q5 = QTensor([[1 / np.sqrt(2), -1j / np.sqrt(2)]])

    assert np.isclose(q1.fidelity(q2), 1.0)
    assert np.isclose(q1.fidelity(q3), 0.0)
    assert np.isclose(q4.fidelity(q5), 0.0)


def test_qtensor_probabilities():
    qket = (ket(0) + ket(1)) * (1 / np.sqrt(2))
    probs = qket.probabilities()
    expected = np.array([0.5, 0.5])
    np.testing.assert_allclose(probs, expected, atol=1e-8)


def test_qtensor_sample_ket():
    qket = (ket(0, 0) + ket(1, 1)) * (1 / np.sqrt(2))
    samples = qket.sample(nshots=1000, seed=42)
    assert sum(samples.values()) == 1000
    assert set(samples) == {"00", "11"}
    assert samples["00"] > 400
    assert samples["11"] > 400


def test_qtensor_sample_density_matrix_matches_ket():
    qket = (ket(0, 1) + ket(1, 0)) * (1 / np.sqrt(2))
    assert qket.sample(nshots=500, seed=7) == qket.to_density_matrix().sample(nshots=500, seed=7)


def test_qtensor_sample_bra():
    qbra = bra(1, 0)
    assert qbra.sample(nshots=100, seed=1) == {"10": 100}


def test_qtensor_sample_mixed_state():
    rho = QTensor(np.diag([0.25, 0.25, 0.25, 0.25]))
    samples = rho.sample(nshots=4000, seed=3)
    assert sum(samples.values()) == 4000
    assert set(samples) == {"00", "01", "10", "11"}


def test_qtensor_sample_unnormalized_state():
    assert (ket(0) * 5).sample(nshots=50, seed=42) == {"0": 50}


def test_qtensor_sample_is_deterministic_with_seed():
    qtensor = ghz(3)
    first = qtensor.sample(nshots=200, seed=11)
    second = qtensor.sample(nshots=200, seed=11)
    assert first == second


def test_qtensor_sample_random_seed():
    samples = QTensor(np.ones((8, 1)) / np.sqrt(8)).sample(nshots=100)
    assert sum(samples.values()) == 100
    assert all(len(bitstring) == 3 for bitstring in samples)


def test_qtensor_sample_invalid_nshots():
    qket = ket(0)
    with pytest.raises(ValueError, match="number of shots must be positive"):
        qket.sample(nshots=0)
    with pytest.raises(ValueError, match="number of shots must be positive"):
        qket.sample(nshots=-1)


def test_qtensor_sample_zero_probability():
    tensor = QTensor(np.zeros((2, 1)))
    with pytest.raises(ValueError, match="zero total probability"):
        tensor.sample(nshots=10)


def test_qtensor_sample_negative_probability_ignored():
    # Negative diagonal entries are numerical noise, they should not contribute any outcomes
    assert QTensor(np.diag([-1e-14, 2.0])).sample(nshots=10, seed=1) == {"1": 10}


def test_qtensor_sample_negative_probability_raises():
    # Pauli Z is not a state, its negative eigenvalue is far too large to be numerical noise
    qt = QTensor(np.diag([1.0, -1.0]))
    with pytest.raises(ValueError, match="negative probabilities"):
        qt.sample(nshots=10, seed=1)
    qt2 = QTensor(np.diag([-0.5, 0.6, 0.6, 0.3]))
    with pytest.raises(ValueError, match="negative probabilities"):
        qt2.sample(nshots=10, seed=1)


def test_qtensor_negative_norm():
    arr = np.array([[1, 2], [3, 4]])
    qobj = QTensor(arr)
    with pytest.raises(ValueError, match="Norm order must be a positive"):
        qobj.norm(order=-1)
    with pytest.raises(ValueError, match="Norm order must be a positive"):
        qobj.norm(order=0)


# --- InitialState Tests ---


def test_initial_state_zero_as_qtensor():
    result = InitialState.ZERO.as_qtensor(2)
    assert isinstance(result, QTensor)
    assert result.shape == (4, 1)


def test_initial_state_uniform_as_qtensor():
    result = InitialState.UNIFORM.as_qtensor(2)
    assert isinstance(result, QTensor)
    assert result.shape == (4, 1)


def test_initial_state_one_as_qtensor():
    result = InitialState.ONE.as_qtensor(2)
    assert isinstance(result, QTensor)
    assert result.shape == (4, 1)


def test_initial_state_unknown_raises():
    class FakeState:
        name = "FAKE"

        def __eq__(self, other):
            return False

        def __hash__(self):
            return hash(self.name)

    fake_state = FakeState()
    with pytest.raises(ValueError, match="Unknown symbolic QTensor"):
        InitialState.as_qtensor(fake_state, 2)


# --- Storage backend selection tests ---


def test_ket_is_stored_column_sparse():
    k = zero(3)
    assert k._qtensor_cpp.storage_format() == "col_sparse"
    assert k.is_ket()


def test_bra_is_stored_row_sparse():
    b = bra(0, 1)
    assert b._qtensor_cpp.storage_format() == "row_sparse"
    assert b.is_bra()


def test_sparse_operator_is_row_sparse():
    op = QTensor(np.diag([1, -1, 1, -1]).astype(complex))  # 4 non-zeros out of 16
    assert op._qtensor_cpp.storage_format() == "row_sparse"


def test_dense_operator_is_dense():
    op = QTensor(np.array([[1, 2], [3, 4]], dtype=complex))
    assert op._qtensor_cpp.storage_format() == "dense"


def test_uniform_is_dense_ket():
    u = QTensor.uniform(3)
    assert u._qtensor_cpp.storage_format() == "dense"
    assert u.is_ket()


@pytest.mark.parametrize("index", [(2, 0), (0, 2), (-1, 0), (0, -1), (2**31 - 1, 0)])
def test_getitem_out_of_range_raises(index):
    dense = QTensor(np.array([[1, 2], [3, 4]]))
    sparse = QTensor(np.array([[1, 0], [0, 0]]))
    assert dense._qtensor_cpp.storage_format() == "dense"
    assert sparse._qtensor_cpp.storage_format() == "row_sparse"

    with pytest.raises(IndexError):
        dense[index]
    with pytest.raises(IndexError):
        sparse[index]


def test_large_zero_ket_is_representable():
    k = zero(20)
    assert k.shape == (2**20, 1)
    assert k._qtensor_cpp.storage_format() == "col_sparse"
    assert np.isclose(k[0, 0], 1.0)


def test_storage_format_roundtrips_through_operations():
    k0 = ket(0)
    rho = k0 @ k0.adjoint()
    assert rho.shape == (2, 2)
    assert rho.trace() == pytest.approx(1.0)
    assert np.allclose(rho.dense(), np.array([[1, 0], [0, 0]], dtype=complex))
    assert k0.adjoint().is_bra()
    assert k0.adjoint()._qtensor_cpp.storage_format() != "col_sparse"


# --- Magic / Stabilizer Rényi Entropy Tests ---

_PAULIS = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def _brute_force_sre(psi: np.ndarray, nqubits: int, alpha: float) -> float:
    """Reference SRE via an explicit sum over all 4**N Pauli strings."""
    if np.isclose(alpha, 1.0):
        xis = []
        for combo in itertools.product("IXYZ", repeat=nqubits):
            pauli = np.array([[1]], dtype=complex)
            for label in combo:
                pauli = np.kron(pauli, _PAULIS[label])
            xis.append((psi.conj() @ pauli @ psi).real ** 2 / 2**nqubits)
        xis = np.array(xis)
        nonzero = xis[xis > 0]
        return -nqubits - float(np.sum(nonzero * np.log2(nonzero)))

    total = 0.0
    for combo in itertools.product("IXYZ", repeat=nqubits):
        pauli = np.array([[1]], dtype=complex)
        for label in combo:
            pauli = np.kron(pauli, _PAULIS[label])
        total += abs(psi.conj() @ pauli @ psi) ** (2 * alpha)
    return (1.0 / (1.0 - alpha)) * np.log2(total / 2**nqubits)


@pytest.mark.parametrize("nqubits", [1, 2, 3, 4])
@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0, 3.0])
def test_magic_matches_brute_force(nqubits, alpha):
    """magic() must agree with the naive Pauli-string sum for random states."""
    rng = np.random.default_rng(nqubits * 10 + int(alpha * 2))
    psi = rng.standard_normal(2**nqubits) + 1j * rng.standard_normal(2**nqubits)
    psi /= np.linalg.norm(psi)
    got = QTensor(psi.reshape(-1, 1)).magic(alpha)
    assert got == pytest.approx(_brute_force_sre(psi, nqubits, alpha), abs=1e-9)


@pytest.mark.parametrize("nqubits", [1, 2, 3])
def test_magic_of_stabilizer_states_is_zero(nqubits):
    """Stabilizer states (|0..0>, GHZ) have vanishing magic (faithfulness)."""
    assert QTensor.zero(nqubits).magic(2) == pytest.approx(0.0, abs=1e-10)
    assert QTensor.ghz(nqubits).magic(2) == pytest.approx(0.0, abs=1e-10)


def test_magic_of_t_state():
    """The single-qubit magic state T|+> has the known SRE M_2 = log2(4/3)."""
    t_plus = np.array([1.0, np.exp(1j * np.pi / 4)]) / np.sqrt(2)
    assert QTensor(t_plus.reshape(-1, 1)).magic(2) == pytest.approx(np.log2(4 / 3))


def test_magic_is_additive_under_tensor_product():
    """M(|a> ⊗ |b>) = M(|a>) + M(|b>)."""
    t_plus = np.array([1.0, np.exp(1j * np.pi / 4)]) / np.sqrt(2)
    a = QTensor(t_plus.reshape(-1, 1))
    b = QTensor(t_plus.reshape(-1, 1))
    combined = QTensor.tensor_product([a, b])
    assert combined.magic(2) == pytest.approx(a.magic(2) + b.magic(2), abs=1e-10)


def test_magic_matches_for_bra_and_ket():
    """The magic of a state is invariant under taking the adjoint (bra vs ket)."""
    t_plus = np.array([1.0, np.exp(1j * np.pi / 4)]) / np.sqrt(2)
    ket_state = QTensor(t_plus.reshape(-1, 1))
    assert ket_state.magic(2) == pytest.approx(ket_state.adjoint().magic(2))


def test_magic_is_normalization_invariant():
    """Unnormalized input is normalized internally, so scaling does not change magic."""
    rng = np.random.default_rng(42)
    psi = rng.standard_normal(8) + 1j * rng.standard_normal(8)
    unscaled = QTensor(psi.reshape(-1, 1))
    scaled = QTensor((psi * 7.0).reshape(-1, 1))
    assert unscaled.magic(2) == pytest.approx(scaled.magic(2), abs=1e-10)


def test_magic_rejects_operators():
    """magic() is only defined for pure states."""
    operator = QTensor.identity(2)
    with pytest.raises(ValueError, match="pure states"):
        operator.magic(2)


@pytest.mark.parametrize("alpha", [0.0, -1.0])
def test_magic_rejects_non_positive_alpha(alpha):
    """The Rényi index must be positive."""
    state = QTensor.zero(2)
    with pytest.raises(ValueError, match="alpha must be positive"):
        state.magic(alpha)


def _majoranas(nqubits):
    """Dense Jordan-Wigner Majorana operators, with qubit 0 as the leftmost tensor factor."""
    out = []
    for q in range(nqubits):
        for local in ("X", "Y"):
            op = np.array([[1]], dtype=complex)
            for j in range(nqubits):
                op = np.kron(op, _PAULIS["Z"] if j < q else _PAULIS[local] if j == q else _PAULIS["I"])
            out.append(op)
    return out


def _brute_force_faf(psi, nqubits, k):
    """Naive F_k = N - tr[(M^T M)^k] / 2 from the dense Majorana covariance matrix."""
    gammas = _majoranas(nqubits)
    cov = np.array([[(-0.5j * psi.conj() @ (gm @ gn - gn @ gm) @ psi).real for gn in gammas] for gm in gammas])
    return nqubits - 0.5 * np.trace(np.linalg.matrix_power(cov.T @ cov, k))


def _random_gaussian_unitary(nqubits, rng):
    """exp(-iH) for a random quadratic Majorana Hamiltonian H = (i/4) sum h_ab gamma_a gamma_b."""
    gammas = _majoranas(nqubits)
    h = rng.standard_normal((2 * nqubits, 2 * nqubits))
    h -= h.T
    ham = sum(0.25j * h[a, b] * gammas[a] @ gammas[b] for a in range(2 * nqubits) for b in range(2 * nqubits))
    return expm(-1j * ham)


@pytest.mark.parametrize("nqubits", [1, 2, 3, 4])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_fermionic_antiflatness_matches_brute_force(nqubits, k):
    """fermionic_antiflatness() must agree with the dense covariance-matrix formula for random states."""
    rng = np.random.default_rng(nqubits * 10 + k)
    psi = rng.standard_normal(2**nqubits) + 1j * rng.standard_normal(2**nqubits)
    psi /= np.linalg.norm(psi)
    got = QTensor(psi.reshape(-1, 1)).fermionic_antiflatness(k)
    assert got == pytest.approx(_brute_force_faf(psi, nqubits, k), abs=1e-9)


@pytest.mark.parametrize("nqubits", [1, 2, 3, 4])
def test_fermionic_antiflatness_of_gaussian_states_is_zero(nqubits):
    """Computational basis states and their Gaussian evolutions are Gaussian, so their FAF vanishes."""
    rng = np.random.default_rng(nqubits)
    unitary = _random_gaussian_unitary(nqubits, rng)
    for bits in [(0,) * nqubits, (1,) * nqubits, tuple(int(b) for b in rng.integers(0, 2, nqubits))]:
        basis = QTensor.ket(*bits)
        evolved = QTensor(unitary @ basis.dense())
        for k in (1, 2):
            assert basis.fermionic_antiflatness(k) == pytest.approx(0.0, abs=1e-10)
            assert evolved.fermionic_antiflatness(k) == pytest.approx(0.0, abs=1e-10)


def test_fermionic_antiflatness_is_invariant_under_gaussian_unitaries():
    """FAF is unchanged by fermionic Gaussian (matchgate) unitaries."""
    rng = np.random.default_rng(7)
    psi = rng.standard_normal(8) + 1j * rng.standard_normal(8)
    state = QTensor((psi / np.linalg.norm(psi)).reshape(-1, 1))
    evolved = QTensor(_random_gaussian_unitary(3, rng) @ state.dense())
    assert evolved.fermionic_antiflatness(2) == pytest.approx(state.fermionic_antiflatness(2), abs=1e-10)


def test_fermionic_antiflatness_of_plus_state_is_maximal():
    """|+> superposes both parities, so M = 0 and F_k = N = 1 for every k."""
    plus = QTensor(np.array([[1.0], [1.0]]) / np.sqrt(2))
    assert plus.fermionic_antiflatness(1) == pytest.approx(1.0)
    assert plus.fermionic_antiflatness(3) == pytest.approx(1.0)


def test_fermionic_antiflatness_matches_for_bra_and_ket():
    """The FAF of a state is invariant under taking the adjoint (bra vs ket)."""
    rng = np.random.default_rng(3)
    psi = rng.standard_normal(4) + 1j * rng.standard_normal(4)
    ket_state = QTensor(psi.reshape(-1, 1))
    assert ket_state.adjoint().fermionic_antiflatness(2) == pytest.approx(ket_state.fermionic_antiflatness(2))


def test_fermionic_antiflatness_is_normalization_invariant():
    """Unnormalized input is normalized internally, so scaling does not change the FAF."""
    rng = np.random.default_rng(5)
    psi = rng.standard_normal(8) + 1j * rng.standard_normal(8)
    unscaled = QTensor(psi.reshape(-1, 1))
    scaled = QTensor(3.7 * psi.reshape(-1, 1))
    assert unscaled.fermionic_antiflatness() == pytest.approx(scaled.fermionic_antiflatness(), abs=1e-10)


def test_fermionic_antiflatness_rejects_operators():
    """fermionic_antiflatness() is only defined for pure states."""
    operator = QTensor.identity(2)
    with pytest.raises(ValueError, match="pure states"):
        operator.fermionic_antiflatness()


@pytest.mark.parametrize("k", [0, -1])
def test_fermionic_antiflatness_rejects_non_positive_order(k):
    """The order k must be at least 1."""
    state = QTensor.zero(2)
    with pytest.raises(ValueError, match="must be at least 1"):
        state.fermionic_antiflatness(k)


# --- OTOC Tests ---


def _otoc_reference(unitary, w, v, rho):
    """Brute-force OTOC straight from the definition, tr(rho W(t)† V† W(t) V)."""
    w_t = unitary.conj().T @ w @ unitary
    return np.trace(rho @ w_t.conj().T @ v.conj().T @ w_t @ v)


def _random_unitary(dim, seed):
    rng = np.random.default_rng(seed)
    return np.linalg.qr(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))[0]


def _random_ket(dim, seed):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=(dim, 1)) + 1j * rng.normal(size=(dim, 1))
    return psi / np.linalg.norm(psi)


@pytest.mark.parametrize("state_kind", ["infinite_temperature", "ket", "density_matrix"])
def test_otoc_matches_definition(state_kind):
    nqubits = 3
    dim = 2**nqubits
    unitary = _random_unitary(dim, seed=1)
    psi = _random_ket(dim, seed=2)
    rho = psi @ psi.conj().T
    state = {"infinite_temperature": None, "ket": QTensor(psi), "density_matrix": QTensor(rho)}[state_kind]
    reference_rho = np.eye(dim) / dim if state is None else rho

    result = QTensor(unitary).otoc(Z(0), X(2), state)

    expected = _otoc_reference(
        unitary, Z(0).to_qtensor(nqubits).dense(), X(2).to_qtensor(nqubits).dense(), reference_rho
    )
    assert np.isclose(result, expected)


def test_otoc_accepts_qtensor_operators():
    unitary = QTensor(_random_unitary(4, seed=3))
    w = Z(0).to_qtensor(2)
    v = X(1).to_qtensor(2)
    assert np.isclose(unitary.otoc(w, v), unitary.otoc(Z(0), X(1)))


def test_otoc_is_one_for_identity_evolution_of_disjoint_paulis():
    assert np.isclose(QTensor.identity(3).otoc(Z(0), X(2)), 1.0)


def test_otoc_anticommuting_paulis_give_minus_one():
    """With no evolution, Z and X on the same qubit anticommute, so ZXZX = -1."""
    assert np.isclose(QTensor.identity(2).otoc(Z(0), X(0)), -1.0)


def test_otoc_basis_state_average_equals_infinite_temperature():
    nqubits = 2
    unitary = QTensor(_random_unitary(2**nqubits, seed=4))
    states = list(itertools.starmap(QTensor.ket, itertools.product([0, 1], repeat=nqubits)))
    average = np.mean([unitary.otoc(Z(0), Z(1), state) for state in states])
    assert np.isclose(average, unitary.otoc(Z(0), Z(1)))


def test_otoc_rejects_non_operator():
    not_an_operator = QTensor.ket(0, 0)
    w, v = Z(0), Z(1)
    with pytest.raises(ValueError, match="square evolution operator"):
        not_an_operator.otoc(w, v)


def test_otoc_rejects_operator_of_wrong_size():
    unitary = QTensor.identity(2)
    too_small = QTensor.identity(1)
    v = Z(1)
    with pytest.raises(ValueError, match=r"w must be a 4x4 operator on 2 qubits"):
        unitary.otoc(too_small, v)


def test_otoc_rejects_hamiltonian_outside_the_evolution():
    unitary = QTensor.identity(2)
    out_of_range = Z(3)
    w = Z(0)
    with pytest.raises(ValueError, match=r"v acts on 4 qubits, but the evolution only has 2 qubits"):
        unitary.otoc(w, out_of_range)


def test_otoc_rejects_bra_state():
    unitary = QTensor.identity(2)
    bra_state = QTensor.bra(0, 0)
    w, v = Z(0), Z(1)
    with pytest.raises(ValueError, match="ket or a density matrix on 2 qubits"):
        unitary.otoc(w, v, bra_state)


@pytest.mark.parametrize("state_kind", ["infinite_temperature", "ket", "density_matrix"])
def test_otoc_matches_definition_for_non_hermitian_operators(state_kind):
    """Paulis are Hermitian, so random operators are needed to check where each dagger goes."""
    nqubits = 2
    dim = 2**nqubits
    rng = np.random.default_rng(5)
    unitary = _random_unitary(dim, seed=6)
    w = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    v = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    psi = _random_ket(dim, seed=7)
    rho = psi @ psi.conj().T
    state = {"infinite_temperature": None, "ket": QTensor(psi), "density_matrix": QTensor(rho)}[state_kind]
    reference_rho = np.eye(dim) / dim if state is None else rho

    result = QTensor(unitary).otoc(QTensor(w), QTensor(v), state)

    assert np.isclose(result, _otoc_reference(unitary, w, v, reference_rho))


def test_otoc_ket_and_its_density_matrix_agree():
    unitary = QTensor(_random_unitary(8, seed=8))
    psi = _random_ket(8, seed=9)
    from_ket = unitary.otoc(Z(0), X(1), QTensor(psi))
    from_density_matrix = unitary.otoc(Z(0), X(1), QTensor(psi @ psi.conj().T))
    assert np.isclose(from_ket, from_density_matrix)


def test_otoc_swap_moves_w_onto_the_probe_qubit():
    """SWAP maps Z(0) to Z(1), which anticommutes with X(1), so the OTOC flips from +1 to -1."""
    swap = QTensor(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex))
    assert np.isclose(QTensor.identity(2).otoc(Z(0), X(1)), 1.0)
    assert np.isclose(swap.otoc(Z(0), X(1)), -1.0)


def test_otoc_rejects_qtensor_state_of_wrong_size():
    unitary = QTensor.identity(2)
    wrong_state = QTensor.ket(0, 0, 0)
    w, v = Z(0), Z(1)
    with pytest.raises(ValueError, match="ket or a density matrix on 2 qubits"):
        unitary.otoc(w, v, wrong_state)
