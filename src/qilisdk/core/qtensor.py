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
from __future__ import annotations

import secrets
from copy import copy
from enum import Enum
from typing import TYPE_CHECKING, Literal

import numpy as np
from loguru import logger
from qtensor_module import QTensorCpp  # ty:ignore
from scipy.sparse import csr_matrix, sparray, spmatrix

from qilisdk.settings import get_settings
from qilisdk.utils.hashing import hash as qili_hash
from qilisdk.utils.visualization.style import QTensorStyle
from qilisdk.yaml import yaml

if TYPE_CHECKING:
    from collections.abc import Iterable

    from qilisdk.analog import Hamiltonian
    from qilisdk.core.types import Number

Complex = int | float | complex
NormTypes = Literal["auto", "frobenius", "trace", "l1", "l2", "inf", "nuclear"] | int
QTensorType = Literal["ket", "bra", "operator"]


# Enum containing state presets like +, 0 etc.
class InitialState(Enum):
    """
    Enumeration of symbolic initial states that can be used to specify the initial state of an evolution without needing to construct the corresponding QTensor manually.
    """

    UNIFORM = "uniform"
    ZERO = "zero"
    ONE = "one"

    def as_qtensor(self, nqubits: int) -> QTensor:
        """
        Convert the symbolic initial state to a QTensor.

        Args:
            nqubits (int): The number of qubits in the system, which determines the size of the resulting QTensor.

        Returns:
            QTensor: A QTensor representing the specified initial state for the given number of qubits.

        Raises:
            ValueError: If the symbolic initial state is not recognized.
        """
        if self == InitialState.ZERO:
            return QTensor.zero(nqubits)
        if self == InitialState.UNIFORM:
            return QTensor.uniform(nqubits)
        if self == InitialState.ONE:
            return QTensor.one(nqubits)
        raise ValueError(f"Unknown symbolic QTensor: {self.name}")


@yaml.register_class
class QTensor:
    """
    Lightweight wrapper around sparse matrices representing quantum states or operators.

    The QTensor class is a wrapper around sparse matrices (or NumPy arrays,
    which are converted to sparse matrices) that represent quantum states (kets, bras, or density matrices)
    or operators. It provides utility methods for common quantum operations such as
    taking the adjoint (dagger), computing tensor products, partial traces, and norms.

    The internal data is stored as an Eigen matrix whose backend is chosen automatically from the
    shape and sparsity: row-major sparse (CSR) for bras and square operators, column-major sparse
    (CSC) for kets, or dense when the data is dense enough that sparse storage would waste memory.
    The expected shapes for the data are:

    - (2**N, 2**N) for operators or density matrices (or scalars),
    - (2**N, 1) for ket states,
    - (1, 2**N) for bra states.

    Example:
        .. code-block:: python

            import numpy as np
            from qilisdk.core import QTensor

            ket = QTensor(np.array([[1.0], [0.0]]))
            density = ket * ket.adjoint()
    """

    def __init__(self, other: np.ndarray | sparray | spmatrix | list[list[Number]]) -> None:
        """
        Args:
            other (np.ndarray | sparray | spmatrix | list[list[Number]]): Dense or sparse matrix defining the quantum object. Expected
                shapes are ``(2**N, 2**N)`` for operators, ``(2**N, 1)`` for kets, ``(1, 2**N)`` for bras, or ``(1, 1)`` for scalars.

        Raises:
            ValueError: If ``data`` is not 2-D or does not correspond to valid qubit dimensions.
        """
        if isinstance(other, QTensorCpp):
            self._qtensor_cpp = other
        elif isinstance(other, np.ndarray):
            self._qtensor_cpp = QTensorCpp(np.array(other, dtype=np.complex128))
        else:
            self._qtensor_cpp = QTensorCpp(other)

    @property
    def data(self) -> csr_matrix:
        """
        Get the contents of the QTensor as a SciPy sparse matrix.

        The result is always a CSR matrix, regardless of the backend used internally (row-major
        sparse, column-major sparse, or dense).

        Returns:
            csr_matrix: The tensor's contents as a SciPy CSR matrix.
        """
        return self._qtensor_cpp.as_scipy()

    @property
    def nqubits(self) -> int:
        """
        Compute the number of qubits represented by the QTensor.

        Returns:
            int: The number of qubits if determinable; otherwise, -1.
        """
        return self._qtensor_cpp.get_nqubits()

    @property
    def shape(self) -> tuple[int, int]:
        """
        Get the shape of the QTensor's internal matrix.

        Returns:
            tuple[int, ...]: The shape of the internal matrix.
        """
        return self._qtensor_cpp.get_shape()

    def dense(self) -> np.ndarray:
        """
        Get the dense (NumPy array) representation of the QTensor.

        Returns:
            np.ndarray: The dense array representation.
        """
        return self._qtensor_cpp.as_numpy()

    def is_ket(self) -> bool:
        """
        Check if the QTensor represents a ket state.

        Returns:
            bool: True if the QTensor is a ket state, False otherwise.
        """
        return self._qtensor_cpp.is_ket()

    def is_bra(self) -> bool:
        """
        Check if the QTensor represents a bra state.

        Returns:
            bool: True if the QTensor is a bra state, False otherwise.
        """
        return self._qtensor_cpp.is_bra()

    def is_scalar(self) -> bool:
        """
        Check if the QTensor represents a scalar.

        Returns:
            bool: True if the QTensor is a scalar, False otherwise.
        """
        return self._qtensor_cpp.is_scalar()

    def is_operator(self) -> bool:
        """
        Check if the QTensor represents an operator (square matrix).

        Returns:
            bool: True if the QTensor is an operator, False otherwise.
        """
        return self._qtensor_cpp.is_operator()

    def is_density_matrix(self, tol: float = get_settings().atol) -> bool:
        """
        Determine if the QTensor is a valid density matrix.

        A valid density matrix must be square, Hermitian, positive semi-definite, and have a trace equal to 1.

        Args:
            tol (float, optional): The absolute tolerance for checking density matrix properties. Defaults to the global setting.

        Returns:
            bool: True if the QTensor is a valid density matrix, False otherwise.
        """
        return self._qtensor_cpp.is_density_matrix(tol)

    def is_hermitian(self, tol: float = get_settings().atol) -> bool:
        """
        Check if the QTensor is Hermitian.

        Args:
            tol (float, optional): The absolute tolerance for checking Hermitian property. Defaults to the global setting.

        Returns:
            bool: True if the QTensor is Hermitian, False otherwise.
        """
        return self._qtensor_cpp.is_hermitian(tol)

    def is_unitary(self, tol: float = get_settings().atol) -> bool:
        """
        Check if the QTensor is unitary.

        Args:
            tol (float, optional): The absolute tolerance for checking unitarity. Defaults to the global setting.

        Returns:
            bool: True if the QTensor is unitary, False otherwise.
        """
        return self._qtensor_cpp.is_unitary(tol)

    def is_symmetric(self, tol: float = get_settings().atol) -> bool:
        """
        Check if the QTensor is symmetric.

        A matrix is symmetric if it is equal to its transpose (A == A^T) within a specified tolerance.

        Args:
            tol (float, optional): The absolute tolerance for checking symmetry. Defaults to the global setting.

        Returns:
            bool: True if the QTensor is symmetric, False otherwise.
        """
        return self._qtensor_cpp.is_symmetric(tol)

    def is_self_adjoint(self, tol: float = get_settings().atol) -> bool:
        """
        Check if the QTensor is self-adjoint (Hermitian).

        A matrix is self-adjoint if it is equal to its conjugate transpose (A == A^†) within a specified tolerance.

        Args:
            tol (float, optional): The absolute tolerance for checking self-adjointness. Defaults to the global setting.

        Returns:
            bool: True if the QTensor is self-adjoint, False otherwise.
        """
        return self._qtensor_cpp.is_self_adjoint(tol)

    def adjoint(self) -> QTensor:
        """
        Compute the adjoint (conjugate transpose) of the QTensor.

        Returns:
            QTensor: A new QTensor that is the adjoint of this object.
        """
        logger.trace("[QTensor] QTensor.adjoint on {} qubits", self.nqubits)
        return QTensor(self._qtensor_cpp.adjoint())

    def conjugate(self) -> QTensor:
        """
        Compute the complex conjugate of the QTensor.

        Returns:
            QTensor: A new QTensor that is the complex conjugate of this object.
        """
        logger.trace("[QTensor] QTensor.conjugate computing complex conjugate on {} qubits", self.nqubits)
        return QTensor(self._qtensor_cpp.conjugate())

    def transpose(self) -> QTensor:
        """
        Compute the transpose of the QTensor.

        Returns:
            QTensor: A new QTensor that is the transpose of this object.
        """
        logger.trace("[QTensor] QTensor.transpose computing transpose on {} qubits", self.nqubits)
        return QTensor(self._qtensor_cpp.transpose())

    def dagger(self) -> QTensor:
        """
        Alias for adjoint() to provide a more familiar method name for quantum objects.

        Returns:
            QTensor: A new QTensor that is the adjoint of this object.
        """
        logger.trace("[QTensor] QTensor.dagger computing adjoint on {} qubits", self.nqubits)
        return self.adjoint()

    def trace(self) -> complex:
        """
        Compute the trace of the QTensor.

        Returns:
            complex: The trace of the QTensor.
        """
        logger.trace("[QTensor] QTensor.trace computing trace on {} qubits", self.nqubits)
        return self._qtensor_cpp.trace()

    def dot(self, other: QTensor) -> Number:
        """
        Compute the dot product (inner product) between this QTensor and another.

        For state vectors, this corresponds to the inner product. For operators, it corresponds to the Hilbert-Schmidt inner product.

        Args:
            other (QTensor): The other QTensor to compute the dot product with.

        Returns:
            Number: The computed dot product, which may be a complex number.
        """
        logger.trace("[QTensor] QTensor.dot computing inner product on {} qubits", self.nqubits)
        return self._qtensor_cpp.dot_python(other)

    def ptrace(self, keep: list[int]) -> QTensor:
        """
        Wrapper for backwards compatibility: see partial_trace().

        Args:
            keep (list[int]): A list of indices corresponding to the subsystems to retain.

        Returns:
            QTensor: A new QTensor representing the reduced density matrix for the subsystems specified in 'keep'.

        Raises:
            ValueError: If there are duplicate indices in the 'keep' list.
        """
        logger.trace("[QTensor] QTensor.ptrace keeping qubits {}", keep)
        as_set = set(keep)
        if len(as_set) != len(keep):
            raise ValueError("Duplicate indices in keep list")
        return self.partial_trace(set(keep))

    def partial_trace(self, keep: set[int]) -> QTensor:
        """
        Compute the partial trace over subsystems not in 'keep'.

        This method calculates the reduced density matrix by tracing out
        the subsystems that are not specified in the 'keep' parameter.

        Args:
            keep (set[int]): A set of indices corresponding to the subsystems to retain.

        Raises:
            ValueError: If the indices in 'keep' are out of range.

        Returns:
            QTensor: A new QTensor representing the reduced density matrix.
        """
        logger.trace("[QTensor] QTensor.partial_trace keeping qubits {}", keep)
        return QTensor(self._qtensor_cpp.partial_trace_python(list(set(keep))))

    def norm(self, order: NormTypes = "auto") -> float:
        """
        Compute the norm of the QTensor.

        If the order is left as "auto", the method will choose an appropriate norm based on the type of QTensor
        (i.e., trace for operators, frobenius for state vectors).
        Integers can also be supplied, where 1 corresponds to the L1 norm and 2 corresponds to the L2 (Frobenius) norm etc.
        Note that here "trace" refers to the trace of the matrix, whilst "nuclear" refers to the trace norm (sum of singular values).

        Args:
            order (Literal["auto", "frobenius", "trace", "l1", "l2", "inf", "nuclear"], optional): The order of the norm. Defaults to "auto".

        Returns:
            float: The computed norm of the QTensor.

        Raises:
            ValueError: If an unsupported norm order is specified.
        """
        logger.trace("[QTensor] QTensor.norm computing norm of order {} on {} qubits", order, self.nqubits)
        if isinstance(order, int):
            if order <= 0:
                raise ValueError("Norm order must be a positive integer")
            return self._qtensor_cpp.norm("l" + str(order))
        if order == "tr":
            return self._qtensor_cpp.norm("nuclear")
        return self._qtensor_cpp.norm(order)

    def eig(self) -> tuple[list[complex], list[QTensor]]:
        """
        Compute the eigendecomposition of the QTensor and return the eigenvalues and eigenvectors.
        The eigendecomposition is only computed once and cached for future use.

        Returns:
            tuple[list[complex], list[QTensor]]: A tuple containing a list of eigenvalues and a list of corresponding eigenvectors as QTensors.

        Raises:
            ValueError: If the QTensor is not a square matrix (i.e., not an operator).
        """
        logger.trace("[QTensor] QTensor.eig computing eigendecomposition on {} qubits", self.nqubits)
        self._qtensor_cpp.compute_eigendecomposition()
        return self.eigenvalues, self.eigenvectors

    def unit(self, order: NormTypes = "auto") -> QTensor:
        """
        Wrapper for backwards compatibility: see normalized().

        Args:
            order (NormTypes, optional): The order of the norm to use for normalization.

        Returns:
            QTensor: A new QTensor that is the normalized version of this object.
        """
        logger.trace("[QTensor] QTensor.unit normalizing with norm order {} on {} qubits", order, self.nqubits)
        return self.normalized(order)

    def normalized(self, order: NormTypes = "auto") -> QTensor:
        """
        Normalize the QTensor.

        Scales the QTensor so that its norm becomes 1, according to the specified norm order.
        See the norm() method for details on the supported norm orders and their behavior.

        Args:
            order (NormTypes, optional): The order of the norm to use for normalization.

        Raises:
            ValueError: If the norm of the QTensor is 0, making normalization impossible.

        Returns:
            QTensor: A new QTensor that is the normalized version of this object.
        """
        logger.trace("[QTensor] QTensor.normalized normalizing with norm order {} on {} qubits", order, self.nqubits)
        return QTensor(self._qtensor_cpp.normalized(order))

    def expm(self) -> QTensor:
        """
        Wrapper for backwards compatibility: see exponential().

        Returns:
            QTensor: A new QTensor representing the matrix exponential.
        """
        logger.trace("[QTensor] QTensor.expm computing matrix exponential on {} qubits", self.nqubits)
        return self.exp()

    def exp(self) -> QTensor:
        """
        Compute the matrix exponential of the QTensor.

        Returns:
            QTensor: A new QTensor representing the matrix exponential.
        """
        logger.trace("[QTensor] QTensor.exp computing matrix exponential on {} qubits", self.nqubits)
        return QTensor(self._qtensor_cpp.exp())

    def inverse(self) -> QTensor:
        """
        Compute the matrix inverse of the QTensor.

        Returns:
            QTensor: A new QTensor representing the matrix inverse.

        Raises:
            ValueError: If the QTensor is not invertible.
        """
        logger.trace("[QTensor] QTensor.inverse computing matrix inverse on {} qubits", self.nqubits)
        return QTensor(self._qtensor_cpp.inverse())

    def fidelity(self, other: QTensor) -> float:
        """
        Compute the fidelity between this QTensor and another QTensor.

        The fidelity is a measure of similarity between two quantum states or operators.
        For state vectors, it is defined as :math:`F(\\psi, \\phi) = |⟨\\psi|\\phi⟩|^2`.
        For density matrices, it is defined as :math:`F(\\rho, \\sigma) = (\\text{tr}(\\sqrt{\\sqrt{\\rho} \\sigma \\sqrt{\\rho}}))^2`.

        Args:
            other (QTensor): The other QTensor to compute the fidelity with.

        Returns:
            float: The fidelity between this QTensor and the other QTensor, ranging from 0 to 1.
        """
        logger.trace("[QTensor] QTensor.fidelity computing fidelity on {} qubits", self.nqubits)
        return self._qtensor_cpp.fidelity_python(other)

    def to_density_matrix(self, max_relative_correction: float = 0.1) -> QTensor:
        """
        Wrapper for backwards compatibility: see as_density_matrix().

        Returns:
            QTensor: A new QTensor representing the density matrix.
        """
        logger.trace("[QTensor] QTensor.to_density_matrix converting to density matrix on {} qubits", self.nqubits)
        return self.as_density_matrix(max_relative_correction=max_relative_correction)

    def as_density_matrix(self, max_relative_correction: float = 0.1) -> QTensor:
        """
        Convert the QTensor to a density matrix.

        If the QTensor represents a state vector (ket or bra), this method
        calculates the corresponding density matrix by taking the outer product.
        If the QTensor is already a density matrix, it is returned unchanged.
        The resulting density matrix is normalized.

        Raises:
            ValueError: If the QTensor is a scalar, as a density matrix cannot be derived.
            ValueError: If the QTensor is an operator that is not a density matrix.

        Returns:
            QTensor: A new QTensor representing the density matrix.
        """
        logger.trace("[QTensor] QTensor.as_density_matrix on {} qubits", self.nqubits)
        return QTensor(self._qtensor_cpp.as_density_matrix(get_settings().atol, max_relative_correction))

    def __add__(self, other: QTensor | Number) -> QTensor:
        logger.trace("[QTensor] QTensor.__add__ adding on {} qubits", self.nqubits)
        return QTensor(self._qtensor_cpp.add_python(other))

    def __radd__(self, other: QTensor | Number) -> QTensor:
        logger.trace("[QTensor] QTensor.__radd__ adding on {} qubits", self.nqubits)
        return self.__add__(other)

    def __sub__(self, other: QTensor) -> QTensor:
        logger.trace("[QTensor] QTensor.__sub__ subtracting on {} qubits", self.nqubits)
        return QTensor(self._qtensor_cpp.sub_python(other))

    def __mul__(self, other: QTensor | Number) -> QTensor:
        logger.trace("[QTensor] QTensor.__mul__ multiplying on {} qubits", self.nqubits)
        return QTensor(self._qtensor_cpp.mul_python(other))

    def __matmul__(self, other: QTensor) -> QTensor:
        logger.trace("[QTensor] QTensor.__matmul__ matrix multiplying on {} qubits", self.nqubits)
        return QTensor(self._qtensor_cpp.matmul_python(other))

    def __rmul__(self, other: QTensor | Number) -> QTensor:
        logger.trace("[QTensor] QTensor.__rmul__ multiplying on {} qubits", self.nqubits)
        return self.__mul__(other)

    def __repr__(self) -> str:
        return self._qtensor_cpp.as_string()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QTensor):
            return NotImplemented
        return self._qtensor_cpp.equals_python(other)

    def __truediv__(self, other: Number) -> QTensor:
        logger.trace("[QTensor] QTensor.__truediv__ dividing on {} qubits", self.nqubits)
        if isinstance(other, (int, float, complex)):
            return QTensor(self._qtensor_cpp.div(other))
        return NotImplemented

    def __hash__(self) -> int:
        return qili_hash(self.data, self.shape, self.nqubits)

    def __getitem__(self, index: tuple[int, int]) -> complex:
        row, col = index
        rows, cols = self.shape
        if row not in range(rows) or col not in range(cols):
            raise IndexError(f"Index {index} is out of range for a QTensor of shape {(rows, cols)}")
        return self._qtensor_cpp.coeff(row, col)

    @classmethod
    def tensor_product(cls, others: list[QTensor], qubits: list[list[int]] | None = None) -> QTensor:
        """
        Compute the tensor product of a list of QTensor.

        By default the factors are concatenated in the order given, so the first QTensor acts on the
        lowest-indexed qubits. If ``qubits`` is provided, the j-th qubit of ``others[k]`` is instead
        placed at qubit ``qubits[k][j]`` of the result. For example, ``tensor_product([a, b], qubits=[[1], [0, 2]])``
        places the single-qubit ``a`` on qubit 1 and the two-qubit ``b`` on qubits 0 and 2.

        Args:
            others (list[QTensor]): A list of QTensors to tensor product.
            qubits (list[list[int]] | None): For each QTensor, the qubits of the result it acts on. Together these
                must contain each index from 0 to the total number of qubits minus one exactly once.

        Returns:
            QTensor: A new QTensor representing the tensor product.

        Raises:
            ValueError: If ``qubits`` does not have one entry per QTensor, if an entry does not match the number of
                qubits of its QTensor, or if the entries are not a permutation of all qubits.
        """
        logger.trace("[QTensor] QTensor.tensor_product computing tensor product of {} tensors", len(others))
        if qubits is None:
            return QTensor(QTensorCpp.tensor_product_python(others))
        if len(qubits) != len(others):
            raise ValueError(f"Expected {len(others)} lists of qubits, one per QTensor, but got {len(qubits)}.")
        for other, other_qubits in zip(others, qubits):
            if len(other_qubits) != other.nqubits:
                raise ValueError(
                    f"QTensor with {other.nqubits} qubits cannot be placed on {len(other_qubits)} qubits {other_qubits}."
                )
        targets = [q for other_qubits in qubits for q in other_qubits]
        nqubits = len(targets)
        if sorted(targets) != list(range(nqubits)):
            raise ValueError(f"Qubits {qubits} must contain each index from 0 to {nqubits - 1} exactly once.")
        order = [0] * nqubits
        for source, target in enumerate(targets):
            order[target] = source
        return QTensor(QTensorCpp.tensor_product_python(others)).permute(order)

    @classmethod
    def ket(cls, *state: int) -> QTensor:
        """
        Create a ket state vector for a given basis state.

        Args:
            state (int): A variable number of integers representing the state of each qubit (e.g., 0, 1, 0 for a 3-qubit state).

        Returns:
            QTensor: A new QTensor representing the ket state.
        """
        logger.trace("[QTensor] QTensor.ket creating ket for state {}", state)
        return QTensor(QTensorCpp.ket_python(state))

    @classmethod
    def bra(cls, *state: int) -> QTensor:
        """
        Create a bra state vector for a given basis state.

        Args:
            state (int): A variable number of integers representing the state of each qubit (e.g., 0, 1, 0 for a 3-qubit state).

        Returns:
            QTensor: A new QTensor representing the bra state.
        """
        logger.trace("[QTensor] QTensor.bra creating bra for state {}", state)
        return QTensor(QTensorCpp.bra_python(state))

    @classmethod
    def zero(cls, nqubits: int) -> QTensor:
        """
        Create a QTensor representing the |0..0> statevector.

        Args:
            nqubits (int): The number of qubits, which determines the size of the zero statevector (2^nqubits x 1).

        Returns:
            QTensor: A new QTensor representing the zero statevector.
        """
        logger.trace("[QTensor] QTensor.zero creating zero statevector on {} qubits", nqubits)
        return QTensor(QTensorCpp.zero(nqubits))

    @classmethod
    def one(cls, nqubits: int) -> QTensor:
        """
        Create a QTensor representing the |1..1> statevector.

        Args:
            nqubits (int): The number of qubits, which determines the size of the one statevector (2^nqubits x 1).

        Returns:
            QTensor: A new QTensor representing the one statevector.
        """
        logger.trace("[QTensor] QTensor.one creating one statevector on {} qubits", nqubits)
        return QTensor(QTensorCpp.one(nqubits))

    @classmethod
    def identity(cls, nqubits: int) -> QTensor:
        """
        Create an identity of the specified dimension.

        Args:
            nqubits (int): The number of qubits, which determines the size of the identity matrix (2^nqubits x 2^nqubits).

        Returns:
            QTensor: A new QTensor representing the identity.
        """
        logger.trace("[QTensor] QTensor.identity creating identity on {} qubits", nqubits)
        return QTensor(QTensorCpp.identity(nqubits))

    @classmethod
    def ghz(cls, nqubits: int) -> QTensor:
        """
        Create a GHZ state for the specified number of qubits.

        Args:
            nqubits (int): The number of qubits in the GHZ state.

        Returns:
            QTensor: A new QTensor representing the GHZ state.
        """
        logger.trace("[QTensor] QTensor.ghz creating GHZ state on {} qubits", nqubits)
        return QTensor(QTensorCpp.ghz(nqubits))

    @classmethod
    def uniform(cls, nqubits: int) -> QTensor:
        """
        Create a uniform superposition state for the specified number of qubits.

        Args:
            nqubits (int): The number of qubits in the uniform superposition state.

        Returns:
            QTensor: A new QTensor representing the uniform superposition state.
        """
        logger.trace("[QTensor] QTensor.uniform creating uniform superposition state on {} qubits", nqubits)
        return QTensor(QTensorCpp.uniform(nqubits))

    @classmethod
    def w(cls, nqubits: int) -> QTensor:
        r"""
        Create a W state for the specified number of qubits.

        This is the equal superposition of all basis states with exactly one qubit in the :math:`|1⟩` state,
        e.g. :math:`(|001⟩ + |010⟩ + |100⟩) / \sqrt{3}` for three qubits.

        Args:
            nqubits (int): The number of qubits in the W state.

        Returns:
            QTensor: A new QTensor representing the W state.

        Raises:
            ValueError: If ``nqubits`` is less than one or more than 30.
        """
        logger.trace("[QTensor] QTensor.w creating W state on {} qubits", nqubits)
        return QTensor(QTensorCpp.w(nqubits))

    @classmethod
    def random(cls, nqubits: int, seed: int | None = None) -> QTensor:
        """
        Create a random normalized statevector for the specified number of qubits.

        The state is sampled uniformly over all pure states (i.e. from the Haar measure), so that it has no bias
        towards any particular region of the Hilbert space.

        Args:
            nqubits (int): The number of qubits in the random state.
            seed (int | None, optional): The random seed used to generate the state. If None, a random seed is generated.

        Returns:
            QTensor: A new QTensor representing the random state.

        Raises:
            ValueError: If ``nqubits`` is negative or more than 30.
        """
        if seed is None:
            seed = secrets.randbits(32)
        logger.trace("[QTensor] QTensor.random creating random state on {} qubits with seed {}", nqubits, seed)
        return QTensor(QTensorCpp.random(nqubits, seed % 2**32))

    @classmethod
    def basis_state(cls, n: int, N: int) -> QTensor:
        r"""
        Generate the n'th basis vector representation, on a N-size Hilbert space (N=2**num_qubits).

        This function creates a column vector (ket) representing the Fock state :math:`|n⟩` in a Hilbert space of dimension N.

        Args:
            n (int): The desired number state (from 0 to N-1).
            N (int): The dimension of the Hilbert space, has a value 2**num_qubits.

        Raises:
            ValueError: If n >= N.

        Returns:
            QTensor: A QTensor representing the n'th basis state on a N-size Hilbert space (N=2**num_qubits).
        """
        logger.trace("[QTensor] QTensor.basis_state creating basis state {} on Hilbert space of dimension {}", n, N)
        if not (0 <= n < N):
            raise ValueError(f"n must be in [0, {N - 1}]")
        # one nonzero at (row=n, col=0), value=1.0
        mat = csr_matrix(([1.0], ([n], [0])), shape=(N, 1))
        return QTensor(mat)

    def expand(self, nqubits: int) -> QTensor:
        if self.nqubits == nqubits:
            return copy(self)
        if self.nqubits > nqubits:
            raise ValueError("Can't scale QTensor down, only can scale it up.")
        logger.trace("[QTensor] QTensor.expand from {} to {} qubits", self.nqubits, nqubits)
        added_qubits = nqubits - self.nqubits
        identity = self.identity(added_qubits)
        return tensor_prod([self, identity])

    def permute(self, order: list[int]) -> QTensor:
        """
        Reorder the qubits of the QTensor.

        Qubit ``i`` of the result is qubit ``order[i]`` of this QTensor. For example, ``order=[1, 0, 2]`` swaps
        the first two qubits, and ``order=[2, 0, 1]`` moves the last qubit to the front. Works for kets, bras
        and operators.

        Args:
            order (list[int]): A permutation of the qubit indices ``0`` to ``nqubits - 1``.

        Returns:
            QTensor: A new QTensor with its qubits reordered.

        Raises:
            ValueError: If ``order`` is not a permutation of all qubit indices.
        """
        logger.trace("[QTensor] QTensor.permute reordering qubits to {}", order)
        return QTensor(self._qtensor_cpp.permute_python(order))

    def reset_qubits(self, qubits: set[int]) -> QTensor:
        """
        Reset the specified qubits to the :math:`|0⟩` state.

        This method applies a reset operation to the specified qubits, effectively tracing out those qubits and replacing them with :math:`|0⟩` states.

        Args:
            qubits (set[int]): A set of indices corresponding to the qubits to reset.

        Returns:
            QTensor: A new QTensor representing the state after resetting the specified qubits.
        """
        logger.trace("[QTensor] QTensor.reset_qubits resetting qubits {}", qubits)
        return QTensor(self._qtensor_cpp.reset_qubits_python(qubits))

    def probabilities(self) -> list[float]:
        """
        Compute the probabilities of measuring each basis state.

        This method calculates the probabilities of obtaining each basis state upon measurement, which is given by the squared magnitudes of the coefficients in the state vector (for kets) or the diagonal elements (for density matrices).

        Returns:
            np.ndarray: A 1D array containing the probabilities of measuring each basis state.
        """
        logger.trace("[QTensor] QTensor.probabilities computing measurement probabilities on {} qubits", self.nqubits)
        return self._qtensor_cpp.probabilities_python()

    def sample(self, nshots: int = 1000, seed: int | None = None) -> dict[str, int]:
        """
        Sample measurement outcomes in the computational basis.

        Args:
            nshots (int): The number of shots to draw. Defaults to 1000.
            seed (int | None): The random seed used for the sampling. If None, a random seed is generated.

        Returns:
            dict[str, int]: A mapping from bitstring (with qubit zero first) to the number of times it was obtained.

        Raises:
            ValueError: If nshots is not positive, if this QTensor is neither a ket, bra, nor operator, or if the
                probabilities do not form a valid distribution.
        """
        if seed is None:
            seed = secrets.randbelow(2**15)
        logger.trace(
            "[QTensor] QTensor.sample drawing {} samples on {} qubits with seed {}", nshots, self.nqubits, seed
        )
        return self._qtensor_cpp.sample_python(nshots, seed)

    def entropy_von_neumann(self) -> float:
        """
        Compute the von Neumann entropy of the QTensor.

        This method calculates the von Neumann entropy, which is defined as S(rho) = -Tr(rho log(rho)), where rho is the density matrix represented by the QTensor.

        Returns:
            float: The von Neumann entropy of the QTensor.
        """
        logger.trace("[QTensor] QTensor.entropy_von_neumann computing von Neumann entropy on {} qubits", self.nqubits)
        return self._qtensor_cpp.entropy_von_neumann()

    def entropy_renyi(self, alpha: float) -> float:
        """
        Compute the Rényi entropy of the QTensor for a given order alpha.

        This method calculates the Rényi entropy, which is defined as :math:`S_\\text{alpha}(\\rho) = (1/(1-\\alpha)) \\text{log}(\\text{tr}(\\rho^\\alpha))`,
        where rho is the density matrix represented by the QTensor and alpha is the order of the entropy.

        Args:
            alpha (float): The order of the Rényi entropy. Must be greater than 0 and not equal to 1.

        Returns:
            float: The Rényi entropy of the QTensor for the specified order alpha.
        """
        logger.trace(
            "[QTensor] QTensor.entropy_renyi computing Renyi entropy of order {} on {} qubits", alpha, self.nqubits
        )
        return self._qtensor_cpp.entropy_renyi(alpha)

    def entanglement_entropy(self, qubits: Iterable[int], alpha: float = 1.0) -> float:
        r"""
        Compute the entanglement entropy of the subsystem made of the given qubits.

        This is the entropy of the reduced density matrix :math:`\rho_A = \operatorname{tr}_B \rho` of the
        subsystem :math:`A`, with :math:`B` the remaining qubits. For :math:`\alpha = 1` it is the von Neumann
        entropy :math:`S(\rho_A) = -\operatorname{tr}(\rho_A \log \rho_A)`, and otherwise the Rényi entropy

        .. math::

            S_\alpha(\rho_A) = \frac{1}{1 - \alpha} \log \operatorname{tr}\!\left(\rho_A^\alpha\right),

        both using the natural logarithm, as :meth:`entropy_von_neumann` and :meth:`entropy_renyi` do. For a
        pure state it vanishes if and only if the state is a product across the cut, is symmetric under
        swapping :math:`A` and :math:`B`, and is at most :math:`\min(|A|, |B|) \log 2`. For a mixed state it is
        the entropy of the reduced state, which is no longer an entanglement measure on its own.

        Kets and bras never build the full density matrix: their amplitudes are reshaped into a
        :math:`2^{|A|} \times 2^{|B|}` matrix whose singular values are the Schmidt coefficients, so the cost is
        :math:`O(2^N \min(2^{|A|}, 2^{|B|}))` time and :math:`O(2^N)` memory. They are normalized internally.

        Example:
            .. code-block:: python

                from qilisdk.core.qtensor import QTensor

                bell = QTensor.ghz(2)
                print(bell.entanglement_entropy([0]))  # log(2) ≈ 0.693
                print(QTensor.zero(3).entanglement_entropy([0, 2]))  # 0.0

        Args:
            qubits (Iterable[int]): The distinct qubit indices making up the subsystem :math:`A`.
            alpha (float, optional): The Rényi order :math:`\alpha > 0`. Defaults to 1, the von Neumann entropy.

        Returns:
            float: The entanglement entropy :math:`S_\alpha(\rho_A)`.

        Raises:
            ValueError: If a qubit index is repeated, not an integer or out of range, if ``alpha`` is not positive,
                or if the QTensor is not a ket, bra or density matrix.
        """
        logger.trace(
            "[QTensor] QTensor.entanglement_entropy computing order {} entropy of qubits {} on {} qubits",
            alpha,
            qubits,
            self.nqubits,
        )
        return self._qtensor_cpp.entanglement_entropy_python(qubits, alpha)

    def magic(self, alpha: float = 2.0) -> float:
        r"""
        Compute the magic (non-stabilizerness) of a pure state via the stabilizer Rényi entropy (SRE).

        The SRE quantifies how far a pure state :math:`|\psi⟩` of :math:`N` qubits departs from the set of
        stabilizer states. For a Rényi index :math:`\alpha > 0`, :math:`\alpha \neq 1`, it is defined as

        .. math::

            M_\alpha(|\psi⟩) = \frac{1}{1 - \alpha}
                \log_2\!\left[\frac{1}{2^N} \sum_{P \in \mathcal{P}_N} ⟨\psi|P|\psi⟩^{2\alpha}\right],

        where the sum runs over all :math:`4^N` Pauli strings :math:`P`. The value :math:`\alpha = 1` is
        obtained via the limit :math:`\alpha \to 1`, giving the Shannon entropy of the Pauli distribution.
        The SRE is non-negative, vanishing if and only if :math:`|\psi⟩` is a stabilizer state, is invariant
        under Clifford unitaries, and is additive under tensor products.

        This is a numerically exact implementation of Algorithm 2 of
        `Sierant, Valles-Muns and Garcia-Saez, "Computing quantum magic of state vectors"
        <https://arxiv.org/abs/2601.07824>`_, which exploits the fast Walsh-Hadamard transform to evaluate
        the SRE in :math:`O(N\,4^N)` time and :math:`O(2^N)` memory, an exponential speedup over the naive
        :math:`O(8^N)` sweep over all Pauli strings.

        Args:
            alpha (float, optional): The Rényi index :math:`\alpha > 0`. Defaults to 2, the value for which
                the SRE is a stabilizer monotone and the most commonly used measure of magic.

        Returns:
            float: The stabilizer Rényi entropy :math:`M_\alpha(|\psi⟩)`.

        Raises:
            ValueError: If the QTensor is not a pure state (ket or bra), or if ``alpha`` is not positive.
        """
        return self._qtensor_cpp.magic(alpha)

    def commutator(self, other: QTensor) -> QTensor:
        """
        Compute the commutator [A, B] = AB - BA with another QTensor.

        Args:
            other (QTensor): The other QTensor to compute the commutator with.

        Returns:
            QTensor: A new QTensor representing the commutator.
        """
        logger.trace("[QTensor] QTensor.commutator computing commutator on {} qubits", self.nqubits)
        return QTensor(self._qtensor_cpp.commutator_python(other))

    def anticommutator(self, other: QTensor) -> QTensor:
        """
        Compute the anticommutator {A, B} = AB + BA with another QTensor.

        Args:
            other (QTensor): The other QTensor to compute the anticommutator with.

        Returns:
            QTensor: A new QTensor representing the anticommutator.
        """
        logger.trace("[QTensor] QTensor.anticommutator computing anticommutator on {} qubits", self.nqubits)
        return QTensor(self._qtensor_cpp.anticommutator_python(other))

    def pow(self, exponent: float) -> QTensor:
        """
        Compute the integer power of the QTensor.

        Args:
            exponent (float): The exponent to raise the QTensor to.

        Returns:
            QTensor: A new QTensor representing the result of raising this QTensor to the given power.

        Raises:
            ValueError: If the exponent is not a real number.
        """
        logger.trace("[QTensor] QTensor.pow raising to power {} on {} qubits", exponent, self.nqubits)
        if not isinstance(exponent, (int, float)):
            raise ValueError("Exponent must be a real number")
        return QTensor(self._qtensor_cpp.pow(exponent))

    def sqrt(self) -> QTensor:
        """
        Compute the matrix square root of the QTensor.

        Returns:
            QTensor: A new QTensor representing the matrix square root.
        """
        logger.trace("[QTensor] QTensor.sqrt computing matrix square root on {} qubits", self.nqubits)
        return QTensor(self._qtensor_cpp.sqrt())

    def rank(self) -> int:
        """
        Compute the rank of the QTensor.

        Returns:
            int: The rank of the QTensor.
        """
        logger.trace("[QTensor] QTensor.rank computing rank on {} qubits", self.nqubits)
        return self._qtensor_cpp.rank()

    def log(self) -> QTensor:
        """
        Compute the matrix logarithm of the QTensor.

        Returns:
            QTensor: A new QTensor representing the matrix logarithm.
        """
        logger.trace("[QTensor] QTensor.log computing matrix logarithm on {} qubits", self.nqubits)
        return QTensor(self._qtensor_cpp.log())

    @property
    def eigenvalues(self) -> list[Number]:
        """
        Get the eigenvalues of the QTensor.
        Note that this computes the eigendecomposition if it has not already been computed and cached.

        Returns:
            list[Number]: A list of eigenvalues of the QTensor.
        """
        logger.trace("[QTensor] QTensor.eigenvalues computing eigenvalues on {} qubits", self.nqubits)
        self._qtensor_cpp.compute_eigendecomposition()
        return self._qtensor_cpp.get_eigenvalues_python()

    @property
    def eigenvectors(self) -> list[QTensor]:
        """
        Get the eigenvectors of the QTensor.
        Note that this computes the eigendecomposition if it has not already been computed and cached.

        Returns:
            list[QTensor]: A list of QTensor objects representing the eigenvectors of the QTensor.
        """
        logger.trace("[QTensor] QTensor.eigenvectors computing eigenvectors on {} qubits", self.nqubits)
        self._qtensor_cpp.compute_eigendecomposition()
        return [QTensor(vec) for vec in self._qtensor_cpp.get_eigenvectors_python()]

    def expectation_value(self, other: QTensor | Hamiltonian, nshots: int = 0, seed: int | None = None) -> complex:
        """
        Compute the expectation value of another QTensor with respect to this QTensor.

        For state vectors, this corresponds to :math:`⟨\\psi|O|\\psi⟩`. For operators, it corresponds to :math:`\\text{tr}(\\rho O)`.

        With nshots > 0 the expectation value is estimated with shot noise. A QTensor observable is measured in its own
        eigenbasis, computing and caching its eigendecomposition if needed, whereas a Hamiltonian observable is handled
        matrix-free by measuring each of its Pauli terms with nshots shots.

        Args:
            other (QTensor | Hamiltonian): The other QTensor or Hamiltonian to compute the expectation value with.
            nshots (int, optional): The number of shots to use for a stochastic estimation of the expectation value. If 0 or negative, the exact expectation value is computed using the trace formula.
            seed (int | None, optional): The random seed used for the shot sampling. If None, a random seed is generated.

        Returns:
            complex: The computed expectation value, which may be a complex number.
        """
        logger.trace(
            "[QTensor] QTensor.expectation_value computing expectation value with {} shots on {} qubits",
            nshots,
            self.nqubits,
        )
        # The C++ generator takes a 32-bit seed, so reduce larger or negative seeds into that range
        return self._qtensor_cpp.expectation_value_python(other, nshots, None if seed is None else seed % 2**32)

    def otoc(self, w: QTensor | Hamiltonian, v: QTensor | Hamiltonian, state: QTensor | None = None) -> complex:
        """
        Compute the out-of-time-ordered correlator (OTOC) for the evolution described by this unitary.

        With this QTensor as the evolution unitary :math:`U` and :math:`W(t) = U^\\dagger W U` the Heisenberg-evolved
        :math:`W`, the OTOC is

        .. math::

            F = \\langle W(t)^\\dagger V^\\dagger W(t) V \\rangle,

        evaluated in ``state`` (a ket or a density matrix), or at infinite temperature as
        :math:`\\text{tr}(W(t)^\\dagger V^\\dagger W(t) V) / 2^n` when ``state`` is None. For unitary Hermitian
        :math:`W` and :math:`V` (e.g. Pauli operators) the squared commutator is
        :math:`\\langle |[W(t), V]|^2 \\rangle = 2(1 - \\text{Re}\\,F)`, so :math:`F` starts at 1 for operators on
        different qubits and decays as :math:`W(t)` spreads onto the support of :math:`V` (information scrambling).

        The calculation is exact and uses dense matrices, so it is intended for small systems. This QTensor is assumed
        to be unitary and is not checked. To compute OTOCs directly from a circuit or a time-independent Hamiltonian,
        see :meth:`~qilisdk.digital.circuit.Circuit.otoc` and :meth:`~qilisdk.analog.hamiltonian.Hamiltonian.otoc`.

        Example:
            .. code-block:: python

                from qilisdk.analog import Z
                from qilisdk.digital import CNOT, H, Circuit

                circuit = Circuit(2)
                circuit.add(H(0))
                circuit.add(CNOT(0, 1))
                # W(t) = U† Z(1) U = X(0) Z(1) anticommutes with V = Z(0), so F = -1
                F = circuit.to_qtensor().otoc(w=Z(1), v=Z(0))

        Args:
            w (QTensor | Hamiltonian): The operator :math:`W` evolved in time. A Hamiltonian is expanded to this QTensor's qubits.
            v (QTensor | Hamiltonian): The static probe operator :math:`V`. A Hamiltonian is expanded to this QTensor's qubits.
            state (QTensor | None): A ket or density matrix to evaluate the OTOC in. If None, the infinite-temperature
                OTOC is returned.

        Returns:
            complex: The OTOC value.

        Raises:
            ValueError: If this QTensor is not a square operator, or if ``w``, ``v`` or ``state`` do not match its
                number of qubits.
        """
        if not self.is_operator():
            raise ValueError(f"The OTOC must be computed on a square evolution operator, got shape {self.shape}")
        logger.trace("[QTensor] QTensor.otoc computing OTOC on {} qubits", self.nqubits)
        unitary = np.asarray(self.dense(), dtype=np.complex128)
        w_t = unitary.conj().T @ _otoc_operator(w, self.nqubits, "w") @ unitary
        return _otoc_from_heisenberg(w_t, _otoc_operator(v, self.nqubits, "v"), _otoc_state(state, self.nqubits))

    def __getstate__(self) -> dict[str, csr_matrix]:
        """
        Get the state of the QTensor for pickling.

        Returns:
            dict: A dictionary containing the state of the QTensor for serialization.
        """
        return {"data": self.data}

    def __setstate__(self, state: dict[str, csr_matrix]) -> None:
        """
        Set the state of the QTensor from a pickled state.

        Args:
            state (dict): A dictionary containing the state of the QTensor for deserialization.
        """
        self.__init__(state["data"])

    def draw(self, style: QTensorStyle | None = None, filepath: str | None = None) -> None:
        """
        Render the QTensor on the Bloch sphere with Matplotlib and optionally save it to a file.

        Only single-qubit QTensors can be drawn, either as a state vector (ket or bra) or as a density matrix, the
        latter allowing one qubit of a larger state to be drawn after reducing it with
        :meth:`~qilisdk.core.qtensor.QTensor.partial_trace`. The arrow is the Bloch vector
        (tr(rho X), tr(rho Y), tr(rho Z)), so a mixed state sits inside the sphere rather than on its surface.
        The state is rendered using the provided style configuration. If ``filepath`` is
        given, the resulting figure is saved to disk (the output format is inferred
        from the file extension, e.g. ``.png``, ``.pdf``, ``.svg``).

        Args:
            style (QTensorStyle | None): Visual style configuration applied to the plot.
                If not provided, the default :class:`QTensorStyle` is used.
            filepath (str | None): Destination file path for the rendered figure.
                If ``None``, the figure is not saved.
        """
        from qilisdk.utils.visualization.qtensor_renderers import (  # ruff:ignore[import-outside-top-level]
            MatplotlibQTensorRenderer,
        )

        renderer = MatplotlibQTensorRenderer(self, style=style or QTensorStyle())
        renderer.plot()
        if filepath:
            renderer.save(filepath)
        renderer.show()


def _otoc_operator(operator: QTensor | Hamiltonian, nqubits: int, name: str) -> np.ndarray:
    """
    Convert an OTOC operator to a dense matrix on ``nqubits`` qubits.

    Args:
        operator (QTensor | Hamiltonian): The operator; a Hamiltonian is expanded to ``nqubits`` qubits.
        nqubits (int): The number of qubits of the evolution.
        name (str): The argument name, used in error messages.

    Returns:
        np.ndarray: The dense complex128 matrix.

    Raises:
        ValueError: If the operator is not a square matrix on ``nqubits`` qubits.
    """
    if not isinstance(operator, QTensor) and operator.nqubits > nqubits:
        raise ValueError(f"{name} acts on {operator.nqubits} qubits, but the evolution only has {nqubits} qubits")
    tensor = operator if isinstance(operator, QTensor) else operator.to_qtensor(nqubits)
    dim = 2**nqubits
    if tensor.shape != (dim, dim):
        raise ValueError(f"{name} must be a {dim}x{dim} operator on {nqubits} qubits, got shape {tensor.shape}")
    return np.asarray(tensor.dense(), dtype=np.complex128)


def _otoc_state(state: QTensor | None, nqubits: int) -> np.ndarray | None:
    """
    Convert an OTOC state to a dense ket or density matrix on ``nqubits`` qubits.

    Args:
        state (QTensor | None): A ket, a density matrix, or None for infinite temperature.
        nqubits (int): The number of qubits of the evolution.

    Returns:
        np.ndarray | None: The dense complex128 state, or None.

    Raises:
        ValueError: If the state is not a ket or a density matrix on ``nqubits`` qubits.
    """
    if state is None:
        return None
    dim = 2**nqubits
    if state.shape not in {(dim, 1), (dim, dim)}:
        raise ValueError(f"The state must be a ket or a density matrix on {nqubits} qubits, got shape {state.shape}")
    return np.asarray(state.dense(), dtype=np.complex128)


def _otoc_from_heisenberg(w_t: np.ndarray, v: np.ndarray, state: np.ndarray | None) -> complex:
    """
    Evaluate :math:`\\langle W(t)^\\dagger V^\\dagger W(t) V \\rangle` from the Heisenberg-evolved ``w_t``.

    The correlator operator equals :math:`B^\\dagger A` with :math:`A = W(t) V` and :math:`B = V W(t)`, so it is
    evaluated as an inner product without forming the full product.

    Args:
        w_t (np.ndarray): The Heisenberg-evolved operator :math:`W(t)`, in the same basis as ``v`` and ``state``.
        v (np.ndarray): The probe operator :math:`V`.
        state (np.ndarray | None): A ket, a density matrix, or None for the infinite-temperature average.

    Returns:
        complex: The OTOC value.
    """
    if state is None:
        return complex(np.vdot(v @ w_t, w_t @ v) / w_t.shape[0])
    if state.shape[1] == 1:
        return complex(np.vdot(v @ (w_t @ state), w_t @ (v @ state)))
    return complex(np.vdot(v @ w_t, w_t @ v @ state))


def ket(*state: int) -> QTensor:
    """
    Wrapper for backwards compatibility: see QTensor.ket().

    Args:
        state (int): A sequence of integers representing the state of each qubit (e.g., 0, 1, 0, 1 for a 4-qubit state).

    Returns:
        QTensor: A new QTensor representing the ket state.
    """
    return QTensor.ket(*state)


def bra(*state: int) -> QTensor:
    """
    Wrapper for backwards compatibility: see QTensor.bra().

    Args:
        state (int): A sequence of integers representing the state of each qubit (e.g., 0, 1, 0, 1 for a 4-qubit state).

    Returns:
        QTensor: A new QTensor representing the bra state.
    """
    return QTensor.bra(*state)


def expect_val(operator: QTensor | Hamiltonian, state: QTensor, nshots: int = 0, seed: int | None = None) -> complex:
    """
    Wrapper for backwards compatibility: see QTensor.expectation_value().

    Args:
        state (QTensor): The state vector or density matrix to compute the expectation value with respect to.
        operator (QTensor): The operator for which to compute the expectation value.
        nshots (int, optional): The number of shots to use for a stochastic estimation of the expectation value. If 0 or negative, the exact expectation value is computed using the trace formula.
        seed (int | None, optional): The random seed used for the shot sampling. If None, a random seed is generated.

    Returns:
        complex: The computed expectation value, which may be a complex number.
    """
    return state.expectation_value(operator, nshots, seed)


def tensor_prod(states: list[QTensor], qubits: list[list[int]] | None = None) -> QTensor:
    """
    Wrapper for backwards compatibility: see QTensor.tensor_product().

    Args:
        states (list[QTensor]): A list of QTensors to tensor product.
        qubits (list[list[int]] | None): For each QTensor, the qubits of the result it acts on.

    Returns:
        QTensor: A new QTensor representing the tensor product.
    """
    return QTensor.tensor_product(states, qubits)


def reset_qubits(state: QTensor, qubits: list[int]) -> QTensor:
    """
    Wrapper for backwards compatibility: see QTensor.reset_qubits().

    Args:
        state (QTensor): The quantum state to reset qubits in.
        qubits (list[int]): A list of indices corresponding to the qubits to reset.

    Returns:
        QTensor: A new QTensor representing the state after resetting the specified qubits.
    """
    return state.reset_qubits(set(qubits))


def zero(nqubits: int) -> QTensor:
    """
    Wrapper for backwards compatibility: see QTensor.zero().

    Args:
        nqubits (int): The number of qubits, which determines the size of the zero statevector (2^nqubits x 1).

    Returns:
        QTensor: A new QTensor representing the zero statevector.
    """
    return QTensor.zero(nqubits)


def basis_state(n: int, N: int) -> QTensor:
    r"""
    Wrapper for backwards compatibility: see QTensor.basis_state().

    Args:
        n (int): The desired number state (from 0 to N-1).
        N (int): The dimension of the Hilbert space, has a value 2**num_qubits.

    Returns:
        QTensor: A QTensor representing the \|n⟩'th basis state on a N-size Hilbert space (N=2**num_qubits).
    """
    return QTensor.basis_state(n, N)


def identity(nqubits: int) -> QTensor:
    """
    Wrapper for QTensor.identity().

    Args:
        nqubits (int): The number of qubits in the identity operator.

    Returns:
        QTensor: A QTensor representing the identity operator of the specified dimension.
    """
    return QTensor(QTensorCpp.identity(nqubits))


def ghz(nqubits: int) -> QTensor:
    """
    Wrapper for QTensor.ghz().

    Args:
        nqubits (int): The number of qubits in the GHZ state.

    Returns:
        QTensor: A QTensor representing the GHZ state for the specified number of qubits.
    """
    return QTensor(QTensorCpp.ghz(nqubits))
