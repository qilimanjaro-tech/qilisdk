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


from __future__ import annotations

import cmath
import math
from copy import deepcopy
from typing import TYPE_CHECKING, Any, ClassVar, TypeGuard

import numpy as np
from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Callable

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
    BasicGate,
    Circuit,
    Gate,
    H,
    I,
    X,
    Y,
    Z,
)
from qilisdk.digital.exceptions import GateHasNoMatrixError
from qilisdk.digital.gates import Adjoint, Barrier, Controlled, M

from .circuit_transpiler_pass import CircuitTranspilerPass
from .numeric_helpers import _EPS, _round_float, _wrap_angle


def _is_controlled(gate: Gate) -> TypeGuard[Controlled[BasicGate]]:
    return isinstance(gate, Controlled)


def _is_adjoint(gate: Gate) -> TypeGuard[Adjoint[BasicGate]]:
    return isinstance(gate, Adjoint)


def _first_nonzero_phase(unitary: np.ndarray) -> float:
    """Return the phase of the first non-zero matrix entry.

    Args:
        unitary (np.ndarray): Matrix to inspect.

    Returns:
        float: Phase angle of the first entry whose modulus is greater than
            `_EPS`. Returns `0.0` when no such entry exists.
    """
    # phase of the first element with |.| > EPS
    for z in np.ravel(unitary, order="K"):
        val = complex(z)
        if abs(val) > _EPS:
            return cmath.phase(val)
    return 0.0


def _wrap_angle_4pi(angle: float) -> float:
    """Wrap an angle to the (-2*pi, 2*pi] range to preserve spinor sign.

    Args:
        angle (float): Angle value in radians.

    Returns:
        float: Angle mapped into the open-closed interval (-2*pi, 2*pi].
    """
    two_pi = 2.0 * math.pi
    wrapped = (angle + two_pi) % (4.0 * math.pi) - two_pi
    if wrapped <= -two_pi:
        wrapped = two_pi
    return wrapped


def _angle_pair(angle: float, *, wrap_fn: Callable[[float], float], exact_phase: bool) -> tuple[float, float]:
    """Wrap an angle and compute its inverse angle for cancellation matching.

    Args:
        angle (float): Gate rotation angle in radians.
        wrap_fn (Callable[[float], float]): Wrapping function for the gate's period.
        exact_phase (bool): When True, wrap the negated angle directly to preserve phase.

    Returns:
        tuple[float, float]: Pair `(wrapped_angle, inverse_angle)`.
    """
    wrapped = wrap_fn(angle)
    inv = wrap_fn(-angle) if exact_phase else -wrapped
    return (wrapped, inv)


def _matrix_signature(unitary: np.ndarray) -> tuple[tuple[float, float], ...]:
    """Return a rounded hashable signature preserving the exact matrix phase.

    Args:
        unitary (np.ndarray): Matrix to convert into a hashable signature.

    Returns:
        tuple[tuple[float, float], ...]: Flattened sequence of rounded
            `(real, imag)` entries. Returns an empty tuple for empty input matrices.
    """
    if unitary.size == 0:
        return ()
    return tuple((_round_float(z.real), _round_float(z.imag)) for z in unitary.reshape(-1))


def _dephased_signature(unitary: np.ndarray) -> tuple[tuple[float, float], ...]:
    """Return a rounded signature that is invariant to global phase.

    Args:
        unitary (np.ndarray): Matrix to convert into a hashable signature.

    Returns:
        tuple[tuple[float, float], ...]: Flattened sequence of rounded
            `(real, imag)` entries after removing global phase. Returns an empty
            tuple for empty input matrices.
    """
    if unitary.size == 0:
        return ()
    phi = _first_nonzero_phase(unitary)
    return _matrix_signature(unitary * np.exp(-1j * phi))


def _try_matrix(g: Gate) -> np.ndarray | None:
    """Safely fetch a gate matrix when available.

    Args:
        g (Gate): Gate whose matrix representation is requested.

    Returns:
        np.ndarray | None: Gate matrix, or `None` when the gate does not expose
            a matrix.
    """
    try:
        return g.matrix.dense()
    except GateHasNoMatrixError:
        return None


# ------------------------ Canonical keys for matching ------------------------


class CancelIdentityPairsPass(CircuitTranspilerPass):
    """
    Cancel pairs of gates whose product is identity (up to global phase), across
    disjoint-qubit operations. Runs to a fixed point.

    It handles:
      • Involutions: H, X, Y, Z, CNOT, CZ, SWAP (gate; same gate cancels).
      • Parameter inverses: RX(θ)/RY(θ)/RZ(φ)/U1(φ) with negative angles;
        U3(θ,φ,λ) with U3(-θ, -λ, -φ).
      • Adjoint pairing: G with Adjoint(G).
      • Controlled^k: Controlled^k(U) with Controlled^k(U†), same controls/target.
      • Fallback: any two gates with matrix product ≈ identity (on the same qubits).

    Blocking:
      • Any operation that touches a qubit clears any pending candidate on that qubit.
      • Operations on disjoint qubits do not block.

    Notes:
      • `I` is dropped immediately.
      • For symmetric 2Q gates (CZ, SWAP) we normalize the qubit key to an unordered pair
        so CZ(a,b) cancels with CZ(b,a).
      • Measurements (M) and barriers block cancellation across them on their qubits.
    """

    # Self-inverse (involution) gate classes we recognize cheaply
    _INVOLUTION_TYPES: ClassVar[tuple[type[Gate], ...]] = (H, X, Y, Z, CNOT, CZ, SWAP)
    _SYMMETRIC_TWO_QUBIT_ARITY: ClassVar[int] = 2

    def run(self, circuit: Circuit) -> Circuit:
        """Cancel inverse gate pairs until no more cancellations are possible.

        Args:
            circuit (Circuit): Input circuit that is not mutated.

        Returns:
            Circuit: New circuit with cancellable identity pairs removed.
        """
        gates = list(circuit.gates)
        logger.debug("[CancelIdentityPairsPass] Running on circuit with {} gates", len(gates))

        sweep = 0
        while True:
            sweep += 1
            stack: dict[tuple[Any, tuple[int, ...]], int] = {}
            to_delete: set[int] = set()

            for idx, g in enumerate(gates):
                # Drop identities immediately
                if isinstance(g, I):
                    to_delete.add(idx)
                    continue

                # Measurements and barriers just block
                if isinstance(g, (M, Barrier)):
                    self._block_overlapping(stack, g.qubits)
                    continue

                # Compute keys
                qkey = self._qubits_key(g)
                fkey, invkey = self._forward_inverse_keys(g)

                if fkey is None:
                    # Unknown gate with no matrix; just block
                    self._block_overlapping(stack, g.qubits)
                    continue

                # If we previously saw an inverse on these qubits, cancel both
                inv_lookup = (invkey, qkey)
                if inv_lookup in stack:
                    prev_idx = stack.pop(inv_lookup)
                    to_delete.update((prev_idx, idx))
                    logger.trace(
                        "[CancelIdentityPairsPass] Cancelling inverse pair at indices {} and {} on qubits {}",
                        prev_idx,
                        idx,
                        qkey,
                    )
                    # Do not push current; pair is canceled
                    continue

                # Otherwise, this gate becomes the current candidate on these qubits
                self._block_overlapping(stack, g.qubits)
                stack[fkey, qkey] = idx

            if not to_delete:
                break

            logger.debug("[CancelIdentityPairsPass] Sweep {} removed {} gates", sweep, len(to_delete))
            gates = [gate for i, gate in enumerate(gates) if i not in to_delete]

        logger.debug(
            "[CancelIdentityPairsPass] Reached fixed point after {} sweeps, {} gates remain", sweep, len(gates)
        )

        # Build new circuit (deepcopy to avoid Parameter sharing)
        out = Circuit(circuit.nqubits)
        for g in gates:
            out.add(deepcopy(g))

        self.append_circuit_to_context(out)
        return out

    # ----------------- key builders -----------------

    @staticmethod
    def _qubits_key(g: Gate) -> tuple[int, ...]:
        """Build the qubit key used for candidate matching.

        Args:
            g (Gate): Gate being considered for cancellation.

        Returns:
            tuple[int, ...]: Normalized qubit tuple. For symmetric 2-qubit
                gates (`CZ`, `SWAP`) the pair is sorted; otherwise gate qubit
                order is preserved.
        """
        qs = g.qubits
        if isinstance(g, (CZ, SWAP)) and len(qs) == CancelIdentityPairsPass._SYMMETRIC_TWO_QUBIT_ARITY:
            a, b = qs
            return (a, b) if a < b else (b, a)
        # For Controlled (non-CZ), direction matters, so keep order (controls then targets)
        return qs

    def _forward_inverse_keys(self, g: Gate) -> tuple[Any | None, Any | None]:
        """
        Compute forward and inverse matching keys for a gate.

        Args:
            g (Gate): Gate to encode.

        Returns:
            tuple[Any | None, Any | None]: Pair `(forward_key, inverse_key)`.
                Keys are hashable descriptors of the unitary up to global phase.
                Returns `(None, None)` when no key can be derived and the gate
                should be treated as a barrier.
        """
        return self._forward_inverse_keys_with_phase(g, exact_phase=False)

    @staticmethod
    def _rotation_keys(
        tag: str,
        angle: float,
        *,
        wrap_fn: Callable[[float], float],
        exact_phase: bool,
    ) -> tuple[tuple[str, float], tuple[str, float]]:
        """Build forward and inverse keys for a single-angle rotation gate.

        Args:
            tag (str): Gate type identifier (for example `"RX"`, `"RY"`, `"RZ"`, or `"U1"`).
            angle (float): Rotation angle in radians.
            wrap_fn (Callable[[float], float]): Wrapping function for the gate's period.
            exact_phase (bool): When True, preserve the exact global phase.

        Returns:
            tuple[tuple[str, float], tuple[str, float]]: Pair `(forward_key, inverse_key)`.
        """
        a, inv_a = _angle_pair(angle, wrap_fn=wrap_fn, exact_phase=exact_phase)
        return ((tag, _round_float(a)), (tag, _round_float(inv_a)))

    @staticmethod
    def _u3_keys(
        theta: float,
        inv_theta: float,
        phi: float,
        gamma: float,
        *,
        exact_phase: bool,
    ) -> tuple[tuple[str, float, float, float], tuple[str, float, float, float]]:
        """Build forward and inverse U3 keys from theta values and raw phi/gamma angles.

        Args:
            theta (float): Wrapped forward theta angle.
            inv_theta (float): Wrapped inverse theta angle.
            phi (float): Raw phi angle in radians.
            gamma (float): Raw gamma angle in radians.
            exact_phase (bool): When True, preserve the exact global phase.

        Returns:
            tuple[tuple[str, float, float, float], tuple[str, float, float, float]]: Pair
                `(forward_key, inverse_key)` using `U3(θ, φ, λ)† = U3(-θ, -λ, -φ)`.
        """
        wrapped_phi, inv_gamma = _angle_pair(phi, wrap_fn=_wrap_angle, exact_phase=exact_phase)
        wrapped_gamma, inv_phi = _angle_pair(gamma, wrap_fn=_wrap_angle, exact_phase=exact_phase)
        return (
            ("U3", _round_float(theta), _round_float(wrapped_phi), _round_float(wrapped_gamma)),
            ("U3", _round_float(inv_theta), _round_float(inv_phi), _round_float(inv_gamma)),
        )

    @classmethod
    def _parametric_gate_keys(cls, g: Gate, *, exact_phase: bool) -> tuple[Any, Any] | None:
        """Build forward and inverse keys for built-in parameterized 1-qubit gates.

        Args:
            g (Gate): Gate to encode.
            exact_phase (bool): When True, distinguish gates differing by a global phase.

        Returns:
            tuple[Any, Any] | None: Pair `(forward_key, inverse_key)` for `RX`, `RY`, `RZ`,
                `U1`, `U2`, or `U3`, or `None` for other gates.
        """
        wrap_rot = _wrap_angle_4pi if exact_phase else _wrap_angle

        if isinstance(g, RX):
            return cls._rotation_keys("RX", g.theta, wrap_fn=wrap_rot, exact_phase=exact_phase)
        if isinstance(g, RY):
            return cls._rotation_keys("RY", g.theta, wrap_fn=wrap_rot, exact_phase=exact_phase)
        if isinstance(g, RZ):
            return cls._rotation_keys("RZ", g.phi, wrap_fn=wrap_rot, exact_phase=exact_phase)
        if isinstance(g, U1):
            return cls._rotation_keys("U1", g.phi, wrap_fn=_wrap_angle, exact_phase=exact_phase)
        if isinstance(g, U2):
            # Treat via U3 equivalence: U2(phi,gamma) == U3(pi/2, phi, gamma)
            theta = math.pi / 2.0
            return cls._u3_keys(theta, -theta, g.phi, g.gamma, exact_phase=exact_phase)
        if isinstance(g, U3):
            theta, inv_theta = _angle_pair(g.theta, wrap_fn=wrap_rot, exact_phase=exact_phase)
            return cls._u3_keys(theta, inv_theta, g.phi, g.gamma, exact_phase=exact_phase)
        return None

    def _controlled_keys(self, g: Controlled[BasicGate], *, exact_phase: bool) -> tuple[Any | None, Any | None]:
        """Build forward and inverse keys for a controlled gate, preserving target global phase.

        Args:
            g (Controlled[BasicGate]): Controlled gate to encode.
            exact_phase (bool): When True, preserve the global phase of the full controlled gate.

        Returns:
            tuple[Any | None, Any | None]: Pair `(forward_key, inverse_key)`, or
                `(None, None)` when no key can be derived.
        """
        k = len(g.control_qubits)
        if type(self) is not CancelIdentityPairsPass:
            base_f, _ = self._forward_inverse_keys(g.basic_gate)
            if base_f is None:
                return self._matrix_keys(g, exact_phase=exact_phase)
        f_base, inv_base = self._forward_inverse_keys_with_phase(g.basic_gate, exact_phase=True)
        if f_base is None:
            # Fallback to matrix signature
            return self._matrix_keys(g, exact_phase=exact_phase)
        return (("C", k, f_base), ("C", k, inv_base))

    def _forward_inverse_keys_with_phase(self, g: Gate, *, exact_phase: bool) -> tuple[Any | None, Any | None]:
        """Compute forward and inverse matching keys, optionally preserving global phase.

        Args:
            g (Gate): Gate to encode.
            exact_phase (bool): When True, distinguish gates differing by a global phase.

        Returns:
            tuple[Any | None, Any | None]: Pair `(forward_key, inverse_key)`, or
                `(None, None)` when no key can be derived.
        """
        # Self-inverse classes (no parameters): all square to +I exactly
        if isinstance(g, self._INVOLUTION_TYPES):
            # CZ/SWAP handled by unordered qubit key; CNOT is directional and self-inverse
            tag = type(g).__name__
            return (("INV", tag), ("INV", tag))

        # Parameterized rotations (RX, RY, RZ, U3 have period 4*pi; 2*pi flips global sign)
        parametric_keys = self._parametric_gate_keys(g, exact_phase=exact_phase)
        if parametric_keys is not None:
            return parametric_keys

        # Adjoint wrapper: swap forward/inverse of the base
        if _is_adjoint(g):
            f, inv = self._forward_inverse_keys_with_phase(g.basic_gate, exact_phase=exact_phase)
            return (inv, f)

        # Controlled: global phase of the target becomes a relative phase on the controls
        if _is_controlled(g):
            return self._controlled_keys(g, exact_phase=exact_phase)

        # Generic w/ matrix fallback (includes Exponential, unknown 1Q BasicGate, etc.)
        return self._matrix_keys(g, exact_phase=exact_phase)

    @staticmethod
    def _matrix_keys(g: Gate, *, exact_phase: bool = False) -> tuple[Any | None, Any | None]:
        """Build matrix-derived fallback keys for generic gates.

        Args:
            g (Gate): Gate to encode from matrix data.
            exact_phase (bool): When True, preserve the global phase of the unitary.

        Returns:
            tuple[Any | None, Any | None]: Pair of keys for `U` and `U^\u2020`,
                or `(None, None)` if no matrix is available.
        """
        U = _try_matrix(g)
        if U is None:
            return (None, None)
        sig_fn = _matrix_signature if exact_phase else _dephased_signature
        sig = sig_fn(U)
        sig_inv = sig_fn(U.conj().T)
        return (("U", sig), ("U", sig_inv))

    # ----------------- blocking policy -----------------

    @staticmethod
    def _block_overlapping(
        stack: dict[tuple[Any, tuple[int, ...]], int],
        qubits: tuple[int, ...],
    ) -> None:
        """Drop pending candidates that overlap with blocked qubits.

        Args:
            stack (dict[tuple[Any, tuple[int, ...]], int]): Pending candidate
                map keyed by `(gate_key, qubit_key)` and valued by gate index.
            qubits (tuple[int, ...]): Qubits touched by the current operation.
        """
        if not qubits:
            stack.clear()
            return
        touched = set(qubits)
        for k in list(stack.keys()):
            _, k_qubits = k
            if touched.intersection(k_qubits):
                stack.pop(k, None)
