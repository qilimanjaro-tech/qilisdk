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
import ast
import math
import re
from pathlib import Path

from loguru import logger

from qilisdk.digital.circuit import Circuit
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
    Barrier,
    BasicGate,
    Controlled,
    Gate,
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
from qilisdk.utils.measurement_export import raise_if_classically_conditioned, warn_if_collapse_is_lost

from .classical_registers import from_qasm_name, to_qasm_names

OPENQASM2_MAP: dict[type[Gate], str] = {
    I: "id",
    X: "x",
    Y: "y",
    Z: "z",
    H: "h",
    S: "s",
    T: "t",
    RX: "rx",
    RY: "ry",
    RZ: "rz",
    U1: "u1",
    U2: "u2",
    U3: "u3",
    CNOT: "cx",
    CZ: "cz",
    SWAP: "swap",
}

# Gate names accepted on import on top of those in OPENQASM2_MAP, here the identity as QiliSDK used to export it.
_QASM2_IMPORT_ALIASES: dict[str, type[Gate]] = {"i": I}

# OpenQASM 2.0 has no inverse modifier, so the adjoint of these gates is written under a dedicated name instead.
_QASM2_ADJOINT_MAP: dict[type[BasicGate], str] = {S: "sdg", T: "tdg"}

# Gates that are their own adjoint, and so are written out unchanged.
_QASM2_SELF_ADJOINT: frozenset[type[Gate]] = frozenset({I, X, Y, Z, H, CNOT, CZ, SWAP})

# Gates whose adjoint is the same gate with every parameter negated.
_QASM2_NEGATED_ADJOINT: frozenset[type[Gate]] = frozenset({RX, RY, RZ, U1})

# Words that OpenQASM 2.0 reserves, which cannot be used as names.
_QASM2_KEYWORDS: frozenset[str] = frozenset(
    {"barrier", "cos", "creg", "exp", "gate", "if", "include", "ln", "measure", "opaque", "pi", "qreg", "reset"}
    | {"sin", "sqrt", "tan"}
)

# Lookups from an OpenQASM 2.0 gate name to the gate, or to the gate whose adjoint it is.
_REVERSE_QASM2_MAP: dict[str, type[Gate]] = {name: gate for gate, name in OPENQASM2_MAP.items()} | _QASM2_IMPORT_ALIASES
_REVERSE_QASM2_ADJOINT_MAP: dict[str, type[BasicGate]] = {name: gate for gate, name in _QASM2_ADJOINT_MAP.items()}

# The Toffoli gate is the only gate acting on more than two qubits that is supported.
_QASM2_TOFFOLI_NQUBITS = 3

# The controlled gates that qelib1.inc names, keyed by the gate they control and their number of control qubits.
_QASM2_CONTROLLED_MAP: dict[tuple[type[BasicGate], int], str] = {
    (X, 1): "cx",
    (Y, 1): "cy",
    (Z, 1): "cz",
    (RZ, 1): "crz",
    (U1, 1): "cu1",
    (U3, 1): "cu3",
    (X, 2): "ccx",
}

_ALLOWED_QASM2_FUNCTIONS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "ln": math.log,
    "sqrt": math.sqrt,
}

_MAX_DEPTH = 2


def _evaluate_qasm2_expression(expr: str) -> float:
    """Safely evaluate a numeric OpenQASM 2.0 parameter expression.
    Raises:
        ValueError: if the parameter expression in the input string is empty or the invalid.
    Returns:
        float: the parameter expression.
    """
    normalized_expr = expr.strip().replace("^", "**")
    if not normalized_expr:
        raise ValueError("Empty parameter expression.")
    try:
        parsed = ast.parse(normalized_expr, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"Invalid parameter expression: {expr}") from error
    return _evaluate_qasm2_ast(parsed.body, expr)


def _evaluate_qasm2_ast_binary(node: ast.BinOp, original_expr: str) -> float:
    left = _evaluate_qasm2_ast(node.left, original_expr)
    right = _evaluate_qasm2_ast(node.right, original_expr)
    if isinstance(node.op, ast.Add):
        return left + right
    if isinstance(node.op, ast.Sub):
        return left - right
    if isinstance(node.op, ast.Mult):
        return left * right
    if isinstance(node.op, ast.Div):
        return left / right
    if isinstance(node.op, ast.Pow):
        return left**right
    raise ValueError(f"Unsupported operator in parameter expression: {original_expr}")


def _evaluate_qasm2_ast(node: ast.AST, original_expr: str) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)

    if isinstance(node, ast.Name):
        if node.id == "pi":
            return math.pi
        raise ValueError(f"Unsupported symbol in parameter expression: {original_expr}")

    if isinstance(node, ast.BinOp):
        return _evaluate_qasm2_ast_binary(node, original_expr)

    if isinstance(node, ast.UnaryOp):
        operand = _evaluate_qasm2_ast(node.operand, original_expr)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError(f"Unsupported unary operator in parameter expression: {original_expr}")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError(f"Unsupported function in parameter expression: {original_expr}")
        func = _ALLOWED_QASM2_FUNCTIONS.get(node.func.id)
        if func is None:
            raise ValueError(f"Unsupported function in parameter expression: {original_expr}")
        if len(node.args) != 1 or node.keywords:
            raise ValueError(f"Unsupported function signature in parameter expression: {original_expr}")
        argument = _evaluate_qasm2_ast(node.args[0], original_expr)
        return float(func(argument))

    raise ValueError(f"Unsupported parameter expression: {original_expr}")


def _parse_qasm2_gate_line(line: str) -> tuple[str, str | None, str] | None:
    """Parse a QASM gate line with bounded parenthesis nesting.

    Returns:
        tuple[str, str | None, str] | None: the gate name, the string representing the parameter if available, and the rest.

    Raises:
        ValueError: if the parameter expression is nested for deeper than the max depth allowed, or the expression is invalid.
    """
    if not line.endswith(";"):
        return None

    body = line[:-1].strip()
    if not body:
        return None

    name_match = re.match(r"^(\w+)", body)
    if name_match is None:
        return None
    gate_name = name_match.group(1)

    # Anything other than a parameter list or a separator after the name means the name itself is malformed.
    separator = body[name_match.end() : name_match.end() + 1]
    if separator not in {"", "(", " ", "\t"}:
        raise ValueError(f"Invalid gate name in: {line}")

    rest = body[name_match.end() :].strip()
    params_str = None
    if rest.startswith("("):
        depth = 0
        closing_index = None
        for index, char in enumerate(rest):
            if char == "(":
                depth += 1
                if depth > _MAX_DEPTH:
                    raise ValueError(f"Parameter expression nesting deeper than {_MAX_DEPTH} levels is not supported.")
            elif char == ")":
                depth -= 1
                if depth == 0:
                    closing_index = index
                    break

        if closing_index is None:
            raise ValueError(f"Unclosed parameter expression in gate: {line}")
        params_str = rest[1:closing_index].strip()
        rest = rest[closing_index + 1 :].strip()

    if not rest:
        return None

    return gate_name, params_str, rest


def _qasm2_name_and_parameters(gate: Gate) -> tuple[str, list[float]]:
    """Resolve the OpenQASM 2.0 name and parameters of a gate.

    OpenQASM 2.0 has no inverse modifier, so the adjoint of a gate has to be expressed as another gate instead.

    Args:
        gate: the gate to export.

    Raises:
        UnsupportedGateError: if the gate cannot be expressed in OpenQASM 2.0.

    Returns:
        tuple[str, list[float]]: the OpenQASM 2.0 gate name, and the parameters to export it with.
    """
    if isinstance(gate, Adjoint):
        inner = gate.basic_gate
        inner_type = type(inner)
        if isinstance(inner, Adjoint):
            # The adjoint of an adjoint is the gate itself.
            return _qasm2_name_and_parameters(inner.basic_gate)
        if inner_type in _QASM2_ADJOINT_MAP:
            return _QASM2_ADJOINT_MAP[inner_type], []
        if inner_type in _QASM2_SELF_ADJOINT:
            return OPENQASM2_MAP[inner_type], []
        if inner_type in _QASM2_NEGATED_ADJOINT:
            return OPENQASM2_MAP[inner_type], [-value for value in inner.get_parameter_values()]
        if inner_type is U3:
            theta, phi, gamma = inner.get_parameter_values()
            return "u3", [-theta, -gamma, -phi]
        if inner_type is U2:
            phi, gamma = inner.get_parameter_values()
            return "u3", [-math.pi / 2, -gamma, -phi]
        raise UnsupportedGateError(f"Cannot express the adjoint of the {inner.name} gate in OpenQASM 2.0.")

    name = OPENQASM2_MAP.get(type(gate))
    if name is None and isinstance(gate, Controlled):
        name = _QASM2_CONTROLLED_MAP.get((type(gate.basic_gate), len(gate.control_qubits)))
    if name is None:
        raise UnsupportedGateError(f"Cannot express the {gate.name} gate in OpenQASM 2.0.")
    return name, gate.get_parameter_values() if gate.is_parameterized else []


def to_qasm2(circuit: Circuit) -> str:
    """
    Convert the circuit to an OpenQASM 2.0 formatted string.

    Measurements with ``collapse=False`` are exported as ones that collapse, with a warning if that can change the results.

    Args:
        circuit: The circuit to convert to OpenQASM 2.0.

    Raises:
        UnsupportedGateError: If a gate of the circuit cannot be expressed in OpenQASM 2.0, such as a classically
            conditioned gate.
        ValueError: If a classical register has a name that is not allowed in OpenQASM 2.0.

    Returns:
        str: The OpenQASM 2.0 representation of the circuit.
    """
    logger.info("[OpenQASM2] Exporting circuit to OpenQASM 2.0")
    raise_if_classically_conditioned(circuit, "OpenQASM 2.0", UnsupportedGateError)
    logger.debug("[OpenQASM2] Exporting {} gates on {} qubits", len(circuit.gates), circuit.nqubits)
    warn_if_collapse_is_lost(circuit, "OpenQASM 2.0")
    qasm_lines: list[str] = []
    # QASM header, standard library and quantum register.
    qasm_lines.extend(("OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{circuit.nqubits}];"))

    # Declare the classical registers that the measurements store into.
    reserved = {
        "q",
        *_QASM2_KEYWORDS,
        *_REVERSE_QASM2_MAP,
        *_REVERSE_QASM2_ADJOINT_MAP,
        *_QASM2_CONTROLLED_MAP.values(),
    }
    creg_names = to_qasm_names(circuit.classical_registers, reserved, r"[a-z][A-Za-z0-9_]*")
    qasm_lines.extend(f"creg {name}[{register.nbits}];" for register, name in creg_names.items())

    # Process each gate.
    for gate in circuit.gates:
        logger.trace("[OpenQASM2] Exporting gate {} on qubits {}", gate.name, gate.qubits)
        if isinstance(gate, Barrier):
            if gate.qubits == tuple(range(circuit.nqubits)):
                qasm_lines.append("barrier q;")
            else:
                qasm_lines.append(f"barrier {', '.join(f'q[{q}]' for q in gate.qubits)};")
        # OpenQASM 2.0 resets either a single qubit or a whole register at a time.
        elif isinstance(gate, Reset):
            qasm_lines.extend(f"reset q[{q}];" for q in gate.qubits)
        # Special conversion for measurement.
        elif isinstance(gate, M):
            outcomes = {(q, bit.register, bit.index) for q, bit in zip(gate.target_qubits, gate.bits)}
            whole = next((r for r in creg_names if outcomes == {(q, r, q) for q in range(circuit.nqubits)}), None)
            if whole is not None and whole.nbits == circuit.nqubits:
                qasm_lines.append(f"measure q -> {creg_names[whole]};")
            else:
                # Generate a measurement for each target qubit.
                qasm_lines.extend(
                    f"measure q[{q}] -> {creg_names[bit.register]}[{bit.index}];"
                    for q, bit in zip(gate.target_qubits, gate.bits)
                )
        else:
            # Map the internal gate name to its QASM equivalent.
            qasm_name, parameters = _qasm2_name_and_parameters(gate)
            # Format parameter string, if any.
            param_str = f"({', '.join(str(p) for p in parameters)})" if parameters else ""
            # An adjoint does not expose the control qubits of the gate it wraps, so take the qubits from that gate.
            gate_to_export = gate
            while isinstance(gate_to_export, Adjoint):
                gate_to_export = gate_to_export.basic_gate
            # Format qubit operands.
            qubit_str = ", ".join(f"q[{q}]" for q in gate_to_export.qubits)
            qasm_lines.append(f"{qasm_name}{param_str} {qubit_str};")

    return "\n".join(qasm_lines)


def to_qasm2_file(circuit: Circuit, filename: str) -> None:
    """
    Save the QASM representation to a file.

    Args:
        circuit: The circuit to convert to OpenQASM 2.0.
        filename (str): The path to the file where the QASM code will be saved.
    """
    qasm_code = to_qasm2(circuit)
    logger.debug("[OpenQASM2] Writing OpenQASM 2.0 to file {}", filename)
    Path(filename).write_text(qasm_code, encoding="utf-8")


# TODO(vyron): Add full support for OpenQASM 2.0 grammar.
def from_qasm2(qasm_str: str) -> Circuit:
    """
    Parse an OpenQASM 2.0 string and create a corresponding Circuit instance.

    This parser supports the following instructions:
        - Quantum register declaration (e.g., "qreg q[3];"), of which there may be several
        - Classical register declaration (e.g., "creg c[3];"), of which there may be several
        - Gate instructions (one-qubit and two-qubit gates, plus the three-qubit "ccx" gate)
        - Measurement instructions (e.g., "measure q[0] -> c[0];")
        - Barrier instructions (e.g., "barrier q[0], q[1];" or "barrier q;")
        - Reset instructions (e.g., "reset q[0];" or "reset q;")

    The registers may be given any name, and any instruction that refers to a register that was never declared
    raises rather than being skipped. Several quantum registers are laid out one after another in the order they
    are declared, so the qubits of "qreg a[2]; qreg b[2];" are 0 and 1 for a, and 2 and 3 for b.

    Each classical register becomes a ClassicalRegister of the same name, except for one named "c" with one bit per
    qubit. This is how the "default" register is exported, so it is imported as that one.

    Args:
        qasm_str (str): The QASM string to parse.

    Returns:
        Circuit: The constructed Circuit object.
    """  # ruff: ignore[docstring-missing-exception]
    logger.info("[OpenQASM2] Importing circuit from OpenQASM 2.0")
    circuit = None
    qregs: dict[str, tuple[int, int]] = {}
    nqubits = 0
    cregs: dict[str, int] = {}
    lines = qasm_str.splitlines()
    logger.debug("[OpenQASM2] Parsing {} lines of OpenQASM 2.0", len(lines))
    for raw_line in lines:
        line = raw_line.strip()
        logger.trace("[OpenQASM2] Parsing line: {}", line)
        if "//" in line:
            line = line.split("//", 1)[0].strip()
        if not line or line.startswith("//"):
            continue

        # Skip header and include lines.
        if line.startswith(("OPENQASM", "include")):
            continue

        # Parse quantum register declaration.
        if line.startswith("qreg"):
            # e.g., "qreg q[3];"
            m = re.match(r"qreg\s+(\w+)\s*\[(\d+)\]\s*;", line)
            if m:
                if circuit is not None:
                    raise ValueError(f"Quantum registers must all be declared before the first instruction: {line}")
                name, size = m.group(1), int(m.group(2))
                if name in qregs:
                    raise ValueError(f"Quantum register '{name}' is declared more than once.")
                qregs[name] = (nqubits, size)
                nqubits += size
            continue

        # Parse classical register declaration, whose name is needed to recognise measurements.
        if line.startswith("creg"):
            # e.g., "creg c[3];"
            m = re.match(r"creg\s+(\w+)\s*\[(\d+)\]\s*;", line)
            if m:
                cregs[m.group(1)] = int(m.group(2))
            continue

        # Quantum registers must be declared before any instructions
        if circuit is None:
            if not qregs:
                raise ValueError(f"A quantum register must be declared before any instruction: {line}")
            circuit = Circuit(nqubits)

        # Process measurement instructions.
        if line.startswith("measure"):
            # e.g., "measure q[0] -> c[0];"
            m = re.fullmatch(r"measure\s+(\w+)\s*\[(\d+)\]\s*->\s*(\w+)\s*\[(\d+)\]\s*;", line)
            if m is not None:
                # TODO(vyron): Check consecutive lines of measurement and combine into single M.
                quantum_name, classical_name, index, bit = m.group(1), m.group(3), int(m.group(2)), int(m.group(4))
            else:
                # Special case: "measure q -> c;" means measure all qubits.
                m = re.fullmatch(r"measure\s+(\w+)\s*->\s*(\w+)\s*;", line)
                if m is None:
                    raise ValueError(f"Invalid measurement instruction: {line}")
                quantum_name, classical_name, index, bit = m.group(1), m.group(2), None, None
            if quantum_name not in qregs:
                raise ValueError(f"Undeclared quantum register '{quantum_name}' in measurement: {line}")
            if classical_name not in cregs:
                raise ValueError(f"Undeclared classical register '{classical_name}' in measurement: {line}")
            offset, size = qregs[quantum_name]
            if index is None:
                measured = tuple(range(offset, offset + size))
            elif index >= size:
                raise ValueError(f"Qubit {index} is out of range for quantum register '{quantum_name}': {line}")
            else:
                measured = (offset + index,)
            register = from_qasm_name(classical_name, cregs[classical_name], nqubits)
            if bit is None and register.nbits != len(measured):
                raise ValueError(f"Registers '{quantum_name}' and '{classical_name}' have different sizes: {line}")
            if bit is not None and bit >= register.nbits:
                raise ValueError(f"Bit {bit} is out of range for classical register '{classical_name}': {line}")
            circuit.add(M(*measured, onto=register if bit is None else register[bit]))
            continue

        # Process barriers and resets, whose operands may be whole registers as well as single qubits.
        instruction = re.match(r"(barrier|reset)\b", line)
        if instruction is not None:
            # e.g., "barrier q[0], q[1];" or "reset q;"
            keyword = instruction.group(1)
            operands = line[len(keyword) :].strip()
            # Unlike a barrier, a reset has a single operand
            if not operands.endswith(";") or not operands[:-1].strip() or (keyword == "reset" and "," in operands):
                raise ValueError(f"Invalid {keyword} instruction: {line}")
            operand_qubits: list[int] = []
            for operand in operands[:-1].split(","):
                om = re.fullmatch(r"(\w+)\s*(?:\[\s*(\d+)\s*\])?", operand.strip())
                if om is None:
                    raise ValueError(f"Invalid {keyword} operand '{operand.strip()}': {line}")
                name = om.group(1)
                if name not in qregs:
                    raise ValueError(f"Undeclared quantum register '{name}' in {keyword}: {line}")
                offset, size = qregs[name]
                if om.group(2) is None:
                    operand_qubits.extend(range(offset, offset + size))
                elif int(om.group(2)) >= size:
                    raise ValueError(f"Qubit {om.group(2)} is out of range for quantum register '{name}': {line}")
                else:
                    operand_qubits.append(offset + int(om.group(2)))
            # A qubit listed twice, directly or through its register, is still only one qubit of the barrier
            circuit.add((Barrier if keyword == "barrier" else Reset)(*dict.fromkeys(operand_qubits)))
            continue

        # Process gate instructions.
        gate_data = _parse_qasm2_gate_line(line)
        if gate_data:
            qasm_gate_name, params_str, operands_str = gate_data
            gate_name = qasm_gate_name.lower()

            # Extract qubit indices, which have to belong to one of the declared quantum registers.
            qubits = []
            for name, index in re.findall(r"\b(\w++)\s*+\[(\d++)\]", operands_str):
                if name not in qregs:
                    raise ValueError(f"Undeclared quantum register '{name}' in gate: {line}")
                offset, size = qregs[name]
                if int(index) >= size:
                    raise ValueError(f"Qubit {index} is out of range for quantum register '{name}': {line}")
                qubits.append(offset + int(index))
            if not qubits:
                raise ValueError(f"Gate operands do not refer to a quantum register: {line}")

            # Parse parameters, if any.
            parameters = []
            if params_str:
                parameters = [_evaluate_qasm2_expression(p) for p in params_str.split(",") if p.strip()]

            # The Toffoli gate is the only supported gate acting on more than two qubits.
            if gate_name == "ccx":
                if len(qubits) != _QASM2_TOFFOLI_NQUBITS:
                    raise UnsupportedGateError(f"The ccx gate acts on three qubits, got {len(qubits)}.")
                circuit.add(Controlled(qubits[0], qubits[1], basic_gate=X(qubits[2])))
                continue
            if len(qubits) not in {1, 2}:
                raise UnsupportedGateError("Only one- and two-qubit gates are supported.")

            # Gates that OpenQASM 2.0 names in place of an inverse modifier, such as "sdg" for the adjoint of S.
            adjoint_of = _REVERSE_QASM2_ADJOINT_MAP.get(gate_name)
            if adjoint_of is not None:
                circuit.add(Adjoint(adjoint_of(qubits[0])))  # ty: ignore[invalid-argument-type]
                continue

            # Convert QASM gate name to internal gate name.
            gate_class = _REVERSE_QASM2_MAP.get(gate_name)
            if gate_class is None:
                raise UnsupportedGateError(f"Unknown gate: {qasm_gate_name}")

            # Build a dictionary of parameter names to values.
            param_dict = {name: parameters[i] for i, name in enumerate(gate_class.PARAMETER_NAMES)}
            circuit.add(gate_class(*qubits, **param_dict))

    if circuit is None:
        raise ValueError("No quantum register declaration found in QASM.")
    logger.debug("[OpenQASM2] Imported circuit with {} qubits and {} gates", circuit.nqubits, len(circuit.gates))
    return circuit


def from_qasm2_file(filename: str) -> Circuit:
    """
    Read an OpenQASM 2.0 file and create a corresponding Circuit instance.

    Args:
        filename (str): The path to the QASM file.

    Returns:
        Circuit: The reconstructed Circuit object.
    """
    logger.debug("[OpenQASM2] Reading OpenQASM 2.0 from file {}", filename)
    qasm_str = Path(filename).read_text(encoding="utf-8")
    return from_qasm2(qasm_str)
