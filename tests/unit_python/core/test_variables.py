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
from copy import copy
from enum import Enum
from io import StringIO

import numpy as np
import pytest
from ruamel.yaml import YAML

from qilisdk.core.comparison import (
    EQ,
    GEQ,
    GT,
    LEQ,
    LT,
    NEQ,
    Comparison,
    ComparisonOperation,
    Equal,
    GreaterThan,
    GreaterThanOrEqual,
    LessThan,
    LessThanOrEqual,
    NotEqual,
)
from qilisdk.core.exceptions import (
    EvaluationError,
    InvalidBoundsError,
    NonPolynomialError,
    NotSupportedOperation,
    OutOfBoundsException,
)
from qilisdk.core.expression import (
    Abs,
    Add,
    Constant,
    Cos,
    Exp,
    Expression,
    Function,
    Inv,
    Log,
    Mul,
    Pow,
    Sin,
    Sqrt,
    Tan,
    _assert_real,
    _float_if_real,
)
from qilisdk.core.variables import (
    LARGE_BOUND,
    MAX_INT,
    MIN_INT,
    BaseVariable,
    BinaryVariable,
    Bitwise,
    Domain,
    DomainWall,
    Number,
    OneHot,
    Parameter,
    SpinVariable,
    Variable,
    _check_output,
    _extract_number,
)


def test_domain_check_value_and_bounds():
    # BINARY domain
    assert Domain.BINARY.check_value(0)
    assert Domain.BINARY.check_value(1)
    assert not Domain.BINARY.check_value(2)
    assert Domain.SPIN.check_value(-1)
    assert Domain.SPIN.check_value(1)
    assert not Domain.SPIN.check_value(0)
    assert Domain.INTEGER.check_value(5)
    assert not Domain.INTEGER.check_value(3.2)
    assert Domain.POSITIVE_INTEGER.check_value(0)
    assert not Domain.POSITIVE_INTEGER.check_value(-1)
    assert Domain.REAL.check_value(3.1)

    # min and max
    assert Domain.BINARY.min() == 0
    assert Domain.BINARY.max() == 1
    assert Domain.SPIN.min() == -1
    assert Domain.SPIN.max() == 1
    assert Domain.INTEGER.min() == MIN_INT
    assert Domain.INTEGER.max() == MAX_INT
    assert Domain.POSITIVE_INTEGER.min() == 0
    assert Domain.POSITIVE_INTEGER.max() == MAX_INT
    # REAL domain
    assert np.isclose(Domain.REAL.min(), -1e30)
    assert np.isclose(Domain.REAL.max(), 1e30)

    # test a different type of domain that doesn't current exist
    assert not Domain.check_value("not a domain", 3.1)


def test_comparison_operators():
    x = Variable("x", Domain.REAL)
    ct = LT(x, 5)
    assert ct.evaluate({x: 4})
    assert not ct.evaluate({x: 5})

    ct = LessThan(x, 5)
    assert ct.evaluate({x: 4})
    assert not ct.evaluate({x: 5})

    ct = LEQ(x, 5)
    assert ct.evaluate({x: 4})
    assert ct.evaluate({x: 5})
    assert not ct.evaluate({x: 6})

    ct = LessThanOrEqual(x, 5)
    assert ct.evaluate({x: 4})
    assert ct.evaluate({x: 5})
    assert not ct.evaluate({x: 6})

    ct = GT(x, 5)
    assert ct.evaluate({x: 6})
    assert not ct.evaluate({x: 5})

    ct = GreaterThan(x, 5)
    assert ct.evaluate({x: 6})
    assert not ct.evaluate({x: 5})

    ct = GEQ(x, 5)
    assert ct.evaluate({x: 6})
    assert ct.evaluate({x: 5})
    assert not ct.evaluate({x: 4})

    ct = GreaterThanOrEqual(x, 5)
    assert ct.evaluate({x: 6})
    assert ct.evaluate({x: 5})
    assert not ct.evaluate({x: 4})

    ct = EQ(x, 5)
    assert ct.evaluate({x: 5})
    assert not ct.evaluate({x: 6})
    assert not ct.evaluate({x: 5.1})

    ct = Equal(x, 5)
    assert ct.evaluate({x: 5})
    assert not ct.evaluate({x: 6})
    assert not ct.evaluate({x: 5.1})

    ct = NEQ(x, 5)
    assert ct.evaluate({x: 6})
    assert ct.evaluate({x: 5.1})
    assert not ct.evaluate({x: 5})

    ct = NotEqual(x, 5)
    assert ct.evaluate({x: 6})
    assert ct.evaluate({x: 5.1})
    assert not ct.evaluate({x: 5})


def test_variable_bounds_validation():
    # valid bounds
    v = Variable("x", Domain.INTEGER, bounds=(1, 10))
    assert v.lower_bound == 1
    assert v.upper_bound == 10

    # invalid domain bound
    with pytest.raises(OutOfBoundsException):
        Variable("y", Domain.BINARY, bounds=(0, 2))

    with pytest.raises(OutOfBoundsException):
        Variable("y", Domain.POSITIVE_INTEGER, bounds=(-1, 2))

    # lower > upper
    with pytest.raises(InvalidBoundsError):
        Variable("z", Domain.INTEGER, bounds=(5, 3))


def test_variable_defaults_to_the_integer_domain():
    assert Variable("x").domain == Domain.INTEGER


def test_set_bounds():
    v = Variable("x", Domain.POSITIVE_INTEGER)
    v.set_bounds(2, 5)
    assert v.bounds == (2, 5)
    with pytest.raises(OutOfBoundsException):
        v.set_bounds(-1, 5)
    with pytest.raises(InvalidBoundsError):
        v.set_bounds(2, 1)


def test_variable_printing():
    label = "x_label"
    x = Variable(label, Domain.REAL)

    assert str(x) == label
    assert repr(x) == label


def test_binaryvar_evaluate_and_copy():
    b = BinaryVariable("b")
    assert b.num_binary_equivalent() == 1
    assert b.evaluate({b: [0]}) == 0
    assert b.evaluate({b: [1]}) == 1
    assert b.evaluate({b: 0.0}) == 0
    assert b.evaluate({b: 1}) == 1
    with pytest.raises(EvaluationError):
        b.evaluate({b: [0, 1]})

    with pytest.raises(EvaluationError):
        b.evaluate({b: 2})
    b2 = copy(b)
    assert isinstance(b2, BinaryVariable)
    assert b2.label == b.label
    with pytest.raises(NotImplementedError):
        b.update_variable(Domain.BINARY, (0, 1))


def test_spinvar_evaluate():
    s = SpinVariable("s")
    assert s.num_binary_equivalent() == 1
    assert s.evaluate({s: [1]}) == 1
    assert s.evaluate({s: [0]}) == -1
    assert s.evaluate({s: 1}) == 1
    assert s.evaluate({s: 0}) == -1
    assert s.evaluate({s: -1}) == -1
    with pytest.raises(EvaluationError):
        s.evaluate({s: [0, 1]})

    with pytest.raises(EvaluationError):
        s.evaluate({s: 2})
    b2 = copy(s)
    assert isinstance(b2, SpinVariable)
    assert b2.label == s.label
    with pytest.raises(NotImplementedError):
        s.update_variable(Domain.BINARY, (0, 1))


def test_arithmetic_and_comparisons():
    a = Variable("a", Domain.INTEGER, bounds=(0, 5))
    b = Variable("b", Domain.INTEGER, bounds=(0, 5))

    t = a + b

    assert t * a == a.__rmul__(t)  # ruff: ignore[unnecessary-dunder-call]

    t = -a

    assert t.evaluate({a: 1}) == -1
    assert t == -1 * a

    # division by a variable is now valid and yields a ``Pow`` factor
    assert (a / b) == Mul.build((a, Pow.build(b, Constant(-1))))

    t = a / 2

    assert t == (a * 0.5)

    t = a + b * 2 - 3
    # t should be an Expression (a canonical Add)
    assert isinstance(t, Add)
    # test evaluation with values: little-endian bits, so a = 2 is [0, 1, 0] and b = 1 is [1, 0, 0]
    val = t.evaluate({a: [0, 1, 0], b: [1, 0, 0]})
    assert val == 2 + 1 * 2 - 3

    # test division by zero
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        _ = a / 0
    # right division / floor division by a variable
    assert (3 / a) == Mul.build((Constant(3), Pow.build(a, Constant(-1))))

    with pytest.raises(NotSupportedOperation):
        _ = 3 // a

    # power operations
    t2 = a**2
    assert isinstance(t2, Pow)
    val = t2.evaluate({a: [0, 1, 0]})
    assert val == 2**2

    t2 = a**0
    assert len(t2.variables()) == 0
    assert t2.evaluate({}) == 1

    t2 = a**1
    assert t2 == a
    val = t2.evaluate({a: [0, 1, 0]})
    assert val == 2

    # negative power is now valid (returns a ``Pow`` node)
    assert isinstance(a**-1, Pow)

    # comparisons
    c = LT(a, 3)
    assert isinstance(c, Comparison)
    assert c.evaluate({a: [0, 1, 0]})  # a = 2
    assert not c.evaluate({a: [1, 1, 1]})  # a = 5
    # comparing two equal sides collapses to ``0 <op> 0``
    c2 = EQ(a, a)
    zero = Constant(0)
    assert c2.lhs == zero
    assert c2.rhs == zero
    with pytest.raises(TypeError):
        _ = bool(a < b)

    assert a != 0

    t = a + b + 2
    # ``Mul`` does not auto-distribute the ``-1``; equality holds after ``expand``
    assert (2 - t).expand() == (-a - b).expand()

    assert -t == -1 * t
    assert 0 * t == Constant(0)

    t = Add.build(())

    assert t * 2 == Constant(0)
    assert 2 * t == Constant(0)

    t2 = -t * 10
    assert t2 == Constant(0)


def test_constant_folding_and_empty_sum():
    # a sum of constants folds into a single Constant
    t = Add.build((Constant(1), Constant(2), Constant(3)))
    assert isinstance(t, Constant)
    assert t == Constant(6)
    ct = EQ(t, 6)
    zero = Constant(0)
    assert ct.lhs == zero
    assert ct.rhs == zero
    # an empty sum is the zero constant
    t0 = Add.build(())
    assert t0 == zero


def test_hobo_num_binary_and_check_valid():
    var = Variable("v2", Domain.INTEGER, bounds=(0, 7), encoding=Bitwise)
    # bounds difference =7 -> floor(log2(7))=2 -> +1 =3
    assert Bitwise.num_binary_equivalent(var) == 3
    assert Bitwise.check_valid([0, 1, 1])[0]
    assert var.check_valid([0, 1, 1])[0]
    assert var.evaluate({var: [0, 1, 1]}) == 6


def test_encoding_constraint_not_needed_for_bitwise():
    # The Bitwise encoding has no invalid binary strings, so it needs no encoding constraint.
    assert Bitwise.encoding_constraint(Variable("v3", Domain.INTEGER, bounds=(0, 1))) is None
    assert Variable("v3b", Domain.POSITIVE_INTEGER, bounds=(0, 5)).encoding_constraint() is None
    # OneHot and DomainWall constraints produce Comparison
    var = Variable("v4", Domain.INTEGER, bounds=(0, 2), encoding=DomainWall)
    cons = DomainWall.encoding_constraint(var)
    assert isinstance(cons, Comparison)


##############################
# Encoding Tests
##############################


def test_encoding():
    assert Bitwise.name == "Bitwise"

    assert Bitwise._bitwise_encode(5, 3) == [1, 0, 1]
    assert Bitwise._bitwise_encode(5, 4) == [1, 0, 1, 0]

    assert OneHot.name == "One-Hot"

    assert OneHot._one_hot_encode(5, 6) == [0, 0, 0, 0, 0, 1]
    assert OneHot._one_hot_encode(5, 7) == [0, 0, 0, 0, 0, 1, 0]
    with pytest.raises(ValueError, match=r"the input value \(5\) must be in range \[0, 4\]"):
        OneHot._one_hot_encode(5, 5)

    assert DomainWall.name == "Domain Wall"

    assert DomainWall._domain_wall_encode(5, 6) == [1, 1, 1, 1, 1, 0]
    assert DomainWall._domain_wall_encode(5, 7) == [1, 1, 1, 1, 1, 0, 0]
    with pytest.raises(ValueError, match=r"the input value \(5\) must be in range \[0, 4\]"):
        DomainWall._domain_wall_encode(5, 4)


def test_one_hot_find_zero():
    x = Variable("x", Domain.INTEGER, (0, 10), OneHot)
    assert OneHot._find_zero(x) == 0

    x = Variable("x", Domain.INTEGER, (-3, 10), OneHot)
    assert OneHot._find_zero(x) == 3

    x = Variable("x", Domain.INTEGER, (-10, 10), OneHot)
    assert OneHot._find_zero(x) == 10

    x = Variable("x", Domain.INTEGER, (0, 0), OneHot)
    assert OneHot._find_zero(x) == 0


def test_num_binary_equivalent():
    x = Variable("x", Domain.INTEGER, (0, 10), Bitwise)
    assert x.num_binary_equivalent() == 4

    x = Variable("x", Domain.REAL, (0, 10), Bitwise, precision=0.1)
    assert x.num_binary_equivalent() == 7


def test_invalid_bit_string(monkeypatch):
    # OneHot
    x = Variable("x", Domain.INTEGER, (-10, 10), OneHot)
    with pytest.raises(ValueError, match=r"invalid binary string"):
        x.evaluate({x: [1, 0, 1]})
    with pytest.raises(ValueError, match=r"invalid binary string"):
        x.evaluate({x: [0, 0, 0]})
    x = Variable("x", Domain.INTEGER, (0, 2), OneHot)
    x.evaluate({x: [0, 0, 1]})
    with pytest.raises(ValueError, match=r"expected 3 variables but received 5"):
        x.evaluate({x: [1, 0, 0, 0, 0]})
    with pytest.raises(ValueError, match=r"invalid binary string"):
        x.evaluate({x: [1, 1, 1]})
    with pytest.raises(ValueError, match=r"invalid binary string"):
        x.evaluate({x: [1, 1, 1]})

    # pretend we inited wrongly
    monkeypatch.setattr(x, "_expression", x.expression + x[0])
    x.evaluate({x: [1, 0, 0]})

    # Bitwise
    x = Variable("x", Domain.INTEGER, (0, 2), Bitwise)
    x.evaluate({x: [0, 0]})
    with pytest.raises(ValueError, match=r"expected 2 variables but received 3"):
        x.evaluate({x: [1, 0, 0]})
    with pytest.raises(EvaluationError, match=r"unsupported value"):
        x.evaluate({x: "string var"})
    monkeypatch.setattr(Bitwise, "check_valid", lambda bits: (False, "invalid binary string"))
    with pytest.raises(ValueError, match=r"invalid binary string"):
        x.evaluate({x: [1, 1]})

    # DomainWall
    x = Variable("x", Domain.INTEGER, (0, 10), DomainWall)
    with pytest.raises(ValueError, match=r"invalid binary string"):
        x.evaluate({x: [1, 0, 1]})
    x = Variable("x", Domain.INTEGER, (0, 2), DomainWall)
    x.evaluate({x: [1, 1]})
    with pytest.raises(ValueError, match=r"expected 2 variables but received 5"):
        x.evaluate({x: [1, 0, 0, 0, 0]})
    with pytest.raises(ValueError, match=r"invalid binary string"):
        x.evaluate({x: [0, 1, 0]})


def test_invalid_variable_evaluate():
    x = Variable("x", Domain.POSITIVE_INTEGER, (0, 3))
    with pytest.raises(ValueError, match=r"The value -1 is invalid for the domain Positive Integer Domain"):
        x.evaluate({x: -1})
    with pytest.raises(ValueError, match=r"The value 4 is outside the defined bounds \(0, 3\)"):
        x.evaluate({x: 4})

    x.update_variable(Domain.INTEGER, (-1, 3))
    with pytest.raises(ValueError, match=r"The value 1.1 is invalid for the domain Integer Domain"):
        x.evaluate({x: 1.1})
    with pytest.raises(ValueError, match=r"The value 4 is outside the defined bounds \(-1, 3\)"):
        x.evaluate({x: 4})

    x.update_variable(Domain.REAL, (-1, 3))
    with pytest.raises(ValueError, match=r"The value 4 is outside the defined bounds \(-1, 3\)"):
        x.evaluate({x: 4})

    x.update_variable(Domain.BINARY, (0, 1))
    with pytest.raises(ValueError, match=r"The value 2 is invalid for the domain Binary Domain"):
        x.evaluate({x: 2})


def test_encoding_and_evaluate():
    # #######################  OneHot #######################

    x = Variable("x", Domain.INTEGER, (-10, 10), OneHot)

    assert x.evaluate({x: [1, 0, 0, 0]}) == -10

    x = Variable("x", Domain.REAL, (0, 10), OneHot, precision=1)

    assert x.evaluate({x: [1, 0, 0, 0]}) == 0
    assert x.evaluate({x: [1]}) == 0

    assert x.expression == sum(i * x[i] for i in range(x.num_binary_equivalent()))
    x.set_precision(1e-1)
    assert x.expression == (sum(i * x[i] for i in range(x.num_binary_equivalent())) * 1e-1)

    var = Variable("v", Domain.INTEGER, bounds=(0, 2), encoding=OneHot)
    # should have 3 binary vars
    assert var.num_binary_equivalent() == 3
    # valid samples
    for i in range(3):
        binary = [1 if j == i else 0 for j in range(3)]
        assert OneHot.check_valid(binary)[0]
        assert var.check_valid(binary)[0]
        val = var.evaluate({var: binary})
        assert val == i
    # invalid sample
    assert not OneHot.check_valid([0, 0, 0])[0]
    assert not var.check_valid([0, 0, 0])[0]

    var = Variable("v", Domain.REAL, bounds=(-1, 2), encoding=OneHot, precision=1e-1)
    # should have 3 binary vars
    assert var.num_binary_equivalent() == 31
    # valid samples
    for i in range(31):
        binary = OneHot._one_hot_encode(i, 31)
        assert OneHot.check_valid(binary)[0]
        assert var.check_valid(binary)[0]
        val = var.evaluate({var: binary})
        assert math.isclose(val, i * 1e-1 - 1, abs_tol=1e-1)
    # # invalid sample
    assert not OneHot.check_valid([0, 0, 0])[0]
    assert not var.check_valid([0, 0, 0])[0]

    # #######################  DomainWall #######################

    var = Variable("v", Domain.REAL, bounds=(-1, 2), encoding=DomainWall, precision=1e-1)
    # should have 3 binary vars
    assert var.num_binary_equivalent() == 30
    # valid samples
    for i in range(30):
        binary = DomainWall._domain_wall_encode(i, 30)
        val = var.evaluate({var: binary})
        assert math.isclose(val, i * 1e-1 - 1, abs_tol=1e-1)

    assert var.evaluate({var: [1]}) == -0.9
    assert var.evaluate({var: [1, 1]}) == -0.8
    assert var.evaluate({var: [0]}) == -1

    # # invalid sample
    assert not DomainWall.check_valid([0, 1, 0])[0]
    assert not var.check_valid([0, 1, 0])[0]

    var = Variable("v", Domain.INTEGER, bounds=(0, 2), encoding=DomainWall)
    assert var.expression == sum(var)

    # #######################  DomainWall #######################

    x = Variable("x", Domain.REAL, (-1, 2), Bitwise, precision=1e-1)
    assert x.evaluate({x: -1}) == -1
    assert x.evaluate({x: -0.5}) == -0.5
    assert x.evaluate({x: [0]}) == -1
    assert x.evaluate({x: [1, 0, 1]}) == -0.5


def test_encoding_constraint():
    x = Variable("x", Domain.INTEGER, (0, 3), OneHot)
    manual_encoding_constraint = EQ(sum(x), 1)
    encoding_constraint = x.encoding_constraint()

    assert encoding_constraint.lhs == manual_encoding_constraint.lhs
    assert encoding_constraint.rhs == manual_encoding_constraint.rhs
    assert encoding_constraint.operation == manual_encoding_constraint.operation

    x = Variable("x", Domain.REAL, (0, 3), OneHot, precision=0.1)
    manual_encoding_constraint = EQ(sum(x), 1)
    encoding_constraint = x.encoding_constraint()

    assert encoding_constraint.lhs == manual_encoding_constraint.lhs
    assert encoding_constraint.rhs == manual_encoding_constraint.rhs
    assert encoding_constraint.operation == manual_encoding_constraint.operation

    x = Variable("x", Domain.INTEGER, (0, 3), DomainWall)
    manual_encoding_constraint = EQ(sum(x[i + 1] * (1 - x[i]) for i in range(len(x.bin_vars) - 1)), 0)
    encoding_constraint = x.encoding_constraint()

    assert encoding_constraint.lhs == manual_encoding_constraint.lhs
    assert encoding_constraint.rhs == manual_encoding_constraint.rhs
    assert encoding_constraint.operation == manual_encoding_constraint.operation

    x = Variable("x", Domain.REAL, (0, 3), DomainWall, precision=0.1)
    manual_encoding_constraint = EQ(sum(x[i + 1] * (1 - x[i]) for i in range(len(x.bin_vars) - 1)), 0)
    encoding_constraint = x.encoding_constraint()

    assert encoding_constraint.lhs == manual_encoding_constraint.lhs
    assert encoding_constraint.rhs == manual_encoding_constraint.rhs
    assert encoding_constraint.operation == manual_encoding_constraint.operation


##############################
# Extra Tests
##############################


def test_setting_bounds():
    x = Variable("x", Domain.INTEGER, (0, 3))
    x.set_bounds(None, None)
    assert x.lower_bound == Domain.INTEGER.min()
    assert x.upper_bound == Domain.INTEGER.max()
    with pytest.raises(OutOfBoundsException):
        x.set_bounds(None, 1.1)

    x = Variable("x", Domain.REAL, (0, 3))
    x.set_bounds(None, None)
    assert x.lower_bound == Domain.REAL.min()
    assert x.upper_bound == Domain.REAL.max()

    x = Variable("x", Domain.POSITIVE_INTEGER, (0, 3))
    x.set_bounds(None, None)
    assert x.lower_bound == Domain.POSITIVE_INTEGER.min()
    assert x.upper_bound == Domain.POSITIVE_INTEGER.max()

    with pytest.raises(OutOfBoundsException):
        x.set_bounds(None, 1.1)

    x = Variable("x", Domain.BINARY, (0, 1))
    x.set_bounds(None, None)
    assert x.lower_bound == Domain.BINARY.min()
    assert x.upper_bound == Domain.BINARY.max()

    with pytest.raises(OutOfBoundsException):
        x.set_bounds(None, 2)


def test_to_binary():
    x = BinaryVariable("x")

    assert isinstance(x.to_binary(), BinaryVariable)
    assert x.to_binary() == x

    s = SpinVariable("s")
    b = BinaryVariable("s(0)")

    assert s.to_binary() == 2 * b - 1
    assert s.to_binary().evaluate({b: 0}) == -1
    assert s.to_binary().evaluate({b: 1}) == 1


##############################
# Test Term
##############################


def test_Term_construction():
    b = BinaryVariable("b")
    x = Variable("x", Domain.REAL)

    # constants fold under addition
    assert Add.build((Constant(1), Constant(1))) == Constant(2)
    assert Add.build((Constant(1), Add.build((Constant(1),)))) == Constant(2)
    assert (Constant(1) + Constant(1)) == Constant(2)

    # binary variables are idempotent under multiplication
    assert Mul.build((b, b)) == b
    assert Mul.build((b, Mul.build((b, b)))) == b

    # like terms combine
    assert Add.build((x, x)) == 2 * x
    assert Add.build((x, Add.build((x, b)))) == 2 * x + b

    # nested constant products fold into the additive constant
    inner = Mul.build((Constant(3), Constant(1)))
    assert Add.build((Constant(1), inner)) == Constant(4)

    # nested products with a like variable combine the coefficients
    inner = Mul.build((Constant(3), x))
    assert Add.build((x, inner)) == Mul.build((Constant(4), x))

    # non-numeric, non-expression operands are rejected
    with pytest.raises(TypeError):
        _ = x + "s"


def test_Term_degree():
    x = Variable("x", Domain.REAL)

    t = x**2 + 3 * x

    assert t.degree == 2

    t = (2 * x + 1) * (3 * x + 4)

    assert t.degree == 2

    t = x * x * x + x**2

    assert t.degree == 3

    y = Variable("y", Domain.REAL)

    t = x * y + x
    assert t.degree == 2

    t = (4 + x**2) * x

    assert t.degree == 3


def test_Term_to_binary():
    b = BinaryVariable("b")
    x = Variable("x", Domain.POSITIVE_INTEGER, (0, 8), Bitwise)

    t = 2 * x * b + 3 * b + 4
    t_binary = 2 * x.to_binary() * b + 3 * b + 4

    assert t.to_binary() == t_binary

    t = 4 * (2 * x + 2)
    t_binary = 4 * (2 * x.to_binary() + 2)
    # products of sums are equal only after expansion (Mul does not auto-distribute)
    assert t.to_binary().expand() == t_binary.expand()


def test_Term_variables():
    b = BinaryVariable("b")
    x = Variable("x", Domain.POSITIVE_INTEGER, (0, 8), Bitwise)
    y = Variable("y", Domain.POSITIVE_INTEGER, (0, 8), Bitwise)

    t = x + 2 * x * b + 3 * x * y

    assert b in t.variables()
    assert x in t.variables()
    assert y in t.variables()


def test_Term_evaluate():
    x = Variable("x", Domain.POSITIVE_INTEGER, (0, 8), Bitwise)
    y = Variable("y", Domain.POSITIVE_INTEGER, (0, 8), Bitwise)

    t = 2 * x + 3

    assert t.evaluate({x: 3}) == 9

    with pytest.raises(EvaluationError, match=r"No value was provided to evaluate the variable"):
        t.evaluate({})

    t = 2 * x * y + 2 * x + 3 * y

    assert t.evaluate({x: 2, y: 1}) == 11
    assert t.evaluate({x: 1, y: 2}) == 12


def test_get_constant():
    x = Variable("x", Domain.POSITIVE_INTEGER, (0, 8), Bitwise)
    y = Variable("y", Domain.POSITIVE_INTEGER, (0, 8), Bitwise)

    # a bare monomial has no additive constant
    assert x.get_constant() == 0
    assert (x * y).get_constant() == 0

    # the numeric coefficient of a monomial is not its additive constant
    t = 3 * x
    assert t.get_constant() == 0

    t = 3 * x + 2
    assert t.get_constant() == 2

    t = 3 * x + 2 * y
    assert t.get_constant() == 0

    t = 3 * x + 2 * y + 4
    assert t.get_constant() == 4

    t = (3 * x) - 3 * x
    assert t.get_constant() == 0


def test_Term_printing():
    x = Variable("x", Domain.POSITIVE_INTEGER, (0, 8), Bitwise)
    y = Variable("y", Domain.POSITIVE_INTEGER, (0, 8), Bitwise)

    t = 2 * x
    expected_t = "2 * x"
    assert repr(t) == expected_t

    t = 2 * x + 1
    expected_t = "1 + 2 * x"
    assert repr(t) == expected_t

    t = 2 * x + 3 * y
    expected_t = "2 * x + 3 * y"
    assert repr(t) == expected_t

    t = 1 + x
    expected_t = "1 + x"
    assert repr(t) == expected_t

    t = x + 0
    expected_t = "x"
    assert repr(t) == expected_t

    t = 1 + x - 1
    expected_t = "x"
    assert repr(t) == expected_t

    t = 1 * x
    expected_t = "x"
    assert repr(t) == expected_t

    t = Add.build(())
    expected_t = "0"
    assert repr(t) == expected_t

    # a product of a constant and a sum is kept un-distributed
    t = (x + y) * 3
    expected_t = "3 * (x + y)"
    assert repr(t) == expected_t

    t = 2 * (x) ** 2
    expected_t = "2 * x**2"
    assert repr(t) == expected_t

    t = 2 * (x * y) + x
    expected_t = "x + 2 * x * y"
    assert repr(t) == expected_t

    t = x * y * 1
    expected_t = "x * y"
    assert repr(t) == expected_t

    t = 1 * x * y
    expected_t = "x * y"
    assert repr(t) == expected_t

    # the numeric coefficient prints first, not last
    t = x * y * 2
    expected_t = "2 * x * y"
    assert repr(t) == expected_t


def test_Term_division():
    x = Variable("x", Domain.REAL)
    t = 2 * x + 2
    # division by an expression is now valid and yields a ``Pow`` factor
    assert (t / x) == Mul.build((t, Pow.build(x, Constant(-1))))
    with pytest.raises(ValueError, match=r"Division by zero is not allowed"):
        _ = t / 0
    # right division by an expression is valid; floor division is not supported
    assert (2 / t) == Mul.build((Constant(2), Pow.build(t, Constant(-1))))
    with pytest.raises(NotSupportedOperation):
        _ = 2 // t

    t /= 2
    # division by a number scales without distributing; equal after ``expand``
    assert t.expand() == (x + 1).expand()


def test_Term_power():
    x = Variable("x", Domain.REAL)
    t = 2 * x**2

    # raising a product to a power does not auto-distribute; equal after ``expand``
    assert (t**3).expand() == 8 * x**6

    t = 2 * x**2 + 2

    assert (t**3).expand() == (8.0) * (x**6) + (24.0) * (x**4) + (24.0) * (x**2) + (8.0)


####################
# Parameter
####################


def test_parameter_value():
    p = Parameter("p", 2, domain=Domain.POSITIVE_INTEGER, bounds=(2, 4))
    assert p.value == 2
    assert p.domain == Domain.POSITIVE_INTEGER
    assert p.bounds == (2, 4)

    p.set_value(3)
    assert p.value == 3

    p.set_bounds(None, 6)
    assert p.bounds == (0, 6)

    p.update_variable(domain=Domain.INTEGER)
    assert p.domain == Domain.INTEGER

    with pytest.raises(
        ValueError, match=r"Parameter value provided \(0.5\) doesn't correspond to the parameter's domain \(INTEGER\)"
    ):
        Parameter("p", 0.5, Domain.INTEGER, (0, 10))

    with pytest.raises(ValueError, match=r"The current value of the parameter \(9\) is outside the bounds \(2, 4\)"):
        Parameter("p", 9, Domain.INTEGER, (2, 4))

    p.set_bounds(2, 9)
    p.set_value(9)
    with pytest.raises(ValueError, match=r"The current value of the parameter \(9\) is outside the bounds \(2, 4\)"):
        p.set_bounds(2, 4)

    p.update_variable(Domain.REAL, (0, 10))
    p.set_value(0.5)
    with pytest.raises(
        ValueError,
        match=r"The provided domain \(INTEGER\) is incompatible with the current parameter value \(0.5\)",
    ):
        p.update_variable(Domain.INTEGER, (0, 10))


class DummyMap(Function):
    """A user-defined identity :class:`Function` (the AST replacement for ``MathematicalMap``)."""

    NAME = "dummy_map"

    @staticmethod
    def _numeric(value: Number) -> Number:
        return value

    def _outer_derivative(self, operand: Expression) -> Expression:
        return Constant(1)


def test_mathematical_map():
    b = BinaryVariable("b")
    p = Parameter("p", 1)
    term = 2 * b + p

    dummy_map = DummyMap(b)
    assert str(dummy_map) == "DummyMap(b)"
    assert dummy_map.evaluate({b: 0}) == 0

    dummy_map = DummyMap(p)
    assert str(dummy_map) == "DummyMap(p)"
    assert dummy_map.evaluate({}) == 1

    dummy_map = DummyMap(term)
    assert str(dummy_map) == f"DummyMap({term})"
    assert dummy_map.evaluate({b: 1}) == 3

    # a numeric operand folds to a Constant; a non-numeric one is rejected
    assert DummyMap(1) == Constant(1)
    with pytest.raises(TypeError):
        DummyMap("not a number")

    assert isinstance(copy(dummy_map), DummyMap)


def test_mathematical_map_nested_in_term():
    """A map is evaluated through its recursive core when it is an element of a larger term."""
    b = BinaryVariable("b")
    c = BinaryVariable("c")
    p = Parameter("p", 1)

    # The map wraps a sum, and is itself nested in a sum, so it is evaluated through the recursion.
    nested = DummyMap(2 * b + p) + 1
    assert nested.evaluate({b: 1}) == 4
    assert nested.evaluate({b: 0}) == 2
    assert nested.evaluate({b: 1, p: 3}) == 6

    assert (Sin(2 * b + p) + 1).evaluate({b: 1}) == pytest.approx(np.sin(3) + 1)
    assert (2 * DummyMap(2 * b + p)).evaluate({b: 1}) == 6

    # Plain variables and parameters nested in a map inside a term.
    assert (DummyMap(b) + c).evaluate({b: 1, c: 1}) == 2
    assert (DummyMap(p) + c).evaluate({c: 1}) == 2

    t = DummyMap(2 * b + p) + c
    with pytest.raises(EvaluationError, match=r"No value was provided to evaluate the binary variable c\."):
        t.evaluate({b: 1})


def test_sin_map():
    b = BinaryVariable("b")
    p = Parameter("p", 1)
    term = 2 * b + p

    sin_map = Sin(b)
    assert str(sin_map) == "Sin(b)"
    assert sin_map.evaluate({b: 0}) == np.sin(0)

    sin_map = Sin(p)
    assert str(sin_map) == "Sin(p)"
    assert sin_map.evaluate({}) == np.sin(1)

    sin_map = Sin(term)
    assert str(sin_map) == f"Sin({term})"
    assert sin_map.evaluate({b: 1}) == np.sin(3)

    assert isinstance(copy(sin_map), Sin)


def test_cos_map():
    b = BinaryVariable("b")
    p = Parameter("p", 1)
    term = 2 * b + p

    cos_map = Cos(b)
    assert str(cos_map) == "Cos(b)"
    assert cos_map.evaluate({b: 0}) == np.cos(0)

    cos_map = Cos(p)
    assert str(cos_map) == "Cos(p)"
    assert cos_map.evaluate({}) == np.cos(1)

    cos_map = Cos(term)
    assert str(cos_map) == f"Cos({term})"
    assert cos_map.evaluate({b: 1}) == np.cos(3)

    assert isinstance(copy(cos_map), Cos)


def test_sqrt_map():
    b = BinaryVariable("b")
    p = Parameter("p", 1)
    term = 2 * b + p

    sqrt_map = Sqrt(b)
    assert str(sqrt_map) == "Sqrt(b)"
    assert sqrt_map.evaluate({b: 0}) == np.sqrt(0)

    sqrt_map = Sqrt(p)
    assert str(sqrt_map) == "Sqrt(p)"
    assert sqrt_map.evaluate({}) == np.sqrt(1)

    sqrt_map = Sqrt(term)
    assert str(sqrt_map) == f"Sqrt({term})"
    assert sqrt_map.evaluate({b: 1}) == np.sqrt(3)

    assert isinstance(copy(sqrt_map), Sqrt)


def test_log_map():
    b = BinaryVariable("b")
    p = Parameter("p", 1)
    term = 2 * b + p

    log_map = Log(b)
    assert str(log_map) == "Log(b)"
    assert log_map.evaluate({b: 1}) == np.log(1)

    log_map = Log(p)
    assert str(log_map) == "Log(p)"
    assert log_map.evaluate({}) == np.log(1)

    log_map = Log(term)
    assert str(log_map) == f"Log({term})"
    assert log_map.evaluate({b: 1}) == np.log(3)

    assert isinstance(copy(log_map), Log)


def test_inv_is_a_power_of_minus_one():
    b = BinaryVariable("b")
    p = Parameter("p", 1)
    q = Parameter("q", 2)
    term = 2 * b + p

    # Inv is a helper over Pow, not a node of its own, so 1/x and Inv(x) are the same expression.
    assert Inv(p) == p**-1
    assert Inv(p) == 1 / p
    assert isinstance(Inv(p), Pow)

    assert str(Inv(q)) == "q**-1"
    assert Inv(q).evaluate({q: 1}) == 1

    assert Inv(p).evaluate({}) == 1

    inv_map = Inv(term)
    assert str(inv_map) == f"({term})**-1"
    assert inv_map.evaluate({b: 1}) == 1 / 3

    assert isinstance(copy(inv_map), Pow)

    # A constant argument is folded on construction.
    assert Inv(4) == Constant(0.25)

    with pytest.raises(TypeError, match=r"Inv expects an Expression or number"):
        Inv("not a number")

    inv_q = Inv(q)
    with pytest.raises(ValueError, match=r"Division by zero is not allowed"):
        inv_q.evaluate({q: 0})


def test_negative_powers_of_a_binary_variable():
    b = BinaryVariable("b")
    # b is 0 or 1, so 1/b is 1 or undefined. Only the zero case is an error, and it is caught at
    # evaluation, like every other division by zero.
    assert (b**-1).evaluate({b: 1}) == 1
    assert (b**-2.5).evaluate({b: 1}) == 1
    with pytest.raises(ValueError, match=r"Division by zero is not allowed"):
        (b**-1).evaluate({b: 0})

    assert 1 / b == b**-1
    assert b / b == Constant(1)

    # Positive powers still collapse, because b**n == b.
    assert b**3 == b


def test_exp_map():
    b = BinaryVariable("b")
    p = Parameter("p", 1)
    term = 2 * b + p

    exp_map = Exp(b)
    assert str(exp_map) == "Exp(b)"
    assert exp_map.evaluate({b: 1}) == np.exp(1)

    exp_map = Exp(p)
    assert str(exp_map) == "Exp(p)"
    assert exp_map.evaluate({}) == np.exp(1)

    exp_map = Exp(term)
    assert str(exp_map) == f"Exp({term})"
    assert exp_map.evaluate({b: 1}) == np.exp(3)

    assert isinstance(copy(exp_map), Exp)


def test_pow_node():
    p = Parameter("p", 2)
    term = 2 * p

    pow_node = p**3
    assert str(pow_node) == "p**3"
    assert pow_node.evaluate({}) == 8

    pow_node = term**3
    assert str(pow_node) == f"({term})**3"
    assert pow_node.evaluate({}) == 64

    assert isinstance(copy(pow_node), Pow)

    with pytest.raises(ValueError, match=r"Division by zero is not allowed"):
        (p**-1).evaluate({p: 0})


def test_symbolic_and_fractional_exponents():
    x = Parameter("x", 4)
    y = Parameter("y", 0.5)

    # None of these were expressible with the old flattened polynomial.
    assert np.isclose(_assert_real((x**y).evaluate({})), 2.0)
    assert np.isclose(_assert_real((x**0.5).evaluate({})), 2.0)
    assert np.isclose(_assert_real((2**y).evaluate({})), np.sqrt(2))

    assert (x**y).free_symbols() == {x, y}
    with pytest.raises(NonPolynomialError):
        _ = (x**y).degree


def test_different_mathematical_maps_of_same_argument_are_not_equal():
    p = Parameter("p", 0.5)

    sin_a, sin_b = Sin(p), Sin(p)
    assert sin_a == sin_b
    assert hash(sin_a) == hash(sin_b)

    for lhs, rhs in [(Sin(p), Cos(p)), (Sin(p), Tan(p)), (Exp(p), Log(p)), (Sqrt(p), Inv(p)), (Inv(p), Abs(p))]:
        assert lhs != rhs
        assert hash(lhs) != hash(rhs)

    assert Sin(p) != DummyMap(p)
    assert hash(Sin(p)) != hash(DummyMap(p))

    b = BinaryVariable("b")
    term = 2 * b + p
    assert Sin(term) != Cos(term)
    assert Sin(b) != Cos(b)


def test_powers_with_different_exponents_are_not_equal():
    p = Parameter("p", 2)

    squared_a, squared_b = p**2, p**2
    assert squared_a == squared_b
    assert hash(squared_a) == hash(squared_b)

    assert p**2 != p**3
    assert hash(p**2) != hash(p**3)


def test_sum_of_different_mathematical_maps_is_not_merged():
    p = Parameter("p", 0.5)

    term = Sin(p) + Cos(p)
    assert len(term.args) == 2
    assert np.isclose(_assert_real(term.evaluate({})), np.sin(0.5) + np.cos(0.5))

    # Maps of the same kind must still be merged.
    same_kind = Sin(p) + Sin(p)
    assert same_kind == 2 * Sin(p)
    assert np.isclose(_assert_real(same_kind.evaluate({})), 2 * np.sin(0.5))

    pow_term = p**2 + p**3
    assert len(pow_term.args) == 2
    assert np.isclose(_assert_real(pow_term.evaluate({})), 0.5**2 + 0.5**3)

    # A product of the same map is a square, not a doubling. The flattened Term model got this wrong.
    squared = Sin(p) * Sin(p)
    assert squared == Sin(p) ** 2
    assert np.isclose(_assert_real(squared.evaluate({})), np.sin(0.5) ** 2)


def test_abs_map():
    p = Parameter("p", -1)
    term = 2 * p

    abs_map = Abs(p)
    assert str(abs_map) == "Abs(p)"
    assert abs_map.evaluate({}) == 1

    abs_map = Abs(term)
    assert str(abs_map) == f"Abs({term})"
    assert abs_map.evaluate({}) == 2

    assert isinstance(copy(abs_map), Abs)

    derivable = Abs(p)
    with pytest.raises(NotSupportedOperation, match=r"The derivative of Abs is not supported."):
        derivable.derivative(p)


def test_tan_map():
    b = BinaryVariable("b")
    p = Parameter("p", 1)
    term = 2 * b + p

    tan_map = Tan(b)
    assert str(tan_map) == "Tan(b)"
    assert tan_map.evaluate({b: 0}) == np.tan(0)

    tan_map = Tan(p)
    assert str(tan_map) == "Tan(p)"
    assert tan_map.evaluate({}) == np.tan(1)

    tan_map = Tan(term)
    assert str(tan_map) == f"Tan({term})"
    assert tan_map.evaluate({b: 1}) == np.tan(3)

    assert isinstance(copy(tan_map), Tan)

    tan_p = Tan(p)
    with pytest.raises(ValueError, match=r"Tangent is not defined for values where cosine is zero."):
        tan_p.evaluate({p: np.pi / 2})


@pytest.mark.parametrize("domain", list(Domain))
def test_domain_yaml(domain):
    yaml = YAML()
    yaml.register_class(Domain)
    stream = StringIO()

    yaml.dump(domain, stream)
    stream.seek(0)

    loaded = yaml.load(stream)

    assert loaded is domain


@pytest.mark.parametrize("comparison_operation", list(ComparisonOperation))
def test_operation_comparison_operator(comparison_operation):
    yaml = YAML()
    yaml.register_class(ComparisonOperation)
    stream = StringIO()

    yaml.dump(comparison_operation, stream)
    stream.seek(0)

    loaded = yaml.load(stream)

    assert loaded is comparison_operation


def test_base_variable():
    class DummyVariable(BaseVariable):
        def evaluate(self, value): ...

        def num_binary_equivalent(self): ...

        def to_binary(self): ...

    a = DummyVariable("a", Domain.INTEGER, (0, 1))

    not_number = "not a number"
    np_generic = np.float64(1.0)

    with pytest.raises(TypeError):
        _ = a + not_number
    with pytest.raises(TypeError):
        _ = not_number + a
    assert (a + np_generic) == (a + 1.0)
    assert (a.__radd__(np_generic)) == (1.0 + a)  # ruff: ignore[unnecessary-dunder-call]

    with pytest.raises(TypeError):
        _ = a - not_number
    with pytest.raises(TypeError):
        _ = not_number - a
    assert (a - np_generic) == (a - 1.0)
    assert (a.__rsub__(np_generic)) == (1.0 - a)  # ruff: ignore[unnecessary-dunder-call]

    with pytest.raises(TypeError):
        _ = a * not_number
    with pytest.raises(TypeError):
        _ = not_number * a
    assert (a * np_generic) == (1.0 * a)
    assert (a.__rmul__(np_generic)) == (1.0 * a)  # ruff: ignore[unnecessary-dunder-call]

    with pytest.raises(TypeError):
        _ = a / not_number
    assert (a / np_generic) == (a / 1.0)


def test_binary_variable_evaluate(monkeypatch):
    x = BinaryVariable("x")
    monkeypatch.setattr(Domain, "check_value", lambda self, value: (True, ""))
    assert x.evaluate({x: 2}) == 2


def test_big_bounds(monkeypatch):
    # capture output of logger.warning
    out = []

    def log_append(msg, *args, **kwargs):
        out.append(msg)

    monkeypatch.setattr("loguru.logger.warning", log_append)
    x = Variable("x", Domain.REAL, (0, LARGE_BOUND + 1))
    x.expression
    assert len(out) >= 1
    assert "Encoding variable" in out[0]


def test_parameter_evaluate():
    p = Parameter("p", 2, domain=Domain.INTEGER, bounds=(0, 10))
    with pytest.raises(ValueError, match=r"doesn't correspond to the parameter's domain"):
        p.evaluate({p: 3.5})
    with pytest.raises(ValueError, match=r"outside the bound"):
        p.evaluate({p: 11})

    assert p.num_binary_equivalent() == 0

    with pytest.raises(NotImplementedError, match=r"with a list"):
        p.evaluate({p: [1, 0, 0]})

    assert p.to_binary() == Constant(2)

    with pytest.raises(ValueError, match=r"Invalid bounds provided"):
        p.update_variable(Domain.BINARY, (0, 1, 2))


def test_parameter_comparisons():
    p1 = Parameter("p1", 2, domain=Domain.INTEGER, bounds=(0, 10))

    assert p1 == 2
    assert p1 != 3
    assert p1 < 3
    assert p1 <= 2
    assert p1 > 1
    assert p1 >= 2

    class Dummy:
        pass

    bad_object = Dummy()
    with pytest.raises(TypeError):
        _ = p1 < bad_object
    with pytest.raises(TypeError):
        _ = p1 <= bad_object
    with pytest.raises(TypeError):
        _ = p1 > bad_object
    with pytest.raises(TypeError):
        _ = p1 >= bad_object
    assert p1 != bad_object


def test_empty_term():
    t = Add.build(())
    assert t == Constant(0)
    assert t.evaluate({}) == 0


def test_term_evaluate_invalid_variable():
    x = Parameter("x", 2)
    term = 2 * x + 3
    with pytest.raises(NotImplementedError, match=r"with a list is not supported"):
        term.evaluate({x: [1]})

    # a (near-)real evaluation result is returned as a float
    v = Variable("v", Domain.REAL)
    real_result = (2 * v).evaluate({v: 3})
    assert real_result == 6
    assert isinstance(real_result, float)

    # a complex result whose imaginary part is negligible collapses to a real float
    collapsed = (complex(2, 0) * v).evaluate({v: 3})
    assert collapsed == 6
    assert isinstance(collapsed, float)

    # a genuinely complex result is returned in full
    complex_result = (2j * v).evaluate({v: 3})
    assert complex_result == 6j


def test_is_parameterized_term():
    b = BinaryVariable("b")
    p = Parameter("p", 1)
    x = Variable("x", Domain.INTEGER, (0, 3))
    term1 = 2 * b + 3
    term2 = 2 * p + 3
    term3 = 2 * x + 3
    term4 = 2 * b + 3 * p + x
    assert not term1.is_parameterized()
    assert term2.is_parameterized()
    assert not term3.is_parameterized()
    assert not term4.is_parameterized()


def test_term_arithmetic():
    not_number = "not a number"
    np_generic = np.float64(1.0)

    b = BinaryVariable("b")
    t = b + 2

    with pytest.raises(TypeError):
        _ = t + not_number
    with pytest.raises(TypeError):
        _ = not_number + t
    assert (t + np_generic) == (t + 1.0)
    assert (t.__radd__(np_generic)) == (1.0 + t)  # ruff: ignore[unnecessary-dunder-call]

    with pytest.raises(TypeError):
        _ = t - not_number
    with pytest.raises(TypeError):
        _ = not_number - t
    assert (t - np_generic) == (t - 1.0)
    assert (t.__rsub__(np_generic)) == (1.0 - t)  # ruff: ignore[unnecessary-dunder-call]

    with pytest.raises(TypeError):
        _ = t * not_number
    with pytest.raises(TypeError):
        _ = not_number * t
    assert (t * np_generic) == (t * 1.0)
    assert (t.__rmul__(np_generic)) == (1.0 * t)  # ruff: ignore[unnecessary-dunder-call]

    with pytest.raises(TypeError):
        _ = t / not_number
    assert (t / np_generic) == (t / 1.0)

    # non-integer exponents are now valid and produce a ``Pow`` node
    assert isinstance(t**2.5, Pow)


def test_strange_comparison_terms():
    # ``2 <= 3`` normalizes to ``0 <= 1`` (the constant moves to the right-hand side)
    comp = Comparison(2, 3, ComparisonOperation.LEQ)
    assert comp.lhs == Constant(0)
    assert comp.rhs == Constant(1)
    assert comp.evaluate({})


def test_bad_comparison_operation():
    class DummyComparisonOperation(Enum):
        DUMMY = "DUMMY"

    comp = Comparison(2, 3, DummyComparisonOperation.DUMMY)
    with pytest.raises(ValueError, match="Unsupported Operation"):
        comp.evaluate({})


def test_complex_comparison_term_evaluate():
    v = Variable("v", Domain.REAL)
    lhs_real = v * 2
    lhs_imag = v * 2j
    rhs_real = v + 3
    rhs_imag = v + 3j
    rhs_almost_imag = v + complex(3, 0)
    lhs_almost_imag = v * complex(2, 0)
    eq_imag_lhs = EQ(lhs_imag, rhs_real)
    eq_imag_rhs = EQ(lhs_real, rhs_imag)
    with pytest.raises(ValueError, match="evaluating inequality constraints"):
        eq_imag_lhs.evaluate({v: 1})
    with pytest.raises(ValueError, match="evaluating inequality constraints"):
        eq_imag_rhs.evaluate({v: 1})
    # complex operands whose imaginary parts are negligible collapse to reals and compare cleanly
    assert not EQ(lhs_almost_imag, rhs_almost_imag).evaluate({v: 1})


def test_comparison_term_equality():
    v = Variable("v", Domain.REAL)
    comp1 = EQ(v + 1, 2)
    comp2 = EQ(v + 1, 2)
    comp3 = EQ(v + 2, 2)
    other = "not a comparison term"

    assert comp1 == comp2
    assert comp1 != comp3
    assert comp1 != other


def test_variable_hash_consistency():
    x1 = Variable("x", Domain.REAL)
    x2 = Variable("x", Domain.REAL)
    y = Variable("y", Domain.REAL)

    assert x1 == x2
    assert hash(x1) == hash(x2)
    assert hash(x1) == hash(x1)
    assert x1 != y
    assert hash(x1) != hash(y)


def test_term_hash_consistency():
    x = Variable("x", Domain.REAL)
    y = Variable("y", Domain.REAL)

    term1 = x + y + 2
    term2 = 2 + y + x
    term3 = x + 2 * y + 2

    assert term1 == term2
    assert hash(term1) == hash(term2)
    assert term1 != term3
    assert hash(term1) != hash(term3)


def test_comparison_term_hash_consistency():
    x = Variable("x", Domain.REAL)
    comp1 = EQ(x + 1, 2)
    comp2 = EQ(x + 1, 2)
    comp3 = EQ(x + 2, 2)

    assert comp1 == comp2
    assert hash(comp1) == hash(comp2)
    assert comp1 != comp3
    assert hash(comp1) != hash(comp3)


def test_check_output():
    x = Variable("x", Domain.INTEGER, (0, 3))
    assert _check_output(x, 3) == 3
    with pytest.raises(ValueError, match=r"is not real"):
        _check_output(x, "test")
    assert _check_output(x, complex(3, 0)) == 3

    b = Variable("b", Domain.BINARY)
    with pytest.raises(ValueError, match=r"violates the Binary Domain"):
        _check_output(b, 4.4)


def test_extract_number():
    assert _extract_number("var(3)") == 3
    assert _extract_number("var(33)") == 33
    assert _extract_number("var(test)") == 0


def test_float_if_real():
    assert np.isclose(_float_if_real(3), 3.0)
    assert np.isclose(_float_if_real(3.5), 3.5)
    assert np.isclose(_float_if_real(complex(3, 0)), 3.0)
    assert np.isclose(_float_if_real(complex(3, 2)), complex(3, 2))


def test_assert_real():
    assert _assert_real(3) == 3
    assert np.isclose(_assert_real(3.5), 3.5)
    assert np.isclose(_assert_real(complex(3, 0)), 3.0)
    with pytest.raises(ValueError, match=r"Only real values"):
        _ = _assert_real(complex(3, 2))


def test_parameter_non_trainable_bounds_are_locked_to_value():
    p = Parameter("p", value=1.0, bounds=(0.0, 2.0), trainable=False)
    assert p.bounds == (0.0, 2.0)

    p.set_value(1.5)
    assert p.bounds == (0.0, 2.0)

    p.set_bounds(0.0, 3.0)
    assert p.bounds == (0.0, 3.0)


def test_variable_copy_preserves_precision_and_encoding():
    x = Variable("x", Domain.REAL, bounds=(1, 2), encoding=Bitwise, precision=1e-1)

    y = copy(x)

    assert y.precision == x.precision
    assert y.encoding is x.encoding
    assert y.to_binary() == x.to_binary()


@pytest.mark.parametrize("precision", [0, -0.1, math.nan, math.inf])
def test_variable_rejects_a_precision_that_is_not_finite_and_positive(precision):
    with pytest.raises(ValueError, match=r"The precision of variable x must be finite and positive"):
        Variable("x", Domain.REAL, bounds=(0, 1), precision=precision)


@pytest.mark.parametrize("precision", [0, -0.1, math.nan, math.inf])
def test_set_precision_rejects_a_precision_that_is_not_finite_and_positive(precision):
    x = Variable("x", Domain.REAL, bounds=(0, 1))

    with pytest.raises(ValueError, match=r"The precision of variable x must be finite and positive"):
        x.set_precision(precision)

    assert x.precision == 1e-2


def test_bitwise_encodes_a_range_narrower_than_the_precision_with_one_binary_variable():
    x = Variable("x", Domain.REAL, bounds=(0, 0.005), encoding=Bitwise, precision=1e-2)

    assert x.num_binary_equivalent() == 1
    assert x.evaluate({x: [0]}) == 0
    assert x.evaluate({x: [1]}) == pytest.approx(0.005)


def test_bitwise_num_binary_equivalent_with_equal_bounds():
    x = Variable("x", Domain.INTEGER, bounds=(3, 3), encoding=Bitwise)

    assert x.num_binary_equivalent() == 1
    # The single binary variable has a zero coefficient, so only the offset survives.
    assert x.to_binary().get_constant() == 3


# ---------------------------------------------------------------------------
# Regression tests for evaluation through deeply nested expressions.
# ---------------------------------------------------------------------------


def test_nested_terms_are_hash_and_eval_stable_across_build_orders():
    # The same nested expression built with commuted operands must be equal,
    # hash-equal, and evaluate identically - a stale cache in any sub-term
    # would break one of these.
    x = Variable("x", Domain.REAL)
    y = Variable("y", Domain.REAL)
    z = Variable("z", Domain.REAL)

    a = (x + y) * (y + z) + 2 * x * z + 5
    b = 5 + 2 * z * x + (z + y) * (y + x)

    assert a == b
    assert hash(a) == hash(b)
    for values in ({x: 0, y: 0, z: 0}, {x: 1, y: 2, z: 3}, {x: -2, y: 1, z: 4}):
        assert a.evaluate(values) == b.evaluate(values)


def test_evaluate_of_deeply_nested_term_matches_manual_computation():
    x = Variable("x", Domain.REAL)
    y = Variable("y", Domain.REAL)
    z = Variable("z", Domain.REAL)

    t = ((x + 1) * (y + 2)) * (z + 3) + 4 * x * y - 2

    for xv, yv, zv in ((0, 0, 0), (1, 1, 1), (2, -1, 3), (-2, 5, -4)):
        expected = ((xv + 1) * (yv + 2)) * (zv + 3) + 4 * xv * yv - 2
        assert t.evaluate({x: xv, y: yv, z: zv}) == expected


def test_evaluate_missing_variable_raises_for_partial_assignment():
    x = Variable("x", Domain.REAL)
    y = Variable("y", Domain.REAL)

    t = x * y + x
    with pytest.raises(EvaluationError, match=r"No value was provided to evaluate the variable y\."):
        t.evaluate({x: 1})


def test_evaluate_uses_parameter_default_and_allows_override():
    x = Variable("x", Domain.REAL)
    p = Parameter("p", 5)

    t = p + x
    assert t.evaluate({x: 2}) == 7  # p falls back to its stored value of 5
    assert t.evaluate({x: 2, p: 3}) == 5  # provided value overrides the default


def test_evaluate_rejects_list_value_for_parameter():
    x = Variable("x", Domain.REAL)
    p = Parameter("p", 1)

    t = p + x
    with pytest.raises(NotImplementedError, match=r"Evaluating the value of a parameter with a list is not supported"):
        t.evaluate({x: 1, p: [1, 0]})


def test_evaluate_applies_math_map_nested_inside_a_term():
    # Regression: a Function nested inside another expression must still have
    # its map applied when reached through the recursive evaluation.
    p = Parameter("p", 1)

    t = Sin(p) + 2
    assert t.evaluate({}) == pytest.approx(np.sin(1) + 2)

    # a map alongside a plain variable in the same ADD term, and a map wrapping a term
    x = Variable("x", Domain.REAL)
    t2 = Sin(x) + x
    assert t2.evaluate({x: 0.5}) == pytest.approx(np.sin(0.5) + 0.5)

    t3 = Cos(2 * x) + 1
    assert t3.evaluate({x: 0.5}) == pytest.approx(np.cos(1.0) + 1)


def test_variable_equality_marker_is_label_based_and_type_safe():
    x1 = Variable("x", Domain.REAL)
    x2 = Variable("x", Domain.REAL)
    y = Variable("y", Domain.REAL)

    assert x1 == x2  # equal by label
    assert x1 != y
    # equality against non-variables must be False, never an error
    assert (x1 == 5) is False
    assert (x1 == "x") is False
    assert (x1 == (x1 + 1)) is False  # a Term is not a variable
    # different variable subclasses with the same label still compare equal by label
    assert BinaryVariable("v") == SpinVariable("v")
