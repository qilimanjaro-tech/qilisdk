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

import numpy as np
import pytest

from qilisdk.analog import Schedule, X, Z
from qilisdk.analog.exceptions import NotAHamiltonianError
from qilisdk.analog.hamiltonian import Hamiltonian, PauliX, PauliZ
from qilisdk.analog.schedule import _TIME_PARAMETER_NAME
from qilisdk.core.interpolator import Interpolation, Interpolator
from qilisdk.core.variables import BinaryVariable, Domain, Parameter, Variable
from qilisdk.digital import X as digital_X
from qilisdk.settings import get_settings


def _isclose(lhs: float, rhs: float) -> bool:
    return bool(np.isclose(lhs, rhs, atol=get_settings().atol, rtol=get_settings().rtol))


# --- Constructor and Property Tests ---


def test_schedule_constructor_default():
    """Schedule constructed without Hamiltonians or schedule uses default values."""
    sched = Schedule(dt=1)
    assert sched.hamiltonians == {}
    # With no Hamiltonians provided, the default schedule is {0: {}}
    assert sched._coefficients == {}
    assert sched.T == 0
    assert sched.dt == 1
    # With no Hamiltonians, nqubits remains 0.
    assert sched.nqubits == 0

    with pytest.raises(ValueError, match=r"dt must be greater than zero."):
        Schedule(dt=0)


def test_schedule_parameters():
    p = [Parameter(f"p({i})", 0, bounds=(-10, 10)) for i in range(4)]

    H0 = p[0] * X(1) + X(0)
    H1 = p[1] * Z(1) + Z(0)

    schedule = Schedule(total_time=10, hamiltonians={"H0": H0, "H1": H1}, coefficients={})

    assert p[0] in list(schedule._filtered_parameter_map().values())
    assert p[1] in list(schedule._filtered_parameter_map().values())
    assert p[2] not in list(schedule._filtered_parameter_map().values())
    assert schedule.nparameters == 2

    schedule = Schedule(
        hamiltonians={"H0": H0, "H1": H1}, coefficients={"H0": {(0, 10): 1 + p[2]}, "H1": {(0, 10): p[3]}}
    )

    assert p[2] in list(schedule._filtered_parameter_map().values())
    assert p[3] in list(schedule._filtered_parameter_map().values())
    assert schedule.nparameters == 4

    schedule = Schedule(hamiltonians={"H0": H0, "H1": H1}, total_time=10)
    schedule.update_hamiltonian("H0", new_coefficients={0: 1 + p[2]})
    schedule.update_hamiltonian("H1", new_coefficients={0: p[3]})

    assert p[2] in list(schedule._filtered_parameter_map().values())
    assert p[3] in list(schedule._filtered_parameter_map().values())
    assert schedule.nparameters == 4

    assert all(_isclose(schedule.get_parameter_values()[i], 0.0) for i in range(schedule.nparameters))
    assert all(list(schedule.get_parameter_bounds().values())[i] == (-10, 10) for i in range(schedule.nparameters))
    assert all(schedule.get_parameter_names()[i] == f"p({i})" for i in range(schedule.nparameters))

    vals = [0, 1, 2, 3]
    schedule.set_parameter_values(vals)
    assert all(schedule.get_parameter_values()[i] == vals[i] for i in range(schedule.nparameters))
    key_vals = {p[i].label: i + 1 for i in range(schedule.nparameters)}
    schedule.set_parameters(key_vals)
    assert all(schedule.get_parameter_values()[i] == list(key_vals.values())[i] for i in range(schedule.nparameters))

    schedule.set_parameter_values([0] * schedule.nparameters)
    schedule.set_parameter_bounds({f"p({i})": (-i, i) for i in range(schedule.nparameters)})
    assert all(list(schedule.get_parameter_bounds().values())[i] == (-i, i) for i in range(schedule.nparameters))

    with pytest.raises(
        ValueError,
        match=r"The provided parameter label test is not defined in the list of parameters in this object.",
    ):
        schedule.set_parameter_bounds({"test": (-10, 10)})

    with pytest.raises(
        ValueError,
        match=r"Parameter test is not defined for this object.",
    ):
        schedule.set_parameters({"test": 0})

    with pytest.raises(ValueError, match=r"Provided 8 but this object has 4 parameters."):
        schedule.set_parameter_values([0] * 8)

    with pytest.raises(ValueError, match=r"Provided 2 but this object has 4 parameters."):
        schedule.set_parameter_values([0] * 2)


def test_schedule_parameter_sync_with_children():
    h_param = Parameter("h_param", 0.5, bounds=(-2.0, 2.0))
    c_param = Parameter("c_param", 0.1, bounds=(-1.0, 1.0))
    hamiltonian = h_param * Z(0)
    schedule = Schedule(
        hamiltonians={"h": hamiltonian},
        coefficients={"h": {0: c_param, 1: 1.0}},
        dt=0.1,
    )

    schedule.set_parameters({"h_param": 0.8, "c_param": 0.2})
    assert _isclose(hamiltonian.get_parameters()["h_param"], 0.8)
    assert _isclose(schedule.coefficients["h"].get_parameters()["c_param"], 0.2)

    hamiltonian.set_parameters({"h_param": 0.9})
    schedule.coefficients["h"].set_parameters({"c_param": 0.3})
    assert _isclose(schedule.get_parameters()["h_param"], 0.9)
    assert _isclose(schedule.get_parameters()["c_param"], 0.3)

    schedule.set_parameter_values([1.1, 0.4])
    assert _isclose(hamiltonian.get_parameters()["h_param"], 1.1)
    assert _isclose(schedule.coefficients["h"].get_parameters()["c_param"], 0.4)

    schedule.set_parameter_bounds({"h_param": (-3.0, 3.0), "c_param": (-0.5, 0.5)})
    assert _isclose(hamiltonian.get_parameter_bounds()["h_param"][0], -3.0)
    assert _isclose(hamiltonian.get_parameter_bounds()["h_param"][1], 3.0)
    assert _isclose(schedule.coefficients["h"].get_parameter_bounds()["c_param"][0], -0.5)
    assert _isclose(schedule.coefficients["h"].get_parameter_bounds()["c_param"][1], 0.5)

    hamiltonian.set_parameter_bounds({"h_param": (-4.0, 4.0)})
    assert _isclose(schedule.get_parameter_bounds()["h_param"][0], -4.0)
    assert _isclose(schedule.get_parameter_bounds()["h_param"][1], 4.0)


def test_schedule_constructor_with_hamiltonians_and_schedule():
    """When Hamiltonians and a partial schedule are provided, missing coefficients default to 0."""
    # H1 acts on qubit 0 (nqubits = 1); H2 acts on qubit 1 (nqubits = 2).
    H1 = PauliZ(0).to_hamiltonian()
    H2 = PauliX(1).to_hamiltonian()
    hams = {"H1": H1, "H2": H2}
    # Provide a schedule that sets only H1 at time step 0.
    sch = {"H1": {0: 0.5}}
    sched = Schedule(dt=1, hamiltonians=hams, coefficients=sch, total_time=10)
    # At t=0, H1 coefficient is set; H2 should be filled in with 0.
    assert _isclose(sched.coefficients["H1"][0], 0.5)
    assert _isclose(sched.coefficients["H2"][0], 1.0)
    # nqubits should be the maximum among Hamiltonians (here, 2 because H2 acts on qubit 1).
    assert sched.nqubits == 2


def test_schedule_constructor_invalid_schedule_reference():
    """Providing a schedule that references a non-declared Hamiltonian raises ValueError."""
    H1 = PauliZ(0).to_hamiltonian()
    hams = {"H1": H1}
    sch = {"H1": {0: 0.5}, "H_unknown": {0: 1.0}}
    with pytest.raises(ValueError, match=r"Missing keys in hamiltonians: {'H_unknown'}"):
        Schedule(dt=1, hamiltonians=hams, coefficients=sch)


@pytest.mark.parametrize(("t", "dt"), [(10, 1), (20, 2)])
def test_len_schedule(t, dt):
    """The length of a Schedule is T/dt (as an integer)."""
    sched = Schedule(dt=dt, total_time=t)
    assert len(sched) == len(sched.tlist)


# --- Schedule Modification Tests ---


def test_add_schedule_step_valid():
    """Adding a new schedule step inserts the coefficient and warns on overwrite."""
    H1 = PauliZ(0).to_hamiltonian()
    hams = {"H1": H1}
    sched = Schedule(total_time=10, dt=1, hamiltonians=hams)
    # Add time step 2 with a new coefficient.
    sched.update_hamiltonian("H1", new_coefficients={2: 1.5})
    assert _isclose(sched.coefficients["H1"][2], 1.5)


def test_add_schedule_step_invalid_reference():
    """Attempting to add a schedule step referencing an undefined Hamiltonian raises ValueError."""
    H1 = PauliZ(0).to_hamiltonian()
    hams = {"H1": H1}
    sched = Schedule(total_time=10, dt=1, hamiltonians=hams)
    with pytest.raises(
        ValueError, match=r"Can't update unknown hamiltonian H_unknown. Did you mean `add_hamiltonian`?"
    ):
        sched.update_hamiltonian("H_unknown", new_coefficients={3: 1.0})


def test_update_hamiltonian_coefficient_valid():
    """Updating the Hamiltonian coefficient at a valid time step works correctly."""
    H1 = PauliZ(0).to_hamiltonian()
    hams = {"H1": H1}
    sched = Schedule(dt=1, hamiltonians=hams, total_time=10)
    sched.update_hamiltonian("H1", new_coefficients={5: 3.0})
    assert _isclose(sched.coefficients["H1"][5], 3.0)


def test_add_hamiltonian_new():
    """Adding a new Hamiltonian updates the schedule using a coefficient function."""
    sched = Schedule(dt=1)
    # Define a coefficient function: coefficient = factor * t.

    def coeff_func(t, factor=2):
        return t * factor

    H1 = PauliZ(0).to_hamiltonian()
    sched.add_hamiltonian("H1", H1, coefficients={(0, 4): coeff_func})
    # For T=4, dt=1, time steps are 0,1,2,3,4; expect coefficient = 2*t.
    for t in range(int(sched.T / sched.dt)):
        assert _isclose(sched.coefficients["H1"][t], float(2 * t))
    # nqubits should update based on the new Hamiltonian.
    assert sched.nqubits >= 1


def test_add_hamiltonian_existing():
    """Adding a Hamiltonian with an existing label warns and does not override the original."""
    H1 = PauliZ(0).to_hamiltonian()
    sched = Schedule(total_time=10, dt=1, hamiltonians={"H1": H1})
    # The original Hamiltonian (H1) remains unchanged.
    assert sched.hamiltonians["H1"] == H1


# --- Schedule Lookup and Iteration Tests ---


def test_getitem_with_exact_time_step():
    """__getitem__ returns the correct Hamiltonian when the time step is defined, including fallback for missing keys."""
    H1 = PauliZ(0).to_hamiltonian()
    H2 = PauliX(1).to_hamiltonian()
    hams = {"H1": H1, "H2": H2}
    # At time step 0: H1 coefficient 0.5, H2 coefficient 0.0; at time step 2: update H2 to 1.0.
    sch = {"H1": {(0, 10): 0.5}, "H2": {0: 0.0, 2: 1.0}}
    sched = Schedule(dt=1, hamiltonians=hams, coefficients=sch)
    # At t=0, expected Hamiltonian = 0.5 * H1.
    result0 = sched[0]
    expected0 = H1 * 0.5
    assert result0 == expected0
    # At t=2, H1 falls back to 0.5 from t=0 and H2 is updated to 1.0.
    result2 = sched[2]
    expected2 = H1 * 0.5 + H2 * 1.0
    assert result2 == expected2


def test_getitem_without_direct_time_step():
    """If a time step is not directly defined, __getitem__ falls back to the most recent earlier time step."""
    H1 = PauliZ(0).to_hamiltonian()
    hams = {"H1": H1}
    sch = {"H1": {0: 0.5}}
    sched = Schedule(dt=1, hamiltonians=hams, coefficients=sch, total_time=10)
    # Requesting time step 3 (undefined) should fall back to time step 0.
    result = sched[3]
    expected = H1 * 0.5
    assert result == expected


def test_get_coefficient():
    """get_coefficient returns the correct coefficient with fallback to earlier time steps."""
    H1 = PauliZ(0).to_hamiltonian()
    hams = {"H1": H1}
    sch = {"H1": {0: 0.5, 4: 1.0}}
    sched = Schedule(hamiltonians=hams, coefficients=sch, interpolation=Interpolation.STEP, dt=0.01)
    assert _isclose(sched.coefficients["H1"][0], 0.5)
    assert _isclose(sched.coefficients["H1"][2], 0.5)  # falls back to t=0
    assert _isclose(sched.coefficients["H1"][4], 1.0)
    assert _isclose(sched.coefficients["H1"][8], 1.0)  # falls back to t=4
    # For an undefined Hamiltonian key, get_coefficient returns 0.

    with pytest.raises(KeyError):
        sched.coefficients["H_unknown"][2]


def test_iteration():
    """Iterating over the Schedule yields Hamiltonians for time steps 0 through T/dt inclusive."""
    H1 = PauliZ(0).to_hamiltonian()
    hams = {"H1": H1}
    # For T=4, dt=1, __len__() returns 4 but iteration yields time steps 0,1,2,3,4 (5 items).
    sched = Schedule(dt=0.01, hamiltonians=hams, coefficients={"H1": {(0, 4): 0.5}})
    results = list(iter(sched))
    assert len(results) == len(sched.tlist)
    # The first item from iteration should equal sched[0].
    assert results[0] == sched[0]


def test_schedule_property_sorting():
    """The schedule property returns a dictionary sorted by time step keys."""
    H1 = PauliZ(0).to_hamiltonian()
    hams = {"H1": H1}
    unsorted_schedule = {"H1": {1: 0.3, 0: 0.1, 2: 0.2}}
    sched = Schedule(hamiltonians=hams, coefficients=unsorted_schedule)
    sorted_keys = list(sched.coefficients.keys())
    assert sorted_keys == sorted(sorted_keys)


def test_schedule_term_and_basevariable_errors():
    # Term with non-Parameter variable
    dummy = BinaryVariable("dummy")
    H1 = PauliZ(0).to_hamiltonian()

    # BaseVariable that is not a Parameter
    # sch2 = {"H1": {0: dummy}}
    # with pytest.raises(
    #     ValueError,
    #     match=r"Tlist can only contain parameters and no variables, but the term dummy contains objects other than parameters.",
    # ):
    #     Schedule(T=10, dt=1, hamiltonians={"H1": H1}, coefficients=sch2)

    term = (dummy) * 2
    sch = {"H1": {0: term}}
    with pytest.raises(
        ValueError,
        match=r"Tlist can only contain parameters and no variables, but the term 2 \* dummy contains objects other than parameters.",
    ):
        Schedule(total_time=10, dt=1, hamiltonians={"H1": H1}, coefficients=sch)


def test_add_schedule_step_term_basevariable_errors():
    dummy = BinaryVariable("dummy")
    term = dummy * 2
    H1 = PauliZ(0).to_hamiltonian()
    sched = Schedule(dt=1, hamiltonians={"H1": H1}, total_time=10)
    with pytest.raises(
        ValueError,
        match=r"Tlist can only contain parameters and no variables, but the term 2 \* dummy contains objects other than parameters.",
    ):
        sched.update_hamiltonian("H1", new_coefficients={0: term})
    with pytest.raises(
        ValueError,
        match=r"Can't update unknown hamiltonian H2. Did you mean `add_hamiltonian`?",
    ):
        sched.update_hamiltonian("H2", new_coefficients={2: dummy})


def test_update_hamiltonian_coefficient_term_basevariable_errors():
    dummy = BinaryVariable("dummy")
    term = dummy * 2
    H1 = PauliZ(0).to_hamiltonian()
    sched = Schedule(total_time=10, dt=1, hamiltonians={"H1": H1})
    with pytest.raises(
        ValueError,
        match=r"Tlist can only contain parameters and no variables, but the term 2 \* dummy contains objects other than parameters.",
    ):
        sched.update_hamiltonian("H1", new_coefficients={1: term})
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad]
        sched.update_hamiltonian("H1", new_coefficients={2: dummy})


def test_draw_method_runs(monkeypatch):
    H1 = PauliZ(0).to_hamiltonian()
    sched = Schedule(total_time=4, dt=1, hamiltonians={"H1": H1}, coefficients={"H1": {0: 0.5}})

    # Monkeypatch renderer to avoid actual plotting
    class DummyRenderer:
        def __init__(self, *a, **kw): ...

        def plot(self, *a, **kw):
            return None

        def save(self, *a, **kw): ...

        def show(self): ...

    monkeypatch.setattr("qilisdk.utils.visualization.schedule_renderers.MatplotlibScheduleRenderer", DummyRenderer)
    sched.draw()
    sched.draw(filepath="dummy_path.png")


def test_add_hamiltonian_term_basevariable_errors():
    # Schedule function returns Term with non-Parameter variable
    dummy = BinaryVariable("dummy")

    def coeff_func_term(t):
        return dummy * 2

    H1 = PauliZ(0).to_hamiltonian()
    sched = Schedule(hamiltonians={"H1": H1}, total_time=10)
    with pytest.raises(
        ValueError,
        match=r"function contains variables that are not time. Only Parameters are allowed.",
    ):
        sched.add_hamiltonian("H2", H1, coefficients={(0, 10): coeff_func_term})

    # Schedule function returns BaseVariable that is not a Parameter
    def coeff_func_basevar(t):
        return dummy

    with pytest.raises(
        ValueError,
        match=r"function contains variables that are not time. Only Parameters are allowed.",
    ):
        sched.add_hamiltonian("H3", H1, coefficients={(0, 10): coeff_func_basevar})


def test_add_schedule_through_function():
    # Define total time and timestep
    T = 10.0
    dt = 0.1
    nqubits = 1

    # Define Hamiltonians
    h_x = sum(X(i) for i in range(nqubits))
    h_z = sum(Z(i) for i in range(nqubits)) - sum(Z(i) * Z(i + 1) for i in range(nqubits - 1))

    # Build a time-dependent schedule
    schedule = Schedule(dt=dt)

    # Add hx with a time-dependent coefficient function
    schedule.add_hamiltonian(label="hx", hamiltonian=h_x, coefficients={(0, T): lambda t: 1 - t / T})

    # Add hz similarly
    schedule.add_hamiltonian(label="hz", hamiltonian=h_z, coefficients={(0, T): lambda t: t / T})

    assert _isclose(schedule.coefficients["hx"][0], 1.0)
    assert _isclose(schedule.coefficients["hz"][0], 0.0)
    assert _isclose(schedule.coefficients["hx"][T], 0.0)
    assert _isclose(schedule.coefficients["hz"][T], 1.0)


def test_linear_schedule_interpolation():
    dt = 1
    H1 = PauliZ(0).to_hamiltonian()
    sch = {"H1": {0: 0, 5: 1, 10: 2}}
    sched = Schedule(dt=dt, hamiltonians={"H1": H1}, coefficients=sch)

    # At t=0, should be 0.0
    assert _isclose(sched.coefficients["H1"][0], 0.0)

    # At t=5, should be 1.0
    assert _isclose(sched.coefficients["H1"][5], 1.0)
    # At t=10, should be 2.0
    assert _isclose(sched.coefficients["H1"][10], 2.0)

    # At t=2, should interpolate between 0 and 1

    assert _isclose(sched.coefficients["H1"][2], 0.4)
    # At t=7, should interpolate between 1 and 2

    assert _isclose(sched.coefficients["H1"][7], 1.4)


def test_linear_schedule_edge_cases():
    T = 10
    dt = 1
    H1 = PauliZ(0).to_hamiltonian()
    # Only one time step defined
    sch = {"H1": {0: 3.0}}
    sched = Schedule(dt=dt, hamiltonians={"H1": H1}, coefficients=sch, total_time=T)
    # All times should return 3.0
    for t in range(0, T + 1, dt):
        assert _isclose(sched.coefficients["H1"][t], 3.0)


def test_linear_schedule_expression():
    dt = 1
    p = Parameter("p", 2.0)
    H1 = PauliZ(0).to_hamiltonian()
    sch = {"H1": {0: p, 10: 4.0}}
    sched = Schedule(dt=dt, hamiltonians={"H1": H1}, coefficients=sch)
    # At t=0, should be p
    assert sched.coefficients["H1"].get_coefficient_expression(0) == p
    # At t=10, should be 4.0
    assert _isclose(sched.coefficients["H1"].get_coefficient_expression(10), 4.0)
    # At t=5, should interpolate between p and 4.0
    expr = sched.coefficients["H1"].get_coefficient(5)
    # Should be a linear combination of p and 4.0
    alpha = (5 - 0) / (10 - 0)
    expected = (1 - alpha) * p + alpha * 4.0
    assert expr == expected.evaluate({p: 2})


def test_schedule_from_interpolator():
    dt = 1
    H1 = PauliZ(0).to_hamiltonian()
    inter = Interpolator({0: 0, 10: 10}, Interpolation.LINEAR)
    sch = {"H1": inter}
    sched1 = Schedule(dt=dt, hamiltonians={"H1": H1}, coefficients=sch)
    assert _isclose(sched1.coefficients["H1"][0], 0.0)
    assert _isclose(sched1.coefficients["H1"][10], 10.0)
    assert _isclose(sched1.coefficients["H1"][5], 5.0)


def test_schedule_get_coeffs_dict():
    dt = 1
    H1 = PauliZ(0).to_hamiltonian()
    coeff_dict_original = {0: 0, 5: 1, 10: 2}
    sch = {"H1": coeff_dict_original}
    sched = Schedule(dt=dt, hamiltonians={"H1": H1}, coefficients=sch)
    coeffs_dict = sched.coefficients_dict
    assert "H1" in coeffs_dict
    assert coeffs_dict["H1"] == coeff_dict_original


def test_schedule_set_dt():
    dt = 1
    H1 = PauliZ(0).to_hamiltonian()
    sch = {"H1": {0: 0, 5: 1, 10: 2}}
    sched = Schedule(dt=dt, hamiltonians={"H1": H1}, coefficients=sch)
    assert sched.dt == dt

    new_dt = 0.5
    sched.set_dt(new_dt)
    assert _isclose(sched.dt, new_dt)

    with pytest.raises(ValueError, match=r"only allowed to be a float"):
        sched.set_dt("test")


def test_schedule_get_value():
    param = Parameter("param", 1.0)
    time_param = Parameter(_TIME_PARAMETER_NAME, 1.0)
    sched = Schedule(dt=1)
    time = 1.0
    term = 2 * param + 3
    assert _isclose(sched._get_value(1.0, time), 1.0)
    assert _isclose(sched._get_value(1.0 + 0j, time), 1.0)
    assert _isclose(sched._get_value(param, time), 1.0)
    assert _isclose(sched._get_value(time_param, time), time)
    with pytest.raises(ValueError, match=r"time is not provided"):
        sched._get_value(time_param)
    assert _isclose(sched._get_value(term, time), 2 * 1.0 + 3)
    with pytest.raises(ValueError, match=r"Invalid value of type"):
        sched._get_value("bad type", time)


def test_schedule_extract_parameters():
    param1 = Parameter("param1", 1.0)
    param2 = Parameter("param2", 2.0)

    sched = Schedule(dt=1)
    term1 = 2 * param1 + 3

    sched._extract_parameters(term1)
    assert param1 in sched._filtered_parameter_map().values()
    assert sched.get_parameter_names() == ["param1"]

    sched = Schedule(dt=1)
    sched._extract_parameters(param1)
    assert param1 in sched._filtered_parameter_map().values()

    var = Variable("var", Domain.REAL)
    bad_term = 2 * param2 + var
    with pytest.raises(ValueError, match=r"contains objects other than parameters"):
        sched._extract_parameters(bad_term)


def test_scale_max_time_bad():
    sched = Schedule(dt=1)
    with pytest.raises(ValueError, match=r"Cannot set the total time to zero."):
        sched.scale_max_time(0)


def test_schedule_add_hamiltonian_from_dict():
    dt = 1
    H1 = PauliZ(0).to_hamiltonian()
    param = Parameter("param", 1.0)
    coeff_dict = {0: 0, 5: param, 10: 2}
    sched = Schedule(dt=dt)
    sched.add_hamiltonian("H1", H1, coefficients=coeff_dict)
    with pytest.raises(ValueError, match=r"already associated"):
        sched.add_hamiltonian("H1", H1, coefficients=coeff_dict)


def test_schedule_add_hamiltonian_from_interpolator():
    dt = 1
    H1 = PauliZ(0).to_hamiltonian()
    param = Parameter("param", 1.0)
    inter = Interpolator({0: 0, 5: param, 10: 2}, Interpolation.LINEAR)
    sched = Schedule(dt=dt)
    sched.add_hamiltonian("H1", H1, coefficients=inter)
    with pytest.raises(ValueError, match=r"already associated"):
        sched.add_hamiltonian("H1", H1, coefficients=inter)


def test_schedule_warns_on_interpolator_extrapolate_mismatch(monkeypatch):
    warnings = []
    monkeypatch.setattr("loguru.logger.warning", lambda msg, *a, **kw: warnings.append(msg))

    H1 = PauliZ(0).to_hamiltonian()
    inter = Interpolator({0: 0, 10: 10}, Interpolation.LINEAR, extrapolate=True)

    # the Interpolator's own setting wins over the Schedule's, but the user is told about it
    sched = Schedule(dt=1, hamiltonians={"H1": H1}, coefficients={"H1": inter}, extrapolate=False)
    assert sched.coefficients["H1"].extrapolate
    assert len(warnings) == 1
    assert "extrapolate set to" in warnings[0]

    # same check on the add_hamiltonian path
    sched2 = Schedule(dt=1, extrapolate=False)
    sched2.add_hamiltonian("H1", H1, coefficients=Interpolator({0: 0, 10: 10}, extrapolate=True))
    assert sched2.coefficients["H1"].extrapolate
    assert len(warnings) == 2


def test_schedule_no_warning_when_extrapolate_matches(monkeypatch):
    warnings = []
    monkeypatch.setattr("loguru.logger.warning", lambda msg, *a, **kw: warnings.append(msg))

    H1 = PauliZ(0).to_hamiltonian()
    inter = Interpolator({0: 0, 10: 10}, Interpolation.LINEAR, extrapolate=True)
    Schedule(dt=1, hamiltonians={"H1": H1}, coefficients={"H1": inter}, extrapolate=True)
    assert not warnings


def test_add_bad_hamiltonian():
    dt = 1
    sched = Schedule(dt=dt)
    with pytest.raises(ValueError, match=r"Expecting a Hamiltonian object"):
        sched.add_hamiltonian("H1", "not a hamiltonian", coefficients={0: 1})
    H1 = PauliZ(0).to_hamiltonian()
    with pytest.raises(ValueError, match=r"Unsupported type of coefficient"):
        sched.add_hamiltonian("H1", H1, coefficients="bad coeffs")


def test_scale_max_time_add_hamiltonian():
    dt = 1
    p = Parameter("p", 2.0)
    H1 = PauliZ(0).to_hamiltonian()
    sch = {"H1": {0: p, 10: 4.0}}
    sched = Schedule(dt=dt)
    sched.scale_max_time(20)
    sched.add_hamiltonian("H1", H1, coefficients=sch["H1"])
    assert _isclose(sched.T, 20.0)


def _schedule_with_different_end_times(**kwargs) -> Schedule:
    return Schedule(
        dt=0.1,
        hamiltonians={"a": X(0), "b": Z(0)},
        coefficients={"a": {0: 0.0, 10: 1.0}, "b": {0: 0.0, 5: 1.0}},
        **kwargs,
    )


@pytest.mark.parametrize(("total", "factor"), [(20, 2.0), (5, 0.5)])
@pytest.mark.parametrize("in_constructor", [True, False])
def test_scale_max_time_keeps_relative_timing(total, factor, in_constructor):
    before = _schedule_with_different_end_times()
    if in_constructor:
        after = _schedule_with_different_end_times(total_time=total)
    else:
        after = _schedule_with_different_end_times()
        after.scale_max_time(total)
    assert _isclose(after.T, total)
    for label in ("a", "b"):
        for t in (1.0, 2.5, 5.0, 8.0, 10.0):
            assert _isclose(after.coefficients[label][t * factor], before.coefficients[label][t])


def test_scale_max_time_twice():
    sched = _schedule_with_different_end_times()
    sched.scale_max_time(20)
    sched.scale_max_time(40)
    assert _isclose(sched.T, 40)
    assert _isclose(sched.coefficients["b"][20.0], 1.0)
    assert _isclose(sched.coefficients["b"][10.0], 0.5)


def test_scale_max_time_add_hamiltonian_uses_original_units():
    sched = _schedule_with_different_end_times(total_time=20)
    sched.add_hamiltonian("c", X(0), coefficients={0: 0.0, 5: 1.0})
    assert sched.coefficients["c"].fixed_tlist == pytest.approx([0, 10])

    # a Hamiltonian ending later than the rest changes the common factor from 2 to 1
    sched.add_hamiltonian("d", X(0), coefficients={0: 0.0, 20: 1.0})
    assert _isclose(sched.T, 20)
    assert sched.coefficients["a"].fixed_tlist == pytest.approx([0, 10])
    assert sched.coefficients["b"].fixed_tlist == pytest.approx([0, 5])
    assert sched.coefficients["d"].fixed_tlist == pytest.approx([0, 20])


def test_scale_max_time_update_hamiltonian_uses_original_units():
    sched = _schedule_with_different_end_times(total_time=20)
    sched.update_hamiltonian("b", new_coefficients={0: 0.0, 2: 1.0})
    assert sched.coefficients["b"].fixed_tlist == pytest.approx([0, 4])

    # shortening the longest Hamiltonian changes the common factor from 2 to 4
    sched.update_hamiltonian("a", new_coefficients={0: 0.0, 5: 1.0})
    assert _isclose(sched.T, 20)
    assert sched.coefficients["a"].fixed_tlist == pytest.approx([0, 20])
    assert sched.coefficients["b"].fixed_tlist == pytest.approx([0, 8])


def test_scale_max_time_follows_parameters():
    end = Parameter("end", 10.0)
    total = Parameter("total", 20.0)
    sched = Schedule(
        hamiltonians={"a": X(0), "b": Z(0)},
        coefficients={"a": {0: 0.0, end: 1.0}, "b": {0: 0.0, 5: 1.0}},
        total_time=total,
    )
    assert sched.coefficients["b"].fixed_tlist == pytest.approx([0, 10])
    sched.set_parameters({"end": 20.0})
    assert sched.coefficients["b"].fixed_tlist == pytest.approx([0, 5])
    sched.set_parameters({"total": 40.0})
    assert sched.coefficients["a"].fixed_tlist == pytest.approx([0, 40])
    assert sched.coefficients["b"].fixed_tlist == pytest.approx([0, 10])


def test_update_hamiltonian_from_interpolator():
    dt = 1
    H1 = PauliZ(0).to_hamiltonian()
    param = Parameter("param", 1.0)
    sched = Schedule(dt=dt, hamiltonians={"H1": H1}, total_time=10)
    inter = Interpolator({0: 0, 5: param, 10: 2}, Interpolation.LINEAR)
    sched.update_hamiltonian("H1", new_coefficients=inter)
    assert _isclose(sched.coefficients["H1"][0], 0.0)
    assert _isclose(sched.coefficients["H1"][10], 2.0)
    assert _isclose(sched.coefficients["H1"][5], 1.0)


def test_bad_update_hamiltonian():
    dt = 1
    H1 = PauliZ(0).to_hamiltonian()
    H2 = PauliX(0).to_hamiltonian()
    sched = Schedule(dt=dt, hamiltonians={"H1": H1}, total_time=10)
    with pytest.raises(ValueError, match=r"Unsupported type of coefficient"):
        sched.update_hamiltonian("H1", new_coefficients="bad coeffs")
    with pytest.raises(ValueError, match=r"Expecting a Hamiltonian object"):
        sched.update_hamiltonian("H1", "bad hamiltonian")
    sched.update_hamiltonian("H1", H2)
    assert sched.hamiltonians["H1"] == H2


def test_print_schedule():
    dt = 1
    H1 = PauliZ(0).to_hamiltonian()
    H2 = PauliX(1).to_hamiltonian()
    hams = {"H1": H1, "H2": H2}
    sch = {"H1": {0: 0.5}, "H2": {0: 0.0, 2: 1.0}}
    sched = Schedule(dt=dt, hamiltonians=hams, coefficients=sch)
    as_str = str(sched)
    assert "Schedule" in as_str
    assert "hamiltonians=" in as_str


# --- Parameter Cache Invalidation Tests ---


def test_schedule_set_parameters_clears_interpolator_cache():
    """set_parameters must clear the Interpolator's evaluated-coefficient cache.

    The Interpolator pre-evaluates Parameter expressions at interpolated time
    steps and stores the resulting float in _cached_time.  If set_parameters
    only updates the Parameter value without calling _delete_cache, the stale
    float is returned instead of the updated one.
    """
    p = Parameter("p", 2.0)
    schedule = Schedule(
        hamiltonians={"H": X(0)},
        coefficients={"H": {0: p, 10: 0.0}},
        dt=1.0,
    )

    # Populate _cached_time with the pre-evaluated float for t=5.
    # Linear interpolation: p*(10-5)/10 + 0.0*(5/10) = p*0.5 = 1.0
    assert _isclose(schedule.coefficients["H"][5.0], 1.0)

    schedule.set_parameters({"p": 4.0})

    # Without cache clearing the stale 1.0 would be returned; must be 2.0.
    assert _isclose(schedule.coefficients["H"][5.0], 2.0)


def test_schedule_set_parameter_values_clears_interpolator_cache():
    """set_parameter_values must clear the Interpolator's evaluated-coefficient cache."""
    p = Parameter("p", 2.0)
    schedule = Schedule(
        hamiltonians={"H": X(0)},
        coefficients={"H": {0: p, 10: 0.0}},
        dt=1.0,
    )

    assert _isclose(schedule.coefficients["H"][5.0], 1.0)

    schedule.set_parameter_values([4.0])

    assert _isclose(schedule.coefficients["H"][5.0], 2.0)


def test_schedule_set_parameter_bounds_propagates_to_interpolator():
    """set_parameter_bounds must update bounds accessible through the Interpolator."""
    p = Parameter("p", 2.0, bounds=(0.0, 3.0))
    schedule = Schedule(
        hamiltonians={"H": X(0)},
        coefficients={"H": {(0, 10): p}},
        dt=1.0,
    )

    assert schedule.get_parameter_bounds()["p"] == (0.0, 3.0)

    schedule.set_parameter_bounds({"p": (0.0, 5.0)})

    assert schedule.get_parameter_bounds()["p"] == (0.0, 5.0)


def test_schedule_linear():
    dt = 1
    H1 = PauliX(0).to_hamiltonian()
    H2 = PauliZ(0).to_hamiltonian()
    sched = Schedule.linear(H1, H2, total_time=10, dt=dt)
    assert sched.hamiltonians == {"driver": H1, "problem": H2}
    assert _isclose(sched.coefficients["driver"][0], 1.0)
    assert _isclose(sched.coefficients["driver"][10], 0.0)
    assert _isclose(sched.coefficients["problem"][0], 0.0)
    assert _isclose(sched.coefficients["problem"][10], 1.0)
    assert _isclose(sched.coefficients["driver"][5], 0.5)
    assert _isclose(sched.coefficients["problem"][5], 0.5)


def test_schedule_quadratic():
    dt = 1
    H1 = PauliX(0).to_hamiltonian()
    H2 = PauliZ(0).to_hamiltonian()
    sched = Schedule.quadratic(H1, H2, total_time=10, dt=dt)
    assert sched.hamiltonians == {"driver": H1, "problem": H2}
    assert _isclose(sched.coefficients["driver"][0], 1.0)
    assert _isclose(sched.coefficients["driver"][10], 0.0)
    assert _isclose(sched.coefficients["problem"][0], 0.0)
    assert _isclose(sched.coefficients["problem"][10], 1.0)
    assert _isclose(sched.coefficients["driver"][5], 0.75)
    assert _isclose(sched.coefficients["problem"][5], 0.25)


def test_schedule_polynomial():
    dt = 1
    H1 = PauliX(0).to_hamiltonian()
    H2 = PauliZ(0).to_hamiltonian()
    sched = Schedule.polynomial(H1, H2, total_time=10, dt=dt, degree=3)
    assert sched.hamiltonians == {"driver": H1, "problem": H2}
    assert _isclose(sched.coefficients["driver"][0], 1.0)
    assert _isclose(sched.coefficients["driver"][10], 0.0)
    assert _isclose(sched.coefficients["problem"][0], 0.0)
    assert _isclose(sched.coefficients["problem"][10], 1.0)
    assert _isclose(sched.coefficients["driver"][5], 0.875)
    assert _isclose(sched.coefficients["problem"][5], 0.125)


def test_schedule_polynomial_with_negative_throws():
    dt = 1
    H1 = PauliX(0).to_hamiltonian()
    H2 = PauliZ(0).to_hamiltonian()
    with pytest.raises(ValueError, match=r"must be at least"):
        Schedule.polynomial(H1, H2, total_time=10, dt=dt, degree=-1)


def test_schedule_sinusoidal():
    dt = 1
    H1 = PauliX(0).to_hamiltonian()
    H2 = PauliZ(0).to_hamiltonian()
    sched = Schedule.sinusoidal(H1, H2, total_time=10, dt=dt)
    assert sched.hamiltonians == {"driver": H1, "problem": H2}
    assert _isclose(sched.coefficients["driver"][0], 1.0)
    assert _isclose(sched.coefficients["driver"][10], 0.0)
    assert _isclose(sched.coefficients["problem"][0], 0.0)
    assert _isclose(sched.coefficients["problem"][10], 1.0)
    assert _isclose(sched.coefficients["driver"][5], math.sqrt(1 / 2))
    assert _isclose(sched.coefficients["problem"][5], 1 - math.sqrt(1 / 2))


def test_calculate_eigenvalues():
    H1 = PauliX(0).to_hamiltonian()
    H2 = PauliZ(0).to_hamiltonian()
    sched = Schedule.linear(H1, H2, total_time=10, dt=1)
    eigenvalues, eigenstates = sched.eig()
    assert len(eigenvalues) == len(sched.tlist)
    assert len(eigenstates) == len(sched.tlist)

    # Check that the at the first step, the eigenvalues are the same as for H1
    evals_h1 = H1.to_qtensor().eigenvalues
    assert np.allclose(eigenvalues[0], evals_h1)

    # Check that at the last step, the eigenvalues are the same as for H2
    evals_h2 = H2.to_qtensor().eigenvalues
    assert np.allclose(eigenvalues[-1], evals_h2)


def test_calculate_eigenvalues_pads_to_full_register():
    # The driver acts on a single qubit while the problem acts on two, so at t=0 (where the
    # problem coefficient vanishes) the summed Hamiltonian only covers one qubit. The spectrum
    # must still be that of the full two qubit register at every time step.
    H1 = PauliX(0).to_hamiltonian()
    H2 = PauliZ(0) * PauliZ(1)
    sched = Schedule.linear(H1, H2, total_time=10, dt=1)
    levels = 4
    eigenvalues, eigenstates = sched.eig(levels=levels)

    assert all(len(evs) == levels for evs in eigenvalues)
    assert all(len(states) == levels for states in eigenstates)

    # At the first step the spectrum is that of H1 padded with an idle qubit.
    evals_h1 = np.sort(np.real(H1.to_qtensor(total_nqubits=2).eigenvalues))
    assert np.allclose(eigenvalues[0], evals_h1[:levels])


def test_schedule_constant():
    dt = 1
    H1 = PauliZ(0).to_hamiltonian()
    sched = Schedule.constant(H1, total_time=10, dt=dt)
    assert sched.hamiltonians == {"constant": H1}
    assert _isclose(sched.coefficients["constant"][0], 1.0)
    assert _isclose(sched.coefficients["constant"][5], 1.0)
    assert _isclose(sched.coefficients["constant"][10], 1.0)
    assert _isclose(sched.T, 10.0)


def test_schedule_chained_linear_single_delegates_to_constant():
    dt = 1
    H1 = PauliX(0).to_hamiltonian()
    sched = Schedule.chained_linear([H1], total_time=10, dt=dt)
    assert "constant" in sched.hamiltonians
    assert _isclose(sched.coefficients["constant"][0], 1.0)
    assert _isclose(sched.coefficients["constant"][10], 1.0)


def test_schedule_chained_linear_two_delegates_to_linear():
    dt = 1
    H1 = PauliX(0).to_hamiltonian()
    H2 = PauliZ(0).to_hamiltonian()
    sched = Schedule.chained_linear([H1, H2], total_time=10, dt=dt)
    assert sched.hamiltonians == {"driver": H1, "problem": H2}
    assert _isclose(sched.coefficients["driver"][0], 1.0)
    assert _isclose(sched.coefficients["problem"][10], 1.0)


def test_schedule_chained_linear_three():
    dt = 1
    H1 = PauliX(0).to_hamiltonian()
    H2 = PauliZ(0).to_hamiltonian()
    H3 = PauliX(0).to_hamiltonian()
    sched = Schedule.chained_linear([H1, H2, H3], total_time=10, dt=dt)
    assert sched.hamiltonians == {"h0": H1, "h1": H2, "h2": H3}

    # boundary values
    assert _isclose(sched.coefficients["h0"][0], 1.0)
    assert _isclose(sched.coefficients["h0"][5], 0.0)
    assert _isclose(sched.coefficients["h0"][10], 0.0)

    assert _isclose(sched.coefficients["h1"][0], 0.0)
    assert _isclose(sched.coefficients["h1"][5], 1.0)
    assert _isclose(sched.coefficients["h1"][10], 0.0)

    assert _isclose(sched.coefficients["h2"][0], 0.0)
    assert _isclose(sched.coefficients["h2"][5], 0.0)
    assert _isclose(sched.coefficients["h2"][10], 1.0)

    # coefficients sum to 1 at all sampled times
    for t in sched.tlist:
        total = sum(sched.coefficients[f"h{i}"][t] for i in range(3))
        assert _isclose(total, 1.0), f"sum={total} at t={t}"


def test_schedule_chained_linear_four():
    dt = 1
    hamiltonians = [
        PauliX(0).to_hamiltonian(),
        PauliZ(0).to_hamiltonian(),
        PauliX(0).to_hamiltonian(),
        PauliZ(0).to_hamiltonian(),
    ]
    sched = Schedule.chained_linear(hamiltonians, total_time=9, dt=dt)
    assert list(sched.hamiltonians.keys()) == ["h0", "h1", "h2", "h3"]

    # each Hamiltonian peaks at its own segment boundary
    assert _isclose(sched.coefficients["h0"][0], 1.0)
    assert _isclose(sched.coefficients["h1"][3], 1.0)
    assert _isclose(sched.coefficients["h2"][6], 1.0)
    assert _isclose(sched.coefficients["h3"][9], 1.0)

    # coefficients sum to 1 at transition midpoints
    for t in [1.5, 4.5, 7.5]:
        total = sum(sched.coefficients[f"h{i}"][t] for i in range(4))
        assert _isclose(total, 1.0), f"sum={total} at t={t}"


def test_schedule_chained_linear_empty_raises():
    with pytest.raises(ValueError, match=r"At least one Hamiltonian"):
        Schedule.chained_linear([], total_time=10)


def test_calculate_eigenvalues_with_too_many_qubits_runs_but_warns(monkeypatch):
    class DummyQTensor:
        def __init__(self, nqubits):
            self.nqubits = nqubits

        def eig(self):
            return np.array([0.0]), []

    warnings = []
    monkeypatch.setattr("loguru.logger.warning", lambda msg, *a, **kw: warnings.append(msg))

    monkeypatch.setattr(Hamiltonian, "to_qtensor", lambda self, total_nqubits=None: DummyQTensor(nqubits=8))
    nqubits = 8
    H1 = sum(X(i) for i in range(nqubits))
    H2 = sum(Z(i) for i in range(nqubits))
    sched = Schedule.linear(H1, H2, total_time=10, dt=1)
    eigenvalues, eigenstates = sched.eig()
    assert any("qubits may be very slow" in w for w in warnings)
    assert len(eigenvalues) == len(sched.tlist)
    assert len(eigenstates) == len(sched.tlist)


def test_schedule_without_max_time_throws():
    H1 = PauliX(0).to_hamiltonian()
    H2 = PauliZ(0).to_hamiltonian()
    with pytest.raises(ValueError, match=r"Total time must be provided at initialization."):
        Schedule(dt=1, hamiltonians={"driver": H1, "problem": H2})


@pytest.mark.parametrize(
    ("total_time", "dt", "expected_npoints"),
    [
        (10.0, 1.0, 11),
        (1.0, 0.1, 11),
        (10.0, 0.5, 21),
        (0.05, 0.1, 2),
    ],
)
def test_tlist_is_spaced_by_dt_and_ends_at_total_time(total_time, dt, expected_npoints):
    """tlist steps by exactly dt, starts at 0 and ends at T."""
    sched = Schedule.linear(PauliX(0), PauliZ(0), total_time, dt=dt)
    tlist = sched.tlist

    assert len(tlist) == expected_npoints
    assert _isclose(tlist[0], 0.0)
    assert _isclose(tlist[-1], total_time)
    spacings = np.diff(tlist)
    assert all(_isclose(spacing, sched.dt) for spacing in spacings)
    assert _isclose(sched.dt, total_time / (expected_npoints - 1))


def test_tlist_snaps_dt_with_a_warning_when_incommensurate(monkeypatch):
    """An incommensurate dt is snapped to divide T exactly, and the user is told once."""
    warnings = []
    monkeypatch.setattr("loguru.logger.warning", lambda msg, *a, **kw: warnings.append(msg))

    sched = Schedule.linear(PauliX(0), PauliZ(0), 10.0, dt=0.3)
    tlist = sched.tlist

    assert len(warnings) == 1
    assert "snapped" in warnings[0]
    assert len(tlist) == 34
    assert _isclose(tlist[-1], 10.0)
    assert _isclose(sched.dt, 10.0 / 33)
    # The warning is not repeated on every access, only once per snapped dt.
    assert sched.tlist == tlist
    assert len(warnings) == 1
    sched.set_dt(0.7)
    assert len(sched.tlist) == 15
    assert len(warnings) == 2


def test_tlist_of_an_empty_schedule_is_the_single_initial_time():
    sched = Schedule(dt=1.0)
    assert sched.T == 0
    assert sched.tlist == [0.0]
    assert sched.dt == 1.0


def _driver_problem_schedule(**kwargs) -> Schedule:
    return Schedule(
        hamiltonians={"driver": PauliX(0).to_hamiltonian(), "problem": PauliZ(0).to_hamiltonian()},
        coefficients={"driver": {0.0: 1.0, 2.0: 0.0}, "problem": {0.0: 0.0, 10.0: 1.0}},
        dt=1.0,
        **kwargs,
    )


def test_schedule_holds_coefficients_defined_over_a_shorter_window(monkeypatch):
    """A coefficient that ends before T stays at its final value instead of being extrapolated."""
    warnings = []
    monkeypatch.setattr("loguru.logger.warning", lambda msg, *a, **kw: warnings.append(msg))

    sched = _driver_problem_schedule()

    assert _isclose(sched.coefficients["driver"][4.0], 0.0)
    assert _isclose(sched.coefficients["driver"][10.0], 0.0)
    assert sched[10.0] == PauliZ(0).to_hamiltonian()
    assert any("assumed constant outside its defined time range" in w for w in warnings)


def test_schedule_extrapolate_extends_the_last_segment():
    sched = _driver_problem_schedule(extrapolate=True)

    assert _isclose(sched.coefficients["driver"][4.0], -1.0)
    assert _isclose(sched.coefficients["driver"][10.0], -4.0)


def test_schedule_add_digital_gate_raises_helpful_error():
    """Adding a digital gate to a schedule points at the analog/digital import mixup."""
    sched = Schedule()
    gate = digital_X(0)
    with pytest.raises(NotAHamiltonianError, match="did you mean to import X, Y, Z or I from qilisdk"):
        sched.add_hamiltonian("h", gate, {0.0: 1.0})


def test_schedule_update_with_digital_gate_raises_helpful_error():
    """Updating a schedule Hamiltonian with a digital gate gives the same guidance."""
    sched = Schedule()
    sched.add_hamiltonian("h", X(0), {0.0: 1.0})
    gate = digital_X(0)
    with pytest.raises(NotAHamiltonianError, match="did you mean to import X, Y, Z or I from qilisdk"):
        sched.update_hamiltonian("h", gate)
