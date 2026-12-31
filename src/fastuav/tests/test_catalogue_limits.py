"""Tests of the limits set by the motor, ESC and battery catalogues."""

import fastoad.api as oad
import openmdao.api as om
import pytest
from fastoad.openmdao.validity_checker import ValidityDomainChecker, ValidityStatus

from fastuav.models.propulsion.energy.battery.catalogue import DF as BATTERIES
from fastuav.models.propulsion.esc.catalogue import DF as ESCS
from fastuav.models.propulsion.motor.catalogue import DF as MOTORS
from fastuav.tests.test_convergence_specs import _make_configuration

# Variable -> (catalogue column, units of the column)
LIMITS = {
    "motor:torque:max": (MOTORS["Tmax_Nm"], "N*m"),
    "motor:speed:constant": (MOTORS["Kv_SI"], "rad/V/s"),
    "esc:power:max": (ESCS["Pmax_W"], "W"),
    "esc:voltage": (ESCS["Vmax_V"], "V"),
    "battery:voltage": (BATTERIES["Voltage_V"], "V"),
    "battery:capacity": (BATTERIES["Capacity_As"], "A*s"),
}


def _check_limits(problem, variable, name):
    """Set values on both sides of each limit and compare the statuses reported."""
    column, units = LIMITS[name]
    for value, status in (
        (0.99 * column.min(), ValidityStatus.TOO_LOW),
        (1.01 * column.min(), ValidityStatus.OK),
        (0.99 * column.max(), ValidityStatus.OK),
        (1.01 * column.max(), ValidityStatus.TOO_HIGH),
    ):
        problem.set_val(variable, value, units=units)
        records = ValidityDomainChecker.check_problem_variables(problem)
        assert [r.status for r in records if r.variable_name == variable] == [status]


def test_the_limits_come_from_the_non_dominated_catalogues():
    """The other tests read the same tables as the models, they would not notice another file."""
    assert MOTORS["Kv_SI"].min() == pytest.approx(15.708, rel=1e-4)
    assert ESCS["Pmax_W"].max() == pytest.approx(11396.0)
    assert BATTERIES["Capacity_As"].max() == pytest.approx(489600.0)


@pytest.fixture(scope="module")
def hybrid_problem(tmp_path_factory):
    """The hybrid holds both propulsion families."""
    workdir = str(tmp_path_factory.mktemp("catalogue_limits"))
    problem = oad.FASTOADProblemConfigurator(
        _make_configuration("hybrid", {}, workdir)
    ).get_problem(read_inputs=True)
    problem.setup()
    problem.run_model()
    return problem


@pytest.mark.parametrize("propulsion", ["multirotor", "fixedwing"])
@pytest.mark.parametrize("name", list(LIMITS))
def test_values_outside_the_catalogue_are_reported(hybrid_problem, propulsion, name):
    """The limits must carry the names and units of the aircraft level, or the check is wrong."""
    _check_limits(hybrid_problem, f"data:propulsion:{propulsion}:{name}:estimated", name)


@pytest.mark.parametrize("name", list(LIMITS))
def test_values_outside_the_catalogue_are_reported_for_a_component_alone(name):
    """A component run on its own keeps the names without the propulsion family."""
    component = oad.RegisterOpenMDAOSystem.get_system(f"fastuav.propulsion.{name.split(':')[0]}")
    problem = om.Problem(reports=False)
    problem.model.add_subsystem("component", component, promotes=["*"])
    problem.setup()
    problem.run_model()
    _check_limits(problem, f"data:propulsion:{name}:estimated", name)
