"""
Profile drag of the wing and tails taken from the airfoil polars, in the VLM aerodynamics.
"""

import logging
import warnings

import neuralfoil as nf
import numpy as np
import openmdao.api as om
import pytest
from fastoad.openmdao.validity_checker import ValidityDomainChecker, ValidityStatus
from openmdao.utils.assert_utils import assert_check_partials
from stdatm import AtmosphereWithPartials

from fastuav.models.aerodynamics import airfoil_folder
from fastuav.models.aerodynamics.aerodynamics_fixedwing import (
    AerodynamicsHighSpeed,
    InducedDragConstantVLM,
    TailProfileDrag,
    WingProfileDrag,
)
from fastuav.models.aerodynamics.components import ComputeUnitReynolds
from fastuav.models.aerodynamics.constants import POLAR_POINT_COUNT
from fastuav.models.aerodynamics.external.neuralfoil.neuralfoil_polar import NeuralfoilPolar

from .test_vlm_cache import INPUTS

WING_CL = "data:aerodynamics:wing:cruise:CL"
WING_CD = "data:aerodynamics:wing:cruise:CD"
CD0_WING = "data:aerodynamics:CD0:wing"
K_PROFILE = "data:aerodynamics:wing:cruise:CD_profile:K"
FIT_ERROR = "data:aerodynamics:wing:cruise:CD_profile:fit_error"
K_VLM = "data:aerodynamics:wing:cruise:CDi:K"
K_TOTAL = "data:aerodynamics:CDi:K"
SPEED = "mission:sizing:main_route:cruise:speed:fixedwing"
ALTITUDE = "mission:sizing:main_route:cruise:altitude"
TEMPERATURE = "mission:sizing:dISA"
VTP_CHORD = "data:geometry:tail:vertical:MAC:length"
VTP_SURFACE = "data:geometry:tail:vertical:surface"
SURFACES = ("wing", "horizontal_tail", "vertical_tail")
TRANSITIONS = ["data:aerodynamics:%s:cruise:transition:chord_ratio" % s for s in SURFACES]
CD0_SURFACES = [CD0_WING] + [
    "data:aerodynamics:CD0:tail:%s" % t for t in ("horizontal", "vertical")
]
SHIPPED_AIRFOILS = [
    "naca0012.af",
    "naca23012.af",
    "naca23015.af",
    "naca23018.af",
    "naca63_415.af",
    "naca652415.af",
]


def _padded(values):
    """The polar components fill the end of their vectors with zeros."""
    return np.append(values, np.zeros(POLAR_POINT_COUNT - len(values)))


def _component(component, lift, drag, surface, **inputs):
    problem = om.Problem(reports=False)
    problem.model.add_subsystem("drag", component, promotes=["*"])
    problem.setup()
    problem.set_val("data:aerodynamics:%s:cruise:CL" % surface, _padded(lift))
    problem.set_val("data:aerodynamics:%s:cruise:CD" % surface, _padded(drag))
    for name, value in inputs.items():
        problem.set_val(name, value)
    problem.run_model()
    return problem


def _wing(lift, drag, tc=0.12):
    return _component(WingProfileDrag(), lift, drag, "wing", **{"data:geometry:wing:tc": tc})


def _aerodynamics(transition=1.0, changes=None, **options):
    """The whole VLM aerodynamics on a small UAV."""
    problem = om.Problem(reports=False)
    problem.model.add_subsystem("aero", AerodynamicsHighSpeed(**options), promotes=["*"])
    problem.setup()
    polars = [name for name in INPUTS if name.endswith((":CL", ":CDp"))]
    for name, (value, units) in INPUTS.items():
        if name not in polars and name != "data:aerodynamics:cruise:mach":
            problem.set_val(name, value, units=units)
    problem.set_val(SPEED, 16.0, units="m/s")
    problem.set_val("data:geometry:wing:tc", 0.12)
    problem.set_val("data:geometry:fuselage:length", 1.5, units="m")
    problem.set_val(VTP_CHORD, 0.15, units="m")
    problem.set_val(VTP_SURFACE, 0.06, units="m**2")
    for name in TRANSITIONS:
        problem.set_val(name, transition)
    for name, value in (changes or {}).items():
        problem.set_val(name, value)
    problem.run_model()
    return problem


def _changed_drags(problem, reference):
    """Surfaces whose zero-lift drag is not the one of the reference."""
    return [
        name
        for name in CD0_SURFACES
        if problem.get_val(name) != pytest.approx(reference.get_val(name), rel=1e-3)
    ]


def _neuralfoil(airfoil, reynolds, transition=1.0):
    """Lift and drag coefficients straight from NeuralFoil, from -5 to 14 degrees."""
    path = NeuralfoilPolar()._create_temp_airfoil_file(f"{airfoil_folder.__path__[0]}/{airfoil}")
    aero = nf.get_aero_from_dat_file(
        path,
        alpha=np.arange(-5.0, 14.0, 0.25),
        Re=reynolds,
        xtr_upper=transition,
        xtr_lower=transition,
    )
    return aero["CL"], aero["CD"]


# Components


def test_wing_parabola_is_recovered():
    lift = np.linspace(-0.9, 1.3, 81)
    problem = _wing(lift, 0.008 + 0.007 * lift**2)

    # The polar is read by linear interpolation, hence the tolerance.
    assert problem.get_val(CD0_WING) == pytest.approx(0.008, rel=2e-3)
    assert problem.get_val(K_PROFILE) == pytest.approx(0.007, rel=2e-3)


def test_wing_fit_ignores_the_stall_and_a_small_lift_dip():
    lift = np.linspace(-0.9, 1.3, 81)
    drag = 0.008 + 0.007 * lift**2
    reference = _wing(lift, drag)

    # A dip at CL = 0.6, where the lift comes back over the values already reached, and the stall,
    # where the lift goes down and the drag shoots up.
    dip = np.searchsorted(lift, 0.6)
    lift_dip = np.concatenate([lift[:dip], [0.55, 0.57], lift[dip:], [1.1, 0.9, 0.7]])
    drag_dip = np.concatenate([drag[:dip], [0.05, 0.05], drag[dip:], [0.1, 0.2, 0.3]])
    problem = _wing(lift_dip, drag_dip)

    assert problem.get_val(CD0_WING) == pytest.approx(reference.get_val(CD0_WING))
    assert problem.get_val(K_PROFILE) == pytest.approx(reference.get_val(K_PROFILE))


def test_wing_drag_stays_at_its_last_value_past_the_maximum_lift():
    lift = np.linspace(-0.9, 0.8, 69)
    drag = 0.008 + 0.007 * lift**2
    grid = np.linspace(0.0, 1.0, 21)
    k, cd0 = np.polyfit(grid**2, np.interp(grid, lift, drag), 1)

    problem = _wing(lift, drag)

    assert problem.get_val(CD0_WING) == pytest.approx(cd0)
    assert problem.get_val(K_PROFILE) == pytest.approx(k)


def test_wing_fit_ends_at_the_stall_when_the_lift_comes_back_higher():
    """At low Reynolds numbers the lift at 20 degrees exceeds the maximum before the stall."""
    lift = np.linspace(-0.9, 0.8, 69)
    drag = 0.008 + 0.007 * lift**2
    reference = _wing(lift, drag)

    problem = _wing(
        np.concatenate([lift, [0.7, 0.6, 0.75, 0.9]]), np.concatenate([drag, [0.1, 0.15, 0.2, 0.3]])
    )

    assert problem.get_val(CD0_WING) == pytest.approx(reference.get_val(CD0_WING))
    assert problem.get_val(K_PROFILE) == pytest.approx(reference.get_val(K_PROFILE))


@pytest.mark.parametrize(
    "lowest_drag_lift, status", [(0.0, ValidityStatus.OK), (0.5, ValidityStatus.TOO_HIGH)]
)
def test_polar_far_from_the_parabola_is_reported(lowest_drag_lift, status):
    """The drag of a cambered airfoil is the lowest at some lift, the parabola has it at zero."""
    lift = np.linspace(-0.5, 1.25, 141)
    drag = 0.008 + 0.02 * (lift - lowest_drag_lift) ** 2
    problem = _wing(lift, drag)

    grid = np.linspace(0.0, 1.0, 21)
    parabola = problem.get_val(CD0_WING) + problem.get_val(K_PROFILE) * grid**2
    gap = np.abs(parabola / np.interp(grid, lift, drag) - 1).max()
    assert problem.get_val(FIT_ERROR) == pytest.approx(gap, abs=1e-9)
    records = ValidityDomainChecker.check_problem_variables(problem)
    assert [r.status for r in records if r.variable_name == FIT_ERROR] == [status]


@pytest.mark.parametrize("lift", [[], [0.1, 0.5, 0.9], [-0.9, -0.5, -0.1]])
@pytest.mark.parametrize("surface", ["wing", "horizontal_tail", "vertical_tail"])
def test_polar_without_zero_lift_is_refused(surface, lift):
    """XFOIL drops the angles of attack where it does not converge."""
    component = (
        WingProfileDrag() if surface == "wing" else TailProfileDrag(tail=surface.split("_")[0])
    )
    with pytest.raises(ValueError, match="'drag'.*zero lift"):
        _component(component, lift, np.full(len(lift), 0.01), surface)


@pytest.mark.parametrize("tail", ["horizontal", "vertical"])
def test_tail_drag_is_the_zero_lift_drag_on_the_wing_surface(tail):
    lift = np.linspace(-0.85, 1.15, 81)
    surfaces = {"data:geometry:tail:%s:surface" % tail: 0.2, "data:geometry:wing:surface": 1.6}
    problem = _component(
        TailProfileDrag(tail=tail), lift, 0.01 + 0.002 * lift, "%s_tail" % tail, **surfaces
    )

    assert problem.get_val("data:aerodynamics:CD0:tail:%s" % tail) == pytest.approx(
        0.01 * 0.2 / 1.6
    )


def test_partials():
    # The maximum lift is below the end of the fit, to go through both parts of the polar.
    lift = np.concatenate([np.linspace(-0.93, 0.87, 60), [0.8, 0.7]])
    drag = 0.008 + 0.001 * lift + 0.007 * lift**2
    surfaces = {
        "data:geometry:tail:horizontal:surface": 0.2,
        "data:geometry:wing:surface": 1.6,
    }
    for problem in (
        _wing(lift, drag),
        _component(TailProfileDrag(tail="horizontal"), lift, drag, "horizontal_tail", **surfaces),
    ):
        data = problem.check_partials(out_stream=None, method="fd", form="central", step=1e-6)
        assert_check_partials(data, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("altitude", [150.0, 12000.0])
def test_partials_of_the_reynolds_number(altitude):
    problem = om.Problem(reports=False)
    problem.model.add_subsystem("reynolds", ComputeUnitReynolds(), promotes=["*"])
    problem.setup()
    problem.set_val(SPEED, 16.0, units="m/s")
    problem.set_val(ALTITUDE, altitude, units="m")
    problem.set_val(TEMPERATURE, 20.0, units="K")
    problem.run_model()

    data = problem.check_partials(out_stream=None, method="fd", form="central", step=1e-2)
    assert_check_partials(data, atol=1e-2, rtol=1e-5)


def test_aircraft_constant_adds_the_profile_drag_due_to_lift():
    problem = om.Problem(reports=False)
    problem.model.add_subsystem("constant", InducedDragConstantVLM(), promotes=["*"])
    problem.setup(force_alloc_complex=True)
    problem.set_val(K_VLM, 0.021)
    problem.set_val(K_PROFILE, 0.007)
    problem.run_model()

    assert problem.get_val(K_TOTAL) == pytest.approx(0.028)
    assert_check_partials(problem.check_partials(out_stream=None, method="cs"))


def test_airfoil_thickness_other_than_the_one_of_the_sizing_is_reported():
    lift = np.linspace(-0.9, 1.3, 81)
    drag = 0.008 + 0.007 * lift**2

    with pytest.warns(UserWarning, match="data:geometry:wing:tc"):
        _wing(lift, drag, tc=0.15)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _wing(lift, drag, tc=0.12)


@pytest.mark.parametrize("transition", [1.0, 0.85, 0.3])
@pytest.mark.parametrize("airfoil", SHIPPED_AIRFOILS)
def test_fit_moves_smoothly_with_the_reynolds_number(airfoil, transition):
    """A jump would stop the optimiser."""
    problem = om.Problem(reports=False)
    problem.model.add_subsystem(
        "polar",
        NeuralfoilPolar(airfoil_file=airfoil, alpha_end=20.0, activate_negative_angle=True),
        promotes_outputs=[("CL", WING_CL), ("CD", WING_CD)],
    )
    problem.model.add_subsystem("drag", WingProfileDrag(airfoil_file=airfoil), promotes=["*"])
    problem.setup()
    problem.set_val("polar.mach", 0.05)
    problem.set_val("polar.transition", transition)
    fits = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for reynolds in np.geomspace(1.5e5, 8.0e5, 60):
            problem.set_val("polar.reynolds", reynolds)
            problem.run_model()
            fits.append([problem.get_val(CD0_WING)[0], problem.get_val(K_PROFILE)[0]])

    steps = np.abs(np.diff(fits, axis=0)).max(axis=0)
    assert steps[0] < 1.0e-3
    assert steps[1] < 2.0e-3


# Whole aerodynamics


@pytest.mark.parametrize("transition, temperature", [(1.0, 0.0), (0.3, 20.0)])
def test_drag_matches_neuralfoil_at_the_cruise_reynolds(transition, temperature):
    problem = _aerodynamics(transition=transition, changes={TEMPERATURE: temperature})

    atmosphere = AtmosphereWithPartials(150.0, temperature, altitude_in_feet=False)
    unit_reynolds = 16.0 / atmosphere.kinematic_viscosity
    wing_surface = INPUTS["data:geometry:wing:surface"][0]

    lift, drag = _neuralfoil(
        "naca23012.af", unit_reynolds * INPUTS["data:geometry:wing:MAC:length"][0], transition
    )
    grid = np.linspace(0.0, 1.0, 21)
    k, cd0 = np.polyfit(grid**2, np.interp(grid, lift, drag), 1)
    assert problem.get_val(CD0_WING) == pytest.approx(cd0, rel=1e-2)
    assert problem.get_val(K_TOTAL) - problem.get_val(K_VLM) == pytest.approx(k, rel=1e-2)
    records = ValidityDomainChecker.check_problem_variables(problem)
    assert ValidityStatus.OK in [r.status for r in records if r.variable_name == FIT_ERROR]

    tails = {
        "horizontal": (INPUTS["data:geometry:tail:horizontal:MAC:length"][0], 0.0501),
        "vertical": (0.15, 0.06),
    }
    for tail, (chord, surface) in tails.items():
        lift, drag = _neuralfoil("naca0012.af", unit_reynolds * chord, transition)
        expected = np.interp(0.0, lift, drag) * surface / wing_surface
        assert problem.get_val("data:aerodynamics:CD0:tail:%s" % tail) == pytest.approx(
            expected, rel=1e-2
        )


def test_airfoils_change_the_drag_of_their_own_surface():
    reference = _aerodynamics()
    for option, output in zip(("wing_airfoil", "htp_airfoil", "vtp_airfoil"), CD0_SURFACES):
        problem = _aerodynamics(**{option: "naca23018.af"})
        assert _changed_drags(problem, reference) == [output]


def test_transitions_change_the_drag_of_their_own_surface():
    reference = _aerodynamics()
    for transition, output in zip(TRANSITIONS, CD0_SURFACES):
        problem = _aerodynamics(changes={transition: 0.3})
        assert _changed_drags(problem, reference) == [output]


def test_consistency_constraint_reads_the_constant_of_the_whole_aircraft():
    guess = "optimization:variables:aerodynamics:CDi:K:guess"
    total = _aerodynamics().get_val(K_TOTAL)[0]

    problem = _aerodynamics(changes={guess: total})

    assert problem.get_val(
        "optimization:constraints:aerodynamics:CDi:K:consistency"
    ) == pytest.approx(0.0, abs=1e-9)


def test_transition_has_to_be_given():
    problem = om.Problem(reports=False)
    problem.model.add_subsystem("aero", AerodynamicsHighSpeed(), promotes=["*"])
    problem.setup()

    assert all(np.isnan(problem.get_val(name)) for name in TRANSITIONS)


def test_xfoil_polars_are_reported_as_unfit_for_an_optimisation(caplog):
    problem = om.Problem(reports=False)
    problem.model.add_subsystem("aero", AerodynamicsHighSpeed(use_neuralfoil=False), promotes=["*"])
    with caplog.at_level(logging.WARNING):
        problem.setup()

    assert "XFOIL" in caplog.text
