"""
The VLM component stores its results in a cache and takes its partials by finite differences.
These tests check that the cache never answers for a geometry it has not computed: otherwise a
finite-difference step returns the stored result and the partial is zero.
"""

import numpy as np
import openmdao.api as om
import pytest

from fastuav.models.aerodynamics.constants import POLAR_POINT_COUNT
from fastuav.models.aerodynamics.external.vlm.compute_aero import _ComputeAeroVLM
from fastuav.models.aerodynamics.external.vlm.vlm import VLMSimpleGeometry

K = "data:aerodynamics:wing:cruise:CDi:K"
CL_ALPHA_HTP = "data:aerodynamics:tail:horizontal:cruise:CL_alpha"
SPAN = "data:geometry:wing:span"
ROOT_CHORD = "data:geometry:wing:root:chord"
TIP_CHORD = "data:geometry:wing:tip:chord"
FUSELAGE_DIAMETER = "data:geometry:fuselage:diameter:mid"
HTP_SURFACE = "data:geometry:tail:horizontal:surface"
K_HTP = "data:aerodynamics:horizontal_tail:cruise:induced_drag_coefficient"
CL_ALPHA_WING = "data:aerodynamics:wing:cruise:CL_alpha"
MACH = "data:aerodynamics:cruise:mach"
WING_SWEEP = "data:geometry:wing:sweep_25"
HTP_SWEEP = "data:geometry:tail:horizontal:sweep_25"
HTP_SPAN = "data:geometry:tail:horizontal:span"
HTP_ROOT_CHORD = "data:geometry:tail:horizontal:root:chord"
HTP_TIP_CHORD = "data:geometry:tail:horizontal:tip:chord"
HTP_CDP = "data:aerodynamics:horizontal_tail:cruise:CDp"

POLAR_CL = np.linspace(-0.8, 1.3, POLAR_POINT_COUNT)
INPUTS = {
    WING_SWEEP: (0.0, "deg"),
    "optimization:variables:geometry:wing:lambda": (0.577, None),
    "optimization:variables:geometry:wing:AR": (8.6, None),
    "data:geometry:wing:kink:span_ratio": (0.0, None),
    "data:geometry:wing:MAC:length": (0.2577, "m"),
    ROOT_CHORD: (0.3192, "m"),
    TIP_CHORD: (0.1842, "m"),
    "data:geometry:wing:surface": (0.5449, "m**2"),
    SPAN: (2.1647, "m"),
    "data:geometry:flap:span_ratio": (0.7, None),
    "data:geometry:flap:chord_ratio": (0.15, None),
    HTP_SWEEP: (4.0, "deg"),
    "data:geometry:tail:horizontal:lambda": (0.9, None),
    "optimization:variables:geometry:tail:horizontal:AR": (6.0, None),
    HTP_SPAN: (0.5482, "m"),
    "data:geometry:tail:horizontal:MAC:length": (0.0915, "m"),
    HTP_ROOT_CHORD: (0.0962, "m"),
    HTP_TIP_CHORD: (0.0866, "m"),
    HTP_SURFACE: (0.0501, "m**2"),
    FUSELAGE_DIAMETER: (0.3, "m"),
    "data:geometry:wing:dihedral": (0.0, "rad"),
    "data:geometry:wing:twist": (0.0, "rad"),
    "data:aerodynamics:wing:cruise:CL": (POLAR_CL, None),
    "data:aerodynamics:wing:cruise:CDp": (0.01 + 0.01 * POLAR_CL**2, None),
    "data:aerodynamics:horizontal_tail:cruise:CL": (POLAR_CL, None),
    "data:aerodynamics:horizontal_tail:cruise:CDp": (0.01 + 0.01 * POLAR_CL**2, None),
    MACH: (0.0471, None),
    "mission:sizing:main_route:cruise:altitude": (150.0, "m"),
}


def _problem(**changes):
    """A VLM component on its own, evaluated at the reference inputs with the given changes."""
    problem = om.Problem(reports=False)
    problem.model.add_subsystem("vlm", _ComputeAeroVLM(), promotes=["*"])
    problem.setup()
    for name, (value, units) in INPUTS.items():
        problem.set_val(name, changes.get(name, value), units=units)
    problem.run_model()
    return problem


def _fresh(output, **changes):
    """The output computed by a component that has never seen another geometry."""
    return _problem(**changes).get_val(output)[0]


@pytest.mark.parametrize(
    "name, value",
    [(SPAN, 2.3), (ROOT_CHORD, 0.34), (TIP_CHORD, 0.17), (FUSELAGE_DIAMETER, 0.4)],
)
def test_changed_geometry_is_recomputed(name, value):
    """Moving an input that shapes the mesh must not return the result of the old mesh."""
    problem = _problem()
    reference = problem.get_val(K)[0]

    problem.set_val(name, value, units="m")
    problem.run_model()

    assert problem.get_val(K)[0] == pytest.approx(_fresh(K, **{name: value}), rel=1e-12)
    assert problem.get_val(K)[0] != pytest.approx(reference, rel=1e-4)


@pytest.mark.parametrize("name", [SPAN, ROOT_CHORD, TIP_CHORD, FUSELAGE_DIAMETER])
def test_partials_see_the_planform(name):
    """The finite-difference partials of K must match differences between fresh evaluations."""
    step = 1e-4
    value = INPUTS[name][0]
    expected = (_fresh(K, **{name: value + step}) - _fresh(K, **{name: value - step})) / (2 * step)

    declared = _problem().compute_totals(of=[K], wrt=[name])[(K, name)][0, 0]

    assert abs(expected) > 1e-3
    assert declared == pytest.approx(expected, rel=1e-3)


def test_partials_see_the_mach_number():
    """The Mach number must not be rounded, otherwise its partial is zero."""
    step = 1e-4
    value = INPUTS[MACH][0]
    expected = (
        _fresh(CL_ALPHA_WING, **{MACH: value + step})
        - _fresh(CL_ALPHA_WING, **{MACH: value - step})
    ) / (2 * step)

    declared = _problem().compute_totals(of=[CL_ALPHA_WING], wrt=[MACH])[(CL_ALPHA_WING, MACH)]

    assert abs(expected) > 1e-2
    assert declared[0, 0] == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize(
    "surface, sweep, root_chord, tip_chord, span, y_root",
    [
        ("wing", WING_SWEEP, ROOT_CHORD, TIP_CHORD, SPAN, INPUTS[FUSELAGE_DIAMETER][0] / 2),
        ("htp", HTP_SWEEP, HTP_ROOT_CHORD, HTP_TIP_CHORD, HTP_SPAN, 0.0),
    ],
)
def test_mesh_follows_the_quarter_chord_sweep(surface, sweep, root_chord, tip_chord, span, y_root):
    """The quarter-chord line of the mesh must have the sweep given in the inputs."""
    mesh = getattr(_problem(**{sweep: 20.0}).model.vlm, surface)
    tip = np.argmax(mesh["y_panel"])
    x_quarter_chord = mesh["x_le"] + mesh["chord"] / 4

    assert mesh["chord"][0] == pytest.approx(INPUTS[root_chord][0])
    assert mesh["chord"][tip] == pytest.approx(INPUTS[tip_chord][0])
    assert (x_quarter_chord[tip] - x_quarter_chord[0]) / (
        INPUTS[span][0] / 2 - y_root
    ) == pytest.approx(np.tan(np.radians(20.0)))


@pytest.mark.parametrize("output, sweep", [(CL_ALPHA_WING, WING_SWEEP), (CL_ALPHA_HTP, HTP_SWEEP)])
def test_sweep_lowers_the_lift_slope(output, sweep):
    """A swept surface has a lower lift slope than a straight one."""
    assert _fresh(output, **{sweep: 30.0}) < 0.95 * _fresh(output, **{sweep: 0.0})


def test_reference_area_alone_reuses_the_stored_result(monkeypatch):
    """The tail coefficients scale with the area ratio, so a new area needs no new VLM run."""
    problem = _problem()
    reference = problem.get_val(CL_ALPHA_HTP)[0]

    def no_solve(*args, **kwargs):
        raise AssertionError("the VLM was run again")

    monkeypatch.setattr(VLMSimpleGeometry, "compute_wing", no_solve)
    problem.set_val(HTP_SURFACE, 2 * INPUTS[HTP_SURFACE][0], units="m**2")
    problem.run_model()

    assert problem.get_val(CL_ALPHA_HTP)[0] == pytest.approx(2 * reference, rel=1e-12)


@pytest.mark.parametrize(
    "name, value",
    [(HTP_SURFACE, 2 * INPUTS[HTP_SURFACE][0]), (HTP_CDP, INPUTS[HTP_CDP][0] + 0.01)],
)
def test_tail_drag_follows_the_inputs_left_out_of_the_key(name, value):
    """The tail drag depends on the area ratio and on the polars, even when the VLM is reused."""
    problem = _problem()
    problem.set_val(name, value, units=INPUTS[name][1])
    problem.run_model()

    assert problem.get_val(K_HTP)[0] == pytest.approx(_fresh(K_HTP, **{name: value}), rel=1e-12)


def test_cache_stays_bounded():
    """Each finite-difference step stores a result: old ones must be dropped."""
    problem = _problem()
    for span in np.linspace(2.0, 2.4, 200):
        problem.set_val(SPAN, span, units="m")
        problem.run_model()

    assert len(problem.model.vlm._aero_cache) < 100
