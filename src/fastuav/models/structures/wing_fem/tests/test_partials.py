"""
Partials of the FEM wing models, checked against central finite differences at the light
delivery anchor (fixed wing, 11.5 kg, 3.8 g manoeuvre on an elliptic half-wing lift).
"""

import numpy as np
import openmdao.api as om
import pytest
from openmdao.utils.assert_utils import assert_check_partials
from scipy.constants import g

from fastuav.models.aerodynamics.constants import SPAN_MESH_POINT
from fastuav.models.structures.wing_fem.load_distribution import WingLoadDistribution
from fastuav.models.structures.wing_fem.tube_spar_foam import TubeSparFoamModel
from fastuav.models.structures.wing_fem.wingbox.wingbox_model import WingboxModel

SPAN = 2.6  # m
MTOW = 11.5  # kg
LOAD_FACTOR = 3.8
HALF_WING_LIFT = LOAD_FACTOR * MTOW * 9.81 / 2.0  # N


def _elliptic_load(n_nodes):
    eta = np.linspace(0.0, 1.0, n_nodes)
    q_root = 4.0 * HALF_WING_LIFT / (np.pi * SPAN / 2.0)
    return q_root * np.sqrt(np.clip(1.0 - eta**2, 0.0, None))


def _problem(model):
    n_nodes = (
        model.options["n_elements"] + 1
        if isinstance(model, TubeSparFoamModel)
        else model.options["n_span"] + 1
    )
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("comp", model, promotes=["*"])
    prob.setup()
    prob["data:geometry:wing:span"] = SPAN
    prob["data:geometry:wing:root:chord"] = 0.30
    prob["data:geometry:wing:tip:chord"] = 0.16
    prob["data:geometry:wing:root:thickness"] = 0.036
    prob["data:geometry:wing:tip:thickness"] = 0.019
    prob["data:loads:wing:q_nodes"] = _elliptic_load(n_nodes)
    prob.run_model()
    return prob


def _load_problem(use_aero_vectors):
    prob = om.Problem(reports=False)
    prob.model.add_subsystem(
        "comp",
        WingLoadDistribution(n_elements=20, use_aero_vectors=use_aero_vectors),
        promotes=["*"],
    )
    prob.setup()
    prob["data:geometry:wing:span"] = SPAN
    prob["mission:sizing:load_factor:ultimate"] = LOAD_FACTOR
    prob["optimization:variables:weight:mtow:guess"] = MTOW
    if use_aero_vectors:
        # Unsorted stations and a negative lift near the tip, to exercise the sort and
        # the clipping of the shape.
        rng = np.random.default_rng(0)
        y = np.linspace(0.02, 1.25, SPAN_MESH_POINT)
        order = rng.permutation(SPAN_MESH_POINT)
        prob["data:aerodynamics:wing:low_speed:Y_vector"] = y[order]
        prob["data:aerodynamics:wing:low_speed:CL_vector"] = (
            0.9 * np.sqrt(1.0 - (y / 1.3) ** 2) - 0.05
        )[order]
        prob["data:aerodynamics:wing:low_speed:chord_vector"] = (0.3 - 0.1 * y)[order]
    prob.run_model()
    return prob


MODELS = {
    "tube_spar_foam": lambda: TubeSparFoamModel(n_elements=20),
    "wingbox_shell": lambda: WingboxModel(n_span=10, n_chord=6),
    "stiffened_wingbox_shell": lambda: WingboxModel(n_span=10, n_chord=6, n_stiffeners=2),
}


@pytest.mark.parametrize("name", list(MODELS))
def test_fem_partials_are_not_finite_differenced(name):
    prob = _problem(MODELS[name]())
    assert "fd" not in prob.model.comp._approx_schemes


@pytest.mark.parametrize("name", list(MODELS))
def test_fem_partials_match_central_differences(name):
    prob = _problem(MODELS[name]())
    # The stiffness matrices are ill-conditioned enough that round-off pollutes the small
    # steps: with a 1e-3 relative central step, the best one, the finite differences of the
    # wingbox are only good to ~1e-5, depending on the platform.
    data = prob.check_partials(
        method="fd", form="central", step=1e-3, step_calc="rel", out_stream=None
    )
    # The outputs along the span have derivatives too small for a relative tolerance: compare
    # them with the size of the output instead.
    partials = data["comp"]
    along_span = [pair for pair in partials if prob[pair[0]].size > 1]
    for output, variable in along_span:
        error = partials[output, variable]["J_fwd"] - partials[output, variable]["J_fd"]
        scale = np.abs(prob[output]).max() / np.abs(prob[variable]).max()
        assert np.abs(error).max() < 1e-4 * scale, (output, variable)
        del partials[output, variable]
    assert_check_partials(data, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("use_aero_vectors", [False, True])
def test_load_distribution_partials(use_aero_vectors):
    prob = _load_problem(use_aero_vectors)
    assert not prob.model.comp._approx_schemes
    data = prob.check_partials(
        method="fd", form="central", step=1e-6, step_calc="rel", out_stream=None
    )
    assert_check_partials(data, atol=1e-6, rtol=1e-6)


def test_load_distribution_carries_the_half_wing_lift():
    prob = _load_problem(use_aero_vectors=False)
    q = prob["data:loads:wing:q_nodes"]
    y = np.linspace(0.0, SPAN / 2.0, q.size)
    assert np.trapezoid(q, y) == pytest.approx(LOAD_FACTOR * MTOW * g / 2.0, rel=1e-12)
