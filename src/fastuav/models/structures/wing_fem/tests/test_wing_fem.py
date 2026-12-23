"""
Checks of the FEM wing models: loads, buckling width, singular solve, spar constraints.
"""

import numpy as np
import openmdao.api as om

from fastuav.models.structures.wing_fem.fe_core.assembly import solve_clamped
from fastuav.models.structures.wing_fem.wingbox import wingbox_model
from fastuav.models.structures.wing_fem.wingbox.wingbox_model import WingboxModel

SPAN = 2.6  # m


def _wingbox(n_span, n_chord, q_nodes):
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("comp", WingboxModel(n_span=n_span, n_chord=n_chord), promotes=["*"])
    prob.setup()
    prob["data:geometry:wing:span"] = SPAN
    prob["data:geometry:wing:root:chord"] = 0.30
    prob["data:geometry:wing:tip:chord"] = 0.16
    prob["data:geometry:wing:root:thickness"] = 0.036
    prob["data:geometry:wing:tip:thickness"] = 0.019
    prob["data:loads:wing:q_nodes"] = q_nodes
    return prob


def test_singular_stiffness_is_not_solved():
    u = solve_clamped(np.diag([1.0, 2.0, 0.0]), np.array([0.0, 1.0, 5.0]), [0])
    assert np.all(np.isnan(u[1:]))


def test_failed_solve_penalises_the_wingbox(monkeypatch):
    monkeypatch.setattr(wingbox_model, "solve_clamped", lambda K, F, fixed: np.full(len(F), np.nan))
    prob = _wingbox(4, 2, np.full(5, 100.0))
    prob.run_model()
    assert prob["data:constraints:structures:wing:failure_margin"] == WingboxModel._PENALTY_MARGIN
    assert prob["data:constraints:structures:wing:buckling_margin"] == WingboxModel._PENALTY_MARGIN
