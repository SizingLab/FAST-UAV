"""
Checks of the FEM wing models: loads, buckling width, singular solve, spar constraints.
"""

import numpy as np
import openmdao.api as om
import pytest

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


@pytest.mark.parametrize("n_span", [1, 4, 10])
def test_wingbox_loads_keep_the_lift_and_the_root_moment(monkeypatch, n_span):
    loads = {}

    def solve(K, F, fixed):
        loads["F"] = F.reshape(-1, 6)[:, 2]
        return solve_clamped(K, F, fixed)

    monkeypatch.setattr(wingbox_model, "solve_clamped", solve)
    # Linear load, from 200 N/m at the root to 0 at the tip
    prob = _wingbox(n_span, 2, np.linspace(200.0, 0.0, n_span + 1))
    prob.run_model()
    lift = loads["F"].reshape(n_span + 1, -1).sum(axis=1)
    semi_span = SPAN / 2.0
    assert lift.sum() == pytest.approx(200.0 * semi_span / 2.0)
    assert lift @ np.linspace(0.0, semi_span, n_span + 1) == pytest.approx(
        200.0 * semi_span**2 / 6.0
    )


def test_skin_buckling_width_is_the_spar_to_spar_distance(monkeypatch):
    widths = []
    critical_stress = wingbox_model.plate_buckling_stress

    def record(E, t, b, nu, kc):
        if kc == 4.0:  # skin panels
            widths.append(float(np.real(b)))
        return critical_stress(E, t, b, nu=nu, kc=kc)

    monkeypatch.setattr(wingbox_model, "plate_buckling_stress", record)
    prob = _wingbox(4, 6, np.linspace(200.0, 0.0, 5))
    prob.run_model()
    # The box covers half of the chord, which goes from 0.30 m to 0.16 m
    assert max(widths) == pytest.approx(0.15)
    assert min(widths) > 0.08
