"""
Checks of the FEM wing models: loads, buckling, stiffeners, masses, singular solve, spar
constraints.
"""

import numpy as np
import openmdao.api as om
import pytest
from openmdao.utils.assert_utils import assert_check_partials

from fastuav.models.structures.wing_fem.buckling import (
    plate_buckling_stress,
    stiffened_panel_buckling_stress,
)
from fastuav.models.structures.wing_fem.constraints import (
    SparRootDiameterConstraint,
    SparRootWallThicknessConstraint,
    SparTipDiameterConstraint,
    SparTipWallThicknessConstraint,
)
from fastuav.models.structures.wing_fem.fe_core.assembly import solve_clamped
from fastuav.models.structures.wing_fem.fe_core.beam_solver import solve_bending_beam
from fastuav.models.structures.wing_fem.fe_core.shell_element import (
    membrane_stress,
    shell_stiffness,
)
from fastuav.models.structures.wing_fem.load_distribution import WingLoadDistribution
from fastuav.models.structures.wing_fem.mass import WingEdgesMass
from fastuav.models.structures.wing_fem.tube_spar_foam import TubeSparFoamModel
from fastuav.models.structures.wing_fem.wing_group import WingStructureFEM
from fastuav.models.structures.wing_fem.wingbox import wingbox_model
from fastuav.models.structures.wing_fem.wingbox.wingbox_model import WingboxModel

SPAN = 2.6  # m


def _wingbox(n_span, n_chord, q_nodes, n_stiffeners=0):
    prob = om.Problem(reports=False)
    prob.model.add_subsystem(
        "comp",
        WingboxModel(n_span=n_span, n_chord=n_chord, n_stiffeners=n_stiffeners),
        promotes=["*"],
    )
    prob.setup()
    prob["data:geometry:wing:span"] = SPAN
    prob["data:geometry:wing:root:chord"] = 0.30
    prob["data:geometry:wing:tip:chord"] = 0.16
    prob["data:geometry:wing:root:thickness"] = 0.036
    prob["data:geometry:wing:tip:thickness"] = 0.019
    prob["data:loads:wing:q_nodes"] = q_nodes
    return prob


def _rectangular_wingbox(**inputs):
    """Wing of constant section: box of 150 mm x 36 mm, two blades under each skin."""
    prob = _wingbox(10, 6, np.linspace(200.0, 0.0, 11), n_stiffeners=2)
    prob["data:geometry:wing:tip:chord"] = 0.30
    prob["data:geometry:wing:tip:thickness"] = 0.036
    for end in ("root", "tip"):
        prob[f"data:structures:wing:skin:thickness:{end}"] = 6e-4
        prob[f"data:structures:wing:spar:cap_area:{end}"] = 3e-5
        prob[f"data:structures:wing:spar:web_thickness:{end}"] = 5e-4
        prob[f"data:structures:wing:stiffeners:height:{end}"] = 6e-3
    prob["data:structures:wing:ribs:thickness"] = 1e-3
    prob["data:weight:airframe:wing:ribs:density"] = 160.0
    prob["data:weight:airframe:wing:spar:density"] = 1500.0
    for name, value in inputs.items():
        prob[name] = value
    prob.run_model()
    return prob


def _rectangular_tube_wing():
    """Wing of constant section: tube of 30 mm x 1 mm in a sandwich of 150 mm x 36 mm."""
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("comp", TubeSparFoamModel(), promotes=["*"])
    prob.setup()
    prob["data:geometry:wing:span"] = SPAN
    for end in ("root", "tip"):
        prob[f"data:geometry:wing:{end}:chord"] = 0.30
        prob[f"data:geometry:wing:{end}:thickness"] = 0.036
        prob[f"data:structures:wing:spar:diameter:outer:{end}"] = 0.030
        prob[f"data:structures:wing:spar:wall:thickness:{end}"] = 1e-3
    prob["data:weight:airframe:wing:spar:density"] = 1500.0
    prob["data:loads:wing:q_nodes"] = np.linspace(200.0, 0.0, 21)
    prob.run_model()
    return prob


def test_masses_of_a_rectangular_wingbox():
    prob = _rectangular_wingbox()
    skin = 2 * 0.15 * SPAN * 6e-4 * 1600.0
    stiffeners = 4 * 6e-3 * 6e-4 * SPAN * 1600.0
    spar = (4 * 3e-5 + 2 * 0.036 * 5e-4) * SPAN * 1500.0
    ribs = 2 * 11 * 0.15 * 0.036 * 1e-3 * 160.0
    assert prob["data:weight:airframe:wing:skin:mass"][0] == pytest.approx(skin)
    assert prob["data:weight:airframe:wing:stiffeners:mass"][0] == pytest.approx(stiffeners)
    assert prob["data:weight:airframe:wing:spar:mass"][0] == pytest.approx(spar)
    assert prob["data:weight:airframe:wing:ribs:mass"][0] == pytest.approx(ribs)
    assert prob["data:weight:airframe:wing:box:mass"][0] == pytest.approx(
        skin + stiffeners + spar + ribs
    )


def test_masses_of_a_rectangular_tube_wing():
    prob = _rectangular_tube_wing()
    spar = np.pi * (0.015**2 - 0.014**2) * SPAN * 1500.0
    skin = 2 * 0.15 * 3e-4 * SPAN * 1600.0
    foam = 0.15 * 0.036 * SPAN * 60.0
    assert prob["data:weight:airframe:wing:spar:mass"][0] == pytest.approx(spar)
    assert prob["data:weight:airframe:wing:skin:mass"][0] == pytest.approx(skin)
    assert prob["data:weight:airframe:wing:foam:mass"][0] == pytest.approx(foam)
    assert prob["data:weight:airframe:wing:box:mass"][0] == pytest.approx(spar + skin + foam)


def test_utilisations_of_a_rectangular_wingbox():
    prob = _rectangular_wingbox()
    # Beam theory at the middle of the third bay, away from the clamped root
    bay = SPAN / 2.0 / 10.0
    y = 2.5 * bay
    moment = 200.0 * (SPAN / 2.0 - y) ** 3 / (6.0 * SPAN / 2.0)
    skins_and_caps = (2 * 0.15 * 6e-4 + 4 * 3e-5) * 0.018**2
    webs = 2 * 5e-4 * 0.036**3 / 12.0
    blades = 4 * 6e-3 * 6e-4 * ((0.018 - 3.3e-3) ** 2 + 6e-3**2 / 12.0)
    stress = moment * 0.018 / (skins_and_caps + webs + blades)
    plate = np.pi**2 * 70e9 / (12.0 * (1.0 - 0.3**2))
    allowable = {
        "buckling:skin": 4.0 * plate * (6e-4 / 0.05) ** 2,  # between two blades
        "buckling:stiffeners": 0.43 * plate * 0.1**2,
        "buckling:panel": stiffened_panel_buckling_stress(70e9, 6e-4, bay, 0.15, 2, 6e-3, 6e-4),
        "buckling:caps": np.pi * 70e9 * 3e-5 / (4.0 * bay**2),  # round caps between two ribs
    }
    for mode, limit in allowable.items():
        utilisation = prob[f"data:loads:wing:{mode}"][2]
        assert utilisation == pytest.approx(stress / limit, rel=0.05), mode
    # The skin bends between its supports on top of that
    assert prob["data:loads:wing:strength"][2] == pytest.approx(stress / 300e6, rel=0.1)


def test_strength_of_the_caps_of_a_rectangular_wingbox():
    # Thick webs and a weak spar material: the caps reach their allowable first
    prob = _rectangular_wingbox(
        **{f"data:structures:wing:spar:web_thickness:{end}": 2e-3 for end in ("root", "tip")},
        **{"data:structures:wing:spar:material:stress:max": 60e6},
    )
    y = 2.5 * SPAN / 2.0 / 10.0
    moment = 200.0 * (SPAN / 2.0 - y) ** 3 / (6.0 * SPAN / 2.0)
    skins_and_caps = (2 * 0.15 * 6e-4 + 4 * 3e-5) * 0.018**2
    webs = 2 * 2e-3 * 0.036**3 / 12.0
    blades = 4 * 6e-3 * 6e-4 * ((0.018 - 3.3e-3) ** 2 + 6e-3**2 / 12.0)
    stress = moment * 0.018 / (skins_and_caps + webs + blades)
    assert prob["data:loads:wing:strength"][2] == pytest.approx(stress / 60e6, rel=0.05)


def test_strength_of_the_webs_of_a_rectangular_wingbox():
    # Thin webs, a strong skin and a high load: the shear of the webs passes its allowable
    prob = _rectangular_wingbox(
        **{f"data:structures:wing:spar:web_thickness:{end}": 2e-4 for end in ("root", "tip")},
        **{"data:structures:wing:skin:material:stress:max": 3000e6},
        **{"data:loads:wing:q_nodes": np.linspace(10e3, 0.0, 11)},
    )
    y = 2.5 * SPAN / 2.0 / 10.0
    shear_force = 10e3 * (SPAN / 2.0 - y) ** 2 / SPAN
    von_mises = np.sqrt(3.0) * shear_force / (2 * 2e-4 * 0.036)
    strength = prob["data:loads:wing:strength"]
    assert strength[2] == pytest.approx(von_mises / 600e6, rel=0.05)
    # The margin of the optimiser sees the webs too
    assert strength.max() > 1.0
    margin = prob["data:constraints:structures:wing:failure_margin"][0]
    assert margin + 1.0 == pytest.approx(strength.max(), abs=0.05)


def test_utilisations_of_a_rectangular_tube_wing():
    prob = _rectangular_tube_wing()
    # Beam theory at the middle of the fifth element
    y = 4.5 * SPAN / 2.0 / 20.0
    moment = 200.0 * (SPAN / 2.0 - y) ** 3 / (6.0 * SPAN / 2.0)
    tube = 70e9 * np.pi / 4.0 * (0.015**4 - 0.014**4)
    faces = 70e9 * 2 * 0.15 * 3e-4 * 0.018**2
    foam = 30e6 * 0.15 * 0.036**3 / 12.0
    curvature = moment / (tube + faces + foam)
    allowable_tube = 0.3 * 70e9 * 1e-3 / 0.015
    allowable_face = 0.5 * (70e9 * 30e6 * 30e6 / 2.6) ** (1.0 / 3.0)
    for mode, stress, limit in (
        ("strength", 70e9 * curvature * 0.018, 300e6),
        ("buckling:tube", 70e9 * curvature * 0.015, allowable_tube),
        ("buckling:face", 70e9 * curvature * 0.018, allowable_face),
    ):
        utilisation = prob[f"data:loads:wing:{mode}"][4]
        assert utilisation == pytest.approx(stress / limit, rel=0.01), mode


def test_von_mises_stress_of_a_sheared_panel():
    coords = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.1, 0.0], [0.0, 0.1, 0.0]])
    u = np.zeros(24)
    u[0::6] = 1e-3 * coords[:, 1]  # shear strain of 1e-3
    shear = 70e9 / 2.6 * 1e-3
    stress, top, bottom = membrane_stress(coords[None], 70e9, 0.3, np.array([5e-4]), u[None])
    np.testing.assert_allclose(stress[0], [0.0, 0.0, shear], atol=1.0)
    np.testing.assert_allclose([top[0], bottom[0]], np.sqrt(3.0) * shear)


@pytest.mark.parametrize("wing_model", ["tube_spar_foam", "wingbox_shell"])
def test_lift_shape_of_the_vlm_is_required_when_asked_for(wing_model):
    prob = om.Problem(reports=False)
    prob.model.add_subsystem(
        "wing", WingStructureFEM(wing_model=wing_model, use_aero_vectors=True), promotes=["*"]
    )
    prob.setup()
    prob.final_setup()
    # FAST-OAD refuses to run with an input at NaN
    for name in ("Y_vector", "CL_vector", "chord_vector"):
        assert np.all(np.isnan(prob[f"data:aerodynamics:wing:low_speed:{name}"]))


def test_rigid_rotation_of_a_shell_costs_no_energy():
    coords = np.array([[0.0, 0.0, 0.0], [0.13, 0.0, 0.01], [0.13, 0.03, 0.012], [0.0, 0.03, 0.002]])
    K = shell_stiffness(coords[None], 70e9, 0.3, np.array([5e-4]))[0][0]
    for axis in np.eye(3):
        u = np.concatenate([np.append(np.cross(axis, node), axis) for node in coords])
        np.testing.assert_allclose(K @ u, 0.0, atol=1e-9 * np.abs(K).max())


def test_thin_panel_of_one_element_bends_in_s_shape():
    # Strip clamped at both ends, one end moved across: 12 D b / L**3
    length, width, t = 0.2, 0.02, 5e-4
    coords = np.array(
        [[0.0, 0.0, 0.0], [length, 0.0, 0.0], [length, width, 0.0], [0.0, width, 0.0]]
    )
    K = shell_stiffness(coords[None], 70e9, 0.3, np.array([t]))[0][0]
    w = [6 + 2, 12 + 2]  # nodes of the end that moves
    bending = 70e9 * t**3 / (12.0 * (1.0 - 0.3**2))
    assert K[np.ix_(w, w)].sum() == pytest.approx(12.0 * bending * width / length**3, rel=1e-3)


@pytest.mark.parametrize("n_span", [5, 10, 20])
def test_spar_webs_carry_the_shear(n_span):
    prob = _wingbox(n_span, 6, np.linspace(200.0, 0.0, n_span + 1), n_stiffeners=2)
    # Constant section, so that the caps are not inclined
    prob["data:geometry:wing:tip:chord"] = 0.30
    prob["data:geometry:wing:tip:thickness"] = 0.036
    prob["data:structures:wing:spar:web_thickness:root"] = 5e-4
    prob["data:structures:wing:spar:web_thickness:tip"] = 5e-4
    prob.run_model()
    # Lift applied to the stations out of each bay, shared by two webs
    y = np.linspace(0.0, SPAN / 2.0, n_span + 1)
    lift = 200.0 * (1.0 - y / y[-1])
    bay = y[1]
    loads = np.zeros(n_span + 1)
    loads[:-1] += bay * (2.0 * lift[:-1] + lift[1:]) / 6.0
    loads[1:] += bay * (lift[:-1] + 2.0 * lift[1:]) / 6.0
    shear = np.cumsum(loads[::-1])[-2::-1]
    expected = shear / (2.0 * 0.036 * 5e-4) / plate_buckling_stress(70e9, 5e-4, 0.036, kc=5.35)
    # The clamped bay and the last one, hardly loaded, are left out
    np.testing.assert_allclose(
        prob["data:loads:wing:buckling:webs"][1:-1], expected[1:-1], rtol=0.04
    )


@pytest.mark.parametrize("n_stiffeners", [0, 2])
def test_slender_wingbox_bends_as_a_beam(n_stiffeners):
    n_span, semi_span = 10, 2.5
    eta = np.linspace(0.0, 1.0, n_span + 1)
    q = 200.0 * np.sqrt(1.0 - eta**2)
    prob = _wingbox(n_span, 6, q, n_stiffeners)
    prob["data:geometry:wing:span"] = 2.0 * semi_span
    prob.run_model()

    # Default gauges of the component, at the middle of the bays
    def taper(root, tip):
        return root + (tip - root) * (eta[1:] + eta[:-1]) / 2.0

    h = taper(0.036, 0.019)
    skins = 2.0 * 0.5 * taper(0.30, 0.16) * taper(8e-4, 4e-4) * (h / 2.0) ** 2
    caps = 4.0 * taper(4e-5, 1e-5) * (h / 2.0) ** 2
    webs = 2.0 * taper(6e-4, 4e-4) * h**3 / 12.0
    height = taper(8e-3, 4e-3)
    arm = h / 2.0 - (taper(8e-4, 4e-4) + height) / 2.0
    stiffeners = 2.0 * n_stiffeners * height**2 / 10.0 * (arm**2 + height**2 / 12.0)
    beam = solve_bending_beam(semi_span * eta, 70e9 * (skins + caps + webs + stiffeners), q)
    assert prob["data:loads:wing:w_tip"][0] == pytest.approx(beam["w_tip"], rel=0.06)


def test_thicker_ribs_do_not_hold_the_skin_buckling():
    margins = []
    for thickness in (3e-4, 4e-3):
        prob = _wingbox(10, 6, np.linspace(200.0, 0.0, 11))
        prob["data:structures:wing:ribs:thickness"] = thickness
        prob.run_model()
        margins.append(prob["data:constraints:structures:wing:buckling_margin"][0] + 1.0)
    assert margins[1] == pytest.approx(margins[0], rel=0.03)


def test_panel_without_stiffeners_buckles_as_a_plate():
    panel = stiffened_panel_buckling_stress(70e9, 1e-3, 0.4, 0.2, 0, 0.0, 0.0)
    assert panel == pytest.approx(plate_buckling_stress(70e9, 1e-3, 0.2, kc=4.0))


def test_stiffened_panel_buckles_as_with_finite_strips():
    # Finite-strip analysis of the skin and of two discrete one-sided blades: 26.6 MPa
    panel = stiffened_panel_buckling_stress(70e9, 0.59e-3, 0.235, 0.173, 2, 6.86e-3, 0.686e-3)
    assert panel == pytest.approx(26.6e6, rel=0.04)


def test_stiffeners_weigh_and_hold_the_skin():
    load = np.linspace(200.0, 0.0, 11)
    plain = _wingbox(10, 6, load)
    plain.run_model()
    stiffened = _wingbox(10, 6, load, n_stiffeners=2)
    stiffened["data:structures:wing:stiffeners:height:root"] = 6e-3
    stiffened["data:structures:wing:stiffeners:height:tip"] = 6e-3
    stiffened.run_model()

    # Two blades of 6 mm x 0.6 mm per skin
    mass = stiffened["data:weight:airframe:wing:stiffeners:mass"][0]
    assert mass == pytest.approx(4 * 6e-3 * 0.6e-3 * SPAN * 1600.0, rel=0.01)
    box = "data:weight:airframe:wing:box:mass"
    assert stiffened[box][0] == pytest.approx(plain[box][0] + mass)
    margin = "data:constraints:structures:wing:buckling_margin"
    assert stiffened[margin][0] < plain[margin][0]


def test_stiffeners_out_of_the_mesh_lines_are_refused():
    with pytest.raises(ValueError, match="does not divide n_chord"):
        _wingbox(10, 6, np.zeros(11), n_stiffeners=3)


def test_outputs_along_the_span_agree_with_the_margins():
    prob = _wingbox(10, 6, np.linspace(200.0, 0.0, 11), n_stiffeners=2)
    prob.run_model()
    modes = ("skin", "stiffeners", "panel", "caps", "webs")
    buckling = max(prob[f"data:loads:wing:buckling:{mode}"].max() for mode in modes)
    margin = prob["data:constraints:structures:wing:buckling_margin"][0]
    assert buckling == pytest.approx(margin + 1.0, abs=0.05)
    margin = prob["data:constraints:structures:wing:failure_margin"][0]
    assert prob["data:loads:wing:strength"].max() == pytest.approx(margin + 1.0, abs=0.05)
    assert prob["data:loads:wing:w_nodes"][0] == 0.0
    assert prob["data:loads:wing:w_nodes"][-1] == prob["data:loads:wing:w_tip"][0]


@pytest.mark.parametrize("wing_model", ["tube_spar_foam", "wingbox_shell"])
def test_wing_mass_counts_the_leading_and_trailing_edges(wing_model):
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("wing", WingStructureFEM(wing_model=wing_model), promotes=["*"])
    prob.setup()
    prob["data:geometry:wing:span"] = SPAN
    prob["data:geometry:wing:surface"] = 0.6
    prob["data:geometry:wing:root:chord"] = 0.30
    prob["data:geometry:wing:tip:chord"] = 0.16
    prob["data:geometry:wing:root:thickness"] = 0.036
    prob["data:geometry:wing:tip:thickness"] = 0.019
    prob["data:weight:airframe:wing:skin:density"] = 0.2
    prob["optimization:variables:weight:mtow:guess"] = 11.5
    prob.run_model()
    # Both surfaces of the half of the chord that the box does not cover
    edges = prob["data:weight:airframe:wing:edges:mass"][0]
    assert edges == pytest.approx(2.0 * 0.5 * 0.6 * 0.2)
    assert prob["data:weight:airframe:wing:mass"][0] == pytest.approx(
        prob["data:weight:airframe:wing:box:mass"][0] + edges
    )


def _wingbox_wing(cap_fixity):
    prob = om.Problem(reports=False)
    prob.model.add_subsystem(
        "wing", WingStructureFEM(wing_model="wingbox_shell", n_stiffeners=2), promotes=["*"]
    )
    prob.setup()
    prob["data:geometry:wing:span"] = SPAN
    prob["data:geometry:wing:surface"] = 0.6
    prob["data:geometry:wing:root:chord"] = 0.30
    prob["data:geometry:wing:tip:chord"] = 0.16
    prob["data:geometry:wing:root:thickness"] = 0.036
    prob["data:geometry:wing:tip:thickness"] = 0.019
    prob["optimization:variables:weight:mtow:guess"] = 11.5
    prob["data:structures:wing:spar:cap_fixity"] = cap_fixity
    prob.run_model()
    return prob


def test_cap_fixity_of_the_input_file_only_holds_the_caps():
    pinned, built_in = _wingbox_wing(1.0), _wingbox_wing(4.0)
    caps = "data:loads:wing:buckling:caps"
    assert pinned[caps].max() > 0.0
    # Euler: the critical stress of a column goes as its end fixity
    np.testing.assert_allclose(built_in[caps], pinned[caps] / 4.0, rtol=1e-12)
    others = ["data:weight:airframe:wing:mass", "data:loads:wing:strength"]
    others += [
        f"data:loads:wing:buckling:{mode}" for mode in ("skin", "stiffeners", "panel", "webs")
    ]
    for name in others:
        np.testing.assert_array_equal(built_in[name], pinned[name], err_msg=name)


def test_cap_fixity_has_to_be_positive():
    with pytest.raises(ValueError, match="cap_fixity"):
        _wingbox_wing(0.0)


def test_edges_mass_partials():
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("comp", WingEdgesMass(), promotes=["*"])
    prob.setup()
    prob["data:geometry:wing:surface"] = 0.6
    prob["data:weight:airframe:wing:skin:density"] = 0.2
    prob.run_model()
    data = prob.check_partials(method="fd", form="central", step=1e-4, out_stream=None)
    assert_check_partials(data, atol=1e-8, rtol=1e-8)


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


def test_default_lift_is_elliptic():
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("comp", WingLoadDistribution(n_elements=20), promotes=["*"])
    prob.setup()
    prob["data:geometry:wing:span"] = SPAN
    prob["optimization:variables:weight:mtow:guess"] = 11.5
    prob.run_model()
    q = prob["data:loads:wing:q_nodes"]
    np.testing.assert_allclose(q / q[0], np.sqrt(1.0 - np.linspace(0.0, 1.0, 21) ** 2), atol=0.01)
    # Centre of half an ellipse at 4 / (3 pi) of the half-span
    half_lift = 3.0 * 11.5 * 9.80665 / 2.0
    assert _root_moment(prob, SPAN) == pytest.approx(
        half_lift * 4.0 / (3.0 * np.pi) * SPAN / 2.0, rel=0.02
    )


def test_zeros_completing_the_vlm_vectors_are_ignored():
    y = np.linspace(0.02, 1.25, 30)
    cl = 0.9 * np.sqrt(1.0 - (y / 1.3) ** 2)
    prob = om.Problem(reports=False)
    prob.model.add_subsystem(
        "comp", WingLoadDistribution(n_elements=20, use_aero_vectors=True), promotes=["*"]
    )
    prob.setup()
    prob["data:geometry:wing:span"] = SPAN
    prob["optimization:variables:weight:mtow:guess"] = 11.5
    prob["data:aerodynamics:wing:low_speed:Y_vector"] = np.append(y, np.zeros(20))
    prob["data:aerodynamics:wing:low_speed:CL_vector"] = np.append(cl, np.zeros(20))
    prob["data:aerodynamics:wing:low_speed:chord_vector"] = np.append(0.3 - 0.1 * y, np.zeros(20))
    prob.run_model()

    q = prob["data:loads:wing:q_nodes"]
    # The stations are centres of panels: the tip is half a panel after the last one
    tip = y[-1] + 0.5 * (y[-1] - y[-2])
    shape = np.interp(np.linspace(0.0, tip, 21), y, cl * (0.3 - 0.1 * y))
    np.testing.assert_allclose(q / q[0], shape / shape[0], rtol=1e-12)

    data = prob.check_partials(
        method="fd", form="central", step=1e-6, step_calc="rel", out_stream=None
    )
    # A finite difference would turn the zeros into stations: compare the real ones only.
    for name in ("Y_vector", "CL_vector", "chord_vector"):
        partials = data["comp"][
            "data:loads:wing:q_nodes", f"data:aerodynamics:wing:low_speed:{name}"
        ]
        np.testing.assert_allclose(
            partials["J_fwd"][:, :30], partials["J_fd"][:, :30], rtol=1e-5, atol=1e-4
        )
        assert not np.any(partials["J_fwd"][:, 30:])


def _triangular_lift(span):
    """Lift falling linearly to the tip, given at the centres of 40 panels of a wing of 4 m."""
    y = (np.arange(40) + 0.5) * 2.0 / 40
    prob = om.Problem(reports=False)
    prob.model.add_subsystem(
        "comp", WingLoadDistribution(n_elements=40, use_aero_vectors=True), promotes=["*"]
    )
    prob.setup()
    prob["data:geometry:wing:span"] = span
    prob["optimization:variables:weight:mtow:guess"] = 11.5
    prob["data:aerodynamics:wing:low_speed:Y_vector"] = np.append(y, np.zeros(10))
    prob["data:aerodynamics:wing:low_speed:CL_vector"] = np.append(1.0 - y / 2.0, np.zeros(10))
    prob["data:aerodynamics:wing:low_speed:chord_vector"] = np.append(np.ones(40), np.zeros(10))
    prob.run_model()
    return prob


def _root_moment(prob, span):
    q = prob["data:loads:wing:q_nodes"]
    y = np.linspace(0.0, span / 2.0, q.size)
    # Simpson's rule: the lift is piecewise linear, its moment piecewise quadratic
    weights = np.ones(q.size)
    weights[1:-1:2], weights[2:-1:2] = 4.0, 2.0
    return weights @ (q * y) * (y[1] - y[0]) / 3.0


def test_lift_shape_of_the_vlm_follows_the_span():
    half_lift = 3.0 * 11.5 * 9.80665 / 2.0
    for span in (4.0, 5.0):
        # Centre of a triangular lift at a third of the half-span (0.424 for an ellipse)
        moment = _root_moment(_triangular_lift(span), span)
        assert moment == pytest.approx(half_lift * span / 2.0 / 3.0, rel=2e-3)


def test_lift_shape_of_the_vlm_partials():
    prob = _triangular_lift(5.0)
    data = prob.check_partials(
        method="fd", form="central", step=1e-6, step_calc="rel", out_stream=None
    )
    out = "data:loads:wing:q_nodes"
    for name in ("Y_vector", "CL_vector", "chord_vector"):
        partials = data["comp"][out, f"data:aerodynamics:wing:low_speed:{name}"]
        np.testing.assert_allclose(
            partials["J_fwd"][:, :40], partials["J_fd"][:, :40], rtol=1e-5, atol=1e-4
        )
    partials = data["comp"][out, "data:geometry:wing:span"]
    np.testing.assert_allclose(partials["J_fwd"], partials["J_fd"], rtol=1e-6)
    # Stations given in another unit of length leave the lift as it is
    stations = prob["data:aerodynamics:wing:low_speed:Y_vector"]
    jacobian = data["comp"][out, "data:aerodynamics:wing:low_speed:Y_vector"]["J_fwd"]
    np.testing.assert_allclose(jacobian @ stations, 0.0, atol=1e-9)


def test_lift_shape_of_the_vlm_needs_two_stations():
    prob = om.Problem(reports=False)
    prob.model.add_subsystem(
        "comp", WingLoadDistribution(n_elements=20, use_aero_vectors=True), promotes=["*"]
    )
    prob.setup()
    prob["data:geometry:wing:span"] = SPAN
    prob["optimization:variables:weight:mtow:guess"] = 11.5
    for name in ("Y_vector", "CL_vector", "chord_vector"):
        prob[f"data:aerodynamics:wing:low_speed:{name}"] = 0.0
    with pytest.raises(ValueError, match="two stations"):
        prob.run_model()


@pytest.mark.parametrize(
    "component, limit, constrained, name",
    [
        (
            SparRootDiameterConstraint,
            "data:geometry:wing:root:thickness",
            "data:structures:wing:spar:diameter:outer:root",
            "diameter:root",
        ),
        (
            SparTipDiameterConstraint,
            "data:geometry:wing:tip:thickness",
            "data:structures:wing:spar:diameter:outer:tip",
            "diameter:tip",
        ),
        (
            SparRootWallThicknessConstraint,
            "data:structures:wing:spar:diameter:outer:root",
            "data:structures:wing:spar:wall:thickness:root",
            "wall:thickness:root",
        ),
        (
            SparTipWallThicknessConstraint,
            "data:structures:wing:spar:diameter:outer:tip",
            "data:structures:wing:spar:wall:thickness:tip",
            "wall:thickness:tip",
        ),
    ],
)
def test_spar_constraints(component, limit, constrained, name):
    prob = om.Problem(reports=False)
    prob.model.add_subsystem("comp", component(), promotes=["*"])
    prob.setup()
    output = f"optimization:constraints:structures:wing:spar:{name}"
    largest = 0.02 if "diameter" in name else 0.01  # the wall is compared with the radius
    prob[limit] = 0.02
    for value, sign in ((0.9 * largest, 1.0), (largest, 0.0), (1.1 * largest, -1.0)):
        prob[constrained] = value
        prob.run_model()
        assert np.sign(np.round(prob[output], 12)) == sign
    data = prob.check_partials(method="fd", form="central", step=1e-7, out_stream=None)
    assert_check_partials(data, atol=1e-5, rtol=1e-5)
