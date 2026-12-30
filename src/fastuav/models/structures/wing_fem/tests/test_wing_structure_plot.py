"""
Check of the figure of the FEM wings, drawn from the file that a run of the model writes.
"""

import numpy as np
import openmdao.api as om
import pytest
from fastoad.io import VariableIO
from fastoad.openmdao.variables import VariableList

from fastuav.models.structures.wing_fem.wing_group import WingStructureFEM
from fastuav.utils.postprocessing.analysis_and_plots import wing_structure_plot

MODES = {
    "tube_spar_foam": {
        "strength": "strength",
        "buckling:tube": "buckling of the tube",
        "buckling:face": "wrinkling of the skin",
    },
    "wingbox_shell": {
        "strength": "strength",
        "buckling:skin": "buckling of the skin",
        "buckling:stiffeners": "buckling of the stiffeners alone",
        "buckling:panel": "buckling of the stiffened panel",
        "buckling:caps": "buckling of the spar caps",
        "buckling:webs": "buckling of the spar webs",
    },
}


@pytest.mark.parametrize("wing_model", ["tube_spar_foam", "wingbox_shell"])
def test_wing_structure_plot_draws_what_the_model_wrote(wing_model, tmp_path):
    prob = om.Problem(reports=False)
    prob.model.add_subsystem(
        "wing", WingStructureFEM(wing_model=wing_model, n_stiffeners=2), promotes=["*"]
    )
    prob.setup()
    prob["data:geometry:wing:span"] = 2.6
    prob["data:geometry:wing:surface"] = 0.6
    prob["data:geometry:wing:root:chord"] = 0.30
    prob["data:geometry:wing:tip:chord"] = 0.16
    prob["data:geometry:wing:root:thickness"] = 0.036
    prob["data:geometry:wing:tip:thickness"] = 0.019
    prob["data:weight:airframe:wing:skin:density"] = 0.2
    prob["optimization:variables:weight:mtow:guess"] = 11.5
    prob.run_model()
    file_path = str(tmp_path / "outputs.xml")
    VariableIO(file_path).write(VariableList.from_problem(prob))

    fig = wing_structure_plot(file_path)

    lines = {trace.name: trace for trace in fig.data if trace.name}
    assert set(lines) == set(MODES[wing_model].values())
    for mode, label in MODES[wing_model].items():
        np.testing.assert_allclose(lines[label].y, prob[f"data:loads:wing:{mode}"], rtol=1e-9)
    (bars,) = (trace for trace in fig.data if trace.type == "bar")
    masses = dict(zip(bars.y, bars.x))
    for part, mass in masses.items():
        assert mass == pytest.approx(1e3 * prob[f"data:weight:airframe:wing:{part}:mass"][0])
    assert sum(masses.values()) == pytest.approx(1e3 * prob["data:weight:airframe:wing:mass"][0])
    assert "%.0f g" % sum(masses.values()) in fig.layout.title.text
