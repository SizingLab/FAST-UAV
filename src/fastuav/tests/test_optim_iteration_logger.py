"""
Post-processing of the recorded optimisations.
"""

import xml.etree.ElementTree as ET

import openmdao.api as om
import pytest

from fastuav.utils.optim_iteration_logger import best_iteration, export_iteration_as_inputs
from fastuav.utils.sql_to_csv import sql_to_csv

BATTERY = "optimization:variables:propulsion:fixedwing:battery:voltage:k"
ESC = "optimization:variables:propulsion:fixedwing:esc:voltage:k"
CONSISTENCY = "optimization:constraints:aerodynamics:CD0:consistency"


@pytest.fixture
def recorded_cases(tmp_path):
    """Two cases: the first exceeds the upper bound of the constraint, the second is feasible."""
    problem = om.Problem(reports=False)
    problem.model.add_subsystem(
        "comp",
        om.ExecComp(["f = battery + esc", "g = battery - esc"]),
        promotes_inputs=[("battery", BATTERY), ("esc", ESC)],
        promotes_outputs=["f", ("g", CONSISTENCY)],
    )
    problem.model.add_design_var(BATTERY, ref=2.0)
    problem.model.add_design_var(ESC)
    problem.model.add_objective("f")
    problem.model.add_constraint(CONSISTENCY, lower=0.0, upper=0.01, ref=0.1)
    sql_path = tmp_path / "cases.sql"
    problem.driver.add_recorder(om.SqliteRecorder(str(sql_path)))
    problem.setup()
    # The values are set in the model: OpenMDAO versions do not scale the points of a DOE alike.
    for case, (battery, esc) in enumerate([(1.0, 0.0), (2.0, 2.0)]):
        problem.set_val(BATTERY, battery)
        problem.set_val(ESC, esc)
        problem.run_driver(case_prefix=str(case))
    problem.cleanup()
    return str(sql_path)


def test_best_iteration_reads_the_upper_bounds(recorded_cases, tmp_path):
    configuration_file = tmp_path / "configuration.yaml"
    configuration_file.write_text(
        "optimization:\n"
        "  constraints:\n"
        f"    - name: {CONSISTENCY}\n"
        "      lower: 0.0\n"
        "      upper: 0.01\n"
        "      ref: 0.1\n"
    )

    result = best_iteration(recorded_cases, str(configuration_file), verbose=False)

    assert result["best_iter"] == 1
    assert [case["n_violated"] for case in result["summary"]] == [1, 0]
    assert result["summary"][0]["worst"] == pytest.approx(0.99)
    assert result["best_dvs"][BATTERY] == pytest.approx(2.0)


def test_export_writes_the_unscaled_design_variables(recorded_cases, tmp_path):
    tags = BATTERY.split(":")
    template = tmp_path / "template.xml"
    template.write_text(
        "<FASTOAD_model>"
        + "".join(f"<{tag}>" for tag in tags)
        + "0.0"
        + "".join(f"</{tag}>" for tag in reversed(tags))
        + "</FASTOAD_model>"
    )

    output = export_iteration_as_inputs(
        recorded_cases, 1, str(template), str(tmp_path / "inputs.xml"), verbose=False
    )

    assert float(ET.parse(output).getroot().find("/".join(tags)).text) == pytest.approx(2.0)


def test_csv_keeps_the_variables_that_end_alike(recorded_cases, tmp_path):
    df = sql_to_csv(recorded_cases, str(tmp_path / "cases.csv"), verbose=False)

    assert list(df["propulsion:fixedwing:battery:voltage:k"]) == [1.0, 2.0]
    assert list(df["propulsion:fixedwing:esc:voltage:k"]) == [0.0, 2.0]
