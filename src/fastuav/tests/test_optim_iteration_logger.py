"""
Post-processing of the recorded optimisations.
"""

import openmdao.api as om
import pytest

from fastuav.utils.optim_iteration_logger import best_iteration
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
    problem.model.add_design_var(BATTERY)
    problem.model.add_design_var(ESC)
    problem.model.add_objective("f")
    problem.model.add_constraint(CONSISTENCY, lower=0.0, upper=0.01, ref=0.1)
    problem.driver = om.DOEDriver(
        om.ListGenerator([[(BATTERY, 1.0), (ESC, 0.0)], [(BATTERY, 2.0), (ESC, 2.0)]])
    )
    sql_path = tmp_path / "cases.sql"
    problem.driver.add_recorder(om.SqliteRecorder(str(sql_path)))
    problem.setup()
    problem.run_driver()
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


def test_csv_keeps_the_variables_that_end_alike(recorded_cases, tmp_path):
    df = sql_to_csv(recorded_cases, str(tmp_path / "cases.csv"), verbose=False)

    assert list(df["propulsion:fixedwing:battery:voltage:k"]) == [1.0, 2.0]
    assert list(df["propulsion:fixedwing:esc:voltage:k"]) == [0.0, 2.0]
