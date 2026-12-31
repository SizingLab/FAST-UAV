"""Test the propeller surrogate models against the APC points they are fitted on."""

from pathlib import Path

import fastoad.api as oad
import numpy as np
import pandas as pd
import pytest
from fastoad.io import VariableIO
from fastoad.openmdao.validity_checker import ValidityDomainChecker, ValidityStatus

import fastuav
from fastuav.models.propulsion.propeller.aerodynamics.surrogate_models import (
    PropellerAerodynamicsModel,
)
from fastuav.tests.test_convergence_specs import _make_configuration

ROOT = Path(fastuav.__file__).parent
POINTS = ROOT / "data/catalogues/Propeller/performances/APC_surrogate_fit_points.csv"
SOURCE_FILES = ROOT / "notebooks/data/source_files"

CASES = [
    ("problem_inputs_DJI_M600.xml", "multirotor", "Multi-Rotor"),
    ("problem_inputs_doe_optim.xml", "multirotor", "Multi-Rotor"),
    ("problem_inputs_hybrid.xml", "multirotor", "Multi-Rotor"),
    ("problem_inputs_FW.xml", "fixedwing", "Thin Electric"),
    ("problem_inputs_VLM.xml", "fixedwing", "Thin Electric"),
    ("problem_inputs_FW_mdo_VLM_fem_tubespar.xml", "fixedwing", "Thin Electric"),
    ("problem_inputs_FW_mdo_VLM_fem_wingbox.xml", "fixedwing", "Thin Electric"),
    ("problem_inputs_hybrid.xml", "fixedwing", "Thin Electric"),
]

# Terms of the laws, as powers of (beta, J)
STATIC = [(0, 0), (1, 0), (2, 0)]
DYNAMIC = [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (0, 3), (1, 1), (2, 1), (1, 2)]


def test_static_law_follows_the_length_of_the_model():
    beta = 0.5
    line = PropellerAerodynamicsModel.aero_coefficients_static(beta, [0.1, 0.2], [0.01, 0.02])
    parabola = PropellerAerodynamicsModel.aero_coefficients_static(
        beta, [0.1, 0.2, -0.4], [0.01, 0.02, 0.04]
    )
    assert line == pytest.approx((0.2, 0.02))
    assert parabola == pytest.approx((0.1, 0.03))


@pytest.mark.parametrize("file_name, propulsion, family", CASES)
def test_input_files_match_the_apc_points(file_name, propulsion, family):
    variables = VariableIO(SOURCE_FILES / file_name).read()

    def model(coefficient, regime):
        name = f"models:propulsion:{propulsion}:propeller:{coefficient}:{regime}:polynomial"
        return np.array(variables[name].val)

    df = pd.read_csv(POINTS, sep=";")
    df = df[df.TYPE == family]
    beta = (df.PITCH_IN / df.DIAMETER_IN).to_numpy()

    static = (df.J == 0).to_numpy()
    c_t, c_p = PropellerAerodynamicsModel.aero_coefficients_static(
        beta[static], model("Ct", "static"), model("Cp", "static")
    )
    assert np.sqrt(np.mean((c_t / df.Ct[static] - 1) ** 2)) < 0.05
    assert np.sqrt(np.mean((c_p / df.Cp[static] - 1) ** 2)) < 0.09

    dynamic = np.array(
        [
            PropellerAerodynamicsModel.aero_coefficients_axial(
                b, J, model("Ct", "dynamic")[:-2], model("Cp", "dynamic")[:-2]
            )
            for b, J in zip(beta, df.J)
        ]
    )
    assert np.sqrt(np.mean((dynamic[:, 0] - df.Ct) ** 2)) < 0.005
    assert np.sqrt(np.mean((dynamic[:, 1] - df.Cp) ** 2)) < 0.004


@pytest.mark.parametrize("coefficient", ["Ct", "Cp"])
@pytest.mark.parametrize("file_name, propulsion, family", CASES)
def test_coefficients_are_the_fit_of_the_apc_points(file_name, propulsion, family, coefficient):
    variables = VariableIO(SOURCE_FILES / file_name).read()
    df = pd.read_csv(POINTS, sep=";")
    df = df[df.TYPE == family].assign(beta=lambda x: x.PITCH_IN / x.DIAMETER_IN)

    for regime, powers, points in (("static", STATIC, df[df.J == 0]), ("dynamic", DYNAMIC, df)):
        name = f"models:propulsion:{propulsion}:propeller:{coefficient}:{regime}:polynomial"
        stored = np.array(variables[name].val)
        law, zero_line = stored[: len(powers)], stored[len(powers) :]
        kept = law != 0  # the terms dropped by the fit are stored as zeros
        terms = np.column_stack([points.beta**b * points.J**j for b, j in powers])
        fit = np.linalg.lstsq(terms[:, kept], points[coefficient], rcond=None)[0]
        assert law[kept] == pytest.approx(fit, abs=1e-5)

    # The last two coefficients: advance ratio where the dynamic law reaches zero, linear in beta
    J = np.linspace(0, 2, 20001)
    betas = np.unique(df.beta)
    values = [sum(c * beta**b * J**j for c, (b, j) in zip(law, DYNAMIC)) for beta in betas]
    zeros = [J[np.argmax(value <= 0)] for value in values]
    assert zero_line == pytest.approx(np.polyfit(betas, zeros, 1)[::-1], abs=1e-3)


def test_diameters_outside_the_fit_are_reported(tmp_path):
    """The limits must carry the names of the aircraft level, or the checker stays silent."""
    problem = oad.FASTOADProblemConfigurator(
        _make_configuration("hybrid", {}, str(tmp_path))
    ).get_problem(read_inputs=True)
    problem.setup()
    problem.run_model()
    names = {
        f"data:propulsion:{propulsion}:propeller:diameter:estimated"
        for propulsion in ("multirotor", "fixedwing")
    }
    for name in names:
        problem.set_val(name, 4, units="inch")
    records = ValidityDomainChecker.check_problem_variables(problem)
    assert names <= {r.variable_name for r in records if r.status == ValidityStatus.TOO_LOW}
