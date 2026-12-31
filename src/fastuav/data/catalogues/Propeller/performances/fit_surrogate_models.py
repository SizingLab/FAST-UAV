"""
Fit the propeller surrogate models (Ct and Cp polynomials) on APC data with pyvplm >= 0.2.

APC_surrogate_fit_points.csv holds APC's own calculations (PER3 files, v2022-0915), taken where
the designs work:
    - Multi-Rotor: 13 propellers, 8 to 18 in, N.D between 25 and 45 m/s (APC limit: 44.45 m/s),
    - Thin Electric: 27 propellers, 12 to 24 in, 2000 and 3000 RPM.

pyvplm is not a dependency of FAST-UAV. Run this file in an environment that has it, then copy the
printed coefficients to the input files.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from pyvplm.addon.variablepowerlaw import model_terms, regression_models

DATA = Path(__file__).parent / "APC_surrogate_fit_points.csv"
# Order of the terms in PropellerAerodynamicsModel, as powers of (beta, J)
STATIC = [(0, 0), (1, 0), (2, 0)]
DYNAMIC = [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (0, 3), (1, 1), (2, 1), (1, 2)]
# Advance ratios where the errors are measured: hover and climb, or climb and cruise
WORKING_RANGE = {"Multi-Rotor": (0.0, 0.15), "Thin Electric": (0.3, 0.9)}


def monomials(powers, df):
    return np.column_stack([df.beta**b * df.J**j for b, j in powers])


def ranked_powers(df, output, inputs, order):
    """Terms of the full polynomial, ranked by pyvplm from the most to the least influential."""
    models = regression_models(
        df[[output] + inputs].to_numpy(float),
        "pi1",
        order,
        log_space=False,
        test_mode=True,
        plots=False,
        skip_cross_validation=True,
    )
    models = models[0] if isinstance(models, tuple) else models
    last = max(key for key in models if isinstance(key, int))
    terms, _ = model_terms(models, last, names=[output] + inputs)
    return [(row["beta"], row["J"] if "J" in terms else 0) for _, row in terms.iterrows()]


def fit(powers, df, output):
    return np.linalg.lstsq(monomials(powers, df), df[output], rcond=None)[0]


def left_out_error(powers, df, output, scored):
    """RMS relative error [%] on each propeller, predicted by a fit made without it."""
    error = np.empty(len(df))
    for model in df.Model.unique():
        out = (df.Model == model).to_numpy()
        coeff = fit(powers, df[~out], output)
        error[out] = monomials(powers, df[out]) @ coeff / df[output][out].clip(lower=1e-6) - 1
    return 100 * np.sqrt(np.mean(error[scored] ** 2))


def zero_advance_ratio(powers, coeff, betas):
    """Straight line in beta through the first zero of the polynomial in J."""
    J = np.linspace(0, 2, 20001)
    zeros = []
    for beta in betas:
        values = monomials(powers, pd.DataFrame({"beta": beta, "J": J})) @ coeff
        zeros.append(J[np.argmax(values <= 0)] if (values <= 0).any() else np.nan)
    found = np.isfinite(zeros)
    return np.polyfit(np.array(betas)[found], np.array(zeros)[found], 1)[::-1]


def ordered(powers, coeff, reference):
    values = dict(zip(powers, coeff))
    return [round(float(values.get(power, 0.0)), 5) for power in reference]


def main():
    data = pd.read_csv(DATA, sep=";")
    data["beta"] = data.PITCH_IN / data.DIAMETER_IN
    for family, (low, high) in WORKING_RANGE.items():
        df = data[data.TYPE == family].reset_index(drop=True)
        static = df[df.J == 0].reset_index(drop=True)
        scored = (df.J.between(low, high) & (df.Ct > 0.02)).to_numpy()
        print(f"\n{family}: {df.Model.nunique()} propellers, {len(df)} points")
        for output in ("Ct", "Cp"):
            powers = ranked_powers(static, output, ["beta"], 2)
            error = left_out_error(powers, static, output, slice(None))
            print(f"  {output} static  {ordered(powers, fit(powers, static, output), STATIC)}")
            print(f"            left-out error {error:.1f} %")

            powers = ranked_powers(df, output, ["beta", "J"], 3)
            errors = [left_out_error(powers[:n], df, output, scored) for n in range(1, 11)]
            # Fewest terms within 5 % of the lowest error. For the fixed-wing Cp, all ten terms fit as well
            # but are further from the APC files at the speeds flown (16 m/s, pitch of 0.7 and above)
            n = next(i for i, e in enumerate(errors, 1) if e <= 1.05 * min(errors))
            coeff = fit(powers[:n], df, output)
            line = zero_advance_ratio(powers[:n], coeff, sorted(df.beta.unique()))
            polynomial = ordered(powers[:n], coeff, DYNAMIC) + [round(float(x), 5) for x in line]
            print(f"  {output} dynamic {polynomial}")
            print(f"            {n} terms, left-out errors {np.round(errors, 1).tolist()} %")


if __name__ == "__main__":
    main()
