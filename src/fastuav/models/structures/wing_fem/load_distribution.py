"""
Spanwise aerodynamic load distribution for the FEM wing models.

Builds the net distributed transverse load q(y) [N/m] along the half-span and
resamples it onto the FE node mesh. The lift is fixed by the ultimate
load factor and the (guessed) MTOW, consistent with FAST-UAV's analytic spar
sizing (``F_max = n_ult * MTOW * g / 2``):

    integral over the half-span of q(y) dy = n_ult * MTOW * g / 2

so the dynamic pressure / air density / true airspeed all cancel out and are
not needed. Only the *shape* of the lift distribution matters; it is taken
from the VLM spanwise ``CL_vector * chord_vector`` with ``use_aero_vectors``, otherwise
an elliptical stand-in ``sqrt(1 - (y/(b/2))^2)`` derived from the span alone. The VLM
stations are read as fractions of the half-span they were computed for, so the shape
follows the span.

Wing self-weight relief is intentionally omitted (as in the analytic model):
it is a secondary effect and would create a feedback loop with the wing mass
that this group also computes.
"""

from __future__ import annotations

import numpy as np
import openmdao.api as om
from scipy.constants import g

from fastuav.models.aerodynamics.constants import SPAN_MESH_POINT


def build_q_distribution(semi_span, y_src, lift_shape_src, n_ult, mass, n_elements):
    """
    Resample a (relative) lift-distribution shape onto the FE node mesh and
    scale it so the half-span integral carries ``n_ult * mass * g / 2``.

    Parameters
    ----------
    semi_span : half-span b/2 [m].
    y_src : source spanwise stations [m], ascending from 0 to ~b/2.
    lift_shape_src : relative lift per unit span at ``y_src`` (any positive scale).
    n_ult : ultimate load factor [-].
    mass : sizing mass (MTOW guess) [kg].
    n_elements : number of beam elements (FE mesh has n_elements + 1 nodes).

    Returns
    -------
    q_nodes : distributed transverse load at FE nodes [N/m], length n_elements + 1.
    """
    n_nodes = n_elements + 1
    y_fe = np.linspace(0.0, semi_span, n_nodes)

    shape_fe = np.interp(y_fe, y_src, lift_shape_src)
    shape_fe = np.clip(shape_fe, 0.0, None)  # only upward lift sizes the spar

    integral = np.trapezoid(shape_fe, y_fe)
    target = n_ult * mass * g / 2.0  # half-wing ultimate lift [N]
    if integral > 0.0:
        q_nodes = target * shape_fe / integral
    else:
        q_nodes = np.full(n_nodes, target / semi_span)
    return q_nodes


def _interp_weights(x, xp):
    """
    Derivatives of ``np.interp(x, xp, fp)`` with respect to ``fp``, ``x`` and ``xp``, given
    as ``(k, t, inside, dx)``: the value is ``fp[k] + t * (fp[k + 1] - fp[k])`` inside the
    range and the clamped end value outside, as ``np.interp`` does.
    """
    k = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, xp.size - 2)
    dx = xp[k + 1] - xp[k]
    safe_dx = np.where(dx > 0.0, dx, 1.0)
    t = np.clip((x - xp[k]) / safe_dx, 0.0, 1.0)
    inside = (x >= xp[0]) & (x <= xp[-1]) & (dx > 0.0)
    return k, t, inside, safe_dx


class WingLoadDistribution(om.ExplicitComponent):
    """
    OpenMDAO wrapper around :func:`build_q_distribution`.

    With ``use_aero_vectors=False`` (default) the lift shape is an elliptical
    stand-in built from the span only, so the component is self-sufficient and
    does not depend on a VLM aerodynamic solve. Set it ``True`` to drive the
    shape from the VLM spanwise ``CL_vector * chord_vector``, which are then required.
    """

    def initialize(self):
        self.options.declare("n_elements", types=int, default=20)
        self.options.declare(
            "use_aero_vectors",
            types=bool,
            default=False,
            desc="Use VLM spanwise CL/chord vectors for the lift shape.",
        )

    def setup(self):
        n_nodes = self.options["n_elements"] + 1

        self.add_input("data:geometry:wing:span", val=np.nan, units="m")
        self.add_input("mission:sizing:load_factor:ultimate", val=3.0, units=None)
        self.add_input("optimization:variables:weight:mtow:guess", val=np.nan, units="kg")

        if self.options["use_aero_vectors"]:
            self.add_input(
                "data:aerodynamics:wing:low_speed:Y_vector",
                shape=SPAN_MESH_POINT,
                val=np.nan,
                units="m",
            )
            self.add_input(
                "data:aerodynamics:wing:low_speed:CL_vector", shape=SPAN_MESH_POINT, val=np.nan
            )
            self.add_input(
                "data:aerodynamics:wing:low_speed:chord_vector",
                shape=SPAN_MESH_POINT,
                val=np.nan,
                units="m",
            )

        self.add_output(
            "data:loads:wing:q_nodes", val=np.zeros(n_nodes), shape=n_nodes, units="N/m"
        )

    def setup_partials(self):
        self.declare_partials("data:loads:wing:q_nodes", "*", method="exact")

    @staticmethod
    def _vlm_order(inputs):
        # The VLM completes its vectors with zeros: keep the stations that have a chord,
        # sorted by y in case the VLM mesh is not ascending.
        stations = np.flatnonzero(inputs["data:aerodynamics:wing:low_speed:chord_vector"] > 0.0)
        y_vlm = inputs["data:aerodynamics:wing:low_speed:Y_vector"]
        return stations[np.argsort(y_vlm[stations])]

    @staticmethod
    def _vlm_semi_span(y_src):
        # The stations are centres of panels: the tip is half a panel after the last one.
        if y_src.size < 2:
            raise ValueError(
                "use_aero_vectors needs at least two stations with a chord in "
                "data:aerodynamics:wing:low_speed:{Y,CL,chord}_vector."
            )
        return 1.5 * y_src[-1] - 0.5 * y_src[-2]

    def _source_shape(self, inputs, semi_span):
        if self.options["use_aero_vectors"]:
            y_vlm = np.asarray(inputs["data:aerodynamics:wing:low_speed:Y_vector"])
            cl_vlm = np.asarray(inputs["data:aerodynamics:wing:low_speed:CL_vector"])
            chord_vlm = np.asarray(inputs["data:aerodynamics:wing:low_speed:chord_vector"])
            order = self._vlm_order(inputs)
            y_src = y_vlm[order]
            return y_src * semi_span / self._vlm_semi_span(y_src), (cl_vlm * chord_vlm)[order]
        # Elliptical stand-in from the span only.
        y_src = np.linspace(0.0, semi_span, SPAN_MESH_POINT)
        eta = y_src / semi_span
        return y_src, np.sqrt(np.clip(1.0 - eta**2, 0.0, 1.0))

    def compute(self, inputs, outputs):
        semi_span = 0.5 * float(inputs["data:geometry:wing:span"][0])
        y_src, shape_src = self._source_shape(inputs, semi_span)
        outputs["data:loads:wing:q_nodes"] = build_q_distribution(
            semi_span=semi_span,
            y_src=y_src,
            lift_shape_src=shape_src,
            n_ult=float(inputs["mission:sizing:load_factor:ultimate"][0]),
            mass=float(inputs["optimization:variables:weight:mtow:guess"][0]),
            n_elements=self.options["n_elements"],
        )

    def compute_partials(self, inputs, partials):
        n_elem = self.options["n_elements"]
        n_nodes = n_elem + 1
        span = float(inputs["data:geometry:wing:span"][0])
        semi_span = 0.5 * span
        n_ult = float(inputs["mission:sizing:load_factor:ultimate"][0])
        mass = float(inputs["optimization:variables:weight:mtow:guess"][0])
        out = "data:loads:wing:q_nodes"

        q = build_q_distribution(
            semi_span, *self._source_shape(inputs, semi_span), n_ult, mass, n_elem
        )
        partials[out, "mission:sizing:load_factor:ultimate"] = q / n_ult
        partials[out, "optimization:variables:weight:mtow:guess"] = q / mass

        vectors = (
            "data:aerodynamics:wing:low_speed:Y_vector",
            "data:aerodynamics:wing:low_speed:CL_vector",
            "data:aerodynamics:wing:low_speed:chord_vector",
        )
        # Both shapes scale with the span, so only the 1/(b/2) of the normalisation is left.
        partials[out, "data:geometry:wing:span"] = -q / span
        if not self.options["use_aero_vectors"]:
            return

        y_vlm, cl_vlm, chord_vlm = (np.asarray(inputs[name], dtype=float) for name in vectors)
        order = self._vlm_order(inputs)
        scale = semi_span / self._vlm_semi_span(y_vlm[order])
        y_src = scale * y_vlm[order]
        f_src = (cl_vlm * chord_vlm)[order]
        eta = np.linspace(0.0, 1.0, n_nodes)
        y_fe = semi_span * eta

        k, t, inside, dx = _interp_weights(y_fe, y_src)
        raw = np.interp(y_fe, y_src, f_src)
        active = raw > 0.0
        n_src = y_src.size
        rows = np.arange(n_nodes)

        # d shape / d f_src and d shape / d y_src, in the sorted order
        d_f = np.zeros((n_nodes, n_src))
        d_y = np.zeros((n_nodes, n_src))
        d_f[rows, k] += np.where(inside, 1.0 - t, 0.0)
        d_f[rows, k + 1] += np.where(inside, t, 0.0)
        d_f[rows[y_fe < y_src[0]], 0] = 1.0
        d_f[rows[y_fe > y_src[-1]], -1] = 1.0
        slope = np.where(inside, (f_src[k + 1] - f_src[k]) / dx, 0.0)
        d_y[rows, k] += slope * (t - 1.0)
        d_y[rows, k + 1] += -slope * t
        # d_y is with respect to the scaled stations: back to the stations of the VLM,
        # whose last two also set the scale.
        d_tip = np.zeros(n_src)
        d_tip[[-1, -2]] = 1.5, -0.5
        d_y = scale * (d_y - np.outer(d_y @ y_src / semi_span, d_tip))
        d_f *= active[:, None]
        d_y *= active[:, None]

        shape = np.clip(raw, 0.0, None)
        dy_fe = semi_span / n_elem
        trap = np.ones(n_nodes)
        trap[[0, -1]] = 0.5
        integral = dy_fe * trap @ shape
        target = n_ult * mass * g / 2.0
        if integral <= 0.0:
            for name in vectors:
                partials[out, name] = 0.0
            return

        def d_q(d_shape, d_integral):
            # q = target * shape / integral
            return target * (d_shape / integral - np.outer(shape, d_integral) / integral**2)

        d_q_f = d_q(d_f, dy_fe * trap @ d_f)
        d_q_y = d_q(d_y, dy_fe * trap @ d_y)

        # Back to the input order: f_src[j] = cl[order[j]] * chord[order[j]]
        d_cl = np.zeros((n_nodes, y_vlm.size))
        d_chord = np.zeros((n_nodes, y_vlm.size))
        d_yv = np.zeros((n_nodes, y_vlm.size))
        d_cl[:, order] = d_q_f * chord_vlm[order]
        d_chord[:, order] = d_q_f * cl_vlm[order]
        d_yv[:, order] = d_q_y
        partials[out, vectors[0]] = d_yv
        partials[out, vectors[1]] = d_cl
        partials[out, vectors[2]] = d_chord
