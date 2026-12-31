"""
``tube_spar_foam`` wing model: a tapered tubular spar (Euler-Bernoulli beam FEM)
with a foam-cored sandwich skin that *shares* the spanwise bending.

Section idealisation at each spanwise station (neutral axis at mid-thickness,
upper/lower symmetric):

* Tube spar              -> E_spar * I_tube
* Two sandwich faces     -> E_skin * I_faces,  I_faces ~= 2 * A_face * (h/2)^2
  separated by the airfoil thickness h, each of area A_face = w_box * t_face
* Foam core (depth h)    -> E_foam * I_foam,   I_foam = w_box * h^3 / 12
  the foam stabilises the faces and provides the shear connection that lets the
  skin carry bending alongside the spar.

Effective bending stiffness  EI_eff(y) = E_spar*I_tube + E_skin*I_faces +
E_foam*I_foam  feeds the shared :func:`solve_bending_beam`. Outer-fibre stresses
are recovered for both the spar and the faces, normalised by their respective
allowables, and KS-aggregated into a single dimensionless failure margin
(``<= 0`` is feasible). The objective for the top-level MDO is the total wing
structural mass (spar + faces + foam, both half-wings).
"""

from __future__ import annotations

import numpy as np
import openmdao.api as om

from .buckling import sandwich_wrinkling_stress, tube_local_buckling_stress
from .fe_core.beam_element import BeamElement2D, tube_section_properties
from .fe_core.beam_solver import solve_bending_beam
from .fe_core.stress import ks_aggregate

# Scalar inputs, in the column order of the forward-mode derivatives below.
_SCALAR_INPUTS = (
    ("span", "data:geometry:wing:span"),
    ("c_root", "data:geometry:wing:root:chord"),
    ("c_tip", "data:geometry:wing:tip:chord"),
    ("h_root", "data:geometry:wing:root:thickness"),
    ("h_tip", "data:geometry:wing:tip:thickness"),
    ("E_spar", "data:structures:wing:spar:material:E"),
    ("sig_spar", "data:structures:wing:spar:material:stress:max"),
    ("E_skin", "data:structures:wing:skin:material:E"),
    ("sig_skin", "data:structures:wing:skin:material:stress:max"),
    ("E_foam", "data:structures:wing:foam:E"),
    ("rho_spar", "data:weight:airframe:wing:spar:density"),
    ("rho_skin", "data:structures:wing:skin:material:density"),
    ("rho_foam", "data:structures:wing:foam:density"),
    ("d_out_root", "data:structures:wing:spar:diameter:outer:root"),
    ("d_out_tip", "data:structures:wing:spar:diameter:outer:tip"),
    ("t_wall_root", "data:structures:wing:spar:wall:thickness:root"),
    ("t_wall_tip", "data:structures:wing:spar:wall:thickness:tip"),
    ("t_face", "data:structures:wing:skin:face:thickness"),
)
_Q_NODES = "data:loads:wing:q_nodes"
_OUTPUTS = (
    "data:weight:airframe:wing:box:mass",
    "data:weight:airframe:wing:spar:mass",
    "data:weight:airframe:wing:skin:mass",
    "data:weight:airframe:wing:foam:mass",
    "data:constraints:structures:wing:failure_margin",
    "data:constraints:structures:wing:buckling_margin",
    "data:loads:wing:sigma_max",
    "data:loads:wing:w_tip",
    "data:loads:wing:w_nodes",
    "data:loads:wing:strength",
    "data:loads:wing:buckling:tube",
    "data:loads:wing:buckling:face",
)

# 2D beam stiffness: K_e = EI * sum(_K_COEF * L**_K_POW) / L**3
_K_COEF = np.array(
    [
        [12.0, 6.0, -12.0, 6.0],
        [6.0, 4.0, -6.0, 2.0],
        [-12.0, -6.0, 12.0, -6.0],
        [6.0, 2.0, -6.0, 4.0],
    ]
)
_K_POW = np.array([[0, 1, 0, 1], [1, 2, 1, 2], [0, 1, 0, 1], [1, 2, 1, 2]]) - 3


_GEOMETRY = ("span", "c_root", "c_tip", "h_root", "h_tip")
_GAUGES = ("d_out_root", "d_out_tip", "t_wall_root", "t_wall_tip", "t_face")
_STIFFNESS = ("E_spar", "E_skin", "E_foam")
_SPAR_MASS = ("span", "d_out_root", "d_out_tip", "t_wall_root", "t_wall_tip", "rho_spar")
_SKIN_MASS = ("span", "c_root", "c_tip", "t_face", "rho_skin")
_FOAM_MASS = ("span", "c_root", "c_tip", "h_root", "h_tip", "rho_foam")
_STRUCTURAL = _GEOMETRY + _GAUGES + _STIFFNESS
# Scalar inputs each output depends on; the structural outputs also depend on the load.
_DEPENDENCIES = {
    "data:weight:airframe:wing:box:mass": tuple(
        dict.fromkeys(_SPAR_MASS + _SKIN_MASS + _FOAM_MASS)
    ),
    "data:weight:airframe:wing:spar:mass": _SPAR_MASS,
    "data:weight:airframe:wing:skin:mass": _SKIN_MASS,
    "data:weight:airframe:wing:foam:mass": _FOAM_MASS,
    "data:constraints:structures:wing:failure_margin": _STRUCTURAL + ("sig_spar", "sig_skin"),
    "data:constraints:structures:wing:buckling_margin": _STRUCTURAL,
    "data:loads:wing:sigma_max": _STRUCTURAL,
    "data:loads:wing:w_tip": _STRUCTURAL,
    "data:loads:wing:w_nodes": _STRUCTURAL,
    "data:loads:wing:strength": _STRUCTURAL + ("sig_spar", "sig_skin"),
    "data:loads:wing:buckling:tube": _STRUCTURAL,
    "data:loads:wing:buckling:face": _STRUCTURAL,
}
_LOADED = _OUTPUTS[4:]


def _ks_weights(values, rho):
    """Gradient of the KS aggregate with respect to its arguments."""
    w = np.exp(rho * (values - values.max()))
    return w / w.sum()


class TubeSparFoamModel(om.ExplicitComponent):
    """FEM sizing of the tube-spar + foam-sandwich-skin wing."""

    def initialize(self):
        self.options.declare("n_elements", types=int, default=20)
        self.options.declare("ks_rho", types=float, default=100.0)
        self.options.declare(
            "box_chord_ratio",
            types=float,
            default=0.5,
            desc="Chord fraction over which the sandwich skin carries spanwise bending.",
        )
        self.options.declare(
            "tube_buckling_coeff",
            types=float,
            default=0.3,
            desc="Knockdown x classical coefficient for thin-tube "
            "local (shell) buckling, sigma_cr = coeff*E*t/R.",
        )
        self.options.declare(
            "wrinkling_coeff",
            types=float,
            default=0.5,
            desc="Coefficient for sandwich-face wrinkling, "
            "sigma_wr = coeff*(E_face*E_core*G_core)^(1/3).",
        )

    def setup(self):
        n_elem = self.options["n_elements"]
        n_nodes = n_elem + 1

        # Geometry
        self.add_input("data:geometry:wing:span", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:thickness", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:thickness", val=np.nan, units="m")

        # Materials
        self.add_input("data:structures:wing:spar:material:E", val=70.0e9, units="Pa")
        self.add_input("data:structures:wing:spar:material:stress:max", val=600.0e6, units="Pa")
        self.add_input("data:structures:wing:skin:material:E", val=70.0e9, units="Pa")
        self.add_input("data:structures:wing:skin:material:stress:max", val=300.0e6, units="Pa")
        self.add_input("data:structures:wing:foam:E", val=30.0e6, units="Pa")
        self.add_input("data:weight:airframe:wing:spar:density", val=1600.0, units="kg/m**3")
        self.add_input("data:structures:wing:skin:material:density", val=1600.0, units="kg/m**3")
        self.add_input("data:structures:wing:foam:density", val=60.0, units="kg/m**3")

        # Design variables (tapered tube + face thickness)
        self.add_input("data:structures:wing:spar:diameter:outer:root", val=0.040, units="m")
        self.add_input("data:structures:wing:spar:diameter:outer:tip", val=0.024, units="m")
        self.add_input("data:structures:wing:spar:wall:thickness:root", val=0.002, units="m")
        self.add_input("data:structures:wing:spar:wall:thickness:tip", val=0.001, units="m")
        self.add_input("data:structures:wing:skin:face:thickness", val=0.0003, units="m")

        # Load (from WingLoadDistribution)
        self.add_input("data:loads:wing:q_nodes", val=np.zeros(n_nodes), shape=n_nodes, units="N/m")

        # Outputs: masses
        self.add_output("data:weight:airframe:wing:box:mass", units="kg", lower=0.0)
        self.add_output("data:weight:airframe:wing:spar:mass", units="kg", lower=0.0)
        self.add_output("data:weight:airframe:wing:skin:mass", units="kg", lower=0.0)
        self.add_output("data:weight:airframe:wing:foam:mass", units="kg", lower=0.0)
        # Outputs: sizing constraints + diagnostics
        self.add_output("data:constraints:structures:wing:failure_margin", units=None)
        self.add_output("data:constraints:structures:wing:buckling_margin", units=None)
        self.add_output("data:loads:wing:sigma_max", units="Pa")
        self.add_output("data:loads:wing:w_tip", units="m")
        # Along the span, for the plots: deflection of the nodes, and utilisation of each
        # element (1: allowable reached at the ultimate load)
        self.add_output("data:loads:wing:w_nodes", shape=n_nodes, units="m")
        self.add_output("data:loads:wing:strength", shape=n_elem, units=None)
        self.add_output("data:loads:wing:buckling:tube", shape=n_elem, units=None)
        self.add_output("data:loads:wing:buckling:face", shape=n_elem, units=None)

    def setup_partials(self):
        # Exact derivatives of the discrete model, carried in forward mode through the
        # beam solve: finite differences needed a step tuned to the thin gauges.
        names = dict(_SCALAR_INPUTS)
        for output, keys in _DEPENDENCIES.items():
            self.declare_partials(output, [names[key] for key in keys], method="exact")
            if output in _LOADED:
                self.declare_partials(output, _Q_NODES, method="exact")

    def compute(self, inputs, outputs):
        values, _ = self._evaluate(inputs, with_derivatives=False)
        for name in _OUTPUTS:
            outputs[name] = values[name]

    def compute_partials(self, inputs, partials):
        _, derivatives = self._evaluate(inputs, with_derivatives=True)
        n_s = len(_SCALAR_INPUTS)
        col = {key: i for i, (key, _) in enumerate(_SCALAR_INPUTS)}
        names = dict(_SCALAR_INPUTS)
        for output, keys in _DEPENDENCIES.items():
            d = derivatives[output]
            for key in keys:
                partials[output, names[key]] = d[col[key]].reshape(-1, 1)
            if output in _LOADED:
                partials[output, _Q_NODES] = d[n_s:].T.reshape(-1, d[n_s:].shape[0])

    def _evaluate(self, inputs, with_derivatives):
        """
        Outputs of the model and, if asked, their derivatives with respect to every input.

        Each quantity ``x`` travels with ``dx``, of shape ``(n_inputs, *x.shape)``: one row
        per scalar input, then one per load node. The beam solve is differentiated
        through ``K du = dF - dK u``.
        """
        n_elem = self.options["n_elements"]
        n_nodes = n_elem + 1
        kbox = self.options["box_chord_ratio"]
        rho_ks = self.options["ks_rho"]

        v = {key: float(inputs[name][0]) for key, name in _SCALAR_INPUTS}
        q_nodes = np.asarray(inputs[_Q_NODES], dtype=float)
        n_s = len(_SCALAR_INPUTS)
        n_in = n_s + n_nodes
        col = {key: i for i, (key, _) in enumerate(_SCALAR_INPUTS)}

        def unit(key, shape=()):
            d = np.zeros((n_in, *shape))
            d[col[key]] = 1.0
            return d

        def taper(root, tip, scale=1.0):
            value = scale * (v[root] + (v[tip] - v[root]) * eta)
            d = np.zeros((n_in, n_nodes))
            d[col[root]] = scale * (1.0 - eta)
            d[col[tip]] = scale * eta
            return value, d

        def mid(x, dx):
            return 0.5 * (x[:-1] + x[1:]), 0.5 * (dx[:, :-1] + dx[:, 1:])

        # --- Spanwise station geometry (linear taper, root->tip) ---
        semi_span = 0.5 * v["span"]
        eta = np.linspace(0.0, 1.0, n_nodes)
        y_nodes = semi_span * eta
        R_out, dR = taper("d_out_root", "d_out_tip", 0.5)
        t_wall, dt = taper("t_wall_root", "t_wall_tip")
        chord, dc = taper("c_root", "c_tip")
        h, dh = taper("h_root", "h_tip")  # airfoil thickness -> box height
        w_box, dw = kbox * chord, kbox * dc
        t_face = v["t_face"]
        e_tf = unit("t_face", (n_nodes,))

        # --- Section properties at nodes ---
        R_in = R_out - t_wall
        A_tube = np.array([tube_section_properties(R, t)[0] for R, t in zip(R_out, t_wall)])
        I_tube = np.array([tube_section_properties(R, t)[1] for R, t in zip(R_out, t_wall)])
        dA_tube = 2.0 * np.pi * (t_wall * dR + R_in * dt)
        dI_tube = np.pi * ((R_out**3 - R_in**3) * dR + R_in**3 * dt)
        A_face = w_box * t_face
        dA_face = t_face * dw + w_box * e_tf
        I_faces = 2.0 * (A_face * (0.5 * h) ** 2 + w_box * t_face**3 / 12.0)
        dI_faces = 2.0 * (
            dA_face * (0.5 * h) ** 2
            + A_face * 0.5 * h * dh
            + dw * t_face**3 / 12.0
            + w_box * t_face**2 / 4.0 * e_tf
        )
        I_foam = w_box * h**3 / 12.0
        dI_foam = dw * h**3 / 12.0 + w_box * h**2 / 4.0 * dh
        EI_eff = v["E_spar"] * I_tube + v["E_skin"] * I_faces + v["E_foam"] * I_foam
        dEI = (
            v["E_spar"] * dI_tube
            + v["E_skin"] * dI_faces
            + v["E_foam"] * dI_foam
            + unit("E_spar", (n_nodes,)) * I_tube
            + unit("E_skin", (n_nodes,)) * I_faces
            + unit("E_foam", (n_nodes,)) * I_foam
        )

        # --- Bending solution on the shared 1D backbone ---
        EI_mid, dEI_mid = mid(EI_eff, dEI)
        sol = solve_bending_beam(y_nodes, EI_mid, q_nodes)
        M = sol["M_bending"]
        w_tip = sol["w_tip"]

        # --- Stress recovery at element midpoints ---
        R_mid, dR_mid = mid(R_out, dR)
        h_mid, dh_mid = mid(h, dh)
        sigma_spar = np.abs(M) * v["E_spar"] * R_mid / EI_mid
        sigma_face = np.abs(M) * v["E_skin"] * (0.5 * h_mid) / EI_mid

        u_spar = sigma_spar / v["sig_spar"]
        u_face = sigma_face / v["sig_skin"]
        u_all = np.concatenate([u_spar, u_face])
        failure_margin = ks_aggregate(u_all, rho_ks) - 1.0

        # --- Buckling utilisation (compression side; |bending stress| is the
        #     compressed-fibre magnitude for the symmetric section) ---
        t_wall_mid, dt_mid = mid(t_wall, dt)
        c_tube = self.options["tube_buckling_coeff"]
        sig_cr_tube = tube_local_buckling_stress(v["E_spar"], t_wall_mid, R_mid, coeff=c_tube)
        sig_wr = sandwich_wrinkling_stress(
            v["E_skin"], v["E_foam"], coeff=self.options["wrinkling_coeff"]
        )
        u_tube_buck = sigma_spar / sig_cr_tube
        u_face_buck = sigma_face / sig_wr
        u_buck = np.concatenate([u_tube_buck, u_face_buck])
        buckling_margin = ks_aggregate(u_buck, rho_ks) - 1.0

        # --- Mass (both half-wings) ---
        m_spar = 2.0 * v["rho_spar"] * np.trapezoid(A_tube, y_nodes)
        m_faces = 2.0 * v["rho_skin"] * np.trapezoid(2.0 * A_face, y_nodes)
        m_foam = 2.0 * v["rho_foam"] * np.trapezoid(w_box * h, y_nodes)

        values = {
            "data:weight:airframe:wing:box:mass": m_spar + m_faces + m_foam,
            "data:weight:airframe:wing:spar:mass": m_spar,
            "data:weight:airframe:wing:skin:mass": m_faces,
            "data:weight:airframe:wing:foam:mass": m_foam,
            "data:constraints:structures:wing:failure_margin": failure_margin,
            "data:constraints:structures:wing:buckling_margin": buckling_margin,
            "data:loads:wing:sigma_max": max(sigma_spar.max(), sigma_face.max()),
            "data:loads:wing:w_tip": w_tip,
            "data:loads:wing:w_nodes": sol["u"][0::2],
            "data:loads:wing:strength": np.maximum(u_spar, u_face),
            "data:loads:wing:buckling:tube": u_tube_buck,
            "data:loads:wing:buckling:face": u_face_buck,
        }
        if not with_derivatives:
            return values, None

        # --- Beam solve: K du = dF - dK u, all inputs at once ---
        u = sol["u"]
        L = semi_span / n_elem
        dL = unit("span") * 0.5 / n_elem
        k_bar = _K_COEF * L**_K_POW
        dk_bar = _K_COEF * _K_POW * L ** (_K_POW - 1.0)
        n_dof = 2 * n_nodes
        rhs = np.zeros((n_in, n_dof))
        K = np.zeros((n_dof, n_dof))
        for e in range(n_elem):
            dofs = slice(2 * e, 2 * e + 4)
            u_e = u[dofs]
            K[dofs, dofs] += EI_mid[e] * k_bar
            rhs[:, dofs] -= np.outer(dEI_mid[:, e], k_bar @ u_e)
            rhs[:, dofs] -= np.outer(dL * EI_mid[e], dk_bar @ u_e)
            ql, qr = q_nodes[e], q_nodes[e + 1]
            rhs[n_s + e, dofs] += BeamElement2D.consistent_load_vector(L, 1.0, 0.0)
            rhs[n_s + e + 1, dofs] += BeamElement2D.consistent_load_vector(L, 0.0, 1.0)
            dF_dL = (
                np.array(
                    [
                        21.0 * ql + 9.0 * qr,
                        2.0 * L * (3.0 * ql + 2.0 * qr),
                        9.0 * ql + 21.0 * qr,
                        -2.0 * L * (2.0 * ql + 3.0 * qr),
                    ]
                )
                / 60.0
            )
            rhs[:, dofs] += np.outer(dL, dF_dL)
        du = np.zeros((n_in, n_dof))
        free = slice(2, n_dof)  # root clamped
        du[:, free] = np.linalg.solve(K[free, free], rhs[:, free].T).T

        # M_e = EI_e * (theta_right - theta_left) / L
        d_theta = u[3::2] - u[1:-2:2]
        dd_theta = du[:, 3::2] - du[:, 1:-2:2]
        dM = (dEI_mid * d_theta + EI_mid * dd_theta) / L - np.outer(dL, EI_mid * d_theta) / L**2
        dw_tip = du[:, 2 * (n_nodes - 1)]

        d_absM = np.sign(M) * dM
        abs_M = np.abs(M)
        d_sigma_spar = (
            d_absM * v["E_spar"] * R_mid / EI_mid
            + unit("E_spar", (n_elem,)) * abs_M * R_mid / EI_mid
            + abs_M * v["E_spar"] * dR_mid / EI_mid
            - sigma_spar * dEI_mid / EI_mid
        )
        d_sigma_face = (
            d_absM * v["E_skin"] * 0.5 * h_mid / EI_mid
            + unit("E_skin", (n_elem,)) * abs_M * 0.5 * h_mid / EI_mid
            + abs_M * v["E_skin"] * 0.5 * dh_mid / EI_mid
            - sigma_face * dEI_mid / EI_mid
        )
        du_spar = (
            d_sigma_spar / v["sig_spar"] - unit("sig_spar", (n_elem,)) * u_spar / v["sig_spar"]
        )
        du_face = (
            d_sigma_face / v["sig_skin"] - unit("sig_skin", (n_elem,)) * u_face / v["sig_skin"]
        )
        d_failure = np.concatenate([du_spar, du_face], axis=1) @ _ks_weights(u_all, rho_ks)

        # sigma_cr = c * E * t / R; sigma_wr ~ (E_skin * E_foam**2)**(1/3)
        d_sig_cr = sig_cr_tube * (
            unit("E_spar", (n_elem,)) / v["E_spar"] + dt_mid / t_wall_mid - dR_mid / R_mid
        )
        d_sig_wr = sig_wr * (
            unit("E_skin") / (3.0 * v["E_skin"]) + unit("E_foam") * 2.0 / (3.0 * v["E_foam"])
        )
        du_tube_buck = d_sigma_spar / sig_cr_tube - u_tube_buck * d_sig_cr / sig_cr_tube
        du_face_buck = d_sigma_face / sig_wr - np.outer(d_sig_wr, u_face_buck) / sig_wr
        d_buckling = np.concatenate([du_tube_buck, du_face_buck], axis=1) @ _ks_weights(
            u_buck, rho_ks
        )

        # Masses: trapezoid with uniform spacing L, both half-wings
        trap = np.full(n_nodes, L)
        trap[[0, -1]] *= 0.5
        d_trap = np.outer(dL, trap / L)

        def d_mass(rho_key, f, df):
            return 2.0 * (unit(rho_key) * (trap @ f) + v[rho_key] * (df @ trap + d_trap @ f))

        d_m_spar = d_mass("rho_spar", A_tube, dA_tube)
        d_m_faces = d_mass("rho_skin", 2.0 * A_face, 2.0 * dA_face)
        d_m_foam = d_mass("rho_foam", w_box * h, dw * h + w_box * dh)

        sigmas = np.concatenate([sigma_spar, sigma_face])
        d_sigmas = np.concatenate([d_sigma_spar, d_sigma_face], axis=1)

        derivatives = {
            "data:weight:airframe:wing:box:mass": d_m_spar + d_m_faces + d_m_foam,
            "data:weight:airframe:wing:spar:mass": d_m_spar,
            "data:weight:airframe:wing:skin:mass": d_m_faces,
            "data:weight:airframe:wing:foam:mass": d_m_foam,
            "data:constraints:structures:wing:failure_margin": d_failure,
            "data:constraints:structures:wing:buckling_margin": d_buckling,
            "data:loads:wing:sigma_max": d_sigmas[:, np.argmax(sigmas)],
            "data:loads:wing:w_tip": dw_tip,
            "data:loads:wing:w_nodes": du[:, 0::2],
            "data:loads:wing:strength": np.where(u_spar >= u_face, du_spar, du_face),
            "data:loads:wing:buckling:tube": du_tube_buck,
            "data:loads:wing:buckling:face": du_face_buck,
        }
        return values, derivatives
