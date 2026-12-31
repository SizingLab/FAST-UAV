"""
``wingbox_shell`` wing model: a true shell + beam finite-element wingbox.

Upper/lower skins, chordwise ribs and spar webs are SRI-Q4 shell elements; the spar caps,
at the four corners of the box, are spanwise beams, and so are the blade stiffeners of the
skins, if any. The box is clamped at the root and loaded by the spanwise lift (applied
vertically at the section nodes). The von Mises stresses of the skins and webs and the
axial stress of the caps are normalised by their allowables and KS-aggregated into a single
failure margin (``<= 0`` feasible); the blades, of the material of the skin and closer
to the neutral axis, are less stressed than it. The objective is the mass of the box
(skins + stiffeners + ribs + spars, both half-wings).
"""

from __future__ import annotations

import numpy as np
import openmdao.api as om

from .mesh import build_wingbox_mesh
from ..buckling import (
    column_buckling_stress,
    plate_buckling_stress,
    stiffened_panel_buckling_stress,
)
from ..fe_core.assembly import assemble, node_dofs, solve_clamped
from ..fe_core.beam_element import BeamElement3D
from ..fe_core.complex_step import cs_abs, cs_max, cs_norm
from ..fe_core.shell_element import membrane_stress, shell_stiffness
from ..fe_core.stress import ks_aggregate


def _quad_area(p):
    """Planar quad area from its diagonals: 0.5 |d1 x d2|."""
    d1 = p[2] - p[0]
    d2 = p[3] - p[1]
    return 0.5 * cs_norm(np.cross(d1, d2))


def _taper(root, tip, eta):
    return root + (tip - root) * eta


def _bay_max(utilisations, n_bays):
    """Largest of the ``(eta, utilisation)`` in each bay, 0 where nothing is loaded."""
    largest = np.zeros(n_bays, dtype=np.result_type(float, *[u for _, u in utilisations]))
    for eta, u in utilisations:
        bay = int(eta * n_bays)
        if np.real(u) > np.real(largest[bay]):
            largest[bay] = u
    return largest


def solve_wingbox(
    mesh,
    *,
    E_skin,
    nu,
    rho_skin,
    t_skin_root,
    t_skin_tip,
    t_rib,
    rho_rib,
    E_cap,
    nu_cap,
    rho_cap,
    A_cap_root,
    A_cap_tip,
    sig_skin,
    sig_cap,
    q_stations,
    ks_rho,
    t_web_root,
    t_web_tip,
    E_web,
    rho_web,
    sig_web,
    kc_skin=4.0,
    cap_fixity=1.0,
    ks_web=5.35,
    n_stiffeners=0,
    h_st_root=0.0,
    h_st_tip=0.0,
    stiffener_slenderness=10.0,
    panel_knockdown=1.0,
):
    """Assemble, solve, and recover stresses/mass for the wingbox. Pure NumPy."""
    nodes = mesh["nodes"]
    n_nodes = len(nodes)
    G_cap = E_cap / (2.0 * (1.0 + nu_cap))
    G_skin = E_skin / (2.0 * (1.0 + nu))

    elements = []  # (node_ids, K_global)
    # --- skin shells ---
    skin_quads = np.array([q for q, _ in mesh["skin_quads"]])
    t_skin = np.array([_taper(t_skin_root, t_skin_tip, eta) for _, eta in mesh["skin_quads"]])
    K_skin, _ = shell_stiffness(nodes[skin_quads], E_skin, nu, t_skin)
    elements.extend(zip(skin_quads, K_skin))
    # --- rib shells ---
    rib_quads = np.array([q for q, _ in mesh["rib_quads"]])
    K_rib, _ = shell_stiffness(nodes[rib_quads], E_skin, nu, np.full(len(rib_quads), t_rib))
    elements.extend(zip(rib_quads, K_rib))
    # --- spar-web shells ---
    web_quads = np.array([q for q, _ in mesh["web_quads"]])
    t_web = np.array([_taper(t_web_root, t_web_tip, eta) for _, eta in mesh["web_quads"]])
    K_web, _ = shell_stiffness(nodes[web_quads], E_web, nu, t_web)
    elements.extend(zip(web_quads, K_web))
    # --- cap beams ---
    cap_records = []
    for e, eta in mesh["cap_beams"]:
        A = _taper(A_cap_root, A_cap_tip, eta)
        R = np.sqrt(A / np.pi)
        I_sec = 0.25 * np.pi * R**4
        J = 2.0 * I_sec
        L = cs_norm(nodes[e[1]] - nodes[e[0]])
        Kl = BeamElement3D.stiffness_matrix(L, E_cap, G_cap, A, I_sec, I_sec, J)
        T = BeamElement3D.transformation_matrix(nodes[e[0]], nodes[e[1]])
        elements.append((e, T.T @ Kl @ T))
        cap_records.append((e, A, L, T))

    # --- stiffener beams ---
    stiffener_mass = 0.0
    for e, eta, surf in mesh["stiffener_beams"]:
        h_st = _taper(h_st_root, h_st_tip, eta)
        t_st = h_st / stiffener_slenderness
        A = h_st * t_st
        I_sec = A * h_st**2 / 12.0
        J = h_st * t_st**3 / 3.0
        L = cs_norm(nodes[e[1]] - nodes[e[0]])
        # The blades run inside the box, their centroid is offset from the mid-plane of the skin
        offset = 0.5 * (_taper(t_skin_root, t_skin_tip, eta) + h_st)
        Kl = BeamElement3D.stiffness_matrix(L, E_skin, G_skin, A, I_sec, I_sec, J)
        T = BeamElement3D.transformation_matrix(nodes[e[0]], nodes[e[1]])
        T = T @ BeamElement3D.offset_matrix(-offset if surf == 0 else offset)
        elements.append((e, T.T @ Kl @ T))
        stiffener_mass += A * L * rho_skin

    K = assemble(n_nodes, elements)

    # --- vertical lift applied at each station's nodes ---
    # The load is linear between stations: its integral against the linear shape
    # functions keeps both the lift and the root bending moment.
    y = mesh["y_stations"]
    F_stations = np.zeros(len(y), dtype=np.result_type(q_stations, y, float))
    for j in range(len(y) - 1):
        bay = y[j + 1] - y[j]
        F_stations[j] += bay * (2.0 * q_stations[j] + q_stations[j + 1]) / 6.0
        F_stations[j + 1] += bay * (q_stations[j] + 2.0 * q_stations[j + 1]) / 6.0
    F = np.zeros(n_nodes * 6, dtype=F_stations.dtype)
    for Fz, snodes in zip(F_stations, mesh["station_nodes"]):
        for n in snodes:
            F[n * 6 + 2] += Fz / len(snodes)

    fixed = [rn * 6 + d for rn in mesh["root_nodes"] for d in range(6)]
    u = solve_clamped(K, F, fixed)

    # --- skin stress (max von Mises over the two surfaces) + panel buckling ---
    u_skin = []
    u_skin_buck = []
    u_stiffener_buck = []
    u_panel_buck = []
    skin_mass = 0.0
    u_elem = np.array([u[node_dofs(q)] for q in skin_quads])
    stresses = zip(*membrane_stress(nodes[skin_quads], E_skin, nu, t_skin, u_elem))
    etas = [eta for _, eta in mesh["skin_quads"]]
    rib_pitch = mesh["y_stations"][1] - mesh["y_stations"][0]
    for q, edge, t, eta, (sigma_m, vm_t, vm_b) in zip(
        skin_quads, mesh["skin_edges"], t_skin, etas, stresses
    ):
        coords = nodes[q]
        u_skin.append((eta, cs_max([vm_t, vm_b]) / sig_skin))
        skin_mass += _quad_area(coords) * t * rho_skin
        # Local x runs root->tip (edge 0->1), so sigma_m[0] is the spanwise
        # membrane stress; only compressed panels (sx < 0) can buckle. The skin is
        # only supported by the spars and the stiffeners, so the buckling width is the
        # distance between them, not the chordwise size of the element.
        sx = sigma_m[0]
        if np.real(sx) < 0.0:
            b = cs_norm(nodes[edge[1]] - nodes[edge[0]])
            sig_cr = plate_buckling_stress(E_skin, t, b / (n_stiffeners + 1), nu=nu, kc=kc_skin)
            u_skin_buck.append((eta, -sx / sig_cr))
            if n_stiffeners > 0:
                h_st = _taper(h_st_root, h_st_tip, eta)
                t_st = h_st / stiffener_slenderness
                # The blade alone, held along the skin and free on the other edge
                sig_cr = plate_buckling_stress(E_skin, t_st, h_st, nu=nu, kc=0.43)
                u_stiffener_buck.append((eta, -sx / sig_cr))
                # The skin and its blades together, between two ribs
                sig_cr = stiffened_panel_buckling_stress(
                    E_skin, t, rib_pitch, b, n_stiffeners, h_st, t_st, nu=nu, coeff=panel_knockdown
                )
                u_panel_buck.append((eta, -sx / sig_cr))

    # --- cap axial stress + column buckling ---
    u_cap = []
    u_cap_buck = []
    cap_mass = 0.0
    for (e, A, L, T), (_, eta) in zip(cap_records, mesh["cap_beams"]):
        u_local = T @ u[node_dofs(e)]
        N = BeamElement3D.axial_force(L, E_cap, A, u_local)
        u_cap.append((eta, cs_abs(N / A) / sig_cap))
        cap_mass += A * L * rho_cap
        if np.real(N) < 0.0:  # only compressed caps buckle (Euler, free length = rib pitch)
            R = np.sqrt(A / np.pi)
            I_sec = 0.25 * np.pi * R**4
            sig_cr = column_buckling_stress(E_cap, I_sec, A, L, coeff=cap_fixity)
            u_cap_buck.append((eta, cs_abs(N / A) / sig_cr))

    # --- spar-web shear stress + shear buckling ---
    u_web = []
    u_web_buck = []
    web_mass = 0.0
    u_elem = np.array([u[node_dofs(q)] for q in web_quads])
    stresses = zip(*membrane_stress(nodes[web_quads], E_web, nu, t_web, u_elem))
    etas = [eta for _, eta in mesh["web_quads"]]
    for q, t, eta, (sigma_m, vm_t, vm_b) in zip(web_quads, t_web, etas, stresses):
        coords = nodes[q]
        u_web.append((eta, cs_max([vm_t, vm_b]) / sig_web))
        web_mass += _quad_area(coords) * t * rho_web
        # The web carries the transverse shear: sigma_m[2] is the in-plane shear
        # (local x runs spanwise, local y vertical). Check shear buckling on the
        # panel, whose governing width is the web height (vertical edge 0->3).
        tau = cs_abs(sigma_m[2])
        b = cs_norm(coords[3] - coords[0])
        tau_cr = plate_buckling_stress(E_web, t, b, nu=nu, kc=ks_web)
        u_web_buck.append((eta, tau / tau_cr))

    # --- rib mass ---
    rib_mass = sum(_quad_area(nodes[list(q)]) * t_rib * rho_rib for q, _ in mesh["rib_quads"])

    utilization = np.array([u for _, u in u_skin + u_cap + u_web])
    failure_margin = ks_aggregate(utilization, ks_rho) - 1.0
    sigma_max = cs_max(utilization) * min(
        sig_skin, sig_cap, sig_web, key=np.real
    )  # representative scale

    buck_list = u_skin_buck + u_stiffener_buck + u_panel_buck + u_cap_buck + u_web_buck
    buck_util = np.array([u for _, u in buck_list]) if buck_list else np.array([0.0])
    buckling_margin = ks_aggregate(buck_util, ks_rho) - 1.0

    # transverse displacement of the stations
    w_nodes = np.array(
        [cs_max(cs_abs([u[n * 6 + 2] for n in snodes])) for snodes in mesh["station_nodes"]]
    )
    n_bays = len(y) - 1

    return {
        "skin_mass": skin_mass,
        "stiffener_mass": stiffener_mass,
        "rib_mass": rib_mass,
        "cap_mass": cap_mass,
        "web_mass": web_mass,
        "failure_margin": failure_margin,
        "buckling_margin": buckling_margin,
        "sigma_max": sigma_max,
        "w_nodes": w_nodes,
        "strength": _bay_max(u_skin + u_cap + u_web, n_bays),
        "skin_buckling": _bay_max(u_skin_buck, n_bays),
        "stiffener_buckling": _bay_max(u_stiffener_buck, n_bays),
        "panel_buckling": _bay_max(u_panel_buck, n_bays),
        "cap_buckling": _bay_max(u_cap_buck, n_bays),
        "web_buckling": _bay_max(u_web_buck, n_bays),
    }


class WingboxModel(om.ExplicitComponent):
    """Shell + beam wingbox FEM sizing component."""

    # Finite penalties substituted when the FE solve returns non-finite results
    # (degenerate mesh): a wing far too heavy and a margin far too large, so that the line
    # search steps back instead of the NaN crashing the nonlinear solver. They are constant:
    # their gradient does not lead out of the region.
    _PENALTY_MASS = 1.0e3  # kg (both half-wings)
    _PENALTY_MARGIN = 1.0e2  # dimensionless KS utilisation - 1 (>> 0)

    def initialize(self):
        self.options.declare("n_span", types=int, default=10)
        self.options.declare("n_chord", types=int, default=6)
        self.options.declare("ks_rho", types=float, default=100.0)
        self.options.declare(
            "fs_ratio",
            types=float,
            default=0.15,
            desc="Front-spar chordwise position (fraction of chord).",
        )
        self.options.declare(
            "rs_ratio",
            types=float,
            default=0.65,
            desc="Rear-spar chordwise position (fraction of chord).",
        )
        self.options.declare("poisson", types=float, default=0.3)
        self.options.declare(
            "kc_skin",
            types=float,
            default=4.0,
            desc="Plate buckling coefficient for the skin panels "
            "(~4 for a long simply-supported plate).",
        )
        self.options.declare(
            "ks_web",
            types=float,
            default=5.35,
            desc="Shear buckling coefficient for the spar-web "
            "panels (~5.35 for a long simply-supported "
            "plate in shear).",
        )
        self.options.declare(
            "n_stiffeners",
            types=int,
            default=0,
            lower=0,
            desc="Number of blade stiffeners under each skin: n_stiffeners + 1 has to divide n_chord.",
        )
        self.options.declare(
            "stiffener_slenderness",
            types=float,
            default=10.0,
            desc="Height-to-thickness ratio of the blade stiffeners.",
        )
        self.options.declare(
            "panel_knockdown",
            types=float,
            default=1.0,
            desc="Knockdown on the buckling of a stiffened skin panel between two ribs.",
        )

    def setup(self):
        n_stations = self.options["n_span"] + 1
        n_stiffeners = self.options["n_stiffeners"]
        if self.options["n_chord"] % (n_stiffeners + 1) != 0:
            raise ValueError(
                f"The stiffeners have to run along mesh lines: n_stiffeners + 1 = "
                f"{n_stiffeners + 1} does not divide n_chord = {self.options['n_chord']}."
            )

        # Geometry
        self.add_input("data:geometry:wing:span", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:thickness", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tip:thickness", val=np.nan, units="m")

        # Materials
        self.add_input("data:structures:wing:skin:material:E", val=70.0e9, units="Pa")
        self.add_input("data:structures:wing:skin:material:stress:max", val=300.0e6, units="Pa")
        self.add_input("data:structures:wing:spar:material:E", val=70.0e9, units="Pa")
        self.add_input("data:structures:wing:spar:material:stress:max", val=600.0e6, units="Pa")
        self.add_input("data:structures:wing:skin:material:density", val=1600.0, units="kg/m**3")
        self.add_input("data:weight:airframe:wing:ribs:density", val=1600.0, units="kg/m**3")
        self.add_input("data:weight:airframe:wing:spar:density", val=1600.0, units="kg/m**3")

        # Design variables
        self.add_input("data:structures:wing:skin:thickness:root", val=0.0008, units="m")
        self.add_input("data:structures:wing:skin:thickness:tip", val=0.0004, units="m")
        self.add_input("data:structures:wing:spar:cap_area:root", val=4.0e-5, units="m**2")
        self.add_input("data:structures:wing:spar:cap_area:tip", val=1.0e-5, units="m**2")
        self.add_input("data:structures:wing:spar:web_thickness:root", val=0.0006, units="m")
        self.add_input("data:structures:wing:spar:web_thickness:tip", val=0.0004, units="m")
        self.add_input("data:structures:wing:ribs:thickness", val=0.0006, units="m")
        self.add_input(
            "data:structures:wing:spar:cap_fixity",
            val=1.0,
            units=None,
            desc="End fixity of the caps between two ribs, for their column buckling "
            "(1 pinned, 4 built-in)",
        )

        if n_stiffeners > 0:
            self.add_input("data:structures:wing:stiffeners:height:root", val=0.008, units="m")
            self.add_input("data:structures:wing:stiffeners:height:tip", val=0.004, units="m")

        # Load (from WingLoadDistribution with n_elements = n_span)
        self.add_input(
            "data:loads:wing:q_nodes", val=np.zeros(n_stations), shape=n_stations, units="N/m"
        )

        # Outputs
        self.add_output("data:weight:airframe:wing:box:mass", units="kg", lower=0.0)
        self.add_output("data:weight:airframe:wing:spar:mass", units="kg", lower=0.0)
        self.add_output("data:weight:airframe:wing:skin:mass", units="kg", lower=0.0)
        if n_stiffeners > 0:
            self.add_output("data:weight:airframe:wing:stiffeners:mass", units="kg", lower=0.0)
        self.add_output("data:weight:airframe:wing:ribs:mass", units="kg", lower=0.0)
        self.add_output("data:constraints:structures:wing:failure_margin", units=None)
        self.add_output("data:constraints:structures:wing:buckling_margin", units=None)
        self.add_output("data:loads:wing:sigma_max", units="Pa")
        self.add_output("data:loads:wing:w_tip", units="m")

        # Along the span, for the plots: deflection of the stations, and largest
        # utilisation of each bay (1: allowable reached at the ultimate load)
        n_bays = self.options["n_span"]
        self.add_output("data:loads:wing:w_nodes", shape=n_stations, units="m")
        self.add_output("data:loads:wing:strength", shape=n_bays, units=None)
        self.add_output("data:loads:wing:buckling:skin", shape=n_bays, units=None)
        self.add_output("data:loads:wing:buckling:caps", shape=n_bays, units=None)
        self.add_output("data:loads:wing:buckling:webs", shape=n_bays, units=None)
        if n_stiffeners > 0:
            self.add_output("data:loads:wing:buckling:stiffeners", shape=n_bays, units=None)
            self.add_output("data:loads:wing:buckling:panel", shape=n_bays, units=None)
            self.add_output("data:structures:wing:stiffeners:number", units=None)

    def setup_partials(self):
        # Complex step through mesh, assembly and solve: exact derivatives, where a
        # finite-difference step cannot suit gauges spanning several decades.
        self.declare_partials("*", "*", method="cs")

    def compute(self, inputs, outputs):
        opt = self.options
        nu = opt["poisson"]
        semi_span = 0.5 * inputs["data:geometry:wing:span"][0]
        cap_fixity = inputs["data:structures:wing:spar:cap_fixity"][0]
        if np.real(cap_fixity) <= 0.0:
            # A column without critical stress would end in the penalty below, silently
            raise ValueError(
                f"data:structures:wing:spar:cap_fixity = {np.real(cap_fixity)} has to be positive."
            )

        mesh = build_wingbox_mesh(
            semi_span=semi_span,
            c_root=inputs["data:geometry:wing:root:chord"][0],
            c_tip=inputs["data:geometry:wing:tip:chord"][0],
            h_root=inputs["data:geometry:wing:root:thickness"][0],
            h_tip=inputs["data:geometry:wing:tip:thickness"][0],
            fs_ratio=opt["fs_ratio"],
            rs_ratio=opt["rs_ratio"],
            n_span=opt["n_span"],
            n_chord=opt["n_chord"],
            n_stiffeners=opt["n_stiffeners"],
        )
        stiffeners = {}
        if opt["n_stiffeners"] > 0:
            stiffeners = {
                "n_stiffeners": opt["n_stiffeners"],
                "h_st_root": inputs["data:structures:wing:stiffeners:height:root"][0],
                "h_st_tip": inputs["data:structures:wing:stiffeners:height:tip"][0],
                "stiffener_slenderness": opt["stiffener_slenderness"],
                "panel_knockdown": opt["panel_knockdown"],
            }

        res = solve_wingbox(
            mesh,
            E_skin=inputs["data:structures:wing:skin:material:E"][0],
            nu=nu,
            rho_skin=inputs["data:structures:wing:skin:material:density"][0],
            t_skin_root=inputs["data:structures:wing:skin:thickness:root"][0],
            t_skin_tip=inputs["data:structures:wing:skin:thickness:tip"][0],
            t_rib=inputs["data:structures:wing:ribs:thickness"][0],
            rho_rib=inputs["data:weight:airframe:wing:ribs:density"][0],
            E_cap=inputs["data:structures:wing:spar:material:E"][0],
            nu_cap=nu,
            rho_cap=inputs["data:weight:airframe:wing:spar:density"][0],
            A_cap_root=inputs["data:structures:wing:spar:cap_area:root"][0],
            A_cap_tip=inputs["data:structures:wing:spar:cap_area:tip"][0],
            sig_skin=inputs["data:structures:wing:skin:material:stress:max"][0],
            sig_cap=inputs["data:structures:wing:spar:material:stress:max"][0],
            q_stations=np.asarray(inputs["data:loads:wing:q_nodes"]),
            ks_rho=opt["ks_rho"],
            # Spar web: same material as the caps, with its own taperable gauge.
            t_web_root=inputs["data:structures:wing:spar:web_thickness:root"][0],
            t_web_tip=inputs["data:structures:wing:spar:web_thickness:tip"][0],
            E_web=inputs["data:structures:wing:spar:material:E"][0],
            rho_web=inputs["data:weight:airframe:wing:spar:density"][0],
            sig_web=inputs["data:structures:wing:spar:material:stress:max"][0],
            kc_skin=opt["kc_skin"],
            cap_fixity=cap_fixity,
            ks_web=opt["ks_web"],
            **stiffeners,
        )

        skin_m = 2.0 * res["skin_mass"]
        stiffener_m = 2.0 * res["stiffener_mass"]
        rib_m = 2.0 * res["rib_mass"]
        # Spar mass = caps (flanges) + webs (shear panels), both half-wings.
        spar_m = 2.0 * (res["cap_mass"] + res["web_mass"])
        box_m = skin_m + stiffener_m + rib_m + spar_m
        fail_margin = res["failure_margin"]
        buck_margin = res["buckling_margin"]
        sigma_max = res["sigma_max"]
        w_nodes = res["w_nodes"]

        # Robustness: a near-singular shell FE solve (degenerate mesh probed by
        # the optimiser) can yield non-finite displacements -> non-finite mass /
        # stresses, which would poison the whole MDA with NaN. Emit a strong but
        # *finite* infeasibility penalty instead of crashing the nonlinear solver.
        if not np.all(
            np.isfinite(
                [skin_m, rib_m, spar_m, box_m, fail_margin, buck_margin, sigma_max, w_nodes[-1]]
            )
        ):
            skin_m = rib_m = spar_m = self._PENALTY_MASS / 3.0
            stiffener_m = 0.0
            box_m = self._PENALTY_MASS
            fail_margin = buck_margin = self._PENALTY_MARGIN
            sigma_max = 0.0
            w_nodes = np.zeros_like(w_nodes)

        outputs["data:weight:airframe:wing:skin:mass"] = skin_m
        if opt["n_stiffeners"] > 0:
            outputs["data:weight:airframe:wing:stiffeners:mass"] = stiffener_m
        outputs["data:weight:airframe:wing:ribs:mass"] = rib_m
        outputs["data:weight:airframe:wing:spar:mass"] = spar_m
        outputs["data:weight:airframe:wing:box:mass"] = box_m
        outputs["data:constraints:structures:wing:failure_margin"] = fail_margin
        outputs["data:constraints:structures:wing:buckling_margin"] = buck_margin
        outputs["data:loads:wing:sigma_max"] = sigma_max
        outputs["data:loads:wing:w_tip"] = w_nodes[-1]
        outputs["data:loads:wing:w_nodes"] = w_nodes
        outputs["data:loads:wing:strength"] = res["strength"]
        outputs["data:loads:wing:buckling:skin"] = res["skin_buckling"]
        outputs["data:loads:wing:buckling:caps"] = res["cap_buckling"]
        outputs["data:loads:wing:buckling:webs"] = res["web_buckling"]
        if opt["n_stiffeners"] > 0:
            outputs["data:loads:wing:buckling:stiffeners"] = res["stiffener_buckling"]
            outputs["data:loads:wing:buckling:panel"] = res["panel_buckling"]
            outputs["data:structures:wing:stiffeners:number"] = opt["n_stiffeners"]
