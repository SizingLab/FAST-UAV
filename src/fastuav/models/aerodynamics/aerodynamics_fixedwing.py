"""
Fixed Wing Aerodynamics (external)
"""

import fastoad.api as oad
import numpy as np
import openmdao.api as om
from fastoad.openmdao.validity_checker import ValidityDomainChecker
from stdatm import AtmosphereWithPartials

from fastuav.constants import FW_PROPULSION
from fastuav.models.aerodynamics.external.vlm import ComputeAeroVLM
from fastuav.models.geometry.profiles.get_profile import get_profile
from fastuav.utils.uncertainty import (
    add_subsystem_with_deviation,
)

from .constants import (
    DEFAULT_INPUT_AOA,
    POLAR_POINT_COUNT,
    PROFILE_DRAG_FIT_ERROR_MAX,
    PROFILE_DRAG_FIT_LIFT,
    STALL_LIFT_DROP,
    _DEFAULT_AIRFOIL_FILE,
)


class AirframeAerodynamicsModel:
    """
    Aerodynamics model for the airframe
    """

    @staticmethod
    def friction_flatplate(V_air, L, nu_air, a_air):
        re = V_air * L / nu_air  # Reynolds number [-]
        # mach = V_air / a_air  # mach number [-]
        cf_turb = 0.455 / (
            np.log10(re) ** 2.58  # * (1 + 0.144 * mach**2) ** (-0.65)
        )  # flat-plate skin friction [-]
        return cf_turb

    @staticmethod
    def friction_flatplate_derivatives(
        V_air: np.ndarray, L: np.ndarray, nu_air: np.ndarray, a_air: np.ndarray
    ) -> dict[str, np.ndarray]:
        """
        Partials of friction coefficient wrt (V_air, L, nu_air, a_air).
        Returns a dict with keys: 'dV', 'dL', 'dnu'
        (a_air not used in current formula, but kept for API consistency)
        """
        re = V_air * L / nu_air
        log10_re = np.log10(re)

        # dcf/d(log10(Re))
        dcf_dlog10re = -0.455 * 2.58 / (log10_re**3.58)

        # d(log10(Re))/dRe
        dlog10re_dre = 1.0 / (re * np.log(10))

        # dRe/d(...)
        dre_dV = L / nu_air
        dre_dL = V_air / nu_air
        dre_dnu = -V_air * L / (nu_air**2)

        # Chain rule
        dcf_dV = dcf_dlog10re * dlog10re_dre * dre_dV
        dcf_dL = dcf_dlog10re * dlog10re_dre * dre_dL
        dcf_dnu = dcf_dlog10re * dlog10re_dre * dre_dnu

        return {"dV": dcf_dV, "dL": dcf_dL, "dnu": dcf_dnu}

    @staticmethod
    def profile_drag(polar_CL, polar_CD, CL):
        """
        Profile drag coefficients read in the polar of an airfoil at the lift coefficients CL,
        with their partials wrt (polar_CL, polar_CD), one row per lift coefficient.

        From zero lift to the maximum lift, only the points with more lift than all the previous
        ones are kept, so that a small dip does not end the polar. A larger fall is the stall: the
        points after it are left out, even if the lift comes back higher at low Reynolds numbers.
        Past the maximum lift the drag stays at its last value.
        """
        max_lift = np.maximum.accumulate(polar_CL)
        stalled = np.flatnonzero((max_lift > 0.0) & (max_lift - polar_CL > STALL_LIFT_DROP))
        end = stalled[0] if len(stalled) else len(polar_CL)
        top = np.argmax(polar_CL[:end])
        before_lift = np.flatnonzero(polar_CL[:top] <= 0.0)
        if len(before_lift) == 0 or polar_CL[top] <= 0.0:
            raise ValueError(
                "the airfoil polar does not go through zero lift, its drag cannot be read. "
                "XFOIL may have converged on too few angles of attack."
            )
        start = before_lift[-1]
        max_before = np.maximum.accumulate(polar_CL[start:top])
        kept = start + 1 + np.flatnonzero(polar_CL[start + 1 : top + 1] > max_before)
        branch = np.append(start, kept)

        # Linear interpolation between the points i and j of the polar
        segment = np.searchsorted(polar_CL[branch], CL, side="right") - 1
        segment = np.minimum(segment, len(branch) - 2)
        i, j = branch[segment], branch[segment + 1]
        dCL, dCD = polar_CL[j] - polar_CL[i], polar_CD[j] - polar_CD[i]
        ratio = np.minimum((CL - polar_CL[i]) / dCL, 1.0)
        slope = np.where(CL < polar_CL[top], dCD / dCL, 0.0)

        rows = np.arange(len(CL))
        dCD_dpolar_CL = np.zeros((len(CL), len(polar_CL)))
        dCD_dpolar_CL[rows, i] = slope * (ratio - 1)
        dCD_dpolar_CL[rows, j] = -slope * ratio
        dCD_dpolar_CD = np.zeros((len(CL), len(polar_CD)))
        dCD_dpolar_CD[rows, i] = 1 - ratio
        dCD_dpolar_CD[rows, j] = ratio

        return polar_CD[i] + ratio * dCD, dCD_dpolar_CL, dCD_dpolar_CD


@oad.RegisterOpenMDAOSystem("fastuav.aerodynamics.fixedwing")
class Aerodynamics(om.Group):
    """
    Group containing the external aerodynamics calculations
    """

    def setup(self):

        # Parasitic drag calculations
        parasitic_drag = self.add_subsystem("parasitic_drag", om.Group(), promotes=["*"])
        parasitic_drag.add_subsystem("wing", WingParasiticDrag(), promotes=["*"])
        parasitic_drag.add_subsystem(
            "horizontal_tail", TailParasiticDrag(tail="horizontal"), promotes=["*"]
        )
        parasitic_drag.add_subsystem(
            "vertical_tail", TailParasiticDrag(tail="vertical"), promotes=["*"]
        )
        parasitic_drag.add_subsystem("fuselage", FuselageParasiticDrag(), promotes=["*"])
        add_subsystem_with_deviation(
            parasitic_drag,
            "total",
            ParasiticDrag(),
            uncertain_outputs={"data:aerodynamics:CD0": None},
        )
        parasitic_drag.add_subsystem("constraint", ParasiticDragConstraint(), promotes=["*"])

        # Lift to drag
        self.add_subsystem("lift_to_drag", MaxLiftToDrag(), promotes=["*"])


@oad.RegisterOpenMDAOSystem(
    "fastuav.aerodynamics.highspeed.legacy.fixedwing"
)  # , domain=ModelDomain.AERODYNAMICS
class AerodynamicsHighSpeed(om.Group):
    """Models for high speed aerodynamics."""

    def initialize(self):
        self.options.declare("result_folder_path", default="", types=str)
        self.options.declare("airfoil_folder_path", default=None, types=str, allow_none=True)
        self.options.declare("wing_airfoil", default="naca23012.af", types=str, allow_none=True)
        self.options.declare("htp_airfoil", default="naca0012.af", types=str, allow_none=True)
        self.options.declare("vtp_airfoil", default="naca0012.af", types=str, allow_none=True)
        self.options.declare("input_angle_of_attack", default=DEFAULT_INPUT_AOA, types=float)
        self.options.declare("use_neuralfoil", default=True, types=bool)

    def setup(self):
        self.add_subsystem(
            "aero_vlm",
            ComputeAeroVLM(
                low_speed_aero=False,
                result_folder_path=self.options["result_folder_path"],
                airfoil_folder_path=self.options["airfoil_folder_path"],
                wing_airfoil_file=self.options["wing_airfoil"],
                htp_airfoil_file=self.options["htp_airfoil"],
                vtp_airfoil_file=self.options["vtp_airfoil"],
                input_angle_of_attack=self.options["input_angle_of_attack"],
                use_neuralfoil=self.options["use_neuralfoil"],
            ),
            promotes=["*"],
        )

        # Parasitic drag calculations. The wing and the tails read the polar of their airfoil.
        parasitic_drag = self.add_subsystem("parasitic_drag", om.Group(), promotes=["*"])
        parasitic_drag.add_subsystem(
            "wing",
            WingProfileDrag(
                airfoil_folder_path=self.options["airfoil_folder_path"],
                airfoil_file=self.options["wing_airfoil"],
            ),
            promotes=["*"],
        )
        parasitic_drag.add_subsystem(
            "horizontal_tail", TailProfileDrag(tail="horizontal"), promotes=["*"]
        )
        parasitic_drag.add_subsystem(
            "vertical_tail", TailProfileDrag(tail="vertical"), promotes=["*"]
        )
        parasitic_drag.add_subsystem("fuselage", FuselageParasiticDrag(), promotes=["*"])
        add_subsystem_with_deviation(
            parasitic_drag,
            "total",
            ParasiticDrag(),
            uncertain_outputs={"data:aerodynamics:CD0": None},
        )

        # Drag constant K of the aircraft, read by the sizing scenarios and the mission analysis.
        self.add_subsystem("induced_drag_constant", InducedDragConstantVLM(), promotes=["*"])

        self.add_subsystem("constraint", ParasiticDragConstraintVLM(), promotes=["*"])


class ParasiticDrag(om.ExplicitComponent):
    """
    Sums up the individual parasitic drags at cruise conditions
    """

    def setup(self):
        self.add_input("data:aerodynamics:CD0:wing", val=np.nan, units=None)
        self.add_input("data:aerodynamics:CD0:tail:horizontal", val=np.nan, units=None)
        self.add_input("data:aerodynamics:CD0:tail:vertical", val=np.nan, units=None)
        self.add_input("data:aerodynamics:CD0:fuselage", val=np.nan, units=None)
        self.add_output("data:aerodynamics:CD0", units=None, lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        outputs["data:aerodynamics:CD0"] = (
            inputs["data:aerodynamics:CD0:wing"]
            + inputs["data:aerodynamics:CD0:tail:horizontal"]
            + inputs["data:aerodynamics:CD0:tail:vertical"]
            + inputs["data:aerodynamics:CD0:fuselage"]
        )


class ParasiticDragConstraintVLM(om.ExplicitComponent):
    """
    Parasitic drag consistency constraint, to ensure that the initial guess equals the estimated value.
    """

    def setup(self):
        self.add_input("optimization:variables:aerodynamics:CD0:guess", val=np.nan, units=None)
        self.add_input("data:aerodynamics:CD0", val=np.nan, units=None)
        self.add_input("optimization:variables:aerodynamics:CDi:K:guess", val=np.nan, units=None)
        self.add_input("data:aerodynamics:CDi:K", val=np.nan, units=None)
        self.add_output("optimization:constraints:aerodynamics:CD0:consistency", units=None)
        self.add_output("optimization:constraints:aerodynamics:CDi:K:consistency", units=None)

    def setup_partials(self):
        # Each constraint only depends on its own guess and estimate.
        self.declare_partials(
            "optimization:constraints:aerodynamics:CD0:consistency",
            ["optimization:variables:aerodynamics:CD0:guess", "data:aerodynamics:CD0"],
            method="exact",
        )
        self.declare_partials(
            "optimization:constraints:aerodynamics:CDi:K:consistency",
            [
                "optimization:variables:aerodynamics:CDi:K:guess",
                "data:aerodynamics:CDi:K",
            ],
            method="exact",
        )

    def compute(self, inputs, outputs):
        CD_0_guess = inputs["optimization:variables:aerodynamics:CD0:guess"]
        k_CD_i_guess = inputs["optimization:variables:aerodynamics:CDi:K:guess"]
        CD_0_com = inputs["data:aerodynamics:CD0"]
        k_CD_i = inputs["data:aerodynamics:CDi:K"]

        CD0_cnstr = (CD_0_guess - CD_0_com) / CD_0_com
        k_cnstr = (k_CD_i_guess - k_CD_i) / k_CD_i

        outputs["optimization:constraints:aerodynamics:CD0:consistency"] = CD0_cnstr
        outputs["optimization:constraints:aerodynamics:CDi:K:consistency"] = k_cnstr

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        CD_0_guess = inputs["optimization:variables:aerodynamics:CD0:guess"]
        CD_0_com = inputs["data:aerodynamics:CD0"]
        k_CD_i_guess = inputs["optimization:variables:aerodynamics:CDi:K:guess"]
        k_CD_i = inputs["data:aerodynamics:CDi:K"]

        partials[
            "optimization:constraints:aerodynamics:CD0:consistency",
            "optimization:variables:aerodynamics:CD0:guess",
        ] = 1 / CD_0_com
        partials[
            "optimization:constraints:aerodynamics:CD0:consistency", "data:aerodynamics:CD0"
        ] = -CD_0_guess / CD_0_com**2
        partials[
            "optimization:constraints:aerodynamics:CDi:K:consistency",
            "optimization:variables:aerodynamics:CDi:K:guess",
        ] = 1 / k_CD_i
        partials[
            "optimization:constraints:aerodynamics:CDi:K:consistency",
            "data:aerodynamics:CDi:K",
        ] = -k_CD_i_guess / k_CD_i**2


class WingParasiticDrag(om.ExplicitComponent):
    """
    Computes parasitic drag of the wing at cruise conditions
    """

    def initialize(self):
        self.options.declare("propulsion_id", default=FW_PROPULSION, values=[FW_PROPULSION])

    def setup(self):
        propulsion_id = self.options["propulsion_id"]
        self.add_input("mission:sizing:main_route:cruise:altitude", val=150.0, units="m")
        self.add_input(
            "mission:sizing:main_route:cruise:speed:%s" % propulsion_id, val=0.0, units="m/s"
        )
        self.add_input("mission:sizing:dISA", val=0.0, units="K")
        self.add_input("data:geometry:wing:tc", val=0.15, units=None)
        self.add_input("data:geometry:wing:MAC:length", val=np.nan, units="m")
        self.add_input("data:geometry:wing:surface", val=np.nan, units="m**2")
        self.add_output("data:aerodynamics:CD0:wing", units=None, lower=0.0)

    def setup_partials(self):
        # The wing surface cancels out (wetted area over reference area): no partial for it.
        propulsion_id = self.options["propulsion_id"]
        self.declare_partials(
            "data:aerodynamics:CD0:wing",
            [
                "data:geometry:wing:tc",
                "data:geometry:wing:MAC:length",
                "mission:sizing:main_route:cruise:speed:%s" % propulsion_id,
                "mission:sizing:main_route:cruise:altitude",
                "mission:sizing:dISA",
            ],
            method="exact",
        )

    def compute(self, inputs, outputs):
        # Geometry
        propulsion_id = self.options["propulsion_id"]
        tc_ratio = inputs["data:geometry:wing:tc"]
        c_MAC_w = inputs["data:geometry:wing:MAC:length"]
        S_w = S_ref = inputs["data:geometry:wing:surface"]

        # Flight parameters
        V_cruise = inputs["mission:sizing:main_route:cruise:speed:%s" % propulsion_id]
        altitude_cruise = inputs["mission:sizing:main_route:cruise:altitude"]
        dISA = inputs["mission:sizing:dISA"]
        atm = AtmosphereWithPartials(altitude_cruise, dISA, altitude_in_feet=False)
        atm.true_airspeed = V_cruise
        a_air = atm.speed_of_sound
        nu_air = atm.kinematic_viscosity

        # Friction coefficients assuming cruise conditions
        cf_wing = AirframeAerodynamicsModel.friction_flatplate(V_cruise, c_MAC_w, nu_air, a_air)

        # Form drag factor
        ff_w = 1 + 0.6 / 0.3 * tc_ratio + 100 * tc_ratio**4
        # * (1.34 * (V_cruise / a_air) ** 0.18)  # compressibility effects

        # Wetted area
        S_wet_w = 2 * S_w

        # Parasitic drag coefficient
        CD_0_wing = (cf_wing * ff_w * S_wet_w) / S_ref

        outputs["data:aerodynamics:CD0:wing"] = CD_0_wing

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        propulsion_id = self.options["propulsion_id"]
        tc_ratio = inputs["data:geometry:wing:tc"]
        c_MAC_w = inputs["data:geometry:wing:MAC:length"]
        V_cruise = inputs["mission:sizing:main_route:cruise:speed:%s" % propulsion_id]
        altitude_cruise = inputs["mission:sizing:main_route:cruise:altitude"]
        dISA = inputs["mission:sizing:dISA"]

        atm = AtmosphereWithPartials(altitude_cruise, dISA, altitude_in_feet=False)
        a_air = atm.speed_of_sound
        nu_air = atm.kinematic_viscosity

        # Compute cf and its derivatives
        cf_wing = AirframeAerodynamicsModel.friction_flatplate(V_cruise, c_MAC_w, nu_air, a_air)
        dcf = AirframeAerodynamicsModel.friction_flatplate_derivatives(
            V_cruise, c_MAC_w, nu_air, a_air
        )

        # Form factor: ff_w = 1 + 0.6/0.3 * tc + 100*tc^4 = 1 + 2*tc + 100*tc^4
        ff_w = 1 + 0.6 / 0.3 * tc_ratio + 100 * tc_ratio**4
        dff_dtc = 2.0 + 400 * tc_ratio**3

        # CD0_wing = cf_wing * ff_w * S_wet_w / S_ref, with S_wet_w = 2 * S_ref
        out = "data:aerodynamics:CD0:wing"

        # dCD0/dtc_ratio = cf_wing * dFF/dtc
        partials[out, "data:geometry:wing:tc"] = cf_wing * dff_dtc * 2

        # dCD0/dc_MAC = dcf/dc_MAC * ff_w * 2
        partials[out, "data:geometry:wing:MAC:length"] = dcf["dL"] * ff_w * 2

        # dCD0/dV_cruise = dcf/dV * ff_w * 2
        partials[out, "mission:sizing:main_route:cruise:speed:%s" % propulsion_id] = (
            dcf["dV"] * ff_w * 2
        )

        # Atmospheric partials (stdatm derivatives)
        dnu_dh = atm.partial_kinematic_viscosity_altitude

        # dISA uses fixed-pressure convention in stdatm: dnu/d(dISA) ≈ -nu/T
        S_sutherland = 110.4  # Sutherland's constant for air [K]
        T = atm.temperature
        dnu_ddISA = (nu_air / T) * (2.5 - T / (T + S_sutherland))

        partials[out, "mission:sizing:main_route:cruise:altitude"] = (
            (dcf["dnu"] * dnu_dh) * ff_w * 2
        )

        partials[out, "mission:sizing:dISA"] = (dcf["dnu"] * dnu_ddISA) * ff_w * 2


class TailParasiticDrag(om.ExplicitComponent):
    """
    Computes parasitic drag of the tails at cruise conditions
    """

    def initialize(self):
        self.options.declare("propulsion_id", default=FW_PROPULSION, values=[FW_PROPULSION])
        self.options.declare("tail", default=None, values=["horizontal", "vertical"])

    def setup(self):
        propulsion_id = self.options["propulsion_id"]
        tail = self.options["tail"]
        self.add_input("mission:sizing:main_route:cruise:altitude", val=150.0, units="m")
        self.add_input(
            "mission:sizing:main_route:cruise:speed:%s" % propulsion_id, val=0.0, units="m/s"
        )
        self.add_input("mission:sizing:dISA", val=0.0, units="K")
        self.add_input("data:geometry:wing:tc", val=0.15, units=None)
        self.add_input("data:geometry:tail:%s:MAC:length" % tail, val=np.nan, units="m")
        self.add_input("data:geometry:tail:%s:surface" % tail, val=np.nan, units="m**2")
        self.add_input("data:geometry:wing:surface", val=np.nan, units="m**2")
        self.add_output("data:aerodynamics:CD0:tail:%s" % tail, units=None, lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        # Geometry
        propulsion_id = self.options["propulsion_id"]
        tail = self.options["tail"]
        tc_ratio = inputs["data:geometry:wing:tc"]
        c_MAc_t = inputs["data:geometry:tail:%s:MAC:length" % tail]
        S_t = inputs["data:geometry:tail:%s:surface" % tail]
        S_ref = inputs["data:geometry:wing:surface"]

        # Flight parameters
        V_cruise = inputs["mission:sizing:main_route:cruise:speed:%s" % propulsion_id]
        altitude_cruise = inputs["mission:sizing:main_route:cruise:altitude"]
        dISA = inputs["mission:sizing:dISA"]
        atm = AtmosphereWithPartials(altitude_cruise, dISA, altitude_in_feet=False)
        atm.true_airspeed = V_cruise
        a_air = atm.speed_of_sound
        nu_air = atm.kinematic_viscosity

        # Friction coefficients assuming cruise conditions
        cf_tail = AirframeAerodynamicsModel.friction_flatplate(V_cruise, c_MAc_t, nu_air, a_air)

        # Form drag factors TODO: add sweep @ 0.3
        ff_tail = (1 + 0.6 / 0.3 * tc_ratio + 100 * tc_ratio**4) * (
            1.34 * (V_cruise / a_air) ** 0.18
        )

        # Wetted area
        S_wet_t = 2 * S_t

        # Parasitic drag coefficient
        CD_0_tail = (cf_tail * ff_tail * S_wet_t) / S_ref

        outputs["data:aerodynamics:CD0:tail:%s" % tail] = CD_0_tail

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        propulsion_id = self.options["propulsion_id"]
        tail = self.options["tail"]
        tc_ratio = inputs["data:geometry:wing:tc"]
        c_MAC_t = inputs["data:geometry:tail:%s:MAC:length" % tail]
        S_t = inputs["data:geometry:tail:%s:surface" % tail]
        S_ref = inputs["data:geometry:wing:surface"]
        V_cruise = inputs["mission:sizing:main_route:cruise:speed:%s" % propulsion_id]
        altitude_cruise = inputs["mission:sizing:main_route:cruise:altitude"]
        dISA = inputs["mission:sizing:dISA"]

        atm = AtmosphereWithPartials(altitude_cruise, dISA, altitude_in_feet=False)
        a_air = atm.speed_of_sound
        nu_air = atm.kinematic_viscosity

        # Compute cf and its derivatives
        cf_tail = AirframeAerodynamicsModel.friction_flatplate(V_cruise, c_MAC_t, nu_air, a_air)
        dcf = AirframeAerodynamicsModel.friction_flatplate_derivatives(
            V_cruise, c_MAC_t, nu_air, a_air
        )

        # Form factor components
        F_form = 1 + 0.6 / 0.3 * tc_ratio + 100 * tc_ratio**4
        dF_form_dtc = 2.0 + 400 * tc_ratio**3

        Mach = V_cruise / a_air
        F_comp = 1.34 * (Mach**0.18)
        ff_tail = F_form * F_comp

        # Derivatives of form factor wrt tc
        dff_dtc = dF_form_dtc * F_comp

        # Derivatives of compressibility factor wrt V and a
        # F_comp = 1.34 * (V/a)^0.18, so dF_comp/dV = 0.18 * F_comp / V
        dF_comp_dV = 0.18 * F_comp / V_cruise if V_cruise > 0 else 0.0
        # dF_comp/da = -0.18 * F_comp / a
        dF_comp_da = -0.18 * F_comp / a_air

        out = "data:aerodynamics:CD0:tail:%s" % tail

        # dCD0/dtc_ratio = cf * dFF/dtc * 2*S_t/S_ref
        partials[out, "data:geometry:wing:tc"] = cf_tail * dff_dtc * 2 * S_t / S_ref

        # dCD0/dS_t = cf * FF * 2 / S_ref
        partials[out, "data:geometry:tail:%s:surface" % tail] = cf_tail * ff_tail * 2 / S_ref

        # dCD0/dS_ref = -cf * FF * 2*S_t / S_ref^2
        partials[out, "data:geometry:wing:surface"] = -cf_tail * ff_tail * 2 * S_t / (S_ref**2)

        # dCD0/dc_MAC = dcf/dc_MAC * FF * 2*S_t/S_ref
        partials[out, "data:geometry:tail:%s:MAC:length" % tail] = (
            dcf["dL"] * ff_tail * 2 * S_t / S_ref
        )

        # dCD0/dV = (dcf/dV * FF + cf * dFF/dV) * 2*S_t/S_ref
        # where dFF/dV = F_form * dF_comp/dV
        dff_dV = F_form * dF_comp_dV
        partials[out, "mission:sizing:main_route:cruise:speed:%s" % propulsion_id] = (
            (dcf["dV"] * ff_tail + cf_tail * dff_dV) * 2 * S_t / S_ref
        )

        # Atmospheric partials
        dnu_dh = atm.partial_kinematic_viscosity_altitude
        da_dh = atm.partial_speed_of_sound_altitude

        # dFF/dh = F_form * dF_comp/da * da/dh
        dff_dh = F_form * dF_comp_da * da_dh

        # dCD0/dh = (dcf/dnu*dnu/dh + cf*dFF/dh) * FF * 2*S_t/S_ref
        partials[out, "mission:sizing:main_route:cruise:altitude"] = (
            (dcf["dnu"] * dnu_dh * ff_tail + cf_tail * dff_dh) * 2 * S_t / S_ref
        )

        # dISA partials (Sutherland correction for kinematic viscosity)
        S_sutherland = 110.4  # Sutherland's constant for air [K]
        T = atm.temperature
        dnu_ddISA = (nu_air / T) * (2.5 - T / (T + S_sutherland))
        da_ddISA = 0.5 * a_air / T

        # dFF/d(dISA) = F_form * dF_comp/da * da/d(dISA)
        dff_ddISA = F_form * dF_comp_da * da_ddISA

        # dCD0/d(dISA) = (dcf/dnu*dnu/d(dISA) + cf*dFF/d(dISA)) * FF * 2*S_t/S_ref
        partials[out, "mission:sizing:dISA"] = (
            (dcf["dnu"] * dnu_ddISA * ff_tail + cf_tail * dff_ddISA) * 2 * S_t / S_ref
        )


# The parabola has its lowest drag at zero lift: it is far from the polar of a cambered airfoil.
@ValidityDomainChecker(
    {"data:aerodynamics:wing:cruise:CD_profile:fit_error": (None, PROFILE_DRAG_FIT_ERROR_MAX)}
)
class WingProfileDrag(om.ExplicitComponent):
    """
    Computes the profile drag of the wing from the polar of its airfoil at cruise conditions.

    The parabola CD0 + K * CL**2 is fitted on the polar, to keep the drag polar of the aircraft in
    the same form. CD0 replaces the flat plate and K adds to the constant of the VLM, which is
    inviscid. Both are constants of the fit, not the drag at zero lift nor an induced drag.
    """

    def initialize(self):
        self.options.declare("airfoil_folder_path", default=None, types=str, allow_none=True)
        self.options.declare("airfoil_file", default=_DEFAULT_AIRFOIL_FILE, types=str)

    def setup(self):
        self.add_input("data:aerodynamics:wing:cruise:CL", val=np.nan, shape=POLAR_POINT_COUNT)
        self.add_input("data:aerodynamics:wing:cruise:CD", val=np.nan, shape=POLAR_POINT_COUNT)
        self.add_input("data:geometry:wing:tc", val=0.15, units=None)
        self.add_output("data:aerodynamics:CD0:wing", units=None, lower=0.0)
        self.add_output("data:aerodynamics:wing:cruise:CD_profile:K", units=None)
        self.add_output("data:aerodynamics:wing:cruise:CD_profile:fit_error", units=None)

        # Least squares: the rows of this matrix give CD0 and K from the drag at the fitted points
        self._parabola = np.column_stack(
            [np.ones_like(PROFILE_DRAG_FIT_LIFT), PROFILE_DRAG_FIT_LIFT**2]
        )
        self._fit = np.linalg.pinv(self._parabola)

    def setup_partials(self):
        self.declare_partials(
            "*",
            ["data:aerodynamics:wing:cruise:CL", "data:aerodynamics:wing:cruise:CD"],
            method="exact",
        )

    def compute(self, inputs, outputs):
        # Warns if the airfoil does not have the thickness ratio used by the rest of the sizing:
        # the drag would not follow it.
        get_profile(
            airfoil_folder_path=self.options["airfoil_folder_path"],
            file_name=self.options["airfoil_file"],
            thickness_ratio=inputs["data:geometry:wing:tc"].item(),
        )

        CD, _, _ = AirframeAerodynamicsModel.profile_drag(
            inputs["data:aerodynamics:wing:cruise:CL"],
            inputs["data:aerodynamics:wing:cruise:CD"],
            PROFILE_DRAG_FIT_LIFT,
        )
        CD_0_wing, K_profile = self._fit @ CD

        outputs["data:aerodynamics:CD0:wing"] = CD_0_wing
        outputs["data:aerodynamics:wing:cruise:CD_profile:K"] = K_profile
        outputs["data:aerodynamics:wing:cruise:CD_profile:fit_error"] = np.max(
            np.abs(self._parabola @ [CD_0_wing, K_profile] / CD - 1)
        )

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        CD, dCD_dpolar_CL, dCD_dpolar_CD = AirframeAerodynamicsModel.profile_drag(
            inputs["data:aerodynamics:wing:cruise:CL"],
            inputs["data:aerodynamics:wing:cruise:CD"],
            PROFILE_DRAG_FIT_LIFT,
        )

        # The largest gap is the one of a single point of the fit
        ratio = self._parabola @ self._fit @ CD / CD
        worst = np.argmax(np.abs(ratio - 1))
        dratio_dCD = self._parabola[worst] @ self._fit / CD[worst]
        dratio_dCD[worst] -= ratio[worst] / CD[worst]

        for out, dout_dCD in {
            "data:aerodynamics:CD0:wing": self._fit[0],
            "data:aerodynamics:wing:cruise:CD_profile:K": self._fit[1],
            "data:aerodynamics:wing:cruise:CD_profile:fit_error": np.sign(ratio[worst] - 1)
            * dratio_dCD,
        }.items():
            partials[out, "data:aerodynamics:wing:cruise:CL"] = dout_dCD @ dCD_dpolar_CL
            partials[out, "data:aerodynamics:wing:cruise:CD"] = dout_dCD @ dCD_dpolar_CD


class TailProfileDrag(om.ExplicitComponent):
    """
    Computes the profile drag of the tails at zero lift from the polar of their airfoil at cruise
    conditions
    """

    def initialize(self):
        self.options.declare("tail", default=None, values=["horizontal", "vertical"])

    def setup(self):
        tail = self.options["tail"]
        polar = "data:aerodynamics:%s_tail:cruise:" % tail
        self.add_input(polar + "CL", val=np.nan, shape=POLAR_POINT_COUNT)
        self.add_input(polar + "CD", val=np.nan, shape=POLAR_POINT_COUNT)
        self.add_input("data:geometry:tail:%s:surface" % tail, val=np.nan, units="m**2")
        self.add_input("data:geometry:wing:surface", val=np.nan, units="m**2")
        self.add_output("data:aerodynamics:CD0:tail:%s" % tail, units=None, lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        tail = self.options["tail"]
        polar = "data:aerodynamics:%s_tail:cruise:" % tail
        S_t = inputs["data:geometry:tail:%s:surface" % tail]
        S_ref = inputs["data:geometry:wing:surface"]

        CD, _, _ = AirframeAerodynamicsModel.profile_drag(
            inputs[polar + "CL"], inputs[polar + "CD"], np.zeros(1)
        )

        outputs["data:aerodynamics:CD0:tail:%s" % tail] = CD * S_t / S_ref

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        tail = self.options["tail"]
        polar = "data:aerodynamics:%s_tail:cruise:" % tail
        S_t = inputs["data:geometry:tail:%s:surface" % tail]
        S_ref = inputs["data:geometry:wing:surface"]

        CD, dCD_dpolar_CL, dCD_dpolar_CD = AirframeAerodynamicsModel.profile_drag(
            inputs[polar + "CL"], inputs[polar + "CD"], np.zeros(1)
        )

        out = "data:aerodynamics:CD0:tail:%s" % tail
        partials[out, polar + "CL"] = dCD_dpolar_CL * S_t / S_ref
        partials[out, polar + "CD"] = dCD_dpolar_CD * S_t / S_ref
        partials[out, "data:geometry:tail:%s:surface" % tail] = CD / S_ref
        partials[out, "data:geometry:wing:surface"] = -CD * S_t / S_ref**2


class FuselageParasiticDrag(om.ExplicitComponent):
    """
    Computes parasitic drag of the fuselage at cruise conditions
    """

    def initialize(self):
        self.options.declare("propulsion_id", default=FW_PROPULSION, values=[FW_PROPULSION])

    def setup(self):
        propulsion_id = self.options["propulsion_id"]
        self.add_input("mission:sizing:main_route:cruise:altitude", val=150.0, units="m")
        self.add_input(
            "mission:sizing:main_route:cruise:speed:%s" % propulsion_id, val=0.0, units="m/s"
        )
        self.add_input("mission:sizing:dISA", val=0.0, units="K")
        self.add_input("data:geometry:fuselage:length", val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:diameter:mid", val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:fineness", val=5.0, units=None)
        self.add_input("data:geometry:wing:surface", val=np.nan, units="m**2")
        self.add_output("data:aerodynamics:CD0:fuselage", units=None, lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        # Geometry
        propulsion_id = self.options["propulsion_id"]
        l_fus = inputs["data:geometry:fuselage:length"]
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]
        lambda_f = inputs["data:geometry:fuselage:fineness"]
        S_ref = inputs["data:geometry:wing:surface"]

        # Flight parameters
        V_cruise = inputs["mission:sizing:main_route:cruise:speed:%s" % propulsion_id]
        altitude_cruise = inputs["mission:sizing:main_route:cruise:altitude"]
        dISA = inputs["mission:sizing:dISA"]
        atm = AtmosphereWithPartials(altitude_cruise, dISA, altitude_in_feet=False)
        atm.true_airspeed = V_cruise
        a_air = atm.speed_of_sound
        nu_air = atm.kinematic_viscosity

        # Friction coefficients assuming cruise conditions
        cf_fus = AirframeAerodynamicsModel.friction_flatplate(V_cruise, l_fus, nu_air, a_air)

        # Form drag factors
        ff_fus = 1 + 60 / lambda_f**3 + lambda_f / 400

        # Wetted areas
        S_wet_fus = (
            np.pi * d_fus_mid * l_fus * (1 - 2 / lambda_f) ** (2 / 3) * (1 + 1 / (lambda_f**2))
        )

        # Parasitic drag coefficient
        CD_0_fus = (cf_fus * S_wet_fus * ff_fus) / S_ref

        outputs["data:aerodynamics:CD0:fuselage"] = CD_0_fus

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        propulsion_id = self.options["propulsion_id"]
        l_fus = inputs["data:geometry:fuselage:length"]
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]
        lambda_f = inputs["data:geometry:fuselage:fineness"]
        S_ref = inputs["data:geometry:wing:surface"]
        V_cruise = inputs["mission:sizing:main_route:cruise:speed:%s" % propulsion_id]
        altitude_cruise = inputs["mission:sizing:main_route:cruise:altitude"]
        dISA = inputs["mission:sizing:dISA"]

        atm = AtmosphereWithPartials(altitude_cruise, dISA, altitude_in_feet=False)
        a_air = atm.speed_of_sound
        nu_air = atm.kinematic_viscosity

        # Compute cf and its derivatives
        cf_fus = AirframeAerodynamicsModel.friction_flatplate(V_cruise, l_fus, nu_air, a_air)
        dcf = AirframeAerodynamicsModel.friction_flatplate_derivatives(
            V_cruise, l_fus, nu_air, a_air
        )

        # Form factor
        ff_fus = 1 + 60 / (lambda_f**3) + lambda_f / 400
        dff_dlambda = -180 / (lambda_f**4) + 1 / 400

        # Wetted area components
        f1 = (1 - 2 / lambda_f) ** (2 / 3)
        f2 = 1 + 1 / (lambda_f**2)
        S_wet_fus = np.pi * d_fus_mid * l_fus * f1 * f2

        # Derivatives of wetted area wrt fineness
        df1_dlambda = (2 / 3) * (1 - 2 / lambda_f) ** (-1 / 3) * (2 / (lambda_f**2))
        df2_dlambda = -2 / (lambda_f**3)
        dS_wet_dlambda = np.pi * d_fus_mid * l_fus * (df1_dlambda * f2 + f1 * df2_dlambda)

        # Derivatives of wetted area wrt geometry
        dS_wet_dl_fus = np.pi * d_fus_mid * f1 * f2
        dS_wet_dd_mid = np.pi * l_fus * f1 * f2

        out = "data:aerodynamics:CD0:fuselage"

        # dCD0/dl_fus = (dcf/dl_fus * S_wet * FF + cf * dS_wet/dl_fus * FF) / S_ref
        partials[out, "data:geometry:fuselage:length"] = (
            dcf["dL"] * S_wet_fus * ff_fus + cf_fus * dS_wet_dl_fus * ff_fus
        ) / S_ref

        # dCD0/dd_fus_mid = cf * dS_wet/dd_mid * FF / S_ref
        partials[out, "data:geometry:fuselage:diameter:mid"] = (
            cf_fus * dS_wet_dd_mid * ff_fus
        ) / S_ref

        # dCD0/dlambda_f = (cf * dS_wet/dlambda * FF + cf * S_wet * dFF/dlambda) / S_ref
        partials[out, "data:geometry:fuselage:fineness"] = (
            cf_fus * dS_wet_dlambda * ff_fus + cf_fus * S_wet_fus * dff_dlambda
        ) / S_ref

        # dCD0/dS_ref = -(cf * S_wet * FF) / S_ref^2
        partials[out, "data:geometry:wing:surface"] = -(cf_fus * S_wet_fus * ff_fus) / (S_ref**2)

        # dCD0/dV_cruise = dcf/dV * S_wet * FF / S_ref
        partials[out, "mission:sizing:main_route:cruise:speed:%s" % propulsion_id] = (
            dcf["dV"] * S_wet_fus * ff_fus
        ) / S_ref

        # Atmospheric partials
        dnu_dh = atm.partial_kinematic_viscosity_altitude

        # dCD0/daltitude = dcf/dnu * dnu/dh * S_wet * FF / S_ref
        partials[out, "mission:sizing:main_route:cruise:altitude"] = (
            dcf["dnu"] * dnu_dh * S_wet_fus * ff_fus
        ) / S_ref

        # dISA partials (Sutherland correction)
        S_sutherland = 110.4
        T = atm.temperature
        dnu_ddISA = (nu_air / T) * (2.5 - T / (T + S_sutherland))

        # dCD0/d(dISA) = dcf/dnu * dnu/d(dISA) * S_wet * FF / S_ref
        partials[out, "mission:sizing:dISA"] = (dcf["dnu"] * dnu_ddISA * S_wet_fus * ff_fus) / S_ref


class ParasiticDragConstraint(om.ExplicitComponent):
    """
    Parasitic drag consistency constraint, to ensure that the initial guess equals the estimated value.
    """

    def setup(self):
        self.add_input("optimization:variables:aerodynamics:CD0:guess", val=np.nan, units=None)
        self.add_input("data:aerodynamics:CD0", val=np.nan, units=None)
        self.add_output("optimization:constraints:aerodynamics:CD0:consistency", units=None)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        CD_0_guess = inputs["optimization:variables:aerodynamics:CD0:guess"]
        CD_0 = inputs["data:aerodynamics:CD0"]

        CD0_cnstr = (CD_0_guess - CD_0) / CD_0

        outputs["optimization:constraints:aerodynamics:CD0:consistency"] = CD0_cnstr

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        CD_0_guess = inputs["optimization:variables:aerodynamics:CD0:guess"]
        CD_0 = inputs["data:aerodynamics:CD0"]

        partials[
            "optimization:constraints:aerodynamics:CD0:consistency",
            "optimization:variables:aerodynamics:CD0:guess",
        ] = 1 / CD_0
        partials[
            "optimization:constraints:aerodynamics:CD0:consistency", "data:aerodynamics:CD0"
        ] = -CD_0_guess / CD_0**2


class MaxLiftToDrag(om.ExplicitComponent):
    """
    Computes maximum lift to drag ratio and speed for best L/D.
    """

    def setup(self):
        self.add_input("data:aerodynamics:CD0", val=np.nan, units=None)
        self.add_input("data:aerodynamics:CDi:K", val=np.nan, units=None)
        self.add_output("data:aerodynamics:LD:max", units=None, lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        CD_0 = inputs["data:aerodynamics:CD0"]
        K = inputs["data:aerodynamics:CDi:K"]

        LDmax = 0.5 / np.sqrt(CD_0 * K)  # [-] max lift-to-drag ratio
        # V_opt = np.sqrt(2 * m_uav * g / rho_air / S_w * np.sqrt(K / CD_0))

        outputs["data:aerodynamics:LD:max"] = LDmax

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        CD_0 = inputs["data:aerodynamics:CD0"]
        K = inputs["data:aerodynamics:CDi:K"]

        partials["data:aerodynamics:LD:max", "data:aerodynamics:CD0"] = -0.25 * K**-0.5 * CD_0**-1.5
        partials["data:aerodynamics:LD:max", "data:aerodynamics:CDi:K"] = (
            -0.25 * CD_0**-0.5 * K**-1.5
        )


class SpanEfficiency(om.ExplicitComponent):
    """
    Computes the span efficiency (used as a preliminary calculation for sizing scenarios)
    """

    def setup(self):
        self.add_input("optimization:variables:geometry:wing:AR", val=np.nan, units=None)
        self.add_output("data:aerodynamics:CDi:e", units=None)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        AR_w = inputs["optimization:variables:geometry:wing:AR"]

        e = (
            1.78 * (1 - 0.045 * AR_w**0.68) - 0.64
        )  # span efficiency factor (empirical estimation for straight wings, Raymer)

        outputs["data:aerodynamics:CDi:e"] = e

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        AR_w = inputs["optimization:variables:geometry:wing:AR"]

        partials["data:aerodynamics:CDi:e", "optimization:variables:geometry:wing:AR"] = (
            -1.78 * 0.045 * 0.68 * AR_w ** (0.68 - 1)
        )


class InducedDragConstant(om.ExplicitComponent):
    """
    Computes the induced drag constant (used as a preliminary calculation for sizing scenarios)
    """

    def setup(self):
        self.add_input("optimization:variables:geometry:wing:AR", val=np.nan, units=None)
        self.add_input("data:aerodynamics:CDi:e", val=np.nan, units=None)
        self.add_output("data:aerodynamics:CDi:K", units=None)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        AR_w = inputs["optimization:variables:geometry:wing:AR"]
        e = inputs["data:aerodynamics:CDi:e"]

        K = 1 / (
            np.pi * e * AR_w
        )  # induced drag constant (correction term for non-elliptical lift distribution)

        outputs["data:aerodynamics:CDi:K"] = K

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        AR_w = inputs["optimization:variables:geometry:wing:AR"]
        e = inputs["data:aerodynamics:CDi:e"]

        partials["data:aerodynamics:CDi:K", "optimization:variables:geometry:wing:AR"] = -1 / (
            np.pi * e * AR_w**2
        )
        partials["data:aerodynamics:CDi:K", "data:aerodynamics:CDi:e"] = -1 / (np.pi * e**2 * AR_w)


class InducedDragConstantVLM(om.ExplicitComponent):
    """
    Constant K of the ``CD = CD_0 + K * CL**2`` drag polar of the aircraft, read by the sizing
    scenarios and the mission analysis.

    It adds the induced drag of the VLM, which is inviscid, and the part of the profile drag of
    the wing that grows with the lift.
    """

    def setup(self):
        self.add_input("data:aerodynamics:wing:cruise:CDi:K", val=np.nan, units=None)
        self.add_input("data:aerodynamics:wing:cruise:CD_profile:K", val=np.nan, units=None)
        self.add_output("data:aerodynamics:CDi:K", units=None, lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        outputs["data:aerodynamics:CDi:K"] = (
            inputs["data:aerodynamics:wing:cruise:CDi:K"]
            + inputs["data:aerodynamics:wing:cruise:CD_profile:K"]
        )
