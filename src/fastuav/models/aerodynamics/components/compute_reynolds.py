"""
Computes Mach number and unitary Reynolds.
"""

#  This file is part of FAST-OAD_CS23 : A framework for rapid Overall Aircraft Design
#  Copyright (C) 2022  ONERA & ISAE-SUPAERO
#  FAST is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <https://www.gnu.org/licenses/>.

import numpy as np
import openmdao.api as om
from stdatm import AtmosphereWithPartials
from stdatm.partials_state_parameters import (
    compute_partial_density,
    compute_partial_dynamic_viscosity,
    compute_partial_kinematic_viscosity,
    compute_partial_speed_of_sound,
)


class ComputeUnitReynolds(om.ExplicitComponent):
    """
    Computes the mach number and reynolds number based on inputs and the ISA model.
    """

    def initialize(self):
        self.options.declare("low_speed_aero", default=False, types=bool)

    def setup(self):
        if self.options["low_speed_aero"]:
            self.add_input("data:TLAR:v_approach", val=np.nan, units="m/s")
            self.add_output("data:aerodynamics:low_speed:mach")
            self.add_output("data:aerodynamics:low_speed:unit_reynolds", units="m**-1")
        else:
            self.add_input(
                "mission:sizing:main_route:cruise:speed:fixedwing", val=np.nan, units="m/s"
            )
            self.add_input("mission:sizing:main_route:cruise:altitude", val=np.nan, units="m")
            self.add_input("mission:sizing:dISA", val=0.0, units="K")
            self.add_output("data:aerodynamics:cruise:mach")
            self.add_output("data:aerodynamics:cruise:unit_reynolds", units="m**-1")

    def setup_partials(self):
        if self.options["low_speed_aero"]:
            # Sea level: both outputs are linear in the approach speed.
            atm = AtmosphereWithPartials(0.0)
            self.declare_partials(
                "data:aerodynamics:low_speed:mach",
                "data:TLAR:v_approach",
                val=1.0 / atm.speed_of_sound,
            )
            self.declare_partials(
                "data:aerodynamics:low_speed:unit_reynolds",
                "data:TLAR:v_approach",
                val=1.0 / atm.kinematic_viscosity,
            )
        else:
            self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
        if self.options["low_speed_aero"]:
            regime = "low_speed"
            atm = AtmosphereWithPartials(0.0)
            atm.true_airspeed = inputs["data:TLAR:v_approach"]
        else:
            regime = "cruise"
            altitude = inputs["mission:sizing:main_route:cruise:altitude"].item()
            dISA = inputs["mission:sizing:dISA"].item()
            atm = AtmosphereWithPartials(altitude, dISA, altitude_in_feet=False)
            atm.true_airspeed = inputs["mission:sizing:main_route:cruise:speed:fixedwing"]

        outputs["data:aerodynamics:%s:mach" % regime] = atm.mach
        outputs["data:aerodynamics:%s:unit_reynolds" % regime] = atm.unitary_reynolds

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        if self.options["low_speed_aero"]:
            return  # constant partials, declared in setup_partials

        speed = "mission:sizing:main_route:cruise:speed:fixedwing"
        altitude = "mission:sizing:main_route:cruise:altitude"
        dISA = "mission:sizing:dISA"
        atm = AtmosphereWithPartials(
            inputs[altitude].item(), inputs[dISA].item(), altitude_in_feet=False
        )
        atm.true_airspeed = inputs[speed]

        # StdAtm gives its partials wrt the altitude. The same functions give them wrt dISA, which
        # adds to the temperature (partial of 1) and leaves the pressure unchanged (partial of 0).
        da_ddISA = compute_partial_speed_of_sound(atm.temperature, 1.0)
        dnu_ddISA = compute_partial_kinematic_viscosity(
            atm.dynamic_viscosity,
            atm.density,
            compute_partial_dynamic_viscosity(atm.temperature, 1.0),
            compute_partial_density(atm.temperature, atm.pressure, 1.0, 0.0),
        )

        # mach = V / a
        partials["data:aerodynamics:cruise:mach", speed] = 1.0 / atm.speed_of_sound
        partials["data:aerodynamics:cruise:mach", altitude] = (
            -atm.mach / atm.speed_of_sound * atm.partial_speed_of_sound_altitude
        )
        partials["data:aerodynamics:cruise:mach", dISA] = -atm.mach / atm.speed_of_sound * da_ddISA

        # unit_reynolds = V / nu
        partials["data:aerodynamics:cruise:unit_reynolds", speed] = 1.0 / atm.kinematic_viscosity
        partials["data:aerodynamics:cruise:unit_reynolds", altitude] = (
            -atm.unitary_reynolds
            / atm.kinematic_viscosity
            * atm.partial_kinematic_viscosity_altitude
        )
        partials["data:aerodynamics:cruise:unit_reynolds", dISA] = (
            -atm.unitary_reynolds / atm.kinematic_viscosity * dnu_ddISA
        )
