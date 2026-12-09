"""
Geometry of the fixed wing airframe parts: each part is a chain of single-output components.

These groups live apart from ``geometry_fixedwing.py`` so that they can be imported without
triggering the registration of the FAST-OAD modules.
"""

import openmdao.api as om

from fastuav.models.geometry.components.fuselage import (
    FuselageLength,
    FuselageMidDiameter,
    FuselageMidLength,
    FuselageMidSurface,
    FuselageMidVolume,
    FuselageNoseLength,
    FuselageNoseSurface,
    FuselageNoseVolume,
    FuselageRearLength,
    FuselageRearSurface,
    FuselageRearVolume,
    FuselageSurface,
    FuselageTipDiameter,
)
from fastuav.models.geometry.components.planform import (
    MacSpanwisePosition,
    MeanAerodynamicChord,
    RootChord,
    SectionThickness,
    Span,
    TipChord,
)
from fastuav.models.geometry.components.tail import (
    HorizontalTailArm,
    HorizontalTailSurface,
    TailMacLeadingEdge,
    TailMacQuarterChord,
    TailRootLeadingEdge,
    TailRootTrailingEdge,
    VerticalTailArm,
    VerticalTailSurface,
)
from fastuav.models.geometry.components.wing import (
    WingMacLeadingEdge,
    WingMacQuarterChord,
    WingRootLeadingEdge,
    WingRootTrailingEdge,
    WingSurface,
    WingTrailingEdgeSweep,
)


class WingGeometry(om.Group):
    """
    Computes Wing geometry
    """

    def setup(self):
        # Sizing
        self.add_subsystem("surface", WingSurface(), promotes=["*"])
        _add_planform(self, "wing")

        # Location
        self.add_subsystem("mac_leading_edge", WingMacLeadingEdge(), promotes=["*"])
        self.add_subsystem("mac_quarter_chord", WingMacQuarterChord(), promotes=["*"])
        self.add_subsystem("root_leading_edge", WingRootLeadingEdge(), promotes=["*"])
        self.add_subsystem("root_trailing_edge", WingRootTrailingEdge(), promotes=["*"])
        self.add_subsystem("trailing_edge_sweep", WingTrailingEdgeSweep(), promotes=["*"])


class HorizontalTailGeometry(om.Group):
    """
    Computes Horizontal Tail geometry
    """

    def setup(self):
        # Sizing
        self.add_subsystem("arm", HorizontalTailArm(), promotes=["*"])
        self.add_subsystem("surface", HorizontalTailSurface(), promotes=["*"])
        _add_planform(self, "horizontal_tail")

        # Location
        _add_tail_location(self, "horizontal")


class VerticalTailGeometry(om.Group):
    """
    Computes Vertical Tail geometry
    """

    def setup(self):
        # Sizing
        self.add_subsystem("arm", VerticalTailArm(), promotes=["*"])
        self.add_subsystem("surface", VerticalTailSurface(), promotes=["*"])
        _add_planform(self, "vertical_tail")

        # Location
        _add_tail_location(self, "vertical")


class FuselageGeometry(om.Group):
    """
    Computes Fuselage geometry
    """

    def setup(self):
        self.add_subsystem("length", FuselageLength(), promotes=["*"])
        self.add_subsystem("mid_diameter", FuselageMidDiameter(), promotes=["*"])
        self.add_subsystem("tip_diameter", FuselageTipDiameter(), promotes=["*"])
        self.add_subsystem("nose_length", FuselageNoseLength(), promotes=["*"])
        self.add_subsystem("rear_length", FuselageRearLength(), promotes=["*"])
        self.add_subsystem("mid_length", FuselageMidLength(), promotes=["*"])
        self.add_subsystem("rear_surface", FuselageRearSurface(), promotes=["*"])
        self.add_subsystem("mid_surface", FuselageMidSurface(), promotes=["*"])
        self.add_subsystem("nose_surface", FuselageNoseSurface(), promotes=["*"])
        self.add_subsystem("total_surface", FuselageSurface(), promotes=["*"])
        self.add_subsystem("nose_volume", FuselageNoseVolume(), promotes=["*"])
        self.add_subsystem("mid_volume", FuselageMidVolume(), promotes=["*"])
        self.add_subsystem("rear_volume", FuselageRearVolume(), promotes=["*"])


def _add_planform(group, surface):
    """Adds the planform of a lifting surface to its group, in the order of computation."""
    group.add_subsystem("span", Span(surface=surface), promotes=["*"])
    group.add_subsystem("root_chord", RootChord(surface=surface), promotes=["*"])
    group.add_subsystem("tip_chord", TipChord(surface=surface), promotes=["*"])
    group.add_subsystem("mac", MeanAerodynamicChord(surface=surface), promotes=["*"])
    group.add_subsystem(
        "root_thickness", SectionThickness(surface=surface, section="root"), promotes=["*"]
    )
    group.add_subsystem(
        "tip_thickness", SectionThickness(surface=surface, section="tip"), promotes=["*"]
    )
    group.add_subsystem("mac_position", MacSpanwisePosition(surface=surface), promotes=["*"])


def _add_tail_location(group, tail):
    """Adds the location of a tail to its group, in the order of computation."""
    group.add_subsystem("mac_quarter_chord", TailMacQuarterChord(tail=tail), promotes=["*"])
    group.add_subsystem("mac_leading_edge", TailMacLeadingEdge(tail=tail), promotes=["*"])
    group.add_subsystem("root_leading_edge", TailRootLeadingEdge(tail=tail), promotes=["*"])
    group.add_subsystem("root_trailing_edge", TailRootTrailingEdge(tail=tail), promotes=["*"])
