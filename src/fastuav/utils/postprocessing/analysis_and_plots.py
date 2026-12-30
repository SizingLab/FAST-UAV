"""
Defines the analysis and plotting functions for postprocessing
"""
#  This file is part of FAST : A framework for rapid Overall Aircraft Design
#  Copyright (C) 2020  ONERA & ISAE-SUPAERO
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

from typing import Dict

import numpy as np
import plotly
import plotly.graph_objects as go
from fastoad.io import VariableIO
from fastoad.openmdao.variables import VariableList
from openmdao.utils.units import convert_units
from plotly.subplots import make_subplots

from fastuav.constants import MR_PROPULSION, PROPULSION_ID_LIST

COLS = plotly.colors.DEFAULT_PLOTLY_COLORS


def mass_breakdown_sun_plot_drone(drone_file_path: str, file_formatter=None):
    """
    Returns a figure sunburst plot of the drone mass breakdown.

    :param drone_file_path: path of data file
    :param file_formatter: the formatter that defines the format of data file. If not provided, default format will
                           be assumed.
    :return: sunburst plot figure
    """
    variables = VariableIO(drone_file_path, file_formatter).read()

    # PROPULSION
    propellers = np.empty(len(PROPULSION_ID_LIST))
    motors = np.empty(len(PROPULSION_ID_LIST))
    gearboxes = np.empty(len(PROPULSION_ID_LIST))
    esc = np.empty(len(PROPULSION_ID_LIST))
    batteries = np.empty(len(PROPULSION_ID_LIST))
    wires = np.empty(len(PROPULSION_ID_LIST))
    propulsion = np.empty(len(PROPULSION_ID_LIST))
    propulsions = 0.0
    for i, propulsion_id in enumerate(PROPULSION_ID_LIST):
        propellers[i] = (
            (
                variables["data:weight:propulsion:%s:propeller:mass" % propulsion_id].value[0]
                * variables["data:propulsion:%s:propeller:number" % propulsion_id].value[0]
            )
            if "data:weight:propulsion:%s:propeller:mass" % propulsion_id in variables.names()
            else 0.0
        )
        motors[i] = (
            (
                variables["data:weight:propulsion:%s:motor:mass" % propulsion_id].value[0]
                * variables["data:propulsion:%s:propeller:number" % propulsion_id].value[0]
            )
            if "data:weight:propulsion:%s:motor:mass" % propulsion_id in variables.names()
            else 0.0
        )
        gearboxes[i] = (
            (
                variables["data:weight:propulsion:%s:gearbox:mass" % propulsion_id].value[0]
                * variables["data:propulsion:%s:propeller:number" % propulsion_id].value[0]
            )
            if "data:weight:propulsion:%s:gearbox:mass" % propulsion_id in variables.names()
            else 0.0
        )
        esc[i] = (
            (
                variables["data:weight:propulsion:%s:esc:mass" % propulsion_id].value[0]
                * variables["data:propulsion:%s:propeller:number" % propulsion_id].value[0]
            )
            if "data:weight:propulsion:%s:esc:mass" % propulsion_id in variables.names()
            else 0.0
        )
        batteries[i] = (
            (variables["data:weight:propulsion:%s:battery:mass" % propulsion_id].value[0])
            if "data:weight:propulsion:%s:battery:mass" % propulsion_id in variables.names()
            else 0.0
        )
        wires[i] = (
            (variables["data:weight:propulsion:%s:wires:mass" % propulsion_id].value[0])
            if "data:weight:propulsion:%s:wires:mass" % propulsion_id in variables.names()
            else 0.0
        )

        propulsion[i] = propellers[i] + motors[i] + gearboxes[i] + esc[i] + batteries[i] + wires[i]
        propulsions += propulsion[i]

    # AIRFRAME
    body = (
        variables["data:weight:airframe:body:mass"].value[0]
        if "data:weight:airframe:body:mass" in variables.names()
        else 0.0
    )
    arms = (
        variables["data:weight:airframe:arms:mass"].value[0]
        if "data:weight:airframe:arms:mass" in variables.names()
        else 0.0
    )
    wing = (
        variables["data:weight:airframe:wing:mass"].value[0]
        if "data:weight:airframe:wing:mass" in variables.names()
        else 0.0
    )
    fuselage = (
        variables["data:weight:airframe:fuselage:mass"].value[0]
        if "data:weight:airframe:fuselage:mass" in variables.names()
        else 0.0
    )
    htail = (
        variables["data:weight:airframe:tail:horizontal:mass"].value[0]
        if "data:weight:airframe:tail:horizontal:mass" in variables.names()
        else 0.0
    )
    vtail = (
        variables["data:weight:airframe:tail:vertical:mass"].value[0]
        if "data:weight:airframe:tail:vertical:mass" in variables.names()
        else 0.0
    )
    airframe = body + arms + wing + fuselage + htail + vtail

    # MISCELLANEOUS
    misc = variables["data:weight:misc:mass"].value[0]

    # PAYLOAD
    payload = variables["mission:sizing:payload:mass"].value[0]

    # FUEL MISSION (not used yet. May be useful for hydrogen)
    fuel_mission = 0

    # MTOW
    MTOW = variables["data:weight:mtow"].value[0]

    if round(MTOW, 6) == round(propulsions + airframe + misc + payload + fuel_mission, 6):
        MTOW = propulsions + airframe + misc + payload + fuel_mission

    # DISPLAYED NAMES AND VALUES
    propellers_str = []
    motors_str = []
    gearboxes_str = []
    esc_str = []
    batteries_str = []
    wires_str = []
    propulsion_str = []
    for i, propulsion_id in enumerate(PROPULSION_ID_LIST):
        propellers_str.append(
            "Propellers"
            + "<br>"
            + str("{0:.2f}".format(propellers[i]))
            + " [kg] ("
            + str(round(propellers[i] / propulsion[i] * 100, 1) if propulsion[i] > 0 else 0.0)
            + "%)"
        )
        motors_str.append(
            "Motors"
            + "<br>"
            + str("{0:.2f}".format(motors[i]))
            + " [kg] ("
            + str(round(motors[i] / propulsion[i] * 100, 1) if propulsion[i] > 0 else 0.0)
            + "%)"
        )
        gearboxes_str.append(
            "Gearboxes"
            + "<br>"
            + str("{0:.2f}".format(gearboxes[i]))
            + " [kg] ("
            + str(round(gearboxes[i] / propulsion[i] * 100, 1) if propulsion[i] > 0 else 0.0)
            + "%)"
        )
        esc_str.append(
            "esc"
            + "<br>"
            + str("{0:.2f}".format(esc[i]))
            + " [kg] ("
            + str(round(esc[i] / propulsion[i] * 100, 1) if propulsion[i] > 0 else 0.0)
            + "%)"
        )
        batteries_str.append(
            "Battery"
            + "<br>"
            + str("{0:.2f}".format(batteries[i]))
            + " [kg] ("
            + str(round(batteries[i] / propulsion[i] * 100, 1) if propulsion[i] > 0 else 0.0)
            + "%)"
        )
        wires_str.append(
            "Wires"
            + "<br>"
            + str("{0:.2f}".format(wires[i]))
            + " [kg] ("
            + str(round(wires[i] / propulsion[i] * 100, 1) if propulsion[i] > 0 else 0.0)
            + "%)"
        )
        propulsion_str.append(
            propulsion_id
            + "<br>"
            + str("{0:.2f}".format(propulsion[i]))
            + " [kg] ("
            + str(round(propulsion[i] / propulsions * 100, 1))
            + "%)"
        )

    propulsions_str = (
        "Propulsion"
        + "<br>"
        + str("{0:.2f}".format(propulsions))
        + " [kg] ("
        + str(round(propulsions / MTOW * 100, 1))
        + "%)"
    )

    body_str = (
        "Body"
        + "<br>"
        + str("{0:.2f}".format(body))
        + " [kg] ("
        + str(round(body / airframe * 100, 1))
        + "%)"
    )
    arms_str = (
        "Arms"
        + "<br>"
        + str("{0:.2f}".format(arms))
        + " [kg] ("
        + str(round(arms / airframe * 100, 1))
        + "%)"
    )
    wing_str = (
        "Wing"
        + "<br>"
        + str("{0:.2f}".format(wing))
        + " [kg] ("
        + str(round(wing / airframe * 100, 1))
        + "%)"
    )
    fuselage_str = (
        "Fuselage"
        + "<br>"
        + str("{0:.2f}".format(fuselage))
        + " [kg] ("
        + str(round(fuselage / airframe * 100, 1))
        + "%)"
    )
    htail_str = (
        "HTP"
        + "<br>"
        + str("{0:.2f}".format(htail))
        + " [kg] ("
        + str(round(htail / airframe * 100, 1))
        + "%)"
    )
    vtail_str = (
        "VTP"
        + "<br>"
        + str("{0:.2f}".format(vtail))
        + " [kg] ("
        + str(round(vtail / airframe * 100, 1))
        + "%)"
    )
    airframe_str = (
        "Airframe"
        + "<br>"
        + str("{0:.2f}".format(airframe))
        + " [kg] ("
        + str(round(airframe / MTOW * 100, 1))
        + "%)"
    )

    misc_str = (
        "Miscellaneous"
        + "<br>"
        + str("{0:.2f}".format(misc))
        + " [kg] ("
        + str(round(misc / MTOW * 100, 1))
        + "%)"
    )

    payload_str = (
        "Payload"
        + "<br>"
        + str("{0:.2f}".format(payload))
        + " [kg] ("
        + str(round(payload / MTOW * 100, 1))
        + "%)"
    )

    fuel_mission_str = (
        "Fuel mission"
        + "<br>"
        + str("{0:.2f}".format(fuel_mission))
        + " [kg] ("
        + str(round(fuel_mission / MTOW * 100, 1))
        + "%)"
    )

    MTOW_str = "MTOW" + "<br>" + str("{0:.2f}".format(MTOW)) + " [kg]"

    # CREATE SUNBURST FIGURE
    labels = [
        MTOW_str,
        payload_str,
        fuel_mission_str,
        propulsions_str,
        airframe_str,
        misc_str,
    ]
    for i, propulsion_id in enumerate(PROPULSION_ID_LIST):
        labels.extend(
            [
                propulsion_str[i],
                propellers_str[i],
                motors_str[i],
                gearboxes_str[i],
                esc_str[i],
                batteries_str[i],
                wires_str[i],
            ]
        )
    labels.extend([body_str, arms_str, wing_str, fuselage_str, htail_str, vtail_str])

    parents = [
        "",
        MTOW_str,
        MTOW_str,
        MTOW_str,
        MTOW_str,
        MTOW_str,
    ]
    for i, propulsion_id in enumerate(PROPULSION_ID_LIST):
        parents.extend(
            [
                propulsions_str,
                propulsion_str[i],
                propulsion_str[i],
                propulsion_str[i],
                propulsion_str[i],
                propulsion_str[i],
                propulsion_str[i],
            ]
        )
    parents.extend(
        [
            airframe_str,
            airframe_str,
            airframe_str,
            airframe_str,
            airframe_str,
            airframe_str,
        ]
    )

    values = [
        MTOW,
        payload,
        fuel_mission,
        propulsions,
        airframe,
        misc,
    ]
    for i, propulsion_id in enumerate(PROPULSION_ID_LIST):
        values.extend(
            [
                propulsion[i],
                propellers[i],
                motors[i],
                gearboxes[i],
                esc[i],
                batteries[i],
                wires[i],
            ]
        )
    values.extend(
        [
            body,
            arms,
            wing,
            fuselage,
            htail,
            vtail,
        ]
    )

    fig = go.Figure(
        go.Sunburst(
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
        ),
    )

    fig.update_layout(margin=dict(t=80, l=0, r=0, b=0), title_text="Mass Breakdown", title_x=0.5)

    return fig


def mass_breakdown_bar_plot_drone(
    drone_file_path: str,
    name=None,
    fig=None,
    file_formatter=None,
    error_y=None,
) -> go.FigureWidget:
    """
    DEPRECATED.

    Returns a figure plot of the drone mass breakdown using bar plots.
    Different designs can be superposed by providing an existing fig.
    Each design can be provided a name.

    :param drone_file_path: path of data file
    :param name: name to give to the trace added to the figure
    :param fig: existing figure to which add the plot
    :param file_formatter: the formatter that defines the format of data file. If not provided, default format will
                           be assumed.
    :return: bar plot figure
    """
    variables = VariableIO(drone_file_path, file_formatter).read()

    # PROPULSION
    propellers = np.empty(len(PROPULSION_ID_LIST))
    motors = np.empty(len(PROPULSION_ID_LIST))
    gearboxes = np.empty(len(PROPULSION_ID_LIST))
    esc = np.empty(len(PROPULSION_ID_LIST))
    batteries = np.empty(len(PROPULSION_ID_LIST))
    wires = np.empty(len(PROPULSION_ID_LIST))
    propulsion = np.empty(len(PROPULSION_ID_LIST))
    propulsions = 0.0
    for i, propulsion_id in enumerate(PROPULSION_ID_LIST):
        propellers[i] = (
            (
                variables["data:weight:propulsion:%s:propeller:mass" % propulsion_id].value[0]
                * variables["data:propulsion:%s:propeller:number" % propulsion_id].value[0]
            )
            if "data:weight:propulsion:%s:propeller:mass" % propulsion_id in variables.names()
            else 0.0
        )
        motors[i] = (
            (
                variables["data:weight:propulsion:%s:motor:mass" % propulsion_id].value[0]
                * variables["data:propulsion:%s:propeller:number" % propulsion_id].value[0]
            )
            if "data:weight:propulsion:%s:motor:mass" % propulsion_id in variables.names()
            else 0.0
        )
        gearboxes[i] = (
            (
                variables["data:weight:propulsion:%s:gearbox:mass" % propulsion_id].value[0]
                * variables["data:propulsion:%s:propeller:number" % propulsion_id].value[0]
            )
            if "data:weight:propulsion:%s:gearbox:mass" % propulsion_id in variables.names()
            else 0.0
        )
        esc[i] = (
            (
                variables["data:weight:propulsion:%s:esc:mass" % propulsion_id].value[0]
                * variables["data:propulsion:%s:propeller:number" % propulsion_id].value[0]
            )
            if "data:weight:propulsion:%s:esc:mass" % propulsion_id in variables.names()
            else 0.0
        )
        batteries[i] = (
            (variables["data:weight:propulsion:%s:battery:mass" % propulsion_id].value[0])
            if "data:weight:propulsion:%s:battery:mass" % propulsion_id in variables.names()
            else 0.0
        )
        wires[i] = (
            (variables["data:weight:propulsion:%s:wires:mass" % propulsion_id].value[0])
            if "data:weight:propulsion:%s:wires:mass" % propulsion_id in variables.names()
            else 0.0
        )

        propulsion[i] = propellers[i] + motors[i] + gearboxes[i] + esc[i] + batteries[i] + wires[i]
        propulsions += propulsion[i]

    # AIRFRAME
    body = (
        variables["data:weight:airframe:body:mass"].value[0]
        if "data:weight:airframe:body:mass" in variables.names()
        else 0.0
    )
    arms = (
        variables["data:weight:airframe:arms:mass"].value[0]
        if "data:weight:airframe:arms:mass" in variables.names()
        else 0.0
    )
    wing = (
        variables["data:weight:airframe:wing:mass"].value[0]
        if "data:weight:airframe:wing:mass" in variables.names()
        else 0.0
    )
    fuselage = (
        variables["data:weight:airframe:fuselage:mass"].value[0]
        if "data:weight:airframe:fuselage:mass" in variables.names()
        else 0.0
    )
    htail = (
        variables["data:weight:airframe:tail:horizontal:mass"].value[0]
        if "data:weight:airframe:tail:horizontal:mass" in variables.names()
        else 0.0
    )
    vtail = (
        variables["data:weight:airframe:tail:vertical:mass"].value[0]
        if "data:weight:airframe:tail:vertical:mass" in variables.names()
        else 0.0
    )
    airframe = body + arms + wing + fuselage + htail + vtail

    # PAYLOAD
    payload = variables["mission:sizing:payload:mass"].value[0]

    # FUEL MISSION (not used yet. May be useful for hydrogen)
    fuel_mission = 0

    # MTOW
    MTOW = variables["data:weight:mtow"].value[0]

    if round(MTOW, 6) == round(propulsions + airframe + payload + fuel_mission, 6):
        MTOW = propulsions + airframe + payload + fuel_mission

    # DISPLAYED NAMES AND VALUES
    weight_labels = [
        "Total",
        "Payload",
        "Battery",
        "ESC",
        "Motors",
        # "Gearboxes",
        "Propellers",
        "Wires",
        "Airframe",
    ]
    weight_values = [
        MTOW,
        payload,
        np.sum(batteries),
        np.sum(esc),
        np.sum(motors),
        # np.sum(gearboxes),
        np.sum(propellers),
        np.sum(wires),
        np.sum(airframe),
    ]

    if fig is None:
        fig = go.Figure()

    # Same color for each drone configuration
    i = len(fig.data)
    fig.add_trace(
        go.Bar(
            name=name,
            x=weight_labels,
            y=weight_values,
            marker_color=COLS[i],
            error_y=dict(type="data", array=error_y),
        ),
    )

    fig.update_layout(margin=dict(t=80, l=0, r=0, b=0), title_text="Mass Breakdown", title_x=0.5)
    fig.update_layout(yaxis_title="Mass [kg]")
    fig.update_layout(xaxis={"categoryorder": "total descending"})

    return fig


def multirotor_geometry_plot(
    drone_file_path: str, name=None, fig=None, file_formatter=None
) -> go.FigureWidget:
    """
    Returns a figure plot of the top view of the drone.
    Different designs can be superposed by providing an existing fig.
    Each design can be provided a name.

    :param drone_file_path: path of data file
    :param name: name to give to the trace added to the figure
    :param fig: existing figure to which add the plot
    :param file_formatter: the formatter that defines the format of data file. If not provided, default format will
                           be assumed.
    :return: drone plot figure
    """

    variables = VariableIO(drone_file_path, file_formatter).read()
    if fig is None:
        fig = go.Figure()
    k = len(fig.data)

    A_body = variables["data:geometry:projected_area:top"].value[0]  # [m**2]
    N_arms = variables["data:geometry:arms:number"].value[0]  # [-]
    arm_length = variables["data:geometry:arms:length"].value[0]  # [m]
    arm_diameter = variables["data:structures:arms:diameter:outer"].value[0]  # [m]
    N_pro_arm = variables["data:geometry:arms:prop_per_arm"].value[0]  # [-]
    D_pro = variables["data:propulsion:%s:propeller:diameter" % MR_PROPULSION].value[0]  # [m]
    Vol_bat = (
        variables["data:propulsion:%s:battery:volume" % MR_PROPULSION].value[0] * 0.000001
    )  # [m**3]
    L_mot = variables["data:propulsion:%s:motor:length:estimated" % MR_PROPULSION].value[
        0
    ]  # [m] TODO: get length from catalogues too

    # BATTERY
    Lbat = 3 * (Vol_bat / 6) ** (1 / 3)  # [m]
    Wbat = (Vol_bat / 6) ** (1 / 3)  # [m]
    # Hbat = 2 * (Vol_bat / 6) ** (1 / 3)  # [m]
    fig.add_shape(
        dict(
            type="rect",
            line=dict(color=COLS[k], width=3),
            fillcolor=COLS[k],
            x0=-Lbat / 2,
            y0=-Wbat / 2,
            x1=Lbat / 2,
            y1=Wbat / 2,
        )
    )

    # BODY - ARMS - PROPELLERS - MOTORS
    R_offset = (A_body / (N_arms * np.cos(np.pi / N_arms) * np.sin(np.pi / N_arms))) ** (
        1 / 2
    )  # body radius offset
    x_arms = []
    y_arms = []
    for i in range(int(N_arms)):
        sep_angle = -i * 2 * np.pi / N_arms

        # Arms
        y_arm = np.array(
            [
                -arm_diameter / 2 * np.sin(sep_angle) + R_offset * np.cos(sep_angle),
                -arm_diameter / 2 * np.sin(sep_angle) + arm_length * np.cos(sep_angle),
                arm_length * np.cos(sep_angle) + arm_diameter / 2 * np.sin(sep_angle),
                arm_diameter / 2 * np.sin(sep_angle) + R_offset * np.cos(sep_angle),
            ]
        )
        x_arm = np.array(
            [
                arm_diameter / 2 * np.cos(sep_angle) + R_offset * np.sin(sep_angle),
                arm_diameter / 2 * np.cos(sep_angle) + arm_length * np.sin(sep_angle),
                arm_length * np.sin(sep_angle) - arm_diameter / 2 * np.cos(sep_angle),
                -arm_diameter / 2 * np.cos(sep_angle) + R_offset * np.sin(sep_angle),
            ]
        )
        x_arms = np.concatenate((x_arms, x_arm))
        y_arms = np.concatenate((y_arms, y_arm))

        # Motors
        # Lhd = 0.25 * L_mot  # [m]
        # Dhd = 0.25 * 2.54  # [m] this shaft diameter is commonly used along the series of APC MR propellers
        D_mot = 0.7 * L_mot  # [m] geometric ratio used for AXI 2208, 2212, 2217
        fig.add_shape(
            dict(
                type="circle",
                line=dict(color=COLS[k], width=3),
                fillcolor=COLS[k],
                x0=arm_length * np.cos(sep_angle) - D_mot / 2,
                y0=arm_length * np.sin(sep_angle) - D_mot / 2,
                x1=arm_length * np.cos(sep_angle) + D_mot / 2,
                y1=arm_length * np.sin(sep_angle) + D_mot / 2,
            )
        )

        # Propellers
        for j in range(int(N_pro_arm)):
            prop_offset = j * D_pro / 15  # slightly shift the second propeller to make it visible
            fig.add_shape(
                dict(
                    type="circle",
                    line=dict(color=COLS[k], width=0),
                    fillcolor=COLS[k],
                    opacity=0.25,
                    x0=arm_length * np.cos(sep_angle) - D_pro / 2 + prop_offset,
                    y0=arm_length * np.sin(sep_angle) - D_pro / 2 + prop_offset,
                    x1=arm_length * np.cos(sep_angle) + D_pro / 2 + prop_offset,
                    y1=arm_length * np.sin(sep_angle) + D_pro / 2 + prop_offset,
                )
            )
    # Arms
    x_arms = np.concatenate((x_arms, [x_arms[0]]))  # to close the trace
    y_arms = np.concatenate((y_arms, [y_arms[0]]))  # to close the trace
    scatter = go.Scatter(x=y_arms, y=x_arms, mode="lines", line_color=COLS[k], name=name)
    fig.add_trace(scatter)

    # Push-pull configuration annotation
    if N_pro_arm == 2:
        config_text = "Coaxial propellers (push-pull)"
    else:
        config_text = "Single propellers"

    fig.add_annotation(
        xanchor="right",
        yanchor="top",
        x=1,
        y=1,
        xref="paper",
        yref="paper",
        text=config_text,
        showarrow=False,
        font=dict(color=COLS[k]),
        align="center",
        xshift=0,
        yshift=-k * 35,
        bordercolor=COLS[k],
        borderwidth=2,
        borderpad=4,
        bgcolor="white",
    )

    fig = go.FigureWidget(fig)
    fig.update_shapes(xref="x", yref="y")
    fig.update_layout(
        title_text="Drone Geometry",
        title_x=0.5,
        xaxis_title="y",
        yaxis_title="x",
    )
    fig.update_layout(yaxis=dict(scaleanchor="x", scaleratio=1))

    return fig


def fixedwing_geometry_plot(
    aircraft_file_path: str, name=None, fig=None, file_formatter=None
) -> go.FigureWidget:
    """
    Returns a figure plot of the top view of the wing.
    Different designs can be superposed by providing an existing fig.
    Each design can be provided a name.

    :param aircraft_file_path: path of data file
    :param name: name to give to the trace added to the figure
    :param fig: existing figure to which add the plot
    :param file_formatter: the formatter that defines the format of data file. If not provided,
                           default format will be assumed.
    :return: wing plot figure
    """
    variables = VariableIO(aircraft_file_path, file_formatter).read()

    # Wing parameters  # TODO: add sweep
    wing_tip_leading_edge_x = 0
    wing_root_y = 0
    wing_tip_y = variables["data:geometry:wing:span"].value[0] / 2.0
    wing_root_chord = variables["data:geometry:wing:root:chord"].value[0]
    wing_tip_chord = variables["data:geometry:wing:tip:chord"].value[0]

    y_wing = np.array([0, wing_root_y, wing_tip_y, wing_tip_y, wing_root_y, 0, 0])

    x_wing = np.array(
        [
            0,
            0,
            wing_tip_leading_edge_x,
            wing_tip_leading_edge_x + wing_tip_chord,
            wing_root_chord,
            wing_root_chord,
            0,
        ]
    )

    # Horizontal Tail parameters
    ht_root_chord = variables["data:geometry:tail:horizontal:root:chord"].value[0]
    ht_tip_chord = variables["data:geometry:tail:horizontal:tip:chord"].value[0]
    ht_span = variables["data:geometry:tail:horizontal:span"].value[0]
    ht_sweep_0 = 0  # variables["data:geometry:horizontal_tail:sweep_0"].value[0]

    ht_tip_leading_edge_x = ht_span / 2.0 * np.tan(ht_sweep_0 * np.pi / 180.0)

    y_ht = np.array([0, ht_span / 2.0, ht_span / 2.0, 0.0, 0.0])

    x_ht = np.array(
        [
            0,
            ht_tip_leading_edge_x,
            ht_tip_leading_edge_x + ht_tip_chord,
            ht_root_chord,
            0,
        ]
    )

    # Fuselage parameters
    fuselage_mid_width = variables["data:geometry:fuselage:diameter:mid"].value[0]
    fuselage_tip_width = variables["data:geometry:fuselage:diameter:tip"].value[0]
    fuselage_length = variables["data:geometry:fuselage:length"].value[0]
    fuselage_nose_length = variables["data:geometry:fuselage:length:nose"].value[0]
    fuselage_mid_length = variables["data:geometry:fuselage:length:mid"].value[0]
    fuselage_front_length = fuselage_nose_length + fuselage_mid_length

    x_fuselage = np.array(
        [
            0.0,
            fuselage_nose_length,
            fuselage_front_length,
            fuselage_length,
            fuselage_length,
        ]
    )

    y_fuselage = np.array(
        [
            0.0,
            fuselage_mid_width / 2.0,
            fuselage_mid_width / 2.0,
            fuselage_tip_width / 2.0,
            0.0,
        ]
    )

    # Absolute positions
    x_wing_root = variables["data:geometry:wing:root:LE:x"].value[0]
    x_ht_root = variables["data:geometry:tail:horizontal:root:LE:x"].value[0]

    x_wing = x_wing + x_wing_root
    x_ht = x_ht + x_ht_root

    # pylint: disable=invalid-name # that's a common naming
    x = np.concatenate((x_fuselage, x_wing, x_ht))
    # pylint: disable=invalid-name # that's a common naming
    y = np.concatenate((y_fuselage, y_wing, y_ht))

    # pylint: disable=invalid-name # that's a common naming
    y = np.concatenate((-y, y))
    # pylint: disable=invalid-name # that's a common naming
    x = np.concatenate((x, x))

    if fig is None:
        fig = go.Figure()

    scatter = go.Scatter(x=y, y=x, mode="lines+markers", name=name)

    fig.add_trace(scatter)

    fig.layout = go.Layout(yaxis=dict(scaleanchor="x", scaleratio=1))

    fig = go.FigureWidget(fig)

    fig.update_layout(title_text="Drone Geometry", title_x=0.5, xaxis_title="y", yaxis_title="x")

    return fig


def wing_structure_plot(
    aircraft_file_path: str,
    file_formatter=None,
    front_spar: float = 0.15,
    rear_spar: float = 0.65,
) -> go.FigureWidget:
    """
    Returns a figure of the structure of a wing sized by finite elements: half-wing from
    above, root section, masses, and bending moment, utilisation and deflection along the span.
    The wall of a tube spar is not drawn to scale.

    :param aircraft_file_path: path of data file
    :param file_formatter: the formatter that defines the format of data file. If not provided,
                           default format will be assumed.
    :param front_spar: chordwise position of the front of the box, as in the FEM models
    :param rear_spar: chordwise position of the rear of the box, as in the FEM models
    :return: wing structure figure
    """
    variables = VariableIO(aircraft_file_path, file_formatter).read()
    is_wingbox = "data:structures:wing:spar:cap_area:root" in variables.names()

    def get(name, units=None):
        value = np.asarray(variables[name].value, dtype=float)
        value = value if units is None else convert_units(value, variables[name].units, units)
        return value if value.size > 1 else value.item()

    semi_span = get("data:geometry:wing:span", "m") / 2.0
    chord = np.array([get(f"data:geometry:wing:{end}:chord", "mm") for end in ("root", "tip")])
    height = get("data:geometry:wing:root:thickness", "mm")
    box = (front_spar, rear_spar)

    fig = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=(
            "Half-wing from above",
            "Root section, thickness of the plates x 5",
            "Mass [g]",
            "Bending moment at the ultimate load [N.m]",
            "Utilisation, 1 = allowable reached at the ultimate load",
            "Deflection at the ultimate load [% of the semi-span]",
        ),
        vertical_spacing=0.2,
    )

    def add_line(row, col, x, y, color=COLS[7], width=1, dash=None, name=None, fill=None):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                name=name,
                showlegend=(row, col) == (2, 2),
                fill="toself" if fill else None,
                fillcolor=fill,
            ),
            row=row,
            col=col,
        )

    def add_rectangle(x0, x1, y0, y1, color):
        fig.add_shape(
            type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=color, line_width=0, row=1, col=2
        )

    # Half-wing from above, leading edge at the top
    span = [0.0, semi_span]
    add_line(1, 1, [*span, *span[::-1], 0], [0, 0, -chord[1], -chord[0], 0])
    add_line(
        1,
        1,
        [*span, *span[::-1], 0],
        [*(-front_spar * chord), *(-rear_spar * chord[::-1]), -front_spar * chord[0]],
        color=COLS[0],
        width=2,
        fill="rgba(31, 119, 180, 0.2)",
    )
    # Root section: outline of a symmetric airfoil, for the scale only
    x = np.linspace(0.0, 1.0, 60)
    airfoil = 5.0 * height * (0.2969 * x**0.5 - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3)
    airfoil -= 5.0 * height * 0.1036 * x**4
    add_line(1, 2, [*x * chord[0], *x[::-1] * chord[0]], [*airfoil, *-airfoil[::-1]])
    left, right = (position * chord[0] for position in box)

    if is_wingbox:
        n_bays = len(variables["data:loads:wing:strength"].value)
        for eta in np.linspace(0.0, 1.0, n_bays + 1):
            local_chord = chord[0] + (chord[1] - chord[0]) * eta
            add_line(1, 1, [eta * semi_span] * 2, [-ratio * local_chord for ratio in box], COLS[0])
        skin = get("data:structures:wing:skin:thickness:root", "mm")
        web = get("data:structures:wing:spar:web_thickness:root", "mm")
        cap = np.sqrt(get("data:structures:wing:spar:cap_area:root", "mm**2"))
        for x_web in (left, right):
            add_rectangle(x_web - 2.5 * web, x_web + 2.5 * web, -height / 2, height / 2, COLS[1])
            for side in (-1, 1):
                y_cap = side * height / 2
                add_rectangle(
                    x_web - cap / 2, x_web + cap / 2, y_cap - cap / 2, y_cap + cap / 2, COLS[1]
                )
        n_stiffeners = 0
        if "data:structures:wing:stiffeners:number" in variables.names():
            n_stiffeners = int(get("data:structures:wing:stiffeners:number"))
            blade = get("data:structures:wing:stiffeners:height:root", "mm")
        for i in range(1, n_stiffeners + 1):
            ratio = front_spar + (rear_spar - front_spar) * i / (n_stiffeners + 1)
            add_line(1, 1, span, -ratio * chord, COLS[2], dash="dot")
            for side in (-1, 1):
                add_rectangle(
                    ratio * chord[0] - blade / 4,
                    ratio * chord[0] + blade / 4,
                    side * height / 2,
                    side * (height / 2 - blade),
                    COLS[2],
                )
    else:
        skin = get("data:structures:wing:skin:face:thickness", "mm")
        diameter = np.array(
            [get(f"data:structures:wing:spar:diameter:outer:{e}", "mm") for e in ("root", "tip")]
        )
        wall = get("data:structures:wing:spar:wall:thickness:root", "mm")
        middle = -(front_spar + rear_spar) / 2 * chord
        for side in (-1, 1):
            add_line(1, 1, span, middle + side * diameter / 2, COLS[1], width=2)
        add_rectangle(left, right, -height / 2, height / 2, "rgba(255, 187, 120, 0.4)")
        angle = np.linspace(0.0, 2.0 * np.pi, 60)
        radius = (diameter[0] - wall) / 2
        x_tube = (left + right) / 2 + radius * np.cos(angle)
        add_line(1, 2, x_tube, radius * np.sin(angle), COLS[1], width=3)
    for side in (-1, 1):
        add_rectangle(left, right, side * height / 2, side * (height / 2 - 5 * skin), COLS[0])

    # Masses
    masses = {}
    for part in ("skin", "stiffeners", "spar", "ribs", "foam", "edges"):
        if f"data:weight:airframe:wing:{part}:mass" in variables.names():
            masses[part] = get(f"data:weight:airframe:wing:{part}:mass", "g")
    fig.add_trace(
        go.Bar(
            x=list(masses.values()),
            y=list(masses),
            orientation="h",
            marker_color=COLS[0],
            texttemplate="%{x:.0f}",
            textposition="outside",
            cliponaxis=False,
            showlegend=False,
        ),
        row=1,
        col=3,
    )

    # Bending moment, integral of the load outboard of each station
    load = get("data:loads:wing:q_nodes", "N/m")
    y_nodes = np.linspace(0.0, semi_span, load.size)
    moment = [np.trapezoid((load * (y_nodes - y))[j:], y_nodes[j:]) for j, y in enumerate(y_nodes)]
    add_line(2, 1, y_nodes, moment, COLS[0], width=2)

    # Utilisation of each mode, at the middle of the bays
    modes = {
        "strength": "strength",
        "buckling:skin": "buckling of the skin",
        "buckling:stiffeners": "buckling of the stiffeners alone",
        "buckling:panel": "buckling of the stiffened panel",
        "buckling:caps": "buckling of the spar caps",
        "buckling:webs": "buckling of the spar webs",
        "buckling:tube": "buckling of the tube",
        "buckling:face": "wrinkling of the skin",
    }
    for i, (mode, label) in enumerate(modes.items()):
        if f"data:loads:wing:{mode}" in variables.names():
            utilisation = get(f"data:loads:wing:{mode}")
            y_mid = semi_span * (np.arange(utilisation.size) + 0.5) / utilisation.size
            add_line(2, 2, y_mid, utilisation, COLS[i], width=2, name=label)
    fig.add_hline(y=1.0, line=dict(color="black", width=1), row=2, col=2)

    deflection = get("data:loads:wing:w_nodes", "m")
    add_line(
        2,
        3,
        np.linspace(0.0, semi_span, deflection.size),
        100.0 * deflection / semi_span,
        COLS[0],
        width=2,
    )

    fig.update_xaxes(title_text="y [m]", range=span, row=2)
    fig.update_xaxes(title_text="y [m]", row=1, col=1)
    fig.update_yaxes(title_text="x [mm]", row=1, col=1)
    fig.update_xaxes(title_text="x [mm]", row=1, col=2)
    fig.update_yaxes(scaleanchor="x2", scaleratio=1, row=1, col=2)
    fig.update_yaxes(autorange="reversed", row=1, col=3)
    fig.update_yaxes(rangemode="tozero", row=2)

    fig = go.FigureWidget(fig)
    fig.update_layout(
        title_text="Wing structure, %.0f g at an ultimate load factor of %.1f"
        % (
            get("data:weight:airframe:wing:mass", "g"),
            get("mission:sizing:load_factor:ultimate"),
        ),
        title_x=0.5,
        height=750,
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.12),
    )

    return fig


def energy_breakdown_sun_plot_drone(
    drone_file_path: str,
    mission_name: str = "sizing",
    file_formatter=None,
    fig=None,
):
    """
    Returns a figure sunburst plot of the drone energy consumption breakdown.

    :param drone_file_path: path of data file
    :param mission_name: name of the mission to plot
    :param fig: existing figure to which add the plot
    :param file_formatter: the formatter that defines the format of data file. If not provided, default format will
                           be assumed.
    :return: sunburst plot figure
    """
    variables = VariableIO(drone_file_path, file_formatter).read()

    var_names_and_new_units = {
        "mission:%s:energy" % mission_name: "W*h",
    }

    total_energy = _get_variable_values_with_new_units(variables, var_names_and_new_units)[0]

    (
        categories_values,
        categories_names,
        categories_labels,
    ) = _data_mission_decomposition(variables, mission_name=mission_name)

    sub_categories_values = []
    sub_categories_labels = []
    sub_categories_parent = []
    for variable in variables.names():
        name_split = variable.split(":")
        if isinstance(name_split, list) and len(name_split) == 5 and name_split[1] == mission_name:
            parent_name = name_split[2]
            if parent_name in categories_names and name_split[-1] == "energy":
                variable_name = name_split[3]
                # variable_name = "_".join(name_split[3:-1])
                sub_categories_values.append(
                    convert_units(variables[variable].value[0], variables[variable].units, "W*h")
                )
                sub_categories_parent.append(categories_labels[categories_names.index(parent_name)])
                # sub_categories_labels.append(variable_name)

                sub_categories_labels.append(
                    variable_name + "<br>" + str(int(sub_categories_values[-1])) + " [Wh] "
                )

    # Define figure data
    figure_labels = [mission_name + "<br>" + str(int(total_energy)) + " [Wh]"]
    figure_labels.extend(categories_labels)
    figure_labels.extend(sub_categories_labels)
    figure_parents = [""]
    for _ in categories_names:
        figure_parents.append(mission_name + "<br>" + str(int(total_energy)) + " [Wh]")
    figure_parents.extend(sub_categories_parent)
    figure_values = [total_energy]
    figure_values.extend(categories_values)
    figure_values.extend(sub_categories_values)

    # Plot figure
    if fig is None:
        fig = go.Figure()

    fig.add_trace(
        go.Sunburst(
            labels=figure_labels,
            parents=figure_parents,
            values=figure_values,
            branchvalues="total",
            domain=dict(column=len(fig.data)),
        )
    )

    fig.update_layout(
        grid=dict(columns=len(fig.data), rows=1),
        margin=dict(t=80, l=0, r=0, b=0),
        title_text="Mission Energy Breakdown",
        title_x=0.5,
    )

    return fig


def _data_mission_decomposition(variables: VariableList, mission_name: str = "sizing"):
    """
    Returns the routes decomposition of mission.

    :param variables: instance containing variables information
    :return: route names
    """
    var_names_and_new_units = {
        "mission:%s:energy" % mission_name: "W*h",
    }
    total_energy = _get_variable_values_with_new_units(variables, var_names_and_new_units)[0]

    category_values = []
    category_names = []
    categories_labels = []
    for variable in variables.names():
        name_split = variable.split(":")
        if isinstance(name_split, list) and len(name_split) == 4:
            if (
                name_split[0] == "mission"
                and name_split[1] == mission_name
                and name_split[-1] == "energy"
            ):
                category_values.append(
                    convert_units(variables[variable].value[0], variables[variable].units, "W*h")
                )
                category_names.append(name_split[2])
                categories_labels.append(
                    name_split[2]
                    + "<br>"
                    + str(int(category_values[-1]))
                    + " [Wh] ("
                    + str(round(category_values[-1] / total_energy * 100, 1))
                    + "%)"
                )

    result = category_values, category_names, categories_labels
    return result


def _data_route_decomposition(
    variables: VariableList, mission_name: str = "sizing", route_name: str = None
):
    """
    Returns the flight phases decomposition of route.

    :param variables: instance containing variables information
    :return: flight phases names
    """
    var_names_and_new_units = {
        "mission:%s:%s:energy" % (mission_name, route_name): "W*h",
    }
    total_energy = _get_variable_values_with_new_units(variables, var_names_and_new_units)[0]

    category_values = []
    category_names = []
    categories_labels = []
    for variable in variables.names():
        name_split = variable.split(":")
        if isinstance(name_split, list) and len(name_split) == 4:
            if (
                name_split[0] == "mission"
                and name_split[1] == mission_name
                and name_split[2] == route_name
                and name_split[-1] == "energy"
            ):
                category_values.append(
                    convert_units(variables[variable].value[0], variables[variable].units, "W*h")
                )
                category_names.append(name_split[2])
                categories_labels.append(
                    name_split[2]
                    + "<br>"
                    + str(int(category_values[-1]))
                    + " [Wh] ("
                    + str(round(category_values[-1] / total_energy * 100, 1))
                    + "%)"
                )

    result = category_values, category_names, categories_labels
    return result


def _get_variable_values_with_new_units(
    variables: VariableList, var_names_and_new_units: Dict[str, str]
):
    """
    Returns the value of the requested variable names with respect to their new units in the order
    in which their were given. This function works only for variable of value with shape=1 or float.

    :param variables: instance containing variables information
    :param var_names_and_new_units: dictionary of the variable names as keys and units as value
    :return: values of the requested variables with respect to their new units
    """
    new_values = []
    for variable_name, unit in var_names_and_new_units.items():
        new_values.append(
            convert_units(variables[variable_name].value[0], variables[variable_name].units, unit)
        )

    return new_values
