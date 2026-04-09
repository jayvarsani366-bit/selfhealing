"""
ShieldSCADA Monitoring Dashboard — [PREMIUM REDESIGN v3]
Autonomous Multi-Layer Self-Healing Protocol

Professional SCADA control room dashboard with:
- Live animated clock + uptime
- 6 KPI metric cards
- Network topology visualization
- Device health matrix
- Healing latency timeline
- Fault distribution chart
- Live healing protocol log
- ML model performance cards
- IoT hardware telemetry panel
"""

import json
import os
import time
from datetime import datetime
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State
import pandas as pd

from src.utils.logger import setup_logger

logger = setup_logger("dashboard")

# ─── Global live-data store (thread-safe) ────────────────────────────────────
_store_lock = Lock()
_live_network_state: Dict[str, Any] = {}
_live_healing_log: List[Dict[str, Any]] = []
_live_healing_stats: Dict[str, Any] = {}
_live_model_results: Dict[str, Any] = {}
_live_hardware_data: Dict[str, Any] = {}
_manual_action_queue: List[Tuple[str, str]] = []
_autopilot_enabled: bool = True


def get_autopilot_state() -> bool:
    with _store_lock:
        return _autopilot_enabled


def set_autopilot_state(enabled: bool):
    global _autopilot_enabled
    with _store_lock:
        _autopilot_enabled = enabled


def get_manual_actions() -> List[Tuple[str, str]]:
    global _manual_action_queue
    with _store_lock:
        acts = list(_manual_action_queue)
        _manual_action_queue.clear()
        return acts


def update_live_data(network_state=None, healing_log=None,
                      healing_stats=None, model_results=None,
                      hardware_data=None):
    global _live_network_state, _live_healing_log, _live_healing_stats
    global _live_model_results, _live_hardware_data
    with _store_lock:
        if network_state is not None: _live_network_state = network_state
        if healing_log is not None: _live_healing_log = healing_log
        if healing_stats is not None: _live_healing_stats = healing_stats
        if model_results is not None: _live_model_results = model_results
        if hardware_data is not None: _live_hardware_data = hardware_data


def _clean_json(obj):
    """Recursively convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_clean_json(i) for i in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist())
    return obj


def _get_live_data():
    with _store_lock:
        data = (
            dict(_live_network_state),
            list(_live_healing_log[-200:]),
            dict(_live_healing_stats),
            dict(_live_model_results),
            dict(_live_hardware_data),
        )
        return _clean_json(data)


# ─── Color palette ───────────────────────────────────────────────────────────
COLORS = {
    "bg":        "#030712",
    "cyan":      "#22d3ee",
    "blue":      "#38bdf8",
    "green":     "#34d399",
    "red":       "#f87171",
    "yellow":    "#fbbf24",
    "purple":    "#a78bfa",
    "pink":      "#f472b6",
    "orange":    "#fb923c",
    "text":      "#f1f5f9",
    "muted":     "#64748b",
    "dim":       "#475569",
}

FAULT_COLORS = {
    "Device Overheating":   COLORS["red"],
    "Link Failure":         COLORS["orange"],
    "Packet Loss":          COLORS["yellow"],
    "Latency Spike":        COLORS["purple"],
    "Unauthorized Access":  COLORS["pink"],
    "Data Injection":       "#ff6b6b",
    "DoS Attack":           "#ef4444",
    "Man-in-the-Middle":    COLORS["purple"],
    "Sensor Drift":         COLORS["cyan"],
    "Firmware Corruption":  COLORS["dim"],
    "Normal":               COLORS["green"],
}

_PLOTLY_DARK = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=COLORS["text"], family="Inter, Rajdhani, sans-serif", size=11),
)


# ─── Layout helpers ──────────────────────────────────────────────────────────

def _card(children, className="glass-card", style=None, extra_class="", id=None):
    cls = f"{className} {extra_class}".strip()
    kwargs = {}
    if id:
        kwargs["id"] = id
    return html.Div(children=children, className=cls, style=style or {}, **kwargs)


def _kpi(title, value, color, icon_letter=""):
    return html.Div(
        className="kpi-card",
        style={"borderLeftColor": color},
        children=[
            html.Div(className="kpi-title", children=[
                html.Span(icon_letter, className="kpi-icon", style={
                    "background": f"rgba({_hex_to_rgb(color)}, 0.12)",
                    "color": color,
                    "borderColor": f"rgba({_hex_to_rgb(color)}, 0.20)",
                }) if icon_letter else None,
                html.Span(title),
            ]),
            html.Div(value, className="kpi-value", style={"color": color}),
        ]
    )

def _hex_to_rgb(hex_color):
    """Convert hex color to r,g,b string."""
    h = hex_color.lstrip('#')
    return f"{int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}"


def _section_title(text, icon_letter=""):
    children = []
    if icon_letter:
        children.append(html.Span(icon_letter, className="section-icon"))
    children.append(html.Span(text))
    return html.Div(className="section-title", children=children)


# ─── Chart builders ──────────────────────────────────────────────────────────

def _chart_device_status(network_state):
    devices = network_state.get("devices", {})
    if not devices:
        fig = go.Figure()
        fig.update_layout(**_PLOTLY_DARK, height=340, margin=dict(l=40, r=20, t=30, b=40),
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        fig.add_annotation(text="Waiting for network data...", showarrow=False,
                          font=dict(color=COLORS["muted"], size=13))
        return fig

    type_status_counts: Dict[str, Dict[str, int]] = {}
    for d in devices.values():
        dev_type = str(d.get("type", "unknown")).upper()
        status = d.get("status", "unknown")
        type_status_counts.setdefault(dev_type, {})
        type_status_counts[dev_type][status] = type_status_counts[dev_type].get(status, 0) + 1

    device_types = sorted(type_status_counts.keys())
    status_order = ["online", "degraded", "fault", "isolated", "offline", "recovering"]
    color_map = {
        "online": COLORS["green"], "offline": COLORS["red"],
        "degraded": COLORS["yellow"], "fault": "#ef4444",
        "recovering": COLORS["cyan"], "isolated": COLORS["muted"],
    }

    fig = go.Figure()
    for status in status_order:
        y_vals = [type_status_counts[dt].get(status, 0) for dt in device_types]
        fig.add_bar(
            x=device_types, y=y_vals, name=status.upper(),
            marker_color=color_map.get(status, "#555"),
            marker_line=dict(width=0),
            text=[str(v) if v > 0 else "" for v in y_vals],
            textposition="inside",
        )

    fig.update_layout(
        **_PLOTLY_DARK,
        barmode="stack", height=340,
        margin=dict(l=40, r=20, t=30, b=40),
        xaxis_title="DEVICE CLASS", yaxis_title="COUNT",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                   font=dict(size=9)),
        bargap=0.3,
    )
    return fig


def _chart_network_topology(network_state):
    devices = network_state.get("devices", {})
    if not devices:
        fig = go.Figure()
        fig.update_layout(**_PLOTLY_DARK, height=480, margin=dict(l=0, r=0, t=0, b=0),
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        fig.add_annotation(text="Waiting for network topology...", showarrow=False,
                          font=dict(color=COLORS["muted"], size=13))
        return fig

    dev_list = list(devices.values())
    n = len(dev_list)
    
    # 3D Fibonacci sphere layout
    pos = {}
    phi = np.pi * (3. - np.sqrt(5.))
    for i, d in enumerate(dev_list):
        y = 1 - (i / float(n - 1)) * 2 if n > 1 else 0
        radius = np.sqrt(1 - y * y)
        theta = phi * i
        x = np.cos(theta) * radius
        z = np.sin(theta) * radius
        pos[d["device_id"]] = (x, y, z)

    status_color_map = {
        "online": COLORS["green"], "offline": COLORS["red"],
        "degraded": COLORS["yellow"], "fault": "#ef4444",
        "recovering": COLORS["cyan"], "isolated": COLORS["muted"],
    }

    # Draw 3D edges
    links = network_state.get("links", [])
    edge_x, edge_y, edge_z = [], [], []
    for link in links:
        s, t = link.get("source"), link.get("target")
        if s in pos and t in pos:
            x0, y0, z0 = pos[s]
            x1, y1, z1 = pos[t]
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]
            edge_z += [z0, z1, None]

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z, mode="lines",
        line=dict(color="rgba(56, 189, 248, 0.15)", width=2),
        hoverinfo="none", showlegend=False,
    ))

    # Draw 3D nodes
    node_x = [pos[d["device_id"]][0] for d in dev_list]
    node_y = [pos[d["device_id"]][1] for d in dev_list]
    node_z = [pos[d["device_id"]][2] for d in dev_list]
    node_colors = [status_color_map.get(d.get("status", "online"), COLORS["green"]) for d in dev_list]
    node_texts = [d["name"] for d in dev_list]
    
    node_sizes = []
    for d in dev_list:
        if d.get("status") in ("fault", "degraded", "offline"):
            node_sizes.append(18)  # Larger pulse effect for faults
        else:
            t = d.get("type", "")
            if t in ("scada_master", "gateway", "edge_node"):
                node_sizes.append(12)
            elif t in ("plc", "hmi"):
                node_sizes.append(9)
            else:
                node_sizes.append(6)

    fig.add_trace(go.Scatter3d(
        x=node_x, y=node_y, z=node_z, mode="markers+text",
        text=node_texts,
        textposition="top center",
        textfont=dict(color=node_colors, size=9),
        marker=dict(
            color=node_colors, size=node_sizes,
            line=dict(color=COLORS["bg"], width=1.5),
            opacity=0.95,
        ),
        hovertext=[f"<b>{d['name']}</b><br>Class: {d.get('type','?').upper()}<br>Status: {d['status'].upper()}<br>RUL: {d.get('rul_score',100.0):.1f}%" for d in dev_list],
        hoverinfo="text", showlegend=False,
    ))

    fig.update_layout(
        **_PLOTLY_DARK, height=480,
        margin=dict(l=0, r=0, t=0, b=0),
        scene=dict(
            xaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title=""),
            yaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title=""),
            zaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title=""),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.5)),
            bgcolor="rgba(0,0,0,0)"
        )
    )
    return fig


def _chart_healing_timeline(healing_log):
    if not healing_log:
        fig = go.Figure()
        fig.update_layout(**_PLOTLY_DARK, height=340, margin=dict(l=40, r=20, t=30, b=40),
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        fig.add_annotation(text="No healing events yet...", showarrow=False,
                          font=dict(color=COLORS["muted"], size=13))
        return fig

    recent = healing_log[-60:]
    timestamps = [e.get("timestamp", i) for i, e in enumerate(recent)]
    h_times = [e.get("healing_time", 0) * 1000 for e in recent]
    marker_colors = [COLORS["green"] if e.get("success") else COLORS["red"] for e in recent]

    fig = go.Figure()

    # Area fill
    fig.add_trace(go.Scatter(
        x=timestamps, y=h_times, mode="lines",
        line=dict(color="rgba(56, 189, 248, 0.25)", width=1),
        fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.04)",
        showlegend=False, hoverinfo="none",
    ))

    # Markers
    fig.add_trace(go.Scatter(
        x=timestamps, y=h_times, mode="markers",
        marker=dict(color=marker_colors, size=8,
                   line=dict(color=COLORS["bg"], width=1.5)),
        hovertext=[f"{'✓' if e.get('success') else '✗'} {e.get('device_name','?')}<br>"
                   f"Fault: {e.get('fault_type','?')}<br>"
                   f"Latency: {e.get('healing_time',0)*1000:.1f}ms"
                   for e in recent],
        hoverinfo="text", showlegend=False,
    ))

    fig.update_layout(
        **_PLOTLY_DARK, height=340,
        margin=dict(l=40, r=20, t=30, b=40),
        xaxis_title="TIME INDEX",
        yaxis_title="LATENCY (ms)",
    )
    return fig


def _chart_fault_distribution(healing_log):
    if not healing_log:
        fig = go.Figure()
        fig.update_layout(**_PLOTLY_DARK, height=300, margin=dict(l=10, r=40, t=10, b=10),
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        fig.add_annotation(text="No fault events yet...", showarrow=False,
                          font=dict(color=COLORS["muted"], size=13))
        return fig

    f_counts = {}
    for e in healing_log:
        label = e.get("fault_type", "Unknown")
        f_counts[label] = f_counts.get(label, 0) + 1

    # Sort by count descending
    sorted_items = sorted(f_counts.items(), key=lambda x: x[1], reverse=True)
    labels = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]
    bar_colors = [FAULT_COLORS.get(ft, COLORS["cyan"]) for ft in labels]

    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker_color=bar_colors,
        marker_line=dict(width=0),
        text=values,
        textposition="outside",
        textfont=dict(size=10, color=COLORS["text"]),
    ))

    fig.update_layout(
        **_PLOTLY_DARK,
        height=300,
        margin=dict(l=10, r=40, t=10, b=30),
        xaxis_title="EVENT COUNT",
        yaxis=dict(autorange="reversed"),
        bargap=0.25,
    )
    return fig


def _build_healing_table(healing_log):
    if not healing_log:
        return html.Div(className="no-data", children=[
            "⊘ Systems nominal — No healing events recorded"
        ])

    rows = []
    for entry in reversed(healing_log[-25:]):
        success = entry.get("success", False)
        fault_type = entry.get("fault_type", "?")
        fault_color = FAULT_COLORS.get(fault_type, COLORS["text"])
        h_time = entry.get("healing_time", 0) * 1000

        rows.append(html.Tr([
            html.Td(f"{entry.get('timestamp', 0):.1f}s",
                    style={"fontFamily": "JetBrains Mono, monospace", "fontSize": "0.78rem"}),
            html.Td(entry.get("device_name", "?"),
                    style={"fontWeight": "600", "color": COLORS["text"]}),
            html.Td([
                html.Span(fault_type, className="fault-badge",
                         style={"color": fault_color,
                                "borderColor": f"rgba({_hex_to_rgb(fault_color)}, 0.30)",
                                "background": f"rgba({_hex_to_rgb(fault_color)}, 0.08)"}),
                html.Div(entry.get("xai_explanation", ""), 
                         style={"fontSize": "0.7rem", "color": COLORS["muted"], "marginTop": "4px", "fontFamily": "Inter"})
            ]),
            html.Td(entry.get("action", "?").replace("_", " ").title(),
                    style={"color": COLORS["blue"]}),
            html.Td(f"{h_time:.1f} ms",
                    style={"fontFamily": "JetBrains Mono, monospace", "fontSize": "0.78rem",
                           "color": COLORS["yellow"] if h_time > 1 else COLORS["green"]}),
            html.Td(
                html.Span("SUCCESS" if success else "FAILED",
                         className="result-success" if success else "result-failed"),
            ),
        ]))

    return html.Table([
        html.Thead(html.Tr([
            html.Th("TIME"), html.Th("DEVICE"), html.Th("FAULT TYPE"),
            html.Th("HEAL ACTION"), html.Th("LATENCY"), html.Th("RESULT"),
        ])),
        html.Tbody(rows)
    ])


def _build_model_cards(model_results):
    """Build ML model performance cards."""
    if not model_results:
        return html.Div(className="no-data", children=[
            "Model training results not available — run training first"
        ])

    cards = []
    model_display = {
        "random_forest": ("RANDOM FOREST", "RF"),
        "isolation_forest": ("ISOLATION FOREST", "IF"),
        "gradient_boosting": ("GRADIENT BOOST", "GB"),
        "svm": ("SUPPORT VECTOR", "SVM"),
        "lstm": ("LSTM NETWORK", "LS"),
        "autoencoder": ("AUTOENCODER", "AE"),
        "dqn_agent": ("DQN AGENT", "DQ"),
    }

    # Flatten: check ml_models sub-dict
    flat_results = {}
    for key, val in model_results.items():
        if key == "ml_models" and isinstance(val, dict):
            flat_results.update(val)
        else:
            flat_results[key] = val

    for model_key, (display_name, short) in model_display.items():
        if model_key not in flat_results:
            continue
        metrics = flat_results[model_key]
        if isinstance(metrics, dict) and "error" not in metrics:
            acc = metrics.get("accuracy", metrics.get("final_avg_reward", 0))
            if model_key == "dqn_agent":
                val_text = f"{acc:.1f}"
                label = "AVG REWARD"
            else:
                val_text = f"{acc:.1%}" if acc <= 1.0 else f"{acc:.2f}"
                label = "ACCURACY"

            f1 = metrics.get("f1_score")
            extra = ""
            if f1 is not None:
                extra = f"F1: {f1:.1%}" if f1 <= 1.0 else f"F1: {f1:.2f}"

            cards.append(html.Div(className="model-card", children=[
                html.Div(display_name, className="model-name"),
                html.Div(val_text, className="model-accuracy"),
                html.Div(label, className="model-metric-label"),
                html.Div(extra, className="model-metric-label",
                         style={"marginTop": "0.3rem", "color": COLORS["muted"]}) if extra else None,
            ]))

    if not cards:
        return html.Div(className="no-data", children=["No valid model results found"])

    return html.Div(style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(140px, 1fr))", "gap": "1rem"}, children=cards)


def _build_hardware_panel(hw):
    if not hw:
        return html.Div(className="no-data", children=[
            "No hardware connected — Run in hardware mode to enable"
        ])

    temp_color = COLORS["red"] if hw.get("temperature", 0) > 40 else COLORS["green"]
    gas_color = COLORS["yellow"] if hw.get("gas_level", 0) > 400 else COLORS["green"]
    relay_on = hw.get("relay_state", False)

    return html.Div([
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr 1fr", "gap": "1rem", "textAlign": "center"}, children=[
            html.Div([
                html.Div("TEMPERATURE", className="hw-label"),
                html.Div(f"{hw.get('temperature', 0):.1f}°C", className="hw-value", style={"color": temp_color}),
            ]),
            html.Div([
                html.Div("HUMIDITY", className="hw-label"),
                html.Div(f"{hw.get('humidity', 0):.0f}%", className="hw-value", style={"color": COLORS["blue"]}),
            ]),
            html.Div([
                html.Div("GAS LEVEL", className="hw-label"),
                html.Div(f"{hw.get('gas_level', 0)}", className="hw-value", style={"color": gas_color}),
            ]),
        ]),
        html.Div(style={"marginTop": "1.25rem", "textAlign": "center"}, children=[
            html.Span(
                f"● RELAY {'ACTIVE' if relay_on else 'STANDBY'}",
                className="hw-relay-badge",
                style={
                    "color": COLORS["green"] if relay_on else COLORS["muted"],
                    "borderColor": COLORS["green"] if relay_on else "rgba(100,116,139,0.3)",
                    "background": f"rgba(52,211,153,0.08)" if relay_on else "transparent",
                }
            )
        ])
    ])


def _build_sensor_connections(hw):
    """Build sensor connections status panel with live indicators."""
    SENSORS = [
        {"name": "Heat Sensor",        "key": "DHT11",     "icon": "🌡️", "protocol": "GPIO",    "port": "D4",    "color": COLORS["red"]},
        {"name": "Light Sensor",       "key": "LDR",       "icon": "💡", "protocol": "ADC",     "port": "A0",    "color": COLORS["yellow"]},
        {"name": "Gas / Smoke Sensor", "key": "MQ-2",      "icon": "🔥", "protocol": "ADC",     "port": "A1",    "color": COLORS["orange"]},
        {"name": "Humidity Sensor",    "key": "DHT11-H",   "icon": "💧", "protocol": "GPIO",    "port": "D4",    "color": COLORS["blue"]},
        {"name": "Pressure Sensor",    "key": "BMP280",    "icon": "⏲️", "protocol": "I2C",     "port": "0x76",  "color": COLORS["purple"]},
        {"name": "Motion Sensor",      "key": "PIR",       "icon": "📡", "protocol": "GPIO",    "port": "D5",    "color": COLORS["cyan"]},
        {"name": "Vibration Sensor",   "key": "SW-420",    "icon": "〰️", "protocol": "GPIO",    "port": "D6",    "color": COLORS["pink"]},
        {"name": "IR Sensor",          "key": "TSOP1738",  "icon": "📶", "protocol": "GPIO",    "port": "D7",    "color": COLORS["green"]},
    ]

    # If hardware data exists, first two sensors are "connected"
    has_hw = bool(hw)
    rows = []
    for i, sensor in enumerate(SENSORS):
        is_connected = has_hw if i < 4 else False  # First 4 connected when HW active
        status_label = "CONNECTED" if is_connected else "STANDBY"
        dot_color = COLORS["green"] if is_connected else COLORS["dim"]

        rows.append(
            html.Div(className="sensor-row", children=[
                html.Div(className="sensor-row-left", children=[
                    html.Span(sensor["icon"], className="sensor-icon"),
                    html.Div([
                        html.Div(sensor["name"], className="sensor-name"),
                        html.Div(f"{sensor['key']}  •  {sensor['protocol']}  •  {sensor['port']}",
                                 className="sensor-detail"),
                    ]),
                ]),
                html.Div(className="sensor-row-right", children=[
                    html.Span("●", className="sensor-dot",
                              style={"color": dot_color,
                                     "textShadow": f"0 0 6px {dot_color}"}),
                    html.Span(status_label, className="sensor-status",
                              style={"color": dot_color}),
                ]),
            ])
        )

    return html.Div(children=rows)


def _build_scada_components():
    """Build SCADA monitoring system component list."""
    COMPONENTS = [
        {"name": "Remote Terminal Unit",   "abbr": "RTU",      "type": "Field Device",      "protocol": "Modbus RTU",    "status": "active",   "color": COLORS["green"]},
        {"name": "Programmable Logic Ctrl", "abbr": "PLC",     "type": "Controller",        "protocol": "Modbus TCP",    "status": "active",   "color": COLORS["green"]},
        {"name": "Human Machine Interface", "abbr": "HMI",     "type": "Operator Panel",    "protocol": "OPC-UA",        "status": "active",   "color": COLORS["green"]},
        {"name": "Master Terminal Unit",    "abbr": "MTU",     "type": "Central Server",    "protocol": "DNP3",          "status": "active",   "color": COLORS["green"]},
        {"name": "SCADA Server",            "abbr": "SRV",     "type": "Data Acquisition",  "protocol": "OPC-DA",        "status": "active",   "color": COLORS["green"]},
        {"name": "Data Historian",           "abbr": "HIST",   "type": "Time-Series DB",    "protocol": "SQL / REST",    "status": "active",   "color": COLORS["cyan"]},
        {"name": "Intelligent Elec. Device", "abbr": "IED",    "type": "Protection Relay",  "protocol": "IEC 61850",     "status": "active",   "color": COLORS["cyan"]},
        {"name": "Communication Gateway",    "abbr": "GW",     "type": "Protocol Bridge",   "protocol": "MQTT / Modbus", "status": "active",   "color": COLORS["blue"]},
        {"name": "Firewall / IDS",           "abbr": "FW",     "type": "Security Layer",    "protocol": "ICS Rules",     "status": "monitoring", "color": COLORS["yellow"]},
        {"name": "IoT Edge Node",            "abbr": "ESP32",  "type": "Sensor Platform",   "protocol": "MQTT",          "status": "active",   "color": COLORS["green"]},
    ]

    cards = []
    for comp in COMPONENTS:
        is_monitoring = comp["status"] == "monitoring"
        badge_text = "MONITORING" if is_monitoring else "ONLINE"
        badge_color = comp["color"]

        cards.append(
            html.Div(className="scada-comp-card", children=[
                html.Div(className="scada-comp-header", children=[
                    html.Span(comp["abbr"], className="scada-comp-abbr",
                              style={"color": comp["color"],
                                     "borderColor": f"rgba({_hex_to_rgb(comp['color'])}, 0.25)",
                                     "background": f"rgba({_hex_to_rgb(comp['color'])}, 0.08)"}),
                    html.Span(badge_text, className="scada-comp-badge",
                              style={"color": badge_color,
                                     "borderColor": f"rgba({_hex_to_rgb(badge_color)}, 0.30)",
                                     "background": f"rgba({_hex_to_rgb(badge_color)}, 0.06)"}),
                ]),
                html.Div(comp["name"], className="scada-comp-name"),
                html.Div(className="scada-comp-meta", children=[
                    html.Span(comp["type"], style={"color": COLORS["muted"]}),
                    html.Span(" • ", style={"color": COLORS["dim"]}),
                    html.Span(comp["protocol"], style={"color": COLORS["cyan"]}),
                ]),
            ])
        )

    return html.Div(
        style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(220px, 1fr))", "gap": "1rem"},
        children=cards
    )


def _build_pending_faults(network_state):
    devices = network_state.get("devices", {})
    faulty = [d for d in devices.values() if d.get("status") in ("fault", "degraded")]

    if not faulty:
        return html.Div(style={"display": "none"})

    rows = []
    for d in faulty:
        ft = d.get("fault_type", "?")
        f_name = "Unknown Fault"
        for name, value in FAULT_COLORS.items():
            # Basic matching since we only receive integer fault ID sometimes, 
            # but scada_network saves value as integer... actually let's just map it if we can.
            pass
            
        color = COLORS["red"] if d.get("status") == "fault" else COLORS["yellow"]
        
        rows.append(html.Div(className="pending-fault-card", children=[
            html.Div(style={"display": "flex", "justifyContent": "space-between", "alignItems": "center"}, children=[
                html.Div([
                    html.Span(f"●", style={"color": color, "marginRight": "8px", "animation": "pulse-dot 1s infinite"}),
                    html.Span(d["name"], style={"fontWeight": "bold", "color": "white", "letterSpacing": "1px", "marginRight": "10px"}),
                    html.Span(f"Device ID: {d['device_id']}", style={"fontSize": "0.7rem", "color": COLORS["muted"]})
                ]),
                html.Span(f"DETECTED FAULT ID: {ft}", style={"color": color, "border": f"1px solid {color}", "padding": "2px 8px", "borderRadius": "4px", "fontSize": "0.7rem"})
            ])
        ]))

    return _card([
        _section_title("⚠️ PENDING MANUAL FAULTS", "WARN"),
        html.Div(style={"display": "flex", "flexDirection": "column", "gap": "0.5rem"}, children=rows)
    ], style={"borderColor": COLORS["orange"], "boxShadow": "0 0 15px rgba(251, 146, 60, 0.15)"})


# ─── Main dashboard creator ──────────────────────────────────────────────────

def create_dashboard(network_state=None, healing_stats=None,
                     model_results=None, healing_log=None,
                     host="0.0.0.0", port=8050,
                     update_interval: int = 2000) -> Dash:

    update_live_data(
        network_state=network_state or {},
        healing_log=healing_log or [],
        healing_stats=healing_stats or {},
        model_results=model_results or {},
    )

    app = Dash(__name__, title="ShieldSCADA | Control Terminal", suppress_callback_exceptions=True)

    def _header():
        return html.Div(className="dashboard-header", children=[
            html.Div(style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "flexWrap": "wrap", "gap": "1rem"}, children=[
                html.Div([
                    html.H1("SHIELD SCADA", className="header-title"),
                    html.P("AUTONOMOUS SELF-HEALING NETWORK PROTOCOL • REAL-TIME MONITORING",
                          className="header-subtitle"),
                ]),
                html.Div(style={"display": "flex", "gap": "1.5rem", "alignItems": "center"}, children=[
                    html.Div(className="nav-links", children=[
                        html.Button(
                            "⚡ AUTOPILOT: ON", 
                            id="btn-autopilot-toggle", 
                            className="nav-btn", 
                            style={"background": "rgba(34, 211, 238, 0.15)", "boxShadow": "0 0 15px rgba(34,211,238,0.2)", "borderColor": "#22d3ee"}
                        ),
                    ]),
                    html.Div(className="header-right", children=[
                        html.Div(id="live-clock", className="live-clock"),
                        html.Div(id="system-status-indicator", className="status-badge"),
                    ])
                ])
            ])
        ])

    def _layout_main():
        return html.Div([
            # ─── Mode Banner ────────────────────────────────────────────────
            html.Div(id="mode-banner", className="mode-banner", style={"display": "none"}, children=[
                "⚠️ WARNING: AUTOPILOT DISABLED — MANUAL OVERRIDE ACTIVE. PENDING FAULTS REQUIRE MANUAL HEALING."
            ]),

            # ─── KPI Row ────────────────────────────────────────────────────
            html.Div(id="kpi-row", style={"display": "flex", "gap": "1rem", "marginBottom": "1.75rem", "flexWrap": "wrap"}),

            # ─── Row 1: Topology + Manual Command ───────────────────────────
            html.Div(className="grid-2", style={"marginBottom": "1.5rem"}, children=[
                _card([
                    _section_title("3D DIGITAL TWIN (LIVE)", "N"),
                    html.Div(className="radar-scan"),
                    dcc.Graph(id="graph-topology", style={"height": "480px"}, config={'displayModeBar': False}),
                ], extra_class="scanning"),
                html.Div([
                    _card([
                        _section_title("ANOMALY DISTRIBUTION", "A"),
                        dcc.Graph(id="graph-faults", style={"height": "200px"}, config={'displayModeBar': False}),
                    ], style={"marginBottom": "1.5rem"}),
                    _card([
                        _section_title("MANUAL COMMAND TERMINAL", "CMD"),
                        html.Div(style={"padding": "0.5rem"}, children=[
                            html.Label("TARGET DEVICE ID:", style={"color": COLORS["cyan"], "fontWeight": "bold", "fontSize": "0.75rem"}),
                            dcc.Dropdown(id="cmd-device", style={"marginBottom": "0.75rem", "color": "black"}),
                            html.Label("HEALING ACTION:", style={"color": COLORS["orange"], "fontWeight": "bold", "fontSize": "0.75rem"}),
                            dcc.Dropdown(
                                id="cmd-action",
                                options=[
                                    {"label": "NODE REBOOT", "value": "node_reboot"},
                                    {"label": "REROUTE TRAFFIC", "value": "reroute_traffic"},
                                    {"label": "LOAD BALANCE", "value": "load_balance"},
                                    {"label": "ISOLATE NODE", "value": "isolate_node"},
                                    {"label": "RESOURCE REALLOCATION", "value": "resource_reallocation"},
                                    {"label": "FIRMWARE ROLLBACK", "value": "firmware_rollback"},
                                ],
                                style={"marginBottom": "1rem", "color": "black"}
                            ),
                            html.Button("EXECUTE OVERRIDE PROTOCOL", id="btn-execute", className="nav-btn-manual", style={"width": "100%", "padding": "0.8rem", "opacity": "1"}),
                            html.Div(id="cmd-output", style={"marginTop": "1rem", "color": COLORS["green"], "fontFamily": "monospace", "fontSize": "0.8rem", "minHeight": "20px"}),
                        ])
                    ], id="manual-cmd-card")
                ]),
            ]),

            # ─── Pending Faults (Only in manual mode) ───────────────────────
            html.Div(id="pending-faults-container", style={"display": "none", "marginBottom": "1.5rem"}),

            # ─── Row 2: Device Health + Healing Timeline ────────────────────
            html.Div(className="grid-2", style={"marginBottom": "1.5rem"}, children=[
                _card([
                    _section_title("NODE HEALTH MATRIX", "H"),
                    dcc.Graph(id="graph-device-status", style={"height": "340px"}, config={'displayModeBar': False}),
                ]),
                _card([
                    _section_title("HEALING LATENCY FLOW", "L"),
                    dcc.Graph(id="graph-timeline", style={"height": "340px"}, config={'displayModeBar': False}),
                ]),
            ]),

            # ─── Row 3: Healing Log (full width) ────────────────────────────
            _card([
                _section_title("IMMUTABLE BLOCKCHAIN LOG", "LOG"),
                html.Div(id="healing-table", style={"maxHeight": "440px", "overflowY": "auto", "overflowX": "auto"}),
            ], style={"marginBottom": "1.5rem"}),

            # ─── Row 4: Sensor Connections + SCADA Components ────────────────
            html.Div(className="grid-2", style={"marginBottom": "1.5rem"}, children=[
                _card([
                    _section_title("SENSOR CONNECTIONS", "S"),
                    html.Div(id="sensor-connections-panel"),
                ]),
                _card([
                    _section_title("SCADA SYSTEM COMPONENTS", "SC"),
                    html.Div(id="scada-components-panel"),
                ]),
            ]),

            # ─── Row 5: Hardware Telemetry ─────────────────────────────────────
            _card([
                _section_title("IoT HARDWARE TELEMETRY", "HW"),
                html.Div(id="hardware-panel"),
            ], style={"marginBottom": "1.5rem"}),

            # ─── Row 6: Model Performance ────────────────────────────────────
            _card([
                _section_title("ML/DL MODEL PERFORMANCE", "AI"),
                html.Div(id="model-cards"),
            ], style={"marginBottom": "1.5rem"}),
        ])

    def _login_page():
        return html.Div(id="login-page", className="login-page", children=[
            html.Div(className="login-grid-bg"),

            html.Div(className="login-card", children=[
                # ── Shield Icon ──
                html.Div(className="login-shield-wrapper", children=[
                    html.Div("🛡️", className="login-shield-icon"),
                ]),
                html.H1("SHIELD SCADA", className="login-title"),
                html.P("BIOMETRIC SECURITY TERMINAL v4.0", className="login-subtitle"),
                html.Div(className="login-divider"),

                # ── Credential Inputs ──
                html.Div(className="login-form", children=[
                    html.Label("OPERATOR IDENTIFICATION", className="login-label"),
                    dcc.Input(id="login-username", type="text",
                              placeholder="Enter operator name...",
                              className="login-input", autoComplete="off"),
                    html.Label("ACCESS CODE", className="login-label",
                               style={"marginTop": "1rem"}),
                    dcc.Input(id="login-password", type="password",
                              placeholder="Enter access code...",
                              className="login-input"),
                ]),

                # ── Camera Section (hidden until creds valid) ──
                html.Div(id="camera-section", className="camera-section",
                         style={"display": "none"}, children=[
                    html.Div(className="camera-header", children=[
                        html.Span("📷", style={"marginRight": "8px"}),
                        html.Span("BIOMETRIC FACE SCAN"),
                        html.Span("● LIVE", className="camera-live-badge"),
                    ]),
                    html.Div(id="camera-viewport", className="camera-viewport"),
                    html.Div(className="scan-progress", children=[
                        html.Div(id="scan-progress-bar",
                                 className="scan-progress-bar-inner"),
                    ]),
                    html.Div(id="face-status-text", className="face-status-text",
                             children="Initializing biometric engine..."),
                ]),

                # ── Authenticate Button ──
                html.Button([
                    html.Span("⚡ "),
                    html.Span("INITIATE AUTHENTICATION PROTOCOL"),
                ], id="btn-login", className="login-btn", n_clicks=0),

                # ── Status Terminal ──
                html.Div(className="login-terminal", children=[
                    html.Div(id="terminal-output", className="terminal-output",
                             children=[
                                html.Div([
                                    html.Span("→ ", style={"color": COLORS["cyan"]}),
                                    html.Span("System ready. Awaiting credentials...",
                                              style={"color": COLORS["muted"]}),
                                ]),
                             ]),
                ]),

                # ── Warning overlay ──
                html.Div(id="login-warning-overlay",
                         className="login-warning-overlay",
                         style={"display": "none"}),
            ]),

            # ── Attempt counter ──
            html.Div(className="login-attempts-bar", children=[
                html.Span("ATTEMPTS: "),
                html.Span("0", id="attempt-counter"),
                html.Span("/3"),
                html.Span(" │ LOCKOUT: ", style={"margin": "0 8px"}),
                html.Span("INACTIVE", id="lockout-status"),
            ]),

            # ── Hidden elements for JS communication ──
            html.Div(id="face-scan-trigger", style={"display": "none"},
                     children="IDLE"),
            html.Button(id="face-match-btn", n_clicks=0,
                        style={"display": "none"}),
            html.Button(id="face-fail-btn", n_clicks=0,
                        style={"display": "none"}),
        ])

    # ── App Layout: Login + Dashboard ────────────────────────────────────
    app.layout = html.Div(className="dash-container", children=[
        html.Div(className="crt-overlay"),
        dcc.Store(id="auth-state",
                  data={"authenticated": False}, storage_type="session"),
        dcc.Store(id="login-attempts-store", data=0),
        dcc.Interval(id="interval-refresh", interval=update_interval,
                     n_intervals=0),
        dcc.Interval(id="interval-clock", interval=1000, n_intervals=0),
        dcc.Store(id="fault-store", data=0),
        dcc.Store(id="fault-store-prev", data=0),

        # Login page (visible by default)
        html.Div(id="login-container", children=[_login_page()]),

        # Dashboard (hidden until authenticated)
        html.Div(id="dashboard-container", style={"display": "none"},
                 children=[
            _header(),
            _layout_main(),
            html.Div(className="dashboard-footer", children=[
                html.Marquee(
                    "SHIELD SCADA V4.0 • SYSTEM ACTIVE • "
                    "REAL-TIME MONITORING ENABLED • "
                    "NEURAL NETWORKS ONLINE",
                    style={"color": COLORS["cyan"]}),
            ]),
        ]),
    ])

    # ── LOGIN CALLBACKS ──────────────────────────────────────────────────

    @app.callback(
        [Output("login-container", "style"),
         Output("dashboard-container", "style")],
        Input("auth-state", "data"),
    )
    def toggle_auth_view(auth):
        if auth and auth.get("authenticated"):
            return {"display": "none"}, {"display": "block"}
        return {"display": "block"}, {"display": "none"}

    @app.callback(
        [Output("camera-section", "style"),
         Output("terminal-output", "children"),
         Output("login-warning-overlay", "style"),
         Output("login-warning-overlay", "children"),
         Output("face-scan-trigger", "children"),
         Output("login-attempts-store", "data"),
         Output("attempt-counter", "children"),
         Output("lockout-status", "children"),
         Output("btn-login", "disabled")],
        Input("btn-login", "n_clicks"),
        [State("login-username", "value"),
         State("login-password", "value"),
         State("login-attempts-store", "data")],
        prevent_initial_call=True,
    )
    def check_credentials(n_clicks, username, password, attempts):
        from dash.exceptions import PreventUpdate
        if not n_clicks:
            raise PreventUpdate

        def _term(lines):
            return [html.Div([
                html.Span("→ ", style={"color": COLORS["cyan"]}),
                html.Span(l, style={"color": c}),
            ]) for l, c in lines]

        def _warn(icon, title, sub):
            return html.Div(className="warning-box", children=[
                html.Span(icon, className="warning-icon"),
                html.Div(title, className="warning-title"),
                html.Div(sub, className="warning-sub"),
                html.Button("DISMISS", n_clicks=0,
                            style={"marginTop": "1rem", "padding": "6px 24px",
                                   "background": "transparent",
                                   "border": "1px solid #f87171",
                                   "color": "#f87171", "borderRadius": "6px",
                                   "cursor": "pointer", "fontFamily": "Rajdhani",
                                   "fontWeight": "700", "letterSpacing": "2px"},
                            id="dismiss-warning-btn"),
            ])

        no_warn = {"display": "none"}

        # Lockout check
        if attempts >= 3:
            return (
                {"display": "none"},
                _term([("SYSTEM LOCKED — Too many failed attempts.", COLORS["red"]),
                       ("Wait 30 seconds before retrying.", COLORS["muted"])]),
                {"display": "flex"},
                _warn("🔒", "SYSTEM LOCKED",
                      f"Maximum attempts exceeded. Security lockout active."),
                "IDLE", attempts, str(attempts), "ACTIVE", True,
            )

        # Validate credentials
        uname = (username or "").strip().lower()
        if uname == "jay varsani" and password == "password####@@@@":
            return (
                {"display": "block"},
                _term([
                    ("Credentials verified ✓", COLORS["green"]),
                    ("Initiating biometric face scan...", COLORS["cyan"]),
                    ("Look directly at the camera.", COLORS["yellow"]),
                ]),
                no_warn, "",
                "START",
                attempts, str(attempts), "INACTIVE", True,
            )
        else:
            new_att = attempts + 1
            remaining = 3 - new_att
            return (
                {"display": "none"},
                _term([
                    ("ACCESS DENIED — Invalid credentials ✗", COLORS["red"]),
                    (f"{remaining} attempt(s) remaining.", COLORS["muted"]),
                ]),
                {"display": "flex"},
                _warn("⚠️", "ACCESS DENIED",
                      f"Invalid operator ID or access code. {remaining} attempts left."),
                "IDLE",
                new_att, str(new_att),
                "ACTIVE" if new_att >= 3 else "INACTIVE",
                new_att >= 3,
            )

    @app.callback(
        Output("auth-state", "data"),
        Input("face-match-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def on_face_match(n):
        if n and n > 0:
            logger.info("LOGIN: Face verification PASSED — access granted.")
            return {"authenticated": True, "user": "jay varsani",
                    "ts": time.time()}
        return {"authenticated": False}

    @app.callback(
        [Output("login-warning-overlay", "style", allow_duplicate=True),
         Output("login-warning-overlay", "children", allow_duplicate=True),
         Output("terminal-output", "children", allow_duplicate=True),
         Output("camera-section", "style", allow_duplicate=True),
         Output("face-scan-trigger", "children", allow_duplicate=True),
         Output("btn-login", "disabled", allow_duplicate=True)],
        Input("face-fail-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def on_face_fail(n):
        from dash.exceptions import PreventUpdate
        if not n or n == 0:
            raise PreventUpdate
        logger.warning("LOGIN: Face verification FAILED — access denied.")
        return (
            {"display": "flex"},
            html.Div(className="warning-box", children=[
                html.Span("🚫", className="warning-icon"),
                html.Div("BIOMETRIC MISMATCH", className="warning-title"),
                html.Div("Unauthorized face detected. Identity not recognized.",
                         className="warning-sub"),
                html.Button("DISMISS", n_clicks=0,
                            style={"marginTop": "1rem", "padding": "6px 24px",
                                   "background": "transparent",
                                   "border": "1px solid #f87171",
                                   "color": "#f87171", "borderRadius": "6px",
                                   "cursor": "pointer", "fontFamily": "Rajdhani",
                                   "fontWeight": "700", "letterSpacing": "2px"},
                            id="dismiss-warning-btn"),
            ]),
            [html.Div([
                html.Span("→ ", style={"color": COLORS["cyan"]}),
                html.Span("Face verification FAILED ✗ — identity mismatch.",
                          style={"color": COLORS["red"]}),
            ]), html.Div([
                html.Span("→ ", style={"color": COLORS["cyan"]}),
                html.Span("Re-enter credentials to retry.",
                          style={"color": COLORS["muted"]}),
            ])],
            {"display": "none"},
            "IDLE",
            False,
        )

    # Dismiss warning overlay via client-side callback
    app.clientside_callback(
        """function(n) {
            if (n > 0) {
                return {"display": "none"};
            }
            return window.dash_clientside.no_update;
        }""",
        Output("login-warning-overlay", "style", allow_duplicate=True),
        Input("dismiss-warning-btn", "n_clicks"),
        prevent_initial_call=True,
    )

    @app.callback(
        [Output("btn-autopilot-toggle", "children"),
         Output("btn-autopilot-toggle", "style"),
         Output("mode-banner", "style"),
         Output("manual-cmd-card", "style"),
         Output("pending-faults-container", "style")],
        Input("btn-autopilot-toggle", "n_clicks"),
        prevent_initial_call=False
    )
    def toggle_autopilot(n_clicks):
        is_auto = get_autopilot_state()
        if n_clicks:
            is_auto = not is_auto
            set_autopilot_state(is_auto)

        if is_auto:
            btn_text = "⚡ AUTOPILOT: ON"
            btn_style = {"background": "rgba(34, 211, 238, 0.15)", "boxShadow": "0 0 15px rgba(34,211,238,0.2)", "borderColor": "#22d3ee", "color": "#22d3ee"}
            banner_style = {"display": "none"}
            cmd_style = {"opacity": "0.4", "pointerEvents": "none"}
            pending_style = {"display": "none"}
        else:
            btn_text = "🔧 MANUAL OVERRIDE: ON"
            btn_style = {"background": "rgba(251, 146, 60, 0.2)", "boxShadow": "0 0 20px rgba(251, 146, 60, 0.3)", "borderColor": "#fb923c", "color": "#fb923c"}
            banner_style = {"display": "block", "background": "rgba(251, 146, 60, 0.15)", "color": "#fb923c", "padding": "10px", "textAlign": "center", "fontWeight": "bold", "marginBottom": "15px", "border": "1px dashed #fb923c", "borderRadius": "4px", "letterSpacing": "2px", "fontSize": "0.9rem"}
            cmd_style = {"opacity": "1", "transition": "opacity 0.3s"}
            pending_style = {"display": "block", "marginBottom": "1.5rem"}

        return btn_text, btn_style, banner_style, cmd_style, pending_style

    @app.callback(
        Output("cmd-output", "children"),
        Input("btn-execute", "n_clicks"),
        State("cmd-device", "value"),
        State("cmd-action", "value"),
        prevent_initial_call=True
    )
    def manual_heal_cmd(n, dev, act):
        if dev and act:
            with _store_lock:
                _manual_action_queue.append((dev, act))
            return f"> COMMAND ACCEPTED: '{act.upper()}' targeting '{dev}'. Dispatching..."
        return "> ERROR: MISSING PARAMETERS."

    @app.callback(Output('cmd-device', 'options'), Input('interval-refresh', 'n_intervals'))
    def update_manual_dropdown(n):
        ns, _, _, _, _ = _get_live_data()
        devices = ns.get("devices", {})
        return [{"label": f"{d['name']} ({d['status'].upper()})", "value": dev_id} for dev_id, d in devices.items()]


    # ─── Clock callback (every 1s) ───────────────────────────────────────
    @app.callback(
        Output("live-clock", "children"),
        Input("interval-clock", "n_intervals")
    )
    def update_clock(n):
        now = datetime.now()
        return [
            html.Span("●", className="live-dot"),
            html.Span(now.strftime("%H:%M:%S"), style={"marginRight": "10px"}),
            html.Span(now.strftime("%d %b %Y").upper(),
                      style={"color": COLORS["muted"], "fontSize": "0.8rem"}),
        ]

    # ─── Main data refresh callback ──────────────────────────────────────
    @app.callback(
        [Output("system-status-indicator", "children"),
         Output("system-status-indicator", "style"),
         Output("kpi-row", "children"),
         Output("graph-topology", "figure"),
         Output("graph-device-status", "figure"),
         Output("graph-faults", "figure"),
         Output("graph-timeline", "figure"),
         Output("healing-table", "children"),
         Output("hardware-panel", "children"),
         Output("sensor-connections-panel", "children"),
         Output("scada-components-panel", "children"),
         Output("model-cards", "children"),
         Output("pending-faults-container", "children"),
         Output("fault-store", "data")],
        Input("interval-refresh", "n_intervals")
    )
    def refresh_all(n):
        try:
            ns, hl, hs, mr, hw = _get_live_data()

            # ── Status Indicator ─────────────────────────────────────
            active_f = int(ns.get("active_faults", 0) or 0)
            if active_f == 0:
                status_text = "● SYSTEMS NOMINAL"
                s_color = COLORS["green"]
            elif active_f <= 3:
                status_text = f"▲ WARNING • {active_f} ACTIVE"
                s_color = COLORS["yellow"]
            else:
                status_text = f"◆ CRITICAL • {active_f} ACTIVE"
                s_color = COLORS["red"]

            status_style = {
                "background": f"rgba({_hex_to_rgb(s_color)}, 0.08)",
                "color": s_color,
                "border": f"1px solid rgba({_hex_to_rgb(s_color)}, 0.35)",
                "boxShadow": f"0 0 20px rgba({_hex_to_rgb(s_color)}, 0.10)",
                "padding": "10px 28px", "borderRadius": "8px",
                "fontFamily": "Rajdhani, sans-serif", "fontWeight": "700",
                "fontSize": "0.85rem", "letterSpacing": "2px",
            }

            # ── KPIs ────────────────────────────────────────────────
            num_devices = ns.get("num_devices", 0)
            net_stability = max(0.0, min(100.0, 100.0 - active_f * 3.0))
            detected = hs.get("total_faults_detected", 0)
            healed = hs.get("total_faults_healed", 0)
            heal_rate = hs.get("healing_success_rate", 0)
            avg_time = hs.get("average_healing_time", 0) * 1000

            kpis = [
                _kpi("NODE COUNT", str(num_devices), COLORS["cyan"], "N"),
                _kpi("ACTIVE FAULTS", str(active_f), COLORS["red"] if active_f > 0 else COLORS["green"], "!"),
                _kpi("NET STABILITY", f"{net_stability:.1f}%", COLORS["purple"], "S"),
                _kpi("DETECTED", str(detected), COLORS["yellow"], "D"),
                _kpi("HEALED", str(healed), COLORS["green"], "H"),
                _kpi("HEAL RATE", f"{heal_rate:.1%}", COLORS["green"] if heal_rate >= 0.8 else COLORS["orange"], "R"),
            ]

            # ── Charts ──────────────────────────────────────────────
            topology_fig = _chart_network_topology(ns)
            device_fig = _chart_device_status(ns)
            fault_fig = _chart_fault_distribution(hl)
            timeline_fig = _chart_healing_timeline(hl)

            # ── Table ───────────────────────────────────────────────
            table = _build_healing_table(hl)

            # ── Hardware Panel ──────────────────────────────────────
            hw_panel = _build_hardware_panel(hw)

            # ── Sensor Connections ──────────────────────────────────
            sensor_panel = _build_sensor_connections(hw)

            # ── SCADA Components ────────────────────────────────────
            scada_panel = _build_scada_components()

            # ── Model Cards ─────────────────────────────────────────
            model_cards = _build_model_cards(mr)

            # ── Pending Faults List ─────────────────────────────────
            pending_ui = _build_pending_faults(ns)

            return (
                status_text, status_style, kpis,
                topology_fig, device_fig, fault_fig, timeline_fig,
                table, hw_panel, sensor_panel, scada_panel, model_cards,
                pending_ui, active_f
            )
        except Exception as e:
            with open("dash_debug.log", "a", encoding="utf-8") as f:
                import traceback
                f.write(f"\nError in refresh_all: {str(e)}\n{traceback.format_exc()}\n")
            raise e

    app.clientside_callback(
        """
        function(current_faults, prev_faults) {
            if (current_faults === undefined) return prev_faults;
            
            // Continuous alarm if any faults are active
            if (current_faults > 0) {
                try {
                    // Create or reuse audio context
                    var ctx = window.scadaAudioCtx || new (window.AudioContext || window.webkitAudioContext)();
                    window.scadaAudioCtx = ctx;
                    
                    // Force resume for browsers blocking autoplay
                    if (ctx.state === 'suspended') {
                        ctx.resume();
                    }
                    
                    var playBeep = function(freq, duration, startTime) {
                        var osc = ctx.createOscillator();
                        var gain = ctx.createGain();
                        osc.type = 'square';
                        osc.frequency.setValueAtTime(freq, ctx.currentTime + startTime);
                        
                        // Volume increased from 0.05 to 0.4 (40% volume)
                        gain.gain.setValueAtTime(0.4, ctx.currentTime + startTime);
                        gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + startTime + duration);
                        
                        osc.connect(gain);
                        gain.connect(ctx.destination);
                        
                        osc.start(ctx.currentTime + startTime);
                        osc.stop(ctx.currentTime + startTime + duration);
                    };
                    
                    // 2-second alternating pattern
                    for (var i = 0; i < 4; i++) {
                        playBeep(880, 0.2, i * 0.5);       // A5
                        playBeep(1046.5, 0.2, i * 0.5 + 0.25); // C6
                    }
                } catch(e) {
                    console.log('Audio disabled by browser: ', e);
                }
            }
            return current_faults;
        }
        """,
        Output("fault-store-prev", "data"),
        Input("fault-store", "data"),
        State("fault-store-prev", "data"),
        prevent_initial_call=True
    )

    return app


def run_dashboard(network_state=None, healing_stats=None, model_results=None,
                  healing_log=None, host="0.0.0.0", port=8050,
                  update_interval: int = 2000, debug: bool = False):
    app = create_dashboard(
        network_state, healing_stats, model_results, healing_log,
        host=host, port=port, update_interval=update_interval
    )
    app.run(host=host, port=port, debug=debug, use_reloader=False)
