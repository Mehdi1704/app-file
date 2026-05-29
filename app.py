"""
app.py — TLI Insurance Tower Explorer
--------------------------------------
Interactive Shiny for Python app to modify per-line insurance tower parameters
and re-run the Monte Carlo simulation without reloading the Excel file.

Run with:
    cd TLI_insurance
    python -m shiny run app.py
"""

import os
import math
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime

from shiny import App, ui, reactive, render

os.chdir(os.path.dirname(os.path.abspath(__file__)))

from loaders.config_loader import load_config
from loaders.config_json_loader import load_config_from_json
from engine.simulation import run_all_lines, summarise, summarise_all
from surrogate import (
    get_param_labels, get_param_ranges, get_config_defaults, get_params_by_risk,
    get_controllable_objectives,
    compute_partial_dependence, optimize_tower, optimize_tower_tradeoff,
    run_full_analysis,
)
from paths import DATA_DIR, ASSUMPTIONS_FILE

# ---------------------------------------------------------------------------
# Load config once at startup — JSON if available, Excel fallback
# ---------------------------------------------------------------------------
if os.path.exists(os.path.join(DATA_DIR, "config.json")):
    print("Loading configuration from data/config.json ...")
    cfg = load_config_from_json(DATA_DIR)
else:
    print("data/config.json not found — falling back to Excel (run export_config.py to speed up startup).")
    cfg = load_config(ASSUMPTIONS_FILE)
print("Ready.")

# Default tower values (for pre-filling inputs)
T = cfg.tower

# Per-peril PDBI list loaded from config (used to generate per-peril inputs)
PDBI_PERILS = T["PDBI"].pdbi_perils  # list[PdbiPeril]

# Surrogate analysis: all param labels and groupings
PARAM_LABELS    = get_param_labels(cfg)       # {param_id: human label}
CONFIG_DEFAULTS = get_config_defaults(cfg)    # {param_id: config default value}
PARAMS_BY_RISK  = get_params_by_risk(cfg)     # {risk: [(param_id, label), ...]}

# Analysis quality presets: (n_samples, n_sim, est_seconds_label)
_ANALYSIS_PRESETS = {
    "fast":    (80,  300, "~1 min"),
    "medium":  (200, 500, "~3 min"),
    "precise": (400, 800, "~8 min"),
}

# Controllable objectives: tower parameters directly affect these
_CONTROLLABLE_OBJECTIVES = {
    "Total_deductible_mean":     "Retained (Deductible) — Mean",
    "Total_captive_paid_mean":   "Captive Paid — Mean",
    "Total_uninsured_mean":      "Uninsured — Mean",
    "TCOR_mean":                 "TCOR (interim) — Mean",  # Placeholder until full formula
}

# Importance heatmap: exclude non-controllable outputs
_HEATMAP_OUTPUTS = list(_CONTROLLABLE_OBJECTIVES.keys())
_HEATMAP_COL_LABELS = _CONTROLLABLE_OBJECTIVES

# Optimization target choices: only controllable outcomes
_OPT_TARGETS = _CONTROLLABLE_OBJECTIVES.copy()
_OPT_TARGETS["TCOR_mean"] = _OPT_TARGETS["TCOR_mean"].replace(" (interim)", " (interim placeholder)")

# PDP output choices: only controllable outcomes
_PDP_OUTPUT_CHOICES = _CONTROLLABLE_OBJECTIVES.copy()

LINES = ["EIL", "EPL", "Marine", "PDBI", "PPL", "Crime", "EB"]
COMPONENTS = [
    ("gross",         "Gross Loss"),
    ("deductible",    "Retained (Ded.)"),
    ("captive_paid",  "Ceded to Captive"),
    ("external_paid", "Ceded to External"),
    ("uninsured",     "Uninsured"),
]

METRIC_SPECS = [
    ("50th (€)", 50.0),
    ("75th (€)", 75.0),
    ("90th (€)", 90.0),
    ("95th (€)", 95.0),
    ("99th (€)", 99.0),
    ("99.5th (€)", 99.5),
    ("99.9th (€)", 99.9),
    ("Mean (€)", None),
]



# ---------------------------------------------------------------------------
# Helper: format a tower value for numeric_input (inf → large sentinel)
# ---------------------------------------------------------------------------
def _fmt(v: float, default_inf: float = 0.0) -> float:
    """Convert math.inf to default_inf (meaning 'not applicable / unlimited')."""
    return default_inf if math.isinf(v) else v


def _read(v: float, unlimited: float = math.inf) -> float:
    """Convert 0 input back to math.inf (unlimited)."""
    return unlimited if (v is None or v == 0.0) else float(v)


# ---------------------------------------------------------------------------
# Tower diagram helper
# ---------------------------------------------------------------------------
def _tower_diagram_html(layers: list[dict]) -> str:
    """
    Render a stacked tower diagram as HTML.

    layers: list of dicts with keys:
        label  – display name for the layer
        amount – float (EUR) or the string "Open" for the uncapped top
        color  – CSS hex color
    Layers should be ordered bottom to top (most retained first).
    Blocks are rendered top-to-bottom in HTML (reversed).
    """
    DIAGRAM_HEIGHT = 260  # total px
    MIN_BLOCK_PX = 30     # minimum visible height per layer

    def _log_val(amount):
        if isinstance(amount, str):      # "Open"
            return math.log10(100_000_000 + 1)
        if math.isinf(amount):
            return math.log10(100_000_000 + 1)
        return math.log10(float(amount) + 1)

    visible = [l for l in layers if isinstance(l["amount"], str)
               or math.isinf(l["amount"])
               or float(l["amount"]) > 0]
    if not visible:
        return "<p class='tower-empty'>No tower layers configured.</p>"

    log_vals = [_log_val(l["amount"]) for l in visible]
    total_log = sum(log_vals) or 1
    raw_h = [DIAGRAM_HEIGHT * lv / total_log for lv in log_vals]
    heights = [max(h, MIN_BLOCK_PX) for h in raw_h]
    scale = DIAGRAM_HEIGHT / sum(heights)
    heights = [h * scale for h in heights]

    blocks = []
    for layer, h in zip(reversed(visible), reversed(heights)):
        amt = layer["amount"]
        if isinstance(amt, str):
            amt_str = amt
        elif math.isinf(amt):
            amt_str = "∞"
        else:
            amt_str = f"€{amt:,.0f}"
        blocks.append(f"""
        <div class="tower-block" style="background:{layer['color']};height:{h:.0f}px;">
          <span class="tower-label">{layer['label']}</span>
          <span class="tower-value">{amt_str}</span>
        </div>""")

    inner = "".join(blocks)
    return f'<div class="tower-shell">{inner}</div>'


# ---------------------------------------------------------------------------
# UI helpers: numeric input with label
# ---------------------------------------------------------------------------
def _num(id_: str, label: str, value: float, disabled: bool = False) -> ui.Tag:
    inp = ui.input_numeric(id_, label, value=int(value), min=0, step=100_000)
    if disabled:
        # Wrap in a div with muted style so user sees it's not applicable
        return ui.div(
            inp,
            ui.tags.small("(no layer — set to 0 to disable)", class_="text-muted"),
            style="opacity: 0.45; pointer-events: none;",
        )
    return inp


def _tower_hint(label: str) -> ui.Tag:
    return ui.tags.p(label, class_="text-muted small mt-3 mb-1 fw-bold")


# ---------------------------------------------------------------------------
# Per-line input panels
# ---------------------------------------------------------------------------

def _eil_inputs():
    t = T["EIL"]
    return ui.div(
        ui.input_switch("eil_use_gross_sims", "Use gross sims (recommended — +0% vs ref)", value=True),
        ui.tags.small(
            "Loss curves deviate +23% from reference. Gross sims match exactly.",
            class_="text-muted d-block mb-2",
        ),
        _tower_hint("Per-claim tower"),
        _num("eil_ded",     "Deductible (€)",   _fmt(t.deductible)),
        _num("eil_ext_eel", "External EEL (€)", _fmt(t.external_eel)),
        _num("eil_ext_agg", "External AGG (€)", _fmt(t.external_agg)),
        ui.input_checkbox("eil_captive_override", "Override captive layer", value=False),
        ui.panel_conditional(
            "input.eil_captive_override",
            _num("eil_cap_eel", "Captive EEL (€)", _fmt(t.captive_eel)),
            _num("eil_cap_agg", "Captive AGG (€)", _fmt(t.captive_agg)),
        ),
        ui.tags.small("Set to 0 = unlimited", class_="text-muted"),
    )


def _epl_inputs():
    t = T["EPL"]
    return ui.div(
        _tower_hint("Annual aggregate tower (no captive)"),
        _num("epl_ded",         "Deductible (€)",         _fmt(t.deductible)),
        _num("epl_primary_eel", "Primary Layer cap (€)",   10_000_000),
        _num("epl_ext_eel",     "External EEL total (€)",  _fmt(t.external_eel)),
        ui.tags.small("Primary layer = 0 → Primary EEL. Excess = Primary EEL → External EEL.", class_="text-muted"),
    )


def _marine_inputs():
    t = T["Marine"]
    return ui.div(
        _tower_hint("Per-claim tower (captive-trailing: external is primary layer)"),
        _num("mar_ded",     "Deductible (€)",   _fmt(t.deductible)),
        _num("mar_ext_eel", "External EEL (€)", _fmt(t.external_eel)),
        ui.tags.small("External is the working/primary layer. Captive sits above.", class_="text-muted"),
        ui.input_checkbox("mar_captive_override", "Override captive layer", value=True),
        ui.panel_conditional(
            "input.mar_captive_override",
            _num("mar_cap_eel", "Captive EEL (€)", _fmt(t.captive_eel)),
            _num("mar_cap_agg", "Captive AGG (€)", _fmt(t.captive_agg)),
        ),
        ui.tags.small("Uncheck captive to use config default.", class_="text-muted"),
    )


def _pdbi_inputs():
    """Per-peril PDBI tower controls. Defaults pre-filled from config — baseline preserved."""
    items = []
    for i, p in enumerate(PDBI_PERILS):
        label = p.name
        items.append(_tower_hint(label))
        items.append(_num(f"pdbi_p{i}_ded",     "Deductible (€)",  _fmt(p.bu_deductible, default_inf=0.0)))
        items.append(_num(f"pdbi_p{i}_cap_eel", "Captive EEL (€)", _fmt(p.captive_eel)))
        items.append(_num(f"pdbi_p{i}_cap_agg", "Captive AGG (€)", _fmt(p.captive_agg)))
        items.append(_num(f"pdbi_p{i}_limit",   "Limit (€)",       _fmt(p.limit, default_inf=0.0)))
    items.append(
        ui.tags.small("Each peril controlled independently. 0 = unlimited (captive/external).",
                      class_="text-muted")
    )
    return ui.div(*items)


def _ppl_inputs():
    t = T["PPL"]
    sub = t.subsidiary_deductibles
    return ui.div(
        _tower_hint("Per-subsidiary deductibles"),
        _num("ppl_ded_tp", "Deductible — Tetra Pak (€)", sub.get("Tetra Pak", 750_000)),
        _num("ppl_ded_dl", "Deductible — De Laval (€)",  sub.get("De Laval",  1_000_000)),
        _num("ppl_ded_si", "Deductible — Sidel (€)",     sub.get("Sidel",     250_000)),
        _tower_hint("Shared captive / external layer"),
        _num("ppl_ext_eel", "External EEL (€)", _fmt(t.external_eel)),
        ui.input_checkbox("ppl_captive_override", "Override captive layer", value=True),
        ui.panel_conditional(
            "input.ppl_captive_override",
            _num("ppl_cap_eel", "Captive EEL (€)", _fmt(t.captive_eel)),
            _num("ppl_cap_agg", "Captive AGG (€)", _fmt(t.captive_agg)),
        ),
        ui.tags.small("Captive AGG overflow routes to external.", class_="text-muted"),
    )


def _crime_inputs():
    t = T["Crime"]
    return ui.div(
        _tower_hint("Per-claim tower"),
        _num("cri_ded",     "Deductible (€)",   _fmt(t.deductible)),
        _num("cri_ext_eel", "External EEL (€)", _fmt(t.external_eel)),
        ui.input_checkbox("cri_captive_override", "Override captive layer", value=True),
        ui.panel_conditional(
            "input.cri_captive_override",
            _num("cri_cap_eel", "Captive EEL (€)", _fmt(t.captive_eel)),
            _num("cri_cap_agg", "Captive AGG (€)", _fmt(t.captive_agg)),
        ),
        ui.tags.small("Captive AGG overflow routes to external.", class_="text-muted"),
    )


def _eb_inputs():
    return ui.div(
        ui.input_switch("eb_use_gross_sims", "Use gross sims (recommended — +0% vs ref)", value=True),
        ui.tags.small(
            "Loss curves deviate −9% from reference. Gross sims match exactly.",
            class_="text-muted d-block mb-2",
        ),
        ui.tags.p(
            "All EB losses are fully ceded to the captive (infinite EEL and AGG). "
            "There is no deductible and no external layer. No tower parameters to edit.",
            class_="text-muted",
        ),
    )


# ---------------------------------------------------------------------------
# Results table renderer (shared across tabs)
# ---------------------------------------------------------------------------
def _results_card(line: str) -> ui.Tag:
    return ui.card(
        ui.card_header(f"{line} — Results"),
        ui.output_ui(f"tbl_{line.lower()}"),
        ui.output_ui(f"epl_detail_{line.lower()}"),
    )


# ---------------------------------------------------------------------------
# UI definition
# ---------------------------------------------------------------------------
app_ui = ui.page_fluid(
    ui.tags.head(
        ui.tags.style("""
            :root {
                --bg: #f4f3ef;
                --bg-alt: #ebe7dd;
                --ink: #1d2a33;
                --muted: #5f6a71;
                --surface: #fcfbf8;
                --surface-2: #f6f2ea;
                --primary: #0f5d5e;
                --primary-deep: #0a4044;
                --accent: #cb7c2e;
                --positive: #2d7c4e;
                --danger: #ad3e2d;
                --line: #d8d2c5;
                --shadow-sm: 0 4px 12px rgba(26, 30, 38, 0.06);
                --shadow-md: 0 18px 38px rgba(15, 38, 42, 0.12);
                --radius-sm: 10px;
                --radius-md: 16px;
                --radius-lg: 24px;
            }

            body {
                font-family: "Segoe UI", "Gill Sans", "Trebuchet MS", sans-serif;
                background:
                    radial-gradient(circle at 12% 10%, rgba(15, 93, 94, 0.13), transparent 38%),
                    radial-gradient(circle at 90% 4%, rgba(203, 124, 46, 0.15), transparent 45%),
                    linear-gradient(180deg, var(--bg) 0%, var(--bg-alt) 100%);
                color: var(--ink);
            }

            .app-shell {
                max-width: 1280px;
                margin: 0 auto;
                padding: 1rem 1rem 2rem;
            }

            .hero {
                background: linear-gradient(140deg, #0f5d5e 0%, #144b61 55%, #6a8d97 100%);
                border-radius: var(--radius-lg);
                color: #f7f8f9;
                padding: 1.5rem 1.7rem;
                box-shadow: var(--shadow-md);
                margin-bottom: 1rem;
                position: relative;
                overflow: hidden;
            }

            .hero::after {
                content: "";
                position: absolute;
                right: -90px;
                bottom: -110px;
                width: 290px;
                height: 290px;
                border-radius: 50%;
                background: rgba(246, 242, 234, 0.17);
            }

            .hero-title {
                margin: 0;
                font-weight: 700;
                letter-spacing: 0.02em;
                font-size: clamp(1.5rem, 2vw, 2.05rem);
            }

            .hero-subtitle {
                margin: 0.55rem 0 0;
                max-width: 76ch;
                color: rgba(245, 247, 248, 0.92);
            }

            .settings-card {
                background: linear-gradient(170deg, #ffffff 0%, var(--surface-2) 100%);
                border: 1px solid var(--line);
                border-radius: var(--radius-md);
                box-shadow: var(--shadow-sm);
                margin-bottom: 1rem;
            }

            .sandbox-card {
                background: linear-gradient(170deg, #ffffff 0%, #f8f3e8 100%);
                border: 1px solid var(--line);
                border-radius: var(--radius-md);
                box-shadow: var(--shadow-sm);
                margin-bottom: 1rem;
            }

            .diagram-card {
                min-height: 100%;
            }

            .card {
                border: 1px solid var(--line);
                border-radius: var(--radius-md);
                background: var(--surface);
                box-shadow: var(--shadow-sm);
                margin-bottom: 1rem;
                overflow: hidden;
            }

            .card-header {
                background: linear-gradient(170deg, #ffffff 0%, var(--surface-2) 100%);
                border-bottom: 1px solid var(--line);
                color: var(--ink);
                font-weight: 700;
            }

            .btn-primary {
                background: linear-gradient(160deg, var(--primary) 0%, var(--primary-deep) 100%);
                border-color: var(--primary-deep);
                border-radius: 999px;
                font-weight: 700;
                letter-spacing: 0.01em;
                box-shadow: 0 12px 20px rgba(10, 64, 68, 0.26);
                transition: transform 0.18s ease, box-shadow 0.18s ease;
            }

            .btn-primary:hover,
            .btn-primary:focus {
                transform: translateY(-1px);
                box-shadow: 0 15px 22px rgba(10, 64, 68, 0.3);
                background: linear-gradient(160deg, var(--primary-deep) 0%, #092f30 100%);
                border-color: #092f30;
            }

            .run-status {
                margin-top: 0.65rem;
                padding: 0.55rem 0.7rem;
                border-radius: var(--radius-sm);
                font-size: 0.88rem;
                border: 1px solid var(--line);
            }

            .run-status-idle {
                background: #f0ece4;
                color: var(--muted);
            }

            .run-status-ok {
                background: #e7f4eb;
                color: var(--positive);
                border-color: rgba(45, 124, 78, 0.35);
            }

            .nav-tabs {
                border-bottom: 1px solid var(--line);
                gap: 0.35rem;
                flex-wrap: wrap;
            }

            .nav-tabs .nav-link {
                border: 0;
                color: var(--muted);
                font-weight: 600;
                border-radius: 10px 10px 0 0;
                transition: background 0.16s ease, color 0.16s ease;
            }

            .nav-tabs .nav-link:hover {
                background: #efe9df;
                color: var(--ink);
            }

            .nav-tabs .nav-link.active {
                background: #ffffff;
                color: var(--primary-deep);
                box-shadow: inset 0 -3px 0 var(--accent);
            }

            .form-control,
            .form-select {
                border-radius: 9px;
                border: 1px solid #cfc7b8;
                background: #fffefa;
            }

            .form-control:focus,
            .form-select:focus,
            .btn:focus,
            .nav-link:focus {
                box-shadow: 0 0 0 0.2rem rgba(15, 93, 94, 0.23) !important;
                border-color: var(--primary) !important;
            }

            .shiny-input-container {
                margin-bottom: 0.7rem;
            }

            .tower-shell {
                border: 1px solid var(--line);
                border-radius: 12px;
                overflow: hidden;
                margin-top: 0.8rem;
                background: #1f3139;
            }

            .tower-block {
                display: flex;
                align-items: center;
                justify-content: space-between;
                padding: 0 10px;
                border-bottom: 1px solid rgba(14, 22, 28, 0.25);
                transition: filter 0.16s ease;
            }

            .tower-block:hover {
                filter: brightness(1.07);
            }

            .tower-label {
                color: rgba(255, 255, 255, 0.95);
                font-weight: 700;
                font-size: 0.72rem;
                white-space: nowrap;
                letter-spacing: 0.01em;
            }

            .tower-value {
                color: rgba(255, 255, 255, 0.85);
                font-size: 0.68rem;
                white-space: nowrap;
            }

            .tower-empty {
                color: var(--muted);
                font-size: 0.86rem;
                margin-top: 0.6rem;
            }

            .table {
                margin-bottom: 0;
                font-size: 0.92rem;
            }

            .table td,
            .table th {
                text-align: right;
                border-color: #d7d0c3;
                vertical-align: middle;
            }

            .table td:first-child,
            .table th:first-child {
                text-align: left;
                font-weight: 600;
            }

            .table-striped tbody tr:nth-of-type(odd) {
                background: rgba(15, 93, 94, 0.05);
            }

            .compact-results {
                margin-top: 0.75rem;
                padding: 0.65rem;
                border: 1px solid var(--line);
                border-radius: 10px;
                background: #fbf8f1;
            }

            .compact-results .table {
                font-size: 0.82rem;
            }

            .compact-results .table td,
            .compact-results .table th {
                padding: 0.28rem 0.38rem;
                line-height: 1.2;
            }

            .compact-results .metric-highlight-mean td,
            .epl-breakdown .metric-highlight-mean td {
                background: rgba(122, 95, 152, 0.20) !important;
            }

            .compact-results .metric-highlight-p995 td,
            .epl-breakdown .metric-highlight-p995 td {
                background: rgba(224, 99, 168, 0.22) !important;
            }

            .epl-breakdown {
                margin-top: 0.75rem;
                padding: 0.65rem;
                border: 1px solid var(--line);
                border-radius: 10px;
                background: #fbf8f1;
            }

            .epl-breakdown .table {
                font-size: 0.82rem;
            }

            .epl-breakdown .table td,
            .epl-breakdown .table th {
                padding: 0.28rem 0.38rem;
                line-height: 1.2;
            }

            .epl-breakdown-title {
                margin-bottom: 0.4rem;
                font-size: 0.82rem;
                font-weight: 700;
                letter-spacing: 0.02em;
                color: #31424c;
                text-transform: uppercase;
            }

            .upload-status {
                margin-top: 0.4rem;
                color: var(--muted);
                font-size: 0.84rem;
            }

            .pie-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
                gap: 0.9rem;
            }

            .pie-card {
                border: 1px solid var(--line);
                border-radius: 12px;
                padding: 0.7rem;
                background: #fcfaf3;
            }

            .pie-title {
                margin: 0 0 0.55rem;
                font-size: 0.84rem;
                font-weight: 700;
                color: #31424c;
                text-transform: uppercase;
                letter-spacing: 0.02em;
            }

            .pie-chart {
                width: 176px;
                height: 176px;
                margin: 0 auto 0.65rem;
                display: block;
            }

            .pie-slice {
                transition: transform 0.16s ease, opacity 0.16s ease;
                transform-origin: 50% 50%;
            }

            .pie-slice:hover {
                opacity: 0.9;
                transform: scale(1.03);
                stroke: #f8f5ed;
                stroke-width: 1.8;
            }

            .pie-legend {
                margin: 0;
                padding: 0;
                list-style: none;
            }

            .pie-legend li {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 0.45rem;
                font-size: 0.82rem;
                margin-bottom: 0.25rem;
            }

            .legend-key {
                display: inline-block;
                width: 10px;
                height: 10px;
                border-radius: 2px;
                margin-right: 0.35rem;
            }

            @media (max-width: 992px) {
                .app-shell {
                    padding: 0.7rem;
                }

                .hero {
                    padding: 1.15rem;
                }
            }

            @media (max-width: 768px) {
                .hero-title {
                    font-size: 1.35rem;
                }

                .hero-subtitle {
                    font-size: 0.92rem;
                }
            }
        """)
    ),
    ui.div(
        ui.h2("TLI Insurance Tower Explorer", class_="hero-title"),
        ui.tags.p(
            "Edit tower parameters by line of business, then run Monte Carlo scenarios "
            "to compare retained, captive, and external outcomes.",
            class_="hero-subtitle",
        ),
        class_="hero",
    ),

    # ── Top controls ────────────────────────────────────────────────────────
    ui.layout_columns(
        ui.card(
            ui.card_header("Simulation settings"),
            ui.input_slider(
                "n_sim", "Number of simulations",
                min=50_000, max=500_000, value=100_000, step=10_000,
            ),
            ui.input_action_button(
                "run_btn", "▶ Run Simulation",
                class_="btn-primary w-100 mt-2",
            ),
            ui.output_ui("run_status"),
            class_="settings-card",
        ),
        ui.card(
            ui.card_header("Sandbox / Test Inputs"),
            ui.input_file("loss_curve_file", "Import new loss curve (CSV)", accept=[".csv"]),
            ui.output_ui("uploaded_curve_info"),
            ui.tags.p("Gross result history (last 10 simulations)", class_="small text-muted mt-2 mb-1 fw-bold"),
            ui.output_data_frame("tbl_recent_runs"),
            class_="sandbox-card",
        ),
        col_widths=[4, 8],
    ),

    # ── Tabs per line ────────────────────────────────────────────────────────
    ui.navset_tab(
        ui.nav_panel(
            "EIL",
            ui.layout_columns(
                ui.card(ui.card_header("Tower Inputs"), _eil_inputs()),
                ui.card(ui.card_header("Tower Graph"), ui.output_ui("diagram_eil"), class_="diagram-card"),
                _results_card("EIL"),
                col_widths=[2, 2, 8],
            ),
        ),
        ui.nav_panel(
            "EPL",
            ui.layout_columns(
                ui.card(ui.card_header("Tower Inputs"), _epl_inputs()),
                ui.card(ui.card_header("Tower Graph"), ui.output_ui("diagram_epl"), class_="diagram-card"),
                _results_card("EPL"),
                col_widths=[2, 2, 8],
            ),
        ),
        ui.nav_panel(
            "Marine",
            ui.layout_columns(
                ui.card(ui.card_header("Tower Inputs"), _marine_inputs()),
                ui.card(ui.card_header("Tower Graph"), ui.output_ui("diagram_marine"), class_="diagram-card"),
                _results_card("Marine"),
                col_widths=[2, 2, 8],
            ),
        ),
        ui.nav_panel(
            "PDBI",
            ui.layout_columns(
                ui.card(ui.card_header("Tower Inputs"), _pdbi_inputs()),
                ui.card(ui.card_header("Tower Graph"), ui.output_ui("diagram_pdbi"), class_="diagram-card"),
                _results_card("PDBI"),
                col_widths=[2, 2, 8],
            ),
        ),
        ui.nav_panel(
            "PPL",
            ui.layout_columns(
                ui.card(ui.card_header("Tower Inputs"), _ppl_inputs()),
                ui.card(ui.card_header("Tower Graph"), ui.output_ui("diagram_ppl"), class_="diagram-card"),
                _results_card("PPL"),
                col_widths=[2, 2, 8],
            ),
        ),
        ui.nav_panel(
            "Crime",
            ui.layout_columns(
                ui.card(ui.card_header("Tower Inputs"), _crime_inputs()),
                ui.card(ui.card_header("Tower Graph"), ui.output_ui("diagram_crime"), class_="diagram-card"),
                _results_card("Crime"),
                col_widths=[2, 2, 8],
            ),
        ),
        ui.nav_panel(
            "EB",
            ui.layout_columns(
                ui.card(ui.card_header("Tower Inputs"), _eb_inputs()),
                ui.card(ui.card_header("Tower Graph"), ui.output_ui("diagram_eb"), class_="diagram-card"),
                _results_card("EB"),
                col_widths=[2, 2, 8],
            ),
        ),
        ui.nav_panel(
            "Analysis",
            ui.layout_columns(
                ui.card(
                    ui.card_header("Surrogate Analysis"),
                    ui.tags.p(
                        "Samples the tower parameter space, runs the simulation at each point, "
                        "trains gradient boosting surrogates, and ranks every parameter by its "
                        "influence on gross, retained, captive, external, and uninsured losses.",
                        class_="text-muted small",
                    ),
                    _tower_hint("Quality preset"),
                    ui.input_radio_buttons(
                        "analysis_preset", None,
                        choices={
                            "fast":    "Fast (~1 min)  — 80 samples",
                            "medium":  "Medium (~3 min) — 200 samples",
                            "precise": "Precise (~8 min) — 400 samples",
                        },
                        selected="medium",
                    ),
                    ui.input_action_button("analysis_run_btn", "▶ Run Analysis",
                                           class_="btn-primary w-100 mt-2"),
                    ui.output_ui("analysis_status"),
                    class_="settings-card",
                ),
                ui.div(
                    ui.navset_tab(
                        ui.nav_panel(
                            "Importance",
                            ui.output_plot("plot_importance", height="700px"),
                        ),
                        ui.nav_panel(
                            "Partial Dependence",
                            ui.layout_columns(
                                ui.input_select("pdp_output", "Output metric",
                                                choices=_PDP_OUTPUT_CHOICES,
                                                selected="TCOR_mean"),
                                ui.input_select("pdp_risk", "Risk (filters params)",
                                                choices={r: r for r in PARAMS_BY_RISK},
                                                selected="PPL"),
                                ui.input_checkbox_group(
                                    "pdp_params", "Parameters to show",
                                    choices={"ppl_cap_eel": "Captive EEL"},
                                    selected=["ppl_cap_eel"],
                                ),
                                col_widths=[3, 3, 6],
                            ),
                            ui.output_plot("plot_pdp", height="420px"),
                        ),
                        ui.nav_panel(
                            "Optimization",
                            ui.layout_columns(
                                ui.input_select("opt_objective", "Objective",
                                                choices=_OPT_TARGETS, selected="TCOR_mean"),
                                ui.input_radio_buttons("opt_direction", "Direction",
                                                       choices={"minimize": "Minimize",
                                                                "maximize": "Maximize"},
                                                       selected="minimize"),
                                col_widths=[8, 4],
                            ),
                            ui.layout_columns(
                                ui.input_checkbox("opt_tradeoff_mode", "Trade-off mode (Pareto frontier)",
                                                  value=False),
                                col_widths=[12],
                            ),
                            ui.input_action_button("opt_run_btn", "▶ Find Optimal Tower",
                                                   class_="btn-primary mt-1"),
                            ui.output_ui("tbl_optimization"),
                        ),
                    ),
                ),
                col_widths=[3, 9],
            ),
        ),
        ui.nav_panel(
            "Summary",
            ui.card(
                ui.card_header("Total Loss Distribution — All Lines"),
                ui.output_ui("tbl_summary_total"),
            ),
            ui.layout_columns(
                ui.output_ui("pie_mean"),
                ui.output_ui("pie_1in200"),
                col_widths=[6, 6],
            ),
        ),
        ui.nav_panel(
            "TCOR",
            ui.layout_columns(
                ui.card(
                    ui.card_header("Assumptions"),
                    ui.input_numeric("tcor_coc", "Cost of capital (%)", value=7, min=0, max=50, step=0.5),
                    ui.input_numeric("tcor_fronting_fees", "Total fronting fees (€)", value=0, min=0, step=10_000),
                    ui.input_numeric("tcor_captive_mgmt_fee", "Captive management fee (€)", value=0, min=0, step=10_000),
                    ui.input_numeric("tcor_captive_net_coc", "Captive net cost of capital (€)", value=0, min=0, step=10_000),
                    ui.input_numeric("tcor_market_ccor", "Market CCOR (€)", value=0, min=0, step=10_000),
                ),
                ui.card(
                    ui.card_header("Total Cost of Risk"),
                    ui.output_ui("tbl_tcor"),
                ),
                col_widths=[3, 9],
            ),
        ),
    ),
    class_="app-shell",
)


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------
def server(input, output, session):
    run_history = reactive.Value([])
    pie_colors = {
        "EIL": "#0f5d5e",
        "EPL": "#cb7c2e",
        "Marine": "#3d6b8d",
        "PDBI": "#9b5b2e",
        "PPL": "#5f7f58",
        "Crime": "#b4473a",
        "EB": "#7a5f98",
    }

    # ── Reactive: read tower overrides from UI inputs ──────────────────────
    def _get_overrides() -> dict:
        # EIL: captive only included when user explicitly enables override
        eil_ov: dict = {
            "deductible":   _read(input.eil_ded()),
            "external_eel": _read(input.eil_ext_eel()),
            "external_agg": _read(input.eil_ext_agg()),
        }
        if input.eil_captive_override():
            eil_ov["captive_eel"] = _read(input.eil_cap_eel())
            eil_ov["captive_agg"] = _read(input.eil_cap_agg())

        # Marine: captive included only when checkbox is checked (default True)
        mar_ov: dict = {
            "deductible":   _read(input.mar_ded()),
            "external_eel": _read(input.mar_ext_eel()),
        }
        if input.mar_captive_override():
            mar_ov["captive_eel"] = _read(input.mar_cap_eel())
            mar_ov["captive_agg"] = _read(input.mar_cap_agg())

        # PDBI: per-peril overrides (all perils, all fields)
        pdbi_perils_ov = {}
        for i, p in enumerate(PDBI_PERILS):
            pdbi_perils_ov[p.name] = {
                "bu_deductible": _read(input[f"pdbi_p{i}_ded"](),     unlimited=0.0),
                "captive_eel":   _read(input[f"pdbi_p{i}_cap_eel"]()),
                "captive_agg":   _read(input[f"pdbi_p{i}_cap_agg"]()),
                "limit":         _read(input[f"pdbi_p{i}_limit"]()),
            }
        pdbi_ov: dict = {"pdbi_perils": pdbi_perils_ov}

        # PPL: captive included only when checkbox is checked (default True)
        ppl_ov: dict = {
            "external_eel": _read(input.ppl_ext_eel()),
            "subsidiary_deductibles": {
                "Tetra Pak": _read(input.ppl_ded_tp(), unlimited=0.0),
                "De Laval":  _read(input.ppl_ded_dl(), unlimited=0.0),
                "Sidel":     _read(input.ppl_ded_si(), unlimited=0.0),
            },
        }
        if input.ppl_captive_override():
            ppl_ov["captive_eel"] = _read(input.ppl_cap_eel())
            ppl_ov["captive_agg"] = _read(input.ppl_cap_agg())

        # Crime: captive included only when checkbox is checked (default True)
        cri_ov: dict = {
            "deductible":   _read(input.cri_ded()),
            "external_eel": _read(input.cri_ext_eel()),
        }
        if input.cri_captive_override():
            cri_ov["captive_eel"] = _read(input.cri_cap_eel())
            cri_ov["captive_agg"] = _read(input.cri_cap_agg())

        return {
            "EIL":    eil_ov,
            "EPL":    {"deductible": _read(input.epl_ded()), "external_eel": _read(input.epl_ext_eel())},
            "Marine": mar_ov,
            "PDBI":   pdbi_ov,
            "PPL":    ppl_ov,
            "Crime":  cri_ov,
            # EB: no editable parameters
        }

    # ── Reactive computation triggered by button ───────────────────────────
    @reactive.calc
    @reactive.event(input.run_btn)
    def sim_results():
        overrides = _get_overrides()
        epl_prim = input.epl_primary_eel() or 10_000_000
        use_gs = {
            "EIL": bool(input.eil_use_gross_sims()),
            "EB":  bool(input.eb_use_gross_sims()),
        }
        return run_all_lines(
            cfg,
            n_sim=input.n_sim(),
            seed=42,
            tower_overrides=overrides,
            epl_primary_eel=float(epl_prim),
            use_gross_sims=use_gs,
        )

    @reactive.effect
    @reactive.event(input.run_btn)
    def _capture_run_history():
        try:
            res = sim_results()
        except Exception:
            return

        total_gross = np.sum([res[line]["gross"] for line in LINES], axis=0)
        hist = run_history.get()
        hist.append({
            "Run time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Simulations": int(input.n_sim() or 0),
            "Gross Mean": float(total_gross.mean()),
            "Gross 1-in-200": float(np.percentile(total_gross, 99.5)),
        })
        run_history.set(hist[-10:])

    # ── Status message ─────────────────────────────────────────────────────
    @render.ui
    def run_status():
        try:
            _ = sim_results()
            n = input.n_sim()
            return ui.tags.p(f"Simulation complete: {n:,} trials processed.", class_="run-status run-status-ok")
        except Exception:
            return ui.tags.p("Click Run Simulation to compute results.", class_="run-status run-status-idle")

    # ── Build compact results tables per line ────────────────────────────
    def _metric_values(arr: np.ndarray) -> dict[str, str]:
        stats = {}
        for metric_label, pct in METRIC_SPECS:
            if pct is None:
                stats[metric_label] = f"€{float(np.mean(arr)):,.0f}"
            else:
                stats[metric_label] = f"€{float(np.percentile(arr, pct)):,.0f}"
        return stats

    def _make_df(line: str) -> pd.DataFrame:
        try:
            res = sim_results()
        except Exception:
            return pd.DataFrame(columns=["Metric"] + [label for _, label in COMPONENTS])

        s = summarise(res[line])
        stats_by_component = {}
        for key, label in COMPONENTS:
            if key not in s:
                continue
            stats_by_component[label] = _metric_values(np.asarray(res[line][key], dtype=float))
        if not stats_by_component:
            return pd.DataFrame(columns=["Metric"])
        return pd.DataFrame(stats_by_component).reset_index().rename(columns={"index": "Metric"})

    def _compact_table(df: pd.DataFrame, title: str | None = None, klass: str = "compact-results") -> ui.Tag:
        inner = []
        if title:
            inner.append(ui.tags.p(title, class_="epl-breakdown-title"))
        table_html = df.to_html(index=False, classes="table table-sm table-bordered table-striped")
        table_html = re.sub(
            r"<tr>\s*<td>99\.5th \(€\)</td>",
            "<tr class='metric-highlight-p995'><td>99.5th (€)</td>",
            table_html,
            flags=re.S,
        )
        table_html = re.sub(
            r"<tr>\s*<td>Mean \(€\)</td>",
            "<tr class='metric-highlight-mean'><td>Mean (€)</td>",
            table_html,
            flags=re.S,
        )
        inner.append(ui.HTML(table_html))
        return ui.div(*inner, class_=klass)

    # ── Table outputs per line ─────────────────────────────────────────────
    @render.ui
    def tbl_eil():
        return _compact_table(_make_df("EIL"))

    @render.ui
    def tbl_epl():
        return _compact_table(_make_df("EPL"))

    @render.ui
    def tbl_marine():
        return _compact_table(_make_df("Marine"))

    @render.ui
    def tbl_pdbi():
        return _compact_table(_make_df("PDBI"))

    @render.ui
    def tbl_ppl():
        return _compact_table(_make_df("PPL"))

    @render.ui
    def tbl_crime():
        return _compact_table(_make_df("Crime"))

    @render.ui
    def tbl_eb():
        return _compact_table(_make_df("EB"))

    # ── EPL extra detail (Primary / Excess split) ─────────────────────────
    @render.ui
    def epl_detail_epl():
        try:
            res = sim_results()["EPL"]
        except Exception:
            return ui.div()

        primary = np.asarray(res["primary_paid"], dtype=float)
        excess = np.asarray(res["excess_paid"], dtype=float)
        df = pd.DataFrame({
            "→ Primary (0–10M)": _metric_values(primary),
            "→ Excess (10M–EEL)": _metric_values(excess),
        }).reset_index().rename(columns={"index": "Metric"})
        return _compact_table(
            df,
            title="External layer breakdown",
            klass="epl-breakdown",
        )

    # Placeholder empty detail panels for non-EPL tabs
    @render.ui
    def epl_detail_eil():
        return ui.div()

    @render.ui
    def epl_detail_marine():
        return ui.div()

    @render.ui
    def epl_detail_pdbi():
        return ui.div()

    @render.ui
    def epl_detail_ppl():
        return ui.div()

    @render.ui
    def epl_detail_crime():
        return ui.div()

    @render.ui
    def epl_detail_eb():
        return ui.div()

    @render.ui
    def uploaded_curve_info():
        file_data = input.loss_curve_file()
        if not file_data:
            return ui.tags.p("No file uploaded yet.", class_="upload-status")

        f = file_data[0]
        size_kb = float(f.get("size", 0.0)) / 1024
        return ui.tags.p(
            f"Loaded candidate file: {f.get('name', 'unknown')} ({size_kb:,.1f} KB).",
            class_="upload-status",
        )

    @render.data_frame
    def tbl_recent_runs():
        hist = run_history.get()
        if not hist:
            return pd.DataFrame(columns=["Run time", "Simulations", "Gross Mean", "Gross 1-in-200"])
        df = pd.DataFrame(hist[::-1])
        df["Gross Mean"] = df["Gross Mean"].map(lambda v: f"€{v:,.0f}")
        df["Gross 1-in-200"] = df["Gross 1-in-200"].map(lambda v: f"€{v:,.0f}")
        return df

    # ── Summary / TCOR table ──────────────────────────────────────────────
    @render.ui
    def tbl_summary_total():
        try:
            res = sim_results()
        except Exception:
            df_empty = pd.DataFrame(columns=["Metric"] + [label for _, label in COMPONENTS])
            return _compact_table(df_empty)

        totals = {}
        for key, label in COMPONENTS:
            arr = np.sum([res[line][key] for line in LINES], axis=0)
            totals[label] = _metric_values(np.asarray(arr, dtype=float))

        df = pd.DataFrame(totals).reset_index().rename(columns={"index": "Metric"})
        return _compact_table(df)

    def _pie_html(title: str, values: dict[str, float]) -> ui.Tag:
        total = sum(values.values()) or 1.0
        cx = 50.0
        cy = 50.0
        radius = 46.0
        start = 0.0

        paths = []
        legend = []

        for line in LINES:
            val = float(values.get(line, 0.0))
            pct = (val / total) * 100.0
            if pct <= 0:
                continue

            color = pie_colors.get(line, "#6f7f88")
            start_angle = (start / 100.0) * 360.0 - 90.0
            end = start + pct
            end_angle = (end / 100.0) * 360.0 - 90.0

            x1 = cx + radius * math.cos(math.radians(start_angle))
            y1 = cy + radius * math.sin(math.radians(start_angle))
            x2 = cx + radius * math.cos(math.radians(end_angle))
            y2 = cy + radius * math.sin(math.radians(end_angle))
            large_arc = 1 if pct > 50 else 0

            path = (
                f"M {cx} {cy} "
                f"L {x1:.3f} {y1:.3f} "
                f"A {radius} {radius} 0 {large_arc} 1 {x2:.3f} {y2:.3f} Z"
            )
            tooltip = f"{line}: {pct:.1f}%"
            paths.append(
                f"<path class='pie-slice' d='{path}' fill='{color}'><title>{tooltip}</title></path>"
            )
            legend.append(
                f"<li><span><span class='legend-key' style='background:{color};'></span>{line}</span>"
                f"<span>{pct:.1f}%</span></li>"
            )
            start = end

        return ui.HTML(
            """
            <div class="pie-card">
              <p class="pie-title">{title}</p>
              <svg class="pie-chart" viewBox="0 0 100 100" role="img" aria-label="{title}">
                {paths}
              </svg>
              <ul class="pie-legend">{legend}</ul>
            </div>
            """.format(title=title, paths="".join(paths), legend="".join(legend))
        )

    @render.ui
    def pie_mean():
        try:
            all_s = summarise_all(sim_results())
        except Exception:
            return ui.tags.p("Run the simulation to render the chart.", class_="text-muted")

        data = {line: float(all_s[line]["gross"]["mean"]) for line in LINES}
        return ui.div(_pie_html("Gross Mean by LoB", data), class_="pie-grid")

    @render.ui
    def pie_1in200():
        try:
            all_s = summarise_all(sim_results())
        except Exception:
            return ui.tags.p("Run the simulation to render the chart.", class_="text-muted")

        data = {line: float(all_s[line]["gross"]["pct"]) for line in LINES}
        return ui.div(_pie_html("Gross 1-in-200 by LoB", data), class_="pie-grid")

    # ── Tower diagram outputs (reactive on input changes, no sim needed) ──
    @render.ui
    def diagram_eil():
        ded     = float(input.eil_ded()     or 0)
        ext_eel = float(input.eil_ext_eel() or 0)
        layers = []
        if ded > 0:
            layers.append({"label": "Deductible",  "amount": ded,     "color": "#c0392b"})
        if ext_eel > 0:
            layers.append({"label": "External",    "amount": ext_eel, "color": "#2980b9"})
        layers.append(    {"label": "Uninsured",   "amount": "Open",  "color": "#7f8c8d"})
        return ui.HTML(_tower_diagram_html(layers))

    @render.ui
    def diagram_epl():
        ded       = float(input.epl_ded()         or 0)
        prim_eel  = float(input.epl_primary_eel() or 10_000_000)
        total_eel = float(input.epl_ext_eel()     or 0)
        excess    = max(total_eel - prim_eel, 0)
        layers = []
        if ded > 0:
            layers.append({"label": "Deductible",       "amount": ded,      "color": "#c0392b"})
        if prim_eel > 0:
            layers.append({"label": "External Primary", "amount": prim_eel, "color": "#2980b9"})
        if excess > 0:
            layers.append({"label": "External Excess",  "amount": excess,   "color": "#1a5276"})
        layers.append(    {"label": "Uninsured",        "amount": "Open",   "color": "#7f8c8d"})
        return ui.HTML(_tower_diagram_html(layers))

    @render.ui
    def diagram_marine():
        ded     = float(input.mar_ded()     or 0)
        ext_eel = float(input.mar_ext_eel() or 0)
        cap_eel = float(input.mar_cap_eel() or 0) if input.mar_captive_override() else 0
        # Marine captive-trailing: external is the working/primary layer, captive sits above
        layers = []
        if ded > 0:
            layers.append({"label": "Deductible",         "amount": ded,     "color": "#c0392b"})
        if ext_eel > 0:
            layers.append({"label": "External (working)", "amount": ext_eel, "color": "#2980b9"})
        if cap_eel > 0:
            layers.append({"label": "Captive (trailing)", "amount": cap_eel, "color": "#e67e22"})
        layers.append(    {"label": "Uninsured",          "amount": "Open",  "color": "#7f8c8d"})
        return ui.HTML(_tower_diagram_html(layers))

    @render.ui
    def diagram_pdbi():
        # Show the Man made peril as representative of the tower structure
        mm_idx = next((i for i, p in enumerate(PDBI_PERILS) if p.name == "Man made"), 0)
        ded     = float(input[f"pdbi_p{mm_idx}_ded"]()     or 0)
        cap_eel = float(input[f"pdbi_p{mm_idx}_cap_eel"]() or 0)
        limit   = float(input[f"pdbi_p{mm_idx}_limit"]()   or 0)
        layers = []
        if ded > 0:
            layers.append({"label": "Deductible (MM)", "amount": ded,     "color": "#c0392b"})
        if cap_eel > 0:
            layers.append({"label": "Captive (MM)",    "amount": cap_eel, "color": "#e67e22"})
        if limit > 0:
            ext_eel = max(limit - cap_eel, 0)
            if ext_eel > 0:
                layers.append({"label": "External (MM)", "amount": ext_eel, "color": "#2980b9"})
        layers.append({"label": "Uninsured", "amount": "Open", "color": "#7f8c8d"})
        return ui.HTML(_tower_diagram_html(layers))

    @render.ui
    def diagram_ppl():
        tp      = float(input.ppl_ded_tp() or 0)
        dl      = float(input.ppl_ded_dl() or 0)
        si      = float(input.ppl_ded_si() or 0)
        cap_eel = float(input.ppl_cap_eel() or 0) if input.ppl_captive_override() else 0
        ext_eel = float(input.ppl_ext_eel() or 0)
        # Show max subsidiary deductible as a representative retained layer
        max_ded = max(tp, dl, si)
        layers = []
        if max_ded > 0:
            layers.append({"label": "Ded (max sub.)", "amount": max_ded, "color": "#c0392b"})
        if cap_eel > 0:
            layers.append({"label": "Captive",        "amount": cap_eel, "color": "#e67e22"})
        if ext_eel > 0:
            layers.append({"label": "External",       "amount": ext_eel, "color": "#2980b9"})
        layers.append(    {"label": "Uninsured",      "amount": "Open",  "color": "#7f8c8d"})
        return ui.HTML(_tower_diagram_html(layers))

    @render.ui
    def diagram_crime():
        ded     = float(input.cri_ded()     or 0)
        cap_eel = float(input.cri_cap_eel() or 0) if input.cri_captive_override() else 0
        ext_eel = float(input.cri_ext_eel() or 0)
        layers = []
        if ded > 0:
            layers.append({"label": "Deductible", "amount": ded,     "color": "#c0392b"})
        if cap_eel > 0:
            layers.append({"label": "Captive",    "amount": cap_eel, "color": "#e67e22"})
        if ext_eel > 0:
            layers.append({"label": "External",   "amount": ext_eel, "color": "#2980b9"})
        layers.append(    {"label": "Uninsured",  "amount": "Open",  "color": "#7f8c8d"})
        return ui.HTML(_tower_diagram_html(layers))

    @render.ui
    def diagram_eb():
        # EB: all losses to captive, no deductible, no external
        layers = [
            {"label": "Captive (∞ EEL)",  "amount": math.inf, "color": "#e67e22"},
        ]
        return ui.HTML(_tower_diagram_html(layers))

    # ── Surrogate Analysis ────────────────────────────────────────────────

    @reactive.extended_task
    async def analysis_task(n_samples: int, n_sim: int):
        import asyncio
        return await asyncio.to_thread(
            lambda: run_full_analysis(cfg, n_samples=n_samples, n_sim=n_sim, seed=42)
        )

    @reactive.effect
    @reactive.event(input.analysis_run_btn)
    def _start_analysis():
        preset = input.analysis_preset()
        n_samples, n_sim, _ = _ANALYSIS_PRESETS.get(preset, (200, 500, "~3 min"))
        analysis_task.invoke(n_samples, n_sim)

    @render.ui
    def analysis_status():
        status = analysis_task.status()
        preset = input.analysis_preset()
        _, _, eta = _ANALYSIS_PRESETS.get(preset, (200, 500, "~3 min"))
        if status == "initial":
            return ui.tags.p("Choose a preset and click Run Analysis.",
                             class_="run-status run-status-idle")
        elif status == "running":
            return ui.tags.p(f"Running… estimated {eta}. Please wait.",
                             class_="run-status run-status-idle")
        elif status == "success":
            result = analysis_task.result()
            return ui.tags.p(
                f"Done — {len(result['X'])} samples, {len(result['models'])} surrogate models.",
                class_="run-status run-status-ok",
            )
        else:
            return ui.tags.p(f"Error: {analysis_task.error()}",
                             class_="run-status run-status-idle")

    def _get_analysis_result():
        if analysis_task.status() != "success":
            return None
        return analysis_task.result()

    # ── Importance heatmap ────────────────────────────────────────────────
    @render.plot
    def plot_importance():
        result = _get_analysis_result()
        if result is None:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "Run the analysis first", ha="center", va="center",
                    transform=ax.transAxes, color="#5f6a71", fontsize=13)
            ax.set_axis_off()
            return fig

        shap_df = result["shap_df"]
        labels  = result["param_labels"]
        cols    = [c for c in _HEATMAP_OUTPUTS if c in shap_df.columns]
        df_norm = shap_df[cols].div(shap_df[cols].max().replace(0, 1))

        row_labels = [labels.get(p, p) for p in df_norm.index]
        col_labels = [_HEATMAP_COL_LABELS.get(c, c) for c in cols]

        n_rows, n_cols = df_norm.shape
        fig, ax = plt.subplots(figsize=(max(10, n_cols * 0.75), max(8, n_rows * 0.38)))
        fig.patch.set_facecolor("#fcfbf8")
        im = ax.imshow(df_norm.values, aspect="auto", cmap="YlOrRd",
                       vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(col_labels, rotation=40, ha="right", fontsize=8.5)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(row_labels, fontsize=8)
        ax.set_xlabel("Output metric", fontsize=10)
        ax.set_ylabel("Tower parameter", fontsize=10)
        ax.set_title(
            "Parameter Importance — Controllable Outcomes Only\n"
            "(Gradient Boosting feature gain, normalised per column)",
            fontsize=11, fontweight="bold",
        )
        plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        fig.tight_layout()
        return fig

    # ── Partial Dependence ────────────────────────────────────────────────
    @reactive.effect
    def _update_pdp_params():
        """Refresh the parameter checkbox choices when risk selection changes."""
        risk = input.pdp_risk()
        params = PARAMS_BY_RISK.get(risk, [])
        choices = {pid: lbl for pid, lbl in params}
        selected = list(choices.keys())  # default: all selected
        ui.update_checkbox_group("pdp_params", choices=choices, selected=selected)

    @render.plot
    def plot_pdp():
        result  = _get_analysis_result()
        out_id  = input.pdp_output()          # single selected output
        params  = list(input.pdp_params())    # checked parameter IDs

        if result is None or not out_id or not params:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5,
                    "Run the analysis first" if result is None else "Select at least one parameter",
                    ha="center", va="center", transform=ax.transAxes, color="#5f6a71")
            ax.set_axis_off()
            return fig

        X      = result["X"]
        models = result["models"]
        labels = result["param_labels"]

        if out_id not in models:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "Output not found in surrogate",
                    ha="center", va="center", transform=ax.transAxes, color="#5f6a71")
            ax.set_axis_off()
            return fig

        model       = models[out_id]
        out_label   = _PDP_OUTPUT_CHOICES.get(out_id, out_id)
        _PARAM_COLORS = [
            "#0f5d5e", "#c0392b", "#2980b9", "#e67e22", "#8e44ad",
            "#16a085", "#d35400", "#2c3e50", "#27ae60", "#c0392b",
        ]

        fig, ax = plt.subplots(figsize=(9, 4.5))
        fig.patch.set_facecolor("#fcfbf8")
        ax.set_facecolor("#f9f6ef")

        for i, param in enumerate(params):
            if param not in X.columns:
                continue
            grid, preds = compute_partial_dependence(model, X, param)
            color = _PARAM_COLORS[i % len(_PARAM_COLORS)]
            label = labels.get(param, param)
            # Plot on absolute parameter values (grid is in original units)
            ax.plot(grid / 1e6, preds / 1e6, color=color, linewidth=2.2, label=label)

        ax.set_xlabel("Parameter value (€M)", fontsize=10)
        ax.set_ylabel(f"{out_label} (€M)", fontsize=10)
        ax.set_title(f"Partial Dependence — {out_label}", fontsize=11, fontweight="bold")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"€{v:.1f}M"))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"€{v:.0f}M"))
        ax.legend(fontsize=8.5, loc="best", framealpha=0.85)
        ax.grid(True, alpha=0.25, linestyle="--")
        fig.tight_layout()
        return fig

    # ── Optimization ──────────────────────────────────────────────────────
    @render.ui
    @reactive.event(input.opt_run_btn)
    def tbl_optimization():
        result = _get_analysis_result()
        if result is None:
            return ui.tags.p("Run the analysis first.", class_="text-muted")

        labels    = result["param_labels"]
        defaults  = result["config_defaults"]
        tradeoff  = input.opt_tradeoff_mode()

        if tradeoff:
            # Trade-off mode: show Pareto frontier across 3 objectives
            objectives = [
                "Total_deductible_mean",
                "Total_captive_paid_mean",
                "Total_uninsured_mean",
            ]

            try:
                pareto_points = optimize_tower_tradeoff(
                    result["models"], result["X"], objectives, constraint_fn=None,
                    max_points=15,
                )
            except Exception as e:
                return ui.tags.p(f"Trade-off optimisation error: {e}", class_="text-muted")

            if not pareto_points:
                return ui.tags.p("No feasible solutions found.", class_="text-muted")

            # Build table of Pareto-optimal solutions
            rows = []
            for i, point in enumerate(pareto_points):
                params_dict = point["params"]
                preds_dict = point["predictions"]

                row = f"<tr><td style='text-align:center;font-weight:bold'>{i+1}</td>"
                for obj in objectives:
                    val = preds_dict[obj]
                    row += f"<td style='text-align:right'>€{val/1e6:.2f}M</td>"

                # Show if params differ substantially from defaults
                has_changes = False
                for param_id in result["X"].columns[:5]:  # Sample a few key params
                    if abs(params_dict.get(param_id, 0) - defaults.get(param_id, 0)) > 1e5:
                        has_changes = True
                        break

                indicator = "✓ differs" if has_changes else "—"
                row += f"<td>{indicator}</td></tr>"
                rows.append(row)

            html = f"""
            <p class="text-muted small mb-2">
              Pareto frontier: {len(pareto_points)} non-dominated parameter sets.
              Trade-offs between retained (deductible), captive, and uninsured components.
            </p>
            <table class="table table-sm table-bordered table-striped">
              <thead><tr>
                <th style="text-align:center">#</th>
                <th style="text-align:right">Retained (€M)</th>
                <th style="text-align:right">Captive (€M)</th>
                <th style="text-align:right">Uninsured (€M)</th>
                <th>Notes</th>
              </tr></thead>
              <tbody>{"".join(rows)}</tbody>
            </table>
            <p class="text-muted small">
              Click a row above to copy its optimal parameters (future: param export feature).
            </p>
            """

            return ui.div(
                ui.HTML(html),
                class_="compact-results",
            )

        else:
            # Single-objective mode (original)
            objective = input.opt_objective()
            minimize  = (input.opt_direction() == "minimize")

            try:
                opt_params, opt_val = optimize_tower(
                    result["models"], result["X"], objective, minimize=minimize
                )
            except Exception as e:
                return ui.tags.p(f"Optimisation error: {e}", class_="text-muted")

            # Predict value at config defaults for comparison
            default_arr = np.array([[defaults.get(p, result["X"][p].median())
                                     for p in result["X"].columns]])
            default_val = float(result["models"][objective].predict(default_arr)[0])

            target_label  = _OPT_TARGETS.get(objective, objective)
            direction_str = "minimise" if minimize else "maximise"
            direction_arrow = "↓" if minimize else "↑"
            delta_obj = opt_val - default_val

            # Build HTML rows with color-coded delta
            row_htmls = []
            for param_id, opt_v in opt_params.items():
                orig_v = defaults.get(param_id, float("nan"))
                label  = labels.get(param_id, param_id)
                delta  = opt_v - orig_v
                if abs(orig_v) < 1 and abs(delta) < 1:  # both effectively zero
                    delta_html = "<span style='color:#888'>—</span>"
                elif delta > 0:
                    delta_html = (f"<span style='color:#2d7c4e;font-weight:600'>"
                                  f"+€{delta:,.0f}</span>")
                else:
                    delta_html = (f"<span style='color:#ad3e2d;font-weight:600'>"
                                  f"−€{abs(delta):,.0f}</span>")
                row_htmls.append(
                    f"<tr><td>{label}</td>"
                    f"<td style='text-align:right'>€{orig_v:,.0f}</td>"
                    f"<td style='text-align:right'>€{opt_v:,.0f}</td>"
                    f"<td style='text-align:right'>{delta_html}</td></tr>"
                )

            obj_delta_color = "#2d7c4e" if delta_obj < 0 else "#ad3e2d"
            obj_delta_sign  = "+" if delta_obj > 0 else "−"

            html = f"""
            <table class="table table-sm table-bordered table-striped">
              <thead><tr>
                <th>Parameter</th>
                <th style="text-align:right">Original (config)</th>
                <th style="text-align:right">Optimal</th>
                <th style="text-align:right">Change</th>
              </tr></thead>
              <tbody>{"".join(row_htmls)}</tbody>
            </table>"""

            return ui.div(
                ui.tags.p(
                    ui.HTML(
                        f"Surrogate {direction_str}d <strong>{target_label}</strong>: "
                        f"€{opt_val:,.0f} {direction_arrow} "
                        f"<span style='color:{obj_delta_color};font-weight:600'>"
                        f"({obj_delta_sign}€{abs(delta_obj):,.0f} vs config default)</span>"
                    ),
                    class_="fw-bold mb-2",
                ),
                ui.tags.p(
                    "⚠ Validate by copying optimal values into the line tabs and re-running the simulation.",
                    class_="text-warning small mb-2",
                ),
                ui.HTML(html),
                class_="compact-results",
            )

    # ── TCOR ─────────────────────────────────────────────────────────────
    @render.ui
    def tbl_tcor():
        try:
            all_s = summarise_all(sim_results())
        except Exception:
            return ui.tags.p("Run the simulation first.", class_="text-muted")

        coc          = input.tcor_coc() / 100
        fronting_fee = float(input.tcor_fronting_fees() or 0.0)
        mgmt_fee     = float(input.tcor_captive_mgmt_fee() or 0.0)
        cap_net_coc  = float(input.tcor_captive_net_coc() or 0.0)
        market_ccor  = float(input.tcor_market_ccor() or 0.0)
        tot_s        = all_s.get("Total", {})

        # Portfolio-level totals from simulation
        mean_ded   = tot_s.get("deductible",   {}).get("mean", 0.0)
        p99_ded    = tot_s.get("deductible",   {}).get("pct",  0.0)
        mean_cap   = tot_s.get("captive_paid", {}).get("mean", 0.0)
        mean_unins = tot_s.get("uninsured",    {}).get("mean", 0.0)
        p99_unins  = tot_s.get("uninsured",    {}).get("pct",  0.0)

        # IG Retained intermediates
        coc_ded   = (p99_ded   - mean_ded)   * coc
        ig_ret    = mean_ded   + coc_ded

        # Captive intermediates
        cap_base  = mean_cap * 1.15
        cap_total = cap_base + fronting_fee + mgmt_fee + cap_net_coc

        # Uninsured intermediates
        coc_unins  = (p99_unins - mean_unins) * coc
        unins_cost = mean_unins + coc_unins

        tcor = ig_ret + cap_total + unins_cost + market_ccor

        def _r(v):
            return f"<td style='text-align:right'>€{v:,.0f}</td>"

        def _label(txt, sub=None):
            s = f"<td><strong>{txt}</strong>"
            if sub:
                s += f"<br><small class='text-muted'>{sub}</small>"
            return s + "</td>"

        rows_html = [
            f"<tr>{_label('IG Retained (deductible)', 'mean + CoC × (P99.5 − mean)')}"
            f"{_r(mean_ded)}{_r(p99_ded)}{_r(coc_ded)}{_r(ig_ret)}</tr>",

            f"<tr>{_label('Captive CCOR', '115% × mean + fronting + management + net CoC')}"
            f"{_r(mean_cap)}<td style='text-align:right'>—</td>{_r(cap_base)}{_r(cap_total)}</tr>",

            f"<tr>{_label('Uninsured', 'mean + CoC × (P99.5 − mean)')}"
            f"{_r(mean_unins)}{_r(p99_unins)}{_r(coc_unins)}{_r(unins_cost)}</tr>",

            f"<tr>{_label('Market CCOR', 'User-entered market CCOR add-on')}"
            f"<td style='text-align:right'>—</td><td style='text-align:right'>—</td>"
            f"<td style='text-align:right'>—</td>{_r(market_ccor)}</tr>",

            f"<tr style='background:#f0f4f8;font-weight:bold'>"
            f"<td><strong>TCOR</strong></td>"
            f"<td colspan='3'></td>"
            f"{_r(tcor)}</tr>",
        ]

        col_hdrs = ["Component", "Mean loss", "P99.5 loss", "Add-on / loading", "Cost"]
        thead = ("<thead><tr>"
                 + "".join(f"<th>{h}</th>" for h in col_hdrs)
                 + "</tr></thead>")
        html  = (f'<table class="table table-sm table-bordered">'
                 f'{thead}<tbody>{"".join(rows_html)}</tbody></table>')

        note = (
            f"CoC = {coc*100:.1f}%.  "
            f"Captive CCOR = 115% × mean + fronting + management + net CoC"
            f".  Fronting = €{fronting_fee:,.0f}"
            f".  Management = €{mgmt_fee:,.0f}"
            f".  Net CoC = €{cap_net_coc:,.0f}"
            f".  Market CCOR = €{market_ccor:,.0f}."
        )
        return ui.div(
            ui.tags.p(ui.HTML(note), class_="text-muted small mb-2"),
            ui.HTML(html),
            class_="compact-results",
        )


app = App(app_ui, server)
