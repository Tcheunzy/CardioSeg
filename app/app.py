"""CardioSeg — AI-assisted cardiac MRI analysis (Dash application).

Run from the project root:
    uv run python app/app.py
then open http://127.0.0.1:8050 in a browser.

The app only *displays* what cardioseg.pipeline.analyze_patient returns: all the
analysis logic lives in src/cardioseg/, exactly as validated on the test set.
"""
import base64
import os
import tempfile
import uuid
from pathlib import Path

import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from dotenv import load_dotenv

from cardioseg.io import load_nifti, load_patient
from cardioseg.pipeline import SEUIL_CONFIANCE, analyze_patient
from cardioseg.resources import get_resources
from cardioseg.rules import (
    SEUIL_FE_VD,
    SEUIL_FE_VG,
    SEUIL_RAPPORT,
    SEUIL_VOL_VD,
    SEUIL_VOL_VG,
)

# ---------------------------------------------------------------------------
# 1. Resources, loaded ONCE when the app starts
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]          # project root (cardioseg/)
load_dotenv(ROOT / ".env")
os.environ.setdefault("CARDIOSEG_MODELS_DIR", str(ROOT / "models"))

# Shared with the API: when both run in the same server, the models load only once
MODELS, CLASSIFIER, DEVICE = get_resources()

# Demo tab: only available where the ACDC data is (not on the online deployment)
TEST_RAW_DIR = Path(os.environ.get("ACDC_DIR", "")) / "testing"

# Analyses are kept on the server (numpy arrays are too large for the browser).
# The browser only keeps a key pointing to the result.
RESULTS = {}
MAX_RESULTS = 10

if TEST_RAW_DIR.is_dir():
    TEST_PATIENTS = sorted(p.name for p in TEST_RAW_DIR.iterdir()
                           if p.is_dir() and p.name.startswith("patient"))
else:
    TEST_PATIENTS = []

# ---------------------------------------------------------------------------
# 2. Labels and colours
# ---------------------------------------------------------------------------
DIAGNOSES = {
    "NOR": "Normal",
    "DCM": "Dilated cardiomyopathy",
    "HCM": "Hypertrophic cardiomyopathy",
    "MINF": "Previous myocardial infarction",
    "RV": "Abnormal right ventricle",
    "inconnu": "Unknown",
}

FEATURE_LABELS = {
    "vol_vg_ed_idx": "LV end-diastolic volume (indexed)",
    "fe_vg": "LV ejection fraction",
    "vol_vd_ed_idx": "RV end-diastolic volume (indexed)",
    "fe_vd": "RV ejection fraction",
    "masse_myo_idx": "Myocardial mass (indexed)",
    "rapport_masse_myo_vol_vg": "Mass / LV volume ratio",
}

# (label, key, unit, abnormality test, threshold text) — thresholds come from rules.py
BIOMARKERS = [
    ("LV end-diastolic volume", "vol_vg_ed", "mL", None, ""),
    ("LV end-systolic volume", "vol_vg_es", "mL", None, ""),
    ("LV ejection fraction", "fe_vg", "%", lambda v: v < SEUIL_FE_VG, f"< {SEUIL_FE_VG:g}"),
    ("LV EDV indexed", "vol_vg_ed_idx", "mL/m²", lambda v: v > SEUIL_VOL_VG, f"> {SEUIL_VOL_VG:g}"),
    ("RV end-diastolic volume", "vol_vd_ed", "mL", None, ""),
    ("RV end-systolic volume", "vol_vd_es", "mL", None, ""),
    ("RV ejection fraction", "fe_vd", "%", lambda v: v < SEUIL_FE_VD, f"< {SEUIL_FE_VD:g}"),
    ("RV EDV indexed", "vol_vd_ed_idx", "mL/m²", lambda v: v > SEUIL_VOL_VD, f"> {SEUIL_VOL_VD:g}"),
    ("Myocardial mass", "masse_myo", "g", None, ""),
    ("Myocardial mass indexed", "masse_myo_idx", "g/m²", None, ""),
    ("Mass / LV EDV ratio", "rapport_masse_myo_vol_vg", "g/mL",
     lambda v: v > SEUIL_RAPPORT, f"> {SEUIL_RAPPORT:g}"),
    ("Body surface area", "bsa", "m²", None, ""),
]

MAUVE = "#9b8ec4"
MAUVE_SOFT = "#d9d2ee"
ROSE = "#e59bb0"
SLATE = "#9fb4cc"

# Segmentation colours: RV, myocardium, LV
MASK_COLORS = ["#7fb7e6", "#f2c46d", "#e57f9a"]
MASK_SCALE = [
    [0.0, MASK_COLORS[0]], [1 / 3, MASK_COLORS[0]],
    [1 / 3, MASK_COLORS[1]], [2 / 3, MASK_COLORS[1]],
    [2 / 3, MASK_COLORS[2]], [1.0, MASK_COLORS[2]],
]


def theme_colors(dark):
    """Text and grid colours for plotly figures, matching the page theme."""
    return {"font": "#e8e4f2" if dark else "#2e2a3a",
            "grid": "#3a3646" if dark else "#ece8f4"}


def base_layout(fig, dark, height):
    c = theme_colors(dark)
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=c["font"], size=12),
    )
    return fig


def empty_figure(dark, height, text="Select or upload a patient, then run the analysis"):
    fig = go.Figure()
    fig.add_annotation(text=text, showarrow=False, font=dict(size=13, color=MAUVE))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return base_layout(fig, dark, height)


# ---------------------------------------------------------------------------
# 3. Figures
# ---------------------------------------------------------------------------
def image_figure(r, phase, overlay, k, dark):
    """MRI slice with the segmentation or the uncertainty map on top."""
    img = r[f"image_{phase}"][:, :, k]
    fig = go.Figure(go.Heatmap(z=img, colorscale="gray", showscale=False, hoverinfo="skip"))

    if overlay == "seg":
        m = r[f"pred_{phase}"][:, :, k].astype(float)
        m[m == 0] = np.nan                                  # background stays transparent
        fig.add_trace(go.Heatmap(z=m, zmin=0.5, zmax=3.5, colorscale=MASK_SCALE,
                                 opacity=0.55, showscale=False, hoverinfo="skip"))
    elif overlay == "unc":
        u = r[f"incert_{phase}"][:, :, k].astype(float)
        u[u < 0.02] = np.nan                                # hide near-certain pixels
        fig.add_trace(go.Heatmap(
            z=u, zmin=0, zmax=0.8, colorscale="Magma", opacity=0.85,
            colorbar=dict(title="Uncertainty", thickness=10, len=0.6),
            hovertemplate="uncertainty %{z:.2f}<extra></extra>"))

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, autorange="reversed", scaleanchor="x")
    return base_layout(fig, dark, 460)


def proba_figure(r, dark):
    probas = sorted(r["probabilites"].items(), key=lambda kv: kv[1])
    labels = [code for code, _ in probas]
    values = [p for _, p in probas]
    colors = [MAUVE if code == r["diagnostic_ml"] else MAUVE_SOFT for code in labels]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=colors,
        text=[f"{v:.0%}" for v in values], textposition="outside",
        hovertext=[DIAGNOSES[c] for c in labels], hoverinfo="text"))
    fig.add_vline(x=SEUIL_CONFIANCE, line_dash="dot", line_color=ROSE,
                  annotation_text=f"threshold {SEUIL_CONFIANCE:.0%}",
                  annotation_position="bottom right", annotation_font_size=10)
    fig.update_xaxes(range=[0, 1.15], tickformat=".0%", gridcolor=theme_colors(dark)["grid"])
    return base_layout(fig, dark, 230)


def contribution_figure(r, dark):
    contrib = sorted(r["contributions"].items(), key=lambda kv: kv[1])
    labels = [FEATURE_LABELS.get(f, f) for f, _ in contrib]
    values = [v for _, v in contrib]
    colors = [MAUVE if v > 0 else SLATE for v in values]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors,
                           text=[f"{v:+.2f}" for v in values], textposition="outside"))
    fig.add_vline(x=0, line_color=theme_colors(dark)["font"], line_width=1)
    pad = max(abs(v) for v in values) * 1.35 + 0.1
    fig.update_xaxes(range=[-pad, pad], gridcolor=theme_colors(dark)["grid"],
                     title=f"← against {r['diagnostic_ml']}   |   towards {r['diagnostic_ml']} →")
    return base_layout(fig, dark, 260)


# ---------------------------------------------------------------------------
# 4. Result panels (HTML)
# ---------------------------------------------------------------------------
def diagnosis_panel(r):
    code = r["diagnostic_ml"]
    confidence = r["confiance"]
    children = [
        html.Div("AI diagnosis", className="cs-overline"),
        html.Div([html.Span(DIAGNOSES.get(code, code), className="cs-diagnosis"),
                  dbc.Badge(code, className="cs-badge ms-2")]),
        html.Div(f"Confidence {confidence:.0%}", className="cs-muted mt-2"),
        dbc.Progress(value=confidence * 100, className="cs-progress mb-3"),
    ]
    if r["a_confirmer"]:
        children.append(dbc.Alert(
            f"Low confidence (< {SEUIL_CONFIANCE:.0%}): this diagnosis should be "
            "confirmed by a cardiologist.", color="warning", className="py-2"))

    rules = r["diagnostic_regles"]
    agree = rules == code
    children.append(html.Div([
        html.Span("Clinical rules: ", className="cs-muted"),
        html.Strong(f"{DIAGNOSES.get(rules, rules)} ({rules})"),
        html.Span(" — agrees" if agree else " — disagrees",
                  className="cs-agree" if agree else "cs-disagree"),
    ]))
    children.append(html.Div([
        html.Span("Segmentation uncertainty: ", className="cs-muted"),
        html.Strong(f"{r['incertitude_segmentation']:.3f}"),
        html.Span("  (higher = less reliable contours)", className="cs-muted small"),
    ]))
    if r.get("reference"):
        ref = r["reference"]
        children.append(html.Div([
            html.Span("ACDC reference diagnosis: ", className="cs-muted"),
            html.Strong(f"{DIAGNOSES.get(ref, ref)} ({ref})"),
        ], className="mt-1"))
    return children


def biomarker_table(r):
    bio = r["biomarqueurs"]
    rows = []
    for label, key, unit, is_abnormal, threshold in BIOMARKERS:
        value = bio.get(key)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            cell, flag = "—", False
        else:
            cell = f"{value:.2f}" if key in ("rapport_masse_myo_vol_vg", "bsa") else f"{value:.1f}"
            flag = bool(is_abnormal and is_abnormal(value))
        rows.append(html.Tr([
            html.Td(label),
            html.Td(cell, className="cs-abnormal" if flag else "text-end"),
            html.Td(unit, className="cs-muted"),
            html.Td(threshold, className="cs-muted small"),
        ]))
    header = html.Thead(html.Tr([html.Th("Biomarker"), html.Th("Value"),
                                 html.Th("Unit"), html.Th("Abnormal if")]))
    return dbc.Table([header, html.Tbody(rows)], size="sm", hover=True,
                     className="cs-table mb-0")


# ---------------------------------------------------------------------------
# 5. Layout
# ---------------------------------------------------------------------------
# DASH_PREFIX is "/app/" when the interface is served inside the API (main.py)
app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP],
           title="CardioSeg — Cardiac MRI AI",
           requests_pathname_prefix=os.environ.get("DASH_PREFIX", "/"))

navbar = dbc.Navbar(
    dbc.Container([
        html.Div([
            html.Span("♥", className="cs-logo me-2"),
            html.Span("CardioSeg", className="cs-brand"),
            html.Span("AI-assisted cardiac MRI analysis", className="cs-tagline ms-3"),
        ], className="d-flex align-items-center"),
        html.Div([
            html.Span("☀", className="me-2"),
            dbc.Switch(id="theme-switch", value=False, className="mb-0"),
            html.Span("☾", className="ms-1"),
        ], className="d-flex align-items-center"),
    ], fluid=True),
    className="cs-navbar mb-4",
)

demo_tab = html.Div([
    html.Label("Test patient (never seen during training)", className="cs-muted small mb-1"),
    dcc.Dropdown(id="patient-dropdown",
                 options=[{"label": p, "value": p} for p in TEST_PATIENTS],
                 value=TEST_PATIENTS[0] if TEST_PATIENTS else None,
                 clearable=False, className="mb-3"),
    dbc.Button("Run analysis", id="btn-demo", className="cs-btn w-100"),
], className="pt-3")

upload_tab = html.Div([
    html.Label("End-diastolic frame (ED)", className="cs-muted small mb-1"),
    dcc.Upload(id="upload-ed", children=html.Div("Drop or select a NIfTI file"),
               className="cs-upload mb-1"),
    html.Div(id="upload-ed-name", className="cs-muted small mb-2"),
    html.Label("End-systolic frame (ES)", className="cs-muted small mb-1"),
    dcc.Upload(id="upload-es", children=html.Div("Drop or select a NIfTI file"),
               className="cs-upload mb-1"),
    html.Div(id="upload-es-name", className="cs-muted small mb-2"),
    dbc.Row([
        dbc.Col([html.Label("Height (cm)", className="cs-muted small mb-1"),
                 dbc.Input(id="input-height", type="number", min=50, max=250, step=1)]),
        dbc.Col([html.Label("Weight (kg)", className="cs-muted small mb-1"),
                 dbc.Input(id="input-weight", type="number", min=10, max=300, step=0.5)]),
    ], className="mb-3"),
    dbc.Button("Run analysis", id="btn-upload", className="cs-btn w-100"),
    html.Div("Short-axis cine frames, .nii or .nii.gz. Height and weight are needed "
             "to index volumes by body surface area.", className="cs-muted small mt-2"),
], className="pt-3")

left = dbc.Col([
    dbc.Card(dbc.CardBody([
        html.H6("Patient", className="cs-card-title"),
        # The ACDC tab is disabled where the dataset is absent (online deployment)
        dbc.Tabs([
            dbc.Tab(demo_tab, tab_id="demo", disabled=not TEST_PATIENTS,
                    label="ACDC test set" if TEST_PATIENTS else "ACDC test set (local only)"),
            dbc.Tab(upload_tab, label="Upload NIfTI", tab_id="upload"),
        ], active_tab="demo" if TEST_PATIENTS else "upload"),
        html.Div(id="analysis-message", className="mt-3"),
    ]), className="cs-card mb-4"),
    dbc.Card(dbc.CardBody([
        html.H6("About", className="cs-card-title"),
        html.P("Segmentation: ensemble of 5 U-Nets (5-fold cross-validation). "
               "Diagnosis: logistic regression on 6 cardiac biomarkers, compared with "
               "guideline-based clinical rules.", className="small mb-2"),
        html.P("Test set (50 unseen patients): 92 % diagnostic accuracy from raw MRI.",
               className="small mb-2"),
        html.P("Research prototype — not a medical device, not for clinical use.",
               className="small cs-disclaimer mb-0"),
    ]), className="cs-card"),
], lg=3)

center = dbc.Col(dbc.Card(dbc.CardBody([
    html.H6("Images", className="cs-card-title"),
    dbc.Row([
        dbc.Col(dbc.RadioItems(id="phase-radio", inline=True, value="ed",
                               options=[{"label": "End-diastole", "value": "ed"},
                                        {"label": "End-systole", "value": "es"}]),
                width="auto"),
        dbc.Col(dbc.RadioItems(id="overlay-radio", inline=True, value="seg",
                               options=[{"label": "Segmentation", "value": "seg"},
                                        {"label": "Uncertainty", "value": "unc"},
                                        {"label": "None", "value": "none"}]),
                width="auto"),
    ], className="mb-2 justify-content-between"),
    dcc.Loading(dcc.Graph(id="image-graph", config={"displayModeBar": False}),
                color=MAUVE),
    html.Div("Slice (base → apex)", className="cs-muted small mt-2"),
    dcc.Slider(id="slice-slider", min=0, max=9, step=1, value=5,
               marks={0: "Base", 9: "Apex"}),
    html.Div([
        html.Span(className="cs-swatch", style={"background": MASK_COLORS[0]}), "Right ventricle",
        html.Span(className="cs-swatch ms-3", style={"background": MASK_COLORS[1]}), "Myocardium",
        html.Span(className="cs-swatch ms-3", style={"background": MASK_COLORS[2]}), "Left ventricle",
    ], className="small mt-2"),
]), className="cs-card"), lg=5)

right = dbc.Col([
    dbc.Card(dbc.CardBody([
        html.H6("Diagnosis", className="cs-card-title"),
        dcc.Loading(html.Div(id="diagnosis-panel",
                             children=html.Div("No analysis yet.", className="cs-muted")),
                    color=MAUVE),
        dcc.Graph(id="proba-graph", config={"displayModeBar": False}),
    ]), className="cs-card mb-4"),
    dbc.Card(dbc.CardBody([
        html.H6("Why this diagnosis? (SHAP contributions)", className="cs-card-title"),
        dcc.Graph(id="contrib-graph", config={"displayModeBar": False}),
    ]), className="cs-card mb-4"),
    dbc.Card(dbc.CardBody([
        html.H6("Biomarkers", className="cs-card-title"),
        html.Div(id="biomarker-table", children=html.Div("—", className="cs-muted")),
    ]), className="cs-card"),
], lg=4)

app.layout = html.Div([
    dcc.Store(id="result-key"),
    dcc.Store(id="theme-dummy"),
    navbar,
    dbc.Container(dbc.Row([left, center, right], className="g-4"), fluid=True,
                  className="pb-5"),
], className="cs-page")


# ---------------------------------------------------------------------------
# 6. Callbacks
# ---------------------------------------------------------------------------
# Day / night: switch the Bootstrap colour mode directly in the browser
app.clientside_callback(
    """
    function(dark) {
        document.documentElement.setAttribute('data-bs-theme', dark ? 'dark' : 'light');
        return window.dash_clientside.no_update;
    }
    """,
    Output("theme-dummy", "data"),
    Input("theme-switch", "value"),
)


@app.callback(Output("upload-ed-name", "children"), Input("upload-ed", "filename"))
def show_ed_name(name):
    return f"✓ {name}" if name else ""


@app.callback(Output("upload-es-name", "children"), Input("upload-es", "filename"))
def show_es_name(name):
    return f"✓ {name}" if name else ""


def read_uploaded_nifti(contents, filename):
    """Decode a dcc.Upload file and read it with the project's load_nifti."""
    data = base64.b64decode(contents.split(",", 1)[1])
    suffix = ".nii.gz" if filename.endswith(".gz") else ".nii"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(data)
        volume, spacing = load_nifti(path)
    return np.asarray(volume), tuple(float(s) for s in spacing)


def build_uploaded_patient(ed_contents, ed_name, es_contents, es_name, height, weight):
    if not (ed_contents and es_contents):
        raise ValueError("Please upload both the ED and the ES frames.")
    if not (height and weight):
        raise ValueError("Please enter the patient's height and weight.")
    image_ed, spacing_ed = read_uploaded_nifti(ed_contents, ed_name)
    image_es, spacing_es = read_uploaded_nifti(es_contents, es_name)
    if image_ed.ndim != 3 or image_ed.shape != image_es.shape:
        raise ValueError(f"ED and ES must be 3D volumes of the same shape "
                         f"(got {image_ed.shape} and {image_es.shape}).")
    if not np.allclose(spacing_ed, spacing_es):
        raise ValueError("ED and ES have different voxel spacings.")
    return {
        "id": "uploaded_patient",
        "image_ed": image_ed,
        "image_es": image_es,
        "spacing": spacing_ed,
        "info": {"Height": float(height), "Weight": float(weight),
                 "NbFrame": None, "ED": None, "ES": None},
    }


@app.callback(
    Output("result-key", "data"),
    Output("analysis-message", "children"),
    Output("slice-slider", "max"),
    Output("slice-slider", "value"),
    Output("slice-slider", "marks"),
    Input("btn-demo", "n_clicks"),
    Input("btn-upload", "n_clicks"),
    State("patient-dropdown", "value"),
    State("upload-ed", "contents"), State("upload-ed", "filename"),
    State("upload-es", "contents"), State("upload-es", "filename"),
    State("input-height", "value"), State("input-weight", "value"),
    prevent_initial_call=True,
)
def run_analysis(_demo, _upload, patient_id, ed_c, ed_n, es_c, es_n, height, weight):
    try:
        if ctx.triggered_id == "btn-demo":
            if not patient_id:
                raise ValueError("No test patient available (check ACDC_DIR in .env).")
            patient = load_patient(TEST_RAW_DIR / patient_id)
            reference = patient["info"].get("Group")
        else:
            patient = build_uploaded_patient(ed_c, ed_n, es_c, es_n, height, weight)
            reference = None

        r = analyze_patient(patient, MODELS, CLASSIFIER, DEVICE)
        r["reference"] = reference
    except Exception as e:  # shown to the user instead of crashing the app
        return (no_update, dbc.Alert(f"Analysis failed: {e}", color="danger", className="py-2"),
                no_update, no_update, no_update)

    key = uuid.uuid4().hex
    RESULTS[key] = r
    while len(RESULTS) > MAX_RESULTS:            # keep memory bounded
        RESULTS.pop(next(iter(RESULTS)))

    n = r["image_ed"].shape[2]
    message = dbc.Alert(f"Analysis complete: {r['id']}", color="success", className="py-2")
    return key, message, n - 1, n // 2, {0: "Base", n - 1: "Apex"}


@app.callback(
    Output("image-graph", "figure"),
    Input("result-key", "data"),
    Input("phase-radio", "value"),
    Input("overlay-radio", "value"),
    Input("slice-slider", "value"),
    Input("theme-switch", "value"),
)
def update_image(key, phase, overlay, k, dark):
    r = RESULTS.get(key)
    if r is None:
        return empty_figure(dark, 460)
    k = min(int(k or 0), r["image_ed"].shape[2] - 1)
    return image_figure(r, phase, overlay, k, dark)


@app.callback(
    Output("diagnosis-panel", "children"),
    Output("proba-graph", "figure"),
    Output("contrib-graph", "figure"),
    Output("biomarker-table", "children"),
    Input("result-key", "data"),
    Input("theme-switch", "value"),
)
def update_results(key, dark):
    r = RESULTS.get(key)
    if r is None:
        return (html.Div("No analysis yet.", className="cs-muted"),
                empty_figure(dark, 230, ""), empty_figure(dark, 260, ""),
                html.Div("—", className="cs-muted"))
    return (diagnosis_panel(r), proba_figure(r, dark), contribution_figure(r, dark),
            biomarker_table(r))


if __name__ == "__main__":
    # debug=False: the debug reloader would load the 5 U-Nets twice
    app.run(debug=False, port=8050)