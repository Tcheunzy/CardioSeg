"""CardioSeg — AI-assisted cardiac MRI analysis (Dash application).

Run from the project root:
    uv run python app/app.py
then open http://127.0.0.1:8050 in a browser.

Layout
    - a fixed header: CardioSeg, the two main tabs and the day / night switch;
    - "Analysis": patient (ACDC or upload), MRI viewer with toggleable layers,
      results in collapsible panels;
    - "HeartBot": the assistant, which talks about the patient currently analysed.

The app only *displays* what cardioseg.pipeline.analyze_patient returns, and HeartBot
only reads that same result through its read-only tools.
"""
import base64
import os
import tempfile
import uuid
from pathlib import Path

import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from dotenv import load_dotenv

from cardioseg.heartbot.agent import HeartBot
from cardioseg.io import load_nifti, load_patient
from cardioseg.labels import BIOMARKERS, DIAGNOSIS_LABELS, FEATURE_LABELS
from cardioseg.pipeline import SEUIL_CONFIANCE, analyze_patient
from cardioseg.resources import get_resources

# ---------------------------------------------------------------------------
# 1. Resources, loaded ONCE when the app starts
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]          # project root (cardioseg/)
load_dotenv(ROOT / ".env")
os.environ.setdefault("CARDIOSEG_MODELS_DIR", str(ROOT / "models"))
KNOWLEDGE_DIR = Path(os.environ.get("CARDIOSEG_KNOWLEDGE_DIR", ROOT / "knowledge"))

# Shared with the API: when both run in the same server, the models load only once
MODELS, CLASSIFIER, DEVICE = get_resources()

# Demo tab: only available where the ACDC data is (not on the online deployment)
TEST_RAW_DIR = Path(os.environ.get("ACDC_DIR", "")) / "testing"
if TEST_RAW_DIR.is_dir():
    TEST_PATIENTS = sorted(p.name for p in TEST_RAW_DIR.iterdir()
                           if p.is_dir() and p.name.startswith("patient"))
else:
    TEST_PATIENTS = []

# Analyses and HeartBot conversations are kept on the server (numpy arrays are too
# large for the browser). The browser only keeps a key pointing to the result.
RESULTS = {}
HEARTBOTS = {}
MAX_RESULTS = 10


def llm_available():
    """HeartBot can answer questions only if a Groq key is configured."""
    return bool(os.environ.get("GROQ_API_KEY"))


# ---------------------------------------------------------------------------
# 2. Labels and colours
# ---------------------------------------------------------------------------
BIO = {key: (label, unit, dec, test, thr) for key, label, unit, dec, test, thr in BIOMARKERS}

# The four headline biomarkers shown as cards above the viewer
KPIS = [("fe_vg", "LV ejection fraction", "bi-heart-pulse"),
        ("vol_vg_ed_idx", "LV volume (EDV, indexed)", "bi-droplet-half"),
        ("fe_vd", "RV ejection fraction", "bi-activity"),
        ("masse_myo_idx", "Myocardial mass (indexed)", "bi-bullseye")]

SUGGESTIONS = ["Explain the diagnosis",
               "Why does the model hesitate with the second hypothesis?",
               "Which biomarkers are abnormal?",
               "Is the segmentation reliable?"]

TOOL_NAMES = {"get_diagnosis": "diagnosis", "get_biomarkers": "biomarkers",
              "get_explanation": "SHAP explanation", "get_segmentation_quality": "segmentation",
              "get_model_info": "model performance", "search_guidelines": "reference sheets"}

MAUVE = "#8f80c2"
MAUVE_SOFT = "#d9d2ee"
ROSE = "#e07b9a"
SLATE = "#9fb4cc"

# Segmentation labels: 1 = RV, 2 = myocardium, 3 = LV
STRUCTURES = {1: ("Right ventricle", "#7fb7e6"),
              2: ("Myocardium", "#f2c46d"),
              3: ("Left ventricle", "#e57f9a")}


def diagnosis_name(code):
    return DIAGNOSIS_LABELS.get(code, code or "Unknown")


def is_missing(v):
    return v is None or (isinstance(v, float) and np.isnan(v))


def format_value(key, v):
    return "—" if is_missing(v) else f"{v:.{BIO[key][2]}f}"


def is_abnormal(key, v):
    test = BIO[key][3]
    return bool(test and not is_missing(v) and test(v))


def theme_colors(dark):
    return {"font": "#e8e4f2" if dark else "#2e2a3a",
            "grid": "#3a3646" if dark else "#ece8f4"}


def base_layout(fig, dark, height):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=theme_colors(dark)["font"], size=12))
    return fig


def empty_figure(dark, height, text=""):
    fig = go.Figure()
    if text:
        fig.add_annotation(text=text, showarrow=False, font=dict(size=13, color="#a39cb8"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return base_layout(fig, dark, height)


# ---------------------------------------------------------------------------
# 3. Figures
# ---------------------------------------------------------------------------
def image_figure(r, phase, layers, k, dark):
    """MRI slice with the selected layers (structures and / or uncertainty) on top."""
    img = r[f"image_{phase}"][:, :, k]
    fig = go.Figure(go.Heatmap(z=img, colorscale="gray", showscale=False, hoverinfo="skip"))

    mask = r[f"pred_{phase}"][:, :, k]
    for label, (name, color) in STRUCTURES.items():
        if str(label) in layers:
            m = np.where(mask == label, 1.0, np.nan)          # other pixels transparent
            fig.add_trace(go.Heatmap(z=m, colorscale=[[0, color], [1, color]], opacity=0.55,
                                     showscale=False, hoverinfo="skip", name=name))

    if "unc" in layers:
        u = r[f"incert_{phase}"][:, :, k].astype(float)
        u[u < 0.02] = np.nan                                   # hide near-certain pixels
        fig.add_trace(go.Heatmap(
            z=u, zmin=0, zmax=0.8, colorscale="Magma", opacity=0.85,
            colorbar=dict(title=dict(text="Uncertainty", font=dict(color="#e8e4f2")),
                          tickfont=dict(color="#e8e4f2"), thickness=10, len=0.6),
            hovertemplate="uncertainty %{z:.2f}<extra></extra>"))

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, autorange="reversed", scaleanchor="x")
    return base_layout(fig, dark, 470)


def proba_figure(r, dark):
    probas = sorted(r["probabilites"].items(), key=lambda kv: kv[1])
    labels = [code for code, _ in probas]
    values = [p for _, p in probas]
    colors = [MAUVE if code == r["diagnostic_ml"] else MAUVE_SOFT for code in labels]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=colors,
        text=[f"{v:.0%}" for v in values], textposition="outside",
        hovertext=[diagnosis_name(c) for c in labels], hoverinfo="text"))
    fig.add_vline(x=SEUIL_CONFIANCE, line_dash="dot", line_color=ROSE,
                  annotation_text=f"threshold {SEUIL_CONFIANCE:.0%}",
                  annotation_position="bottom right", annotation_font_size=10)
    fig.update_xaxes(range=[0, 1.15], tickformat=".0%", gridcolor=theme_colors(dark)["grid"])
    return base_layout(fig, dark, 210)


def contribution_figure(contributions, code, dark):
    contrib = sorted(contributions.items(), key=lambda kv: kv[1])
    labels = [FEATURE_LABELS.get(f, f) for f, _ in contrib]
    values = [v for _, v in contrib]
    colors = [MAUVE if v > 0 else SLATE for v in values]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors,
                           text=[f"{v:+.2f}" for v in values], textposition="outside"))
    fig.add_vline(x=0, line_color=theme_colors(dark)["font"], line_width=1)
    pad = max(abs(v) for v in values) * 1.35 + 0.1
    fig.update_xaxes(range=[-pad, pad], gridcolor=theme_colors(dark)["grid"],
                     title=dict(text=f"← against {code}   |   towards {code} →",
                                font=dict(size=11)))
    return base_layout(fig, dark, 250)


# ---------------------------------------------------------------------------
# 4. Building blocks (HTML)
# ---------------------------------------------------------------------------
def kpi_card(key, label, icon, r=None):
    value = r["biomarqueurs"].get(key) if r else None
    unit = BIO[key][1]
    if r is None or is_missing(value):
        badge = html.Span("—", className="cs-status cs-status-none")
    elif is_abnormal(key, value):
        badge = html.Span(f"abnormal ({BIO[key][4]})", className="cs-status cs-status-bad")
    else:
        badge = html.Span("normal", className="cs-status cs-status-ok")
    return html.Div([
        html.Div(html.I(className=f"bi {icon}"), className="cs-kpi-icon"),
        html.Div([
            html.Div(label, className="cs-kpi-label"),
            html.Div([html.Span(format_value(key, value), className="cs-kpi-value"),
                      html.Span(unit, className="cs-kpi-unit")]),
            badge,
        ]),
    ], className="cs-kpi")


def kpi_row(r=None):
    return dbc.Row([dbc.Col(kpi_card(key, label, icon, r), xs=6, xl=3)
                    for key, label, icon in KPIS], className="g-3")


def diagnosis_panel(r):
    code = r["diagnostic_ml"]
    confidence = r["confiance"]
    children = [
        html.Div("AI diagnosis", className="cs-overline"),
        html.Div([html.Span(diagnosis_name(code), className="cs-diagnosis"),
                  html.Span(code, className="cs-chip ms-2")]),
        html.Div([html.Span("Confidence", className="cs-muted"),
                  html.Strong(f"{confidence:.0%}")],
                 className="d-flex justify-content-between mt-2 small"),
        dbc.Progress(value=confidence * 100, className="cs-progress mb-3"),
    ]
    if r["a_confirmer"]:
        children.append(html.Div([
            html.I(className="bi bi-exclamation-triangle me-2"),
            f"Confidence below {SEUIL_CONFIANCE:.0%}: to be confirmed by a cardiologist.",
        ], className="cs-alert mb-3"))

    rows = []
    if r.get("diagnostic_alternatif"):
        alt = r["diagnostic_alternatif"]
        rows.append(("Second hypothesis",
                     f"{diagnosis_name(alt)} ({r['probabilites'][alt]:.0%})", None))
    rules = r["diagnostic_regles"]
    agree = rules == code
    rows.append(("Clinical rules", f"{diagnosis_name(rules)} ({rules})",
                 ("agrees", "cs-agree") if agree else ("disagrees", "cs-disagree")))
    if r.get("reference"):
        rows.append(("ACDC reference", f"{diagnosis_name(r['reference'])} ({r['reference']})",
                     None))
    for label, value, flag in rows:
        children.append(html.Div([
            html.Span(label, className="cs-muted"),
            html.Span([html.Strong(value),
                       html.Span(f" · {flag[0]}", className=flag[1]) if flag else None]),
        ], className="cs-kv"))
    return children


def biomarker_table(r):
    rows = []
    for key, label, unit, _dec, _test, threshold in BIOMARKERS:
        value = r["biomarqueurs"].get(key)
        flag = is_abnormal(key, value)
        rows.append(html.Tr([
            html.Td(label),
            html.Td(format_value(key, value), className="cs-abnormal" if flag else "text-end"),
            html.Td(unit, className="cs-muted"),
            html.Td(threshold or "", className="cs-muted small"),
        ]))
    header = html.Thead(html.Tr([html.Th("Biomarker"), html.Th("Value", className="text-end"),
                                 html.Th("Unit"), html.Th("Abnormal if")]))
    return dbc.Table([header, html.Tbody(rows)], size="sm", hover=True,
                     className="cs-table mb-0")


def quality_panel(r):
    score = r["incertitude_segmentation"]
    return [
        html.Div([html.Span("Mean uncertainty", className="cs-muted"),
                  html.Strong(f"{score:.3f}")], className="cs-kv"),
        html.Div([html.Span("Range on the test set", className="cs-muted"),
                  html.Strong("0.05 – 0.15")], className="cs-kv"),
        html.P("Disagreement between the 5 U-Nets. A higher value means less reliable "
               "contours (correlation with the Dice score on the test set: ρ = −0.43). "
               "There is no validated alert threshold: look at the uncertainty layer "
               "in the viewer to see where the models disagree.",
               className="small cs-muted mt-2 mb-0"),
    ]


def explanation_panel(r, dark):
    code = r["diagnostic_ml"]
    children = [
        html.P(f"How each biomarker pushes the model towards or away from {code}.",
               className="small cs-muted mb-1"),
        dcc.Graph(figure=contribution_figure(r["contributions"], code, dark),
                  config={"displayModeBar": False}),
    ]
    if r.get("contributions_alternatif"):
        alt = r["diagnostic_alternatif"]
        children += [
            html.P(f"Same for the second hypothesis ({alt}).",
                   className="small cs-muted mb-1 mt-3"),
            dcc.Graph(figure=contribution_figure(r["contributions_alternatif"], alt, dark),
                      config={"displayModeBar": False}),
        ]
    return children


def placeholder(text="Run an analysis to see this section."):
    return html.Div(text, className="cs-muted small")


# --- HeartBot -------------------------------------------------------------
def mascot(size="md"):
    return html.Img(src=app.get_asset_url("heartbot.svg"), alt="HeartBot",
                    className=f"cs-mascot cs-mascot-{size}")


def message_bubble(m):
    if m["role"] == "user":
        return html.Div(html.Div(m["text"], className="cs-bubble cs-bubble-user"),
                        className="cs-msg cs-msg-user")

    footer = []
    if m.get("kind") == "answer":
        if m.get("verified"):
            footer.append(html.Span([html.I(className="bi bi-patch-check me-1"),
                                     "Figures checked against the analysis"],
                                    className="cs-verified"))
        else:
            footer.append(html.Span([html.I(className="bi bi-shield-exclamation me-1"),
                                     "Answer withheld: its figures could not be verified"],
                                    className="cs-unverified"))
        tools = list(dict.fromkeys(TOOL_NAMES.get(t, t) for t in m.get("tools", [])))
        if tools:
            footer.append(html.Span("Sources: " + ", ".join(tools), className="cs-sources"))
    elif m.get("kind") == "error":
        footer.append(html.Span([html.I(className="bi bi-x-octagon me-1"), "Error"],
                                className="cs-unverified"))

    return html.Div([
        mascot("sm"),
        html.Div([dcc.Markdown(m["text"], className="cs-md"),
                  html.Div(footer, className="cs-bubble-footer") if footer else None],
                 className="cs-bubble cs-bubble-bot"),
    ], className="cs-msg cs-msg-bot")


def welcome_message(r):
    if r is None:
        text = ("Hello, I am **HeartBot**. Run an analysis in the *Analysis* tab, "
                "then come back: I will answer your questions about that patient.")
    else:
        text = (f"Hello, I am **HeartBot**. I can explain the analysis of **{r['id']}**: "
                "the diagnosis, the biomarkers, the segmentation quality, or write the report. "
                "I only use the results of the analysis, and I never give treatments.")
    return {"role": "bot", "kind": "welcome", "text": text}


def patient_summary(r):
    if r is None:
        return html.Div([html.I(className="bi bi-hourglass me-2"), "No patient analysed yet."],
                        className="cs-muted small")
    code = r["diagnostic_ml"]
    items = [
        html.Div([html.Span("Patient", className="cs-muted"), html.Strong(r["id"])],
                 className="cs-kv"),
        html.Div([html.Span("AI diagnosis", className="cs-muted"),
                  html.Strong(f"{diagnosis_name(code)} ({r['confiance']:.0%})")],
                 className="cs-kv"),
    ]
    if r["a_confirmer"]:
        items.append(html.Div([html.I(className="bi bi-exclamation-triangle me-2"),
                               "To be confirmed"], className="cs-alert mt-2"))
    return items


# ---------------------------------------------------------------------------
# 5. Layout
# ---------------------------------------------------------------------------
# DASH_PREFIX is "/app/" when the interface is served inside the API (main.py)
app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.icons.BOOTSTRAP],
           title="CardioSeg — Cardiac MRI AI",
           requests_pathname_prefix=os.environ.get("DASH_PREFIX", "/"))

header = html.Header(html.Div([
    html.Div([
        html.Div(html.I(className="bi bi-heart-pulse-fill"), className="cs-logo"),
        html.Div([html.Div("CardioSeg", className="cs-brand"),
                  html.Div("AI-assisted cardiac MRI analysis", className="cs-tagline")]),
    ], className="d-flex align-items-center gap-3"),
    dbc.RadioItems(
        id="main-tab", value="analysis",
        options=[{"label": html.Span([html.I(className="bi bi-grid-1x2 me-2"), "Analysis"]),
                  "value": "analysis"},
                 {"label": html.Span([html.Img(src=app.get_asset_url("heartbot.svg"),
                                               className="cs-tab-mascot me-2"), "HeartBot"]),
                  "value": "heartbot"}],
        className="cs-segmented", inputClassName="btn-check",
        labelClassName="cs-segmented-btn", labelCheckedClassName="active"),
    html.Div([
        html.I(className="bi bi-sun"),
        dbc.Switch(id="theme-switch", value=False, className="mb-0 ms-2"),
        html.I(className="bi bi-moon-stars"),
    ], className="cs-theme d-flex align-items-center"),
], className="cs-header-inner"), className="cs-header")

# --- Analysis page --------------------------------------------------------
demo_tab = html.Div([
    html.Label("Test patient (never seen during training)", className="cs-label"),
    dcc.Dropdown(id="patient-dropdown",
                 options=[{"label": p, "value": p} for p in TEST_PATIENTS],
                 value=TEST_PATIENTS[0] if TEST_PATIENTS else None,
                 clearable=False, className="mb-3"),
    dbc.Button([html.I(className="bi bi-play-fill me-1"), "Run analysis"],
               id="btn-demo", className="cs-btn w-100"),
], className="pt-3")

upload_tab = html.Div([
    html.Label("End-diastolic frame (ED)", className="cs-label"),
    dcc.Upload(id="upload-ed", className="cs-upload mb-1",
               children=html.Div([html.I(className="bi bi-cloud-arrow-up me-2"),
                                  "Drop or select a NIfTI file"])),
    html.Div(id="upload-ed-name", className="cs-file-name mb-2"),
    html.Label("End-systolic frame (ES)", className="cs-label"),
    dcc.Upload(id="upload-es", className="cs-upload mb-1",
               children=html.Div([html.I(className="bi bi-cloud-arrow-up me-2"),
                                  "Drop or select a NIfTI file"])),
    html.Div(id="upload-es-name", className="cs-file-name mb-2"),
    dbc.Row([
        dbc.Col([html.Label("Height (cm)", className="cs-label"),
                 dbc.Input(id="input-height", type="number", min=50, max=250, step=1)]),
        dbc.Col([html.Label("Weight (kg)", className="cs-label"),
                 dbc.Input(id="input-weight", type="number", min=10, max=300, step=0.5)]),
    ], className="mb-3 g-2"),
    dbc.Button([html.I(className="bi bi-play-fill me-1"), "Run analysis"],
               id="btn-upload", className="cs-btn w-100"),
    html.Div("Short-axis cine frames, .nii or .nii.gz. Height and weight are needed "
             "to index volumes by body surface area.", className="cs-muted small mt-2"),
], className="pt-3")

patient_card = html.Div([
    html.Div([html.I(className="bi bi-person-vcard me-2"), "Patient"], className="cs-card-title"),
    # The ACDC tab is disabled where the dataset is absent (online deployment)
    dbc.Tabs([
        dbc.Tab(demo_tab, tab_id="demo", disabled=not TEST_PATIENTS,
                label="ACDC test set" if TEST_PATIENTS else "ACDC (local only)"),
        dbc.Tab(upload_tab, label="Upload NIfTI", tab_id="upload"),
    ], active_tab="demo" if TEST_PATIENTS else "upload", className="cs-tabs"),
    html.Div(id="analysis-message", className="mt-3"),
], className="cs-card")

about_card = html.Div([
    html.Div([html.I(className="bi bi-info-circle me-2"), "About the models"],
             className="cs-card-title"),
    html.Div([html.Span("Segmentation", className="cs-muted"), html.Strong("5 U-Nets")],
             className="cs-kv"),
    html.Div([html.Span("Diagnosis", className="cs-muted"), html.Strong("Logistic regression")],
             className="cs-kv"),
    html.Div([html.Span("Test accuracy", className="cs-muted"), html.Strong("92 % (50 patients)")],
             className="cs-kv"),
    html.P("Research prototype — not a medical device, not for clinical use.",
           className="small cs-disclaimer mt-2 mb-0"),
], className="cs-card")

viewer_card = html.Div([
    html.Div([
        html.Div([html.I(className="bi bi-image me-2"), "MRI viewer"],
                 className="cs-card-title mb-0"),
        dbc.RadioItems(id="phase-radio", value="ed",
                       options=[{"label": "End-diastole", "value": "ed"},
                                {"label": "End-systole", "value": "es"}],
                       className="cs-segmented cs-segmented-sm", inputClassName="btn-check",
                       labelClassName="cs-segmented-btn", labelCheckedClassName="active"),
    ], className="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-3"),
    html.Div([
        html.Span("Layers", className="cs-label me-2 mb-0"),
        dbc.Checklist(
            id="layer-checklist", value=["1", "2", "3"], inline=True,
            options=[{"label": html.Span([html.Span(className="cs-swatch",
                                                    style={"background": color}), name]),
                      "value": str(label)} for label, (name, color) in STRUCTURES.items()]
            + [{"label": html.Span([html.Span(className="cs-swatch cs-swatch-unc"),
                                    "Uncertainty"]), "value": "unc"}],
            className="cs-layers", inputClassName="btn-check",
            labelClassName="cs-layer-btn", labelCheckedClassName="active"),
    ], className="d-flex align-items-center flex-wrap mb-3"),
    html.Div(dcc.Loading(dcc.Graph(id="image-graph", config={"displayModeBar": False}),
                         color=MAUVE), className="cs-viewer"),
    html.Div([html.Span("Base", className="cs-muted small"),
              html.Span(id="slice-label", className="cs-muted small"),
              html.Span("Apex", className="cs-muted small")],
             className="d-flex justify-content-between mt-3 mb-1"),
    dcc.Slider(id="slice-slider", min=0, max=9, step=1, value=5, marks=None,
               allow_direct_input=False),
], className="cs-card cs-viewer-card")

results_accordion = dbc.Accordion([
    dbc.AccordionItem(html.Div(id="diagnosis-panel", children=placeholder()),
                      title=html.Span([html.I(className="bi bi-clipboard2-pulse me-2"),
                                       "Diagnosis"]), item_id="diag"),
    dbc.AccordionItem(dcc.Graph(id="proba-graph", config={"displayModeBar": False}),
                      title=html.Span([html.I(className="bi bi-bar-chart me-2"),
                                       "Class probabilities"]), item_id="proba"),
    dbc.AccordionItem(html.Div(id="explanation-panel", children=placeholder()),
                      title=html.Span([html.I(className="bi bi-lightbulb me-2"),
                                       "Why this diagnosis? (SHAP)"]), item_id="shap"),
    dbc.AccordionItem(html.Div(id="biomarker-table", children=placeholder()),
                      title=html.Span([html.I(className="bi bi-table me-2"), "Biomarkers"]),
                      item_id="bio"),
    dbc.AccordionItem(html.Div(id="quality-panel", children=placeholder()),
                      title=html.Span([html.I(className="bi bi-bullseye me-2"),
                                       "Segmentation quality"]), item_id="quality"),
], active_item=["diag", "proba"], always_open=True, className="cs-accordion")

analysis_page = html.Div([
    html.Div(kpi_row(), id="kpi-row", className="mb-4"),
    dbc.Row([
        dbc.Col([patient_card, html.Div(className="mb-4"), about_card], lg=3),
        dbc.Col(viewer_card, lg=5),
        dbc.Col(results_accordion, lg=4),
    ], className="g-4"),
], id="page-analysis")

# --- HeartBot page --------------------------------------------------------
assistant_card = html.Div([
    html.Div([html.Div(className="cs-orb"), mascot("lg")], className="cs-orb-wrap"),
    html.Div("HeartBot", className="cs-bot-name"),
    html.Div("Your assistant for the patient being analysed", className="cs-muted small mb-3"),
    html.Div(id="bot-patient", className="cs-bot-patient text-start"),
    html.Div("Structured report", className="cs-label mt-3"),
    html.Div([
        dbc.Button([html.I(className="bi bi-file-earmark-text me-1"), "Français"],
                   id="btn-report-fr", className="cs-btn-soft flex-fill"),
        dbc.Button([html.I(className="bi bi-file-earmark-text me-1"), "English"],
                   id="btn-report-en", className="cs-btn-soft flex-fill"),
    ], className="d-flex gap-2"),
    html.Div(id="llm-status", className="mt-3"),
    html.P("HeartBot reads the analysis results only. It does not compute anything itself, "
           "and every figure in its answers is checked automatically.",
           className="small cs-muted mt-3 mb-0"),
], className="cs-card cs-assistant text-center")

chat_card = html.Div([
    html.Div([html.Img(src=app.get_asset_url("heartbot.svg"), className="cs-tab-mascot me-2"),
              "Conversation"], className="cs-card-title"),
    html.Div(id="chat-messages", className="cs-chat"),
    html.Div([html.Span(), html.Span(), html.Span()], id="typing",
             className="cs-typing", style={"display": "none"}),
    html.Div([dbc.Button(s, id={"type": "suggestion", "index": i}, className="cs-suggestion")
              for i, s in enumerate(SUGGESTIONS)], className="cs-suggestions"),
    html.Div([
        dbc.Input(id="chat-input", placeholder="Ask HeartBot about this patient…",
                  autocomplete="off", debounce=False, className="cs-chat-input"),
        dbc.Button(html.I(className="bi bi-send-fill"), id="btn-send",
                   className="cs-btn cs-send", title="Send"),
    ], className="cs-composer"),
], className="cs-card cs-chat-card")

heartbot_page = html.Div(
    dbc.Row([dbc.Col(assistant_card, lg=4, xl=3), dbc.Col(chat_card, lg=8, xl=9)],
            className="g-4"),
    id="page-heartbot", style={"display": "none"})

app.layout = html.Div([
    dcc.Store(id="result-key"),
    dcc.Store(id="chat-store", data=[]),
    dcc.Store(id="pending-question"),
    dcc.Store(id="theme-dummy"),
    dcc.Store(id="scroll-dummy"),
    header,
    html.Main([analysis_page, heartbot_page], className="cs-main"),
], className="cs-page")


# ---------------------------------------------------------------------------
# 6. Callbacks — page chrome (run in the browser, no server round trip)
# ---------------------------------------------------------------------------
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

app.clientside_callback(
    """
    function(tab) {
        const show = {display: 'block'}, hide = {display: 'none'};
        return tab === 'heartbot' ? [hide, show] : [show, hide];
    }
    """,
    Output("page-analysis", "style"),
    Output("page-heartbot", "style"),
    Input("main-tab", "value"),
)

# Keep the latest message visible
app.clientside_callback(
    """
    function(children) {
        setTimeout(function() {
            const el = document.getElementById('chat-messages');
            if (el) { el.scrollTop = el.scrollHeight; }
        }, 50);
        return window.dash_clientside.no_update;
    }
    """,
    Output("scroll-dummy", "data"),
    Input("chat-messages", "children"),
)


@app.callback(Output("upload-ed-name", "children"), Input("upload-ed", "filename"))
def show_ed_name(name):
    return [html.I(className="bi bi-check-circle me-1"), name] if name else ""


@app.callback(Output("upload-es-name", "children"), Input("upload-es", "filename"))
def show_es_name(name):
    return [html.I(className="bi bi-check-circle me-1"), name] if name else ""


# ---------------------------------------------------------------------------
# 7. Callbacks — analysis
# ---------------------------------------------------------------------------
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
        return (no_update,
                html.Div([html.I(className="bi bi-x-circle me-2"), f"Analysis failed: {e}"],
                         className="cs-alert cs-alert-danger"),
                no_update, no_update)

    key = uuid.uuid4().hex
    RESULTS[key] = r
    while len(RESULTS) > MAX_RESULTS:            # keep memory bounded
        old = next(iter(RESULTS))
        RESULTS.pop(old)
        HEARTBOTS.pop(old, None)

    n = r["image_ed"].shape[2]
    message = html.Div([html.I(className="bi bi-check-circle me-2"),
                        f"Analysis complete: {r['id']}"], className="cs-alert cs-alert-ok")
    return key, message, n - 1, n // 2


@app.callback(
    Output("image-graph", "figure"),
    Output("slice-label", "children"),
    Input("result-key", "data"),
    Input("phase-radio", "value"),
    Input("layer-checklist", "value"),
    Input("slice-slider", "value"),
    Input("theme-switch", "value"),
)
def update_image(key, phase, layers, k, dark):
    r = RESULTS.get(key)
    if r is None:
        return empty_figure(dark, 470, "Select or upload a patient, then run the analysis"), ""
    n = r["image_ed"].shape[2]
    k = min(int(k or 0), n - 1)
    return image_figure(r, phase, layers or [], k, dark), f"Slice {k + 1} / {n}"


@app.callback(
    Output("kpi-row", "children"),
    Output("diagnosis-panel", "children"),
    Output("proba-graph", "figure"),
    Output("explanation-panel", "children"),
    Output("biomarker-table", "children"),
    Output("quality-panel", "children"),
    Input("result-key", "data"),
    Input("theme-switch", "value"),
)
def update_results(key, dark):
    r = RESULTS.get(key)
    if r is None:
        return (kpi_row(), placeholder(), empty_figure(dark, 210, "No analysis yet"),
                placeholder(), placeholder(), placeholder())
    return (kpi_row(r), diagnosis_panel(r), proba_figure(r, dark), explanation_panel(r, dark),
            biomarker_table(r), quality_panel(r))


# ---------------------------------------------------------------------------
# 8. Callbacks — HeartBot
# ---------------------------------------------------------------------------
def get_bot(key):
    """One HeartBot per analysis: it can only read the result it was created with."""
    if key not in HEARTBOTS:
        HEARTBOTS[key] = HeartBot(RESULTS[key], knowledge_dir=KNOWLEDGE_DIR)
    return HEARTBOTS[key]


@app.callback(
    Output("bot-patient", "children"),
    Output("llm-status", "children"),
    Input("result-key", "data"),
)
def update_assistant_card(key):
    if llm_available():
        status = html.Span([html.Span(className="cs-dot cs-dot-ok"), "Online"],
                           className="cs-llm-status")
    else:
        status = html.Span([html.Span(className="cs-dot cs-dot-off"),
                            "Questions unavailable (no GROQ_API_KEY) · reports still work"],
                           className="cs-llm-status")
    return patient_summary(RESULTS.get(key)), status


@app.callback(
    Output("chat-store", "data"),
    Output("chat-input", "value"),
    Output("pending-question", "data"),
    Input("result-key", "data"),
    Input("btn-send", "n_clicks"),
    Input("chat-input", "n_submit"),
    Input("btn-report-fr", "n_clicks"),
    Input("btn-report-en", "n_clicks"),
    Input({"type": "suggestion", "index": ALL}, "n_clicks"),
    State("chat-input", "value"),
    State("chat-store", "data"),
)
def chat_input(key, _send, _submit, _fr, _en, _suggestions, text, messages):
    """Step 1: show the physician's message at once (the answer comes in step 2)."""
    trigger = ctx.triggered_id
    r = RESULTS.get(key)

    # New analysis (or first load): a fresh conversation about the new patient
    if trigger in (None, "result-key"):
        return [welcome_message(r)], "", None

    # Pattern-matching buttons also fire when they are first rendered (n_clicks = None)
    if isinstance(trigger, dict) and not ctx.triggered[0]["value"]:
        return no_update, no_update, no_update

    messages = list(messages or [])
    if r is None:
        messages.append({"role": "bot", "kind": "info",
                         "text": "Please run an analysis first, in the *Analysis* tab."})
        return messages, "", None

    # The report is written by code (no LLM): it is instantaneous
    if trigger in ("btn-report-fr", "btn-report-en"):
        langue = "fr" if trigger == "btn-report-fr" else "en"
        messages.append({"role": "user",
                         "text": "Compte rendu" if langue == "fr" else "Report"})
        out = get_bot(key).report(langue)
        messages.append({"role": "bot", "kind": "answer", "text": out["answer"],
                         "verified": out["verified"], "tools": out["tools_used"]})
        return messages, "", None

    question = SUGGESTIONS[trigger["index"]] if isinstance(trigger, dict) else (text or "").strip()
    if not question:
        return no_update, no_update, no_update
    messages.append({"role": "user", "text": question})

    if not llm_available():
        messages.append({"role": "bot", "kind": "info",
                         "text": "Questions are unavailable on this server: no `GROQ_API_KEY` "
                                 "is configured. The structured report still works."})
        return messages, "", None

    # uuid: asking the same question twice must still trigger step 2
    return messages, "", {"key": key, "question": question, "id": uuid.uuid4().hex}


@app.callback(
    Output("chat-store", "data", allow_duplicate=True),
    Input("pending-question", "data"),
    State("chat-store", "data"),
    running=[(Output("typing", "style"), {"display": "flex"}, {"display": "none"}),
             (Output("btn-send", "disabled"), True, False)],
    prevent_initial_call=True,
)
def chat_answer(pending, messages):
    """Step 2: HeartBot answers (several seconds: LLM + tools + checks)."""
    if not pending or pending["key"] not in RESULTS:
        return no_update
    messages = list(messages or [])
    try:
        out = get_bot(pending["key"]).ask(pending["question"])
    except Exception as e:  # network, quota, invalid key...
        messages.append({"role": "bot", "kind": "error",
                         "text": f"HeartBot could not answer ({type(e).__name__}). "
                                 "Please try again in a moment."})
        return messages
    messages.append({"role": "bot", "kind": "answer", "text": out["answer"],
                     "verified": out["verified"], "tools": out["tools_used"]})
    return messages


@app.callback(Output("chat-messages", "children"), Input("chat-store", "data"))
def render_chat(messages):
    return [message_bubble(m) for m in messages or []]


if __name__ == "__main__":
    # debug=False: the debug reloader would load the 5 U-Nets twice
    app.run(debug=False, port=8050)
