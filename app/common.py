import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "app"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import CLEAN, MODEL, REPORTS
from src.features import LaptopFeatures
from src.pricing import short_name, to_spec
from src.segments import named_segments

LIGHT = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "grey": "#b9c4c8", "ink": "#0f2a33",
         "muted": "#51666e", "grid": "#e3eaed", "surface": "#ffffff"}
DARK = {"blue": "#338ced", "orange": "#e76624", "aqua": "#00a888", "grey": "#5f7a84", "ink": "#eaf2f4",
        "muted": "#a9bcc3", "grid": "#28444f", "surface": "#10242c"}
STATUS = {"good": ("#0aac23", "✓"), "warning": ("#fbb315", "!"), "critical": ("#dc3c3d", "✕")}

CSS = """
<style>
@font-face {font-family:"Anek Shelf"; src:url("app/static/anek-latin.woff2") format("woff2"),url("/app/static/anek-latin.woff2") format("woff2");
  font-weight:100 800; font-stretch:75% 125%; unicode-range:U+0000-00FF,U+2000-206F,U+2212}
@font-face {font-family:"Anek Shelf"; src:url("app/static/anek-latin-ext.woff2") format("woff2"),url("/app/static/anek-latin-ext.woff2") format("woff2");
  font-weight:100 800; font-stretch:75% 125%; unicode-range:U+0100-02BA,U+20A0-20AB,U+20AD-20C0}
[data-testid="stMainBlockContainer"] {max-width:1240px; padding-top:5rem; padding-bottom:3rem}
h1 {font-family:"Anek Shelf",sans-serif !important; font-stretch:80%; font-size:2.9rem !important; line-height:1 !important;
  letter-spacing:-.01em; padding-bottom:.2rem !important}
[data-testid="stMetricValue"], .shelf-price, .shelf-used, .tile-price {font-family:"Anek Shelf",sans-serif; font-stretch:80%; font-weight:700;
  font-variant-numeric:tabular-nums}
h3 {font-size:1.13rem !important; font-weight:700 !important}
.lead {font-size:1.08rem; line-height:1.5; max-width:62ch; opacity:.82; margin:0 0 .6rem}
.shelf {background:#ffd23f; color:#0f2a33; padding:1.25rem 1.4rem 1.15rem; border-radius:4px 4px 0 0; border-bottom:10px solid #0f2a33}
.shelf p {margin:0}
.shelf-name {font-weight:600; line-height:1.3}
.shelf-row {display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:.4rem 2rem; margin-top:.7rem}
.shelf-label {font-size:.95rem; line-height:1.2}
.shelf-price {font-size:clamp(3.4rem,8vw,5.4rem); line-height:.88; font-weight:800; letter-spacing:-.02em}
.shelf-used {font-size:2.3rem; line-height:.95}
.gauge {position:relative; height:3.7rem; margin:1.1rem .2rem 0}
.gauge-line {position:absolute; top:1.55rem; height:.5rem; left:0; right:0; background:rgba(15,42,51,.18); border-radius:.25rem}
.gauge-range {position:absolute; top:1.55rem; height:.5rem; background:#0f2a33; border-radius:.25rem}
.gauge-mark {position:absolute; top:.95rem; width:4px; height:1.7rem; margin-left:-2px; background:#0f2a33; outline:2px solid #ffd23f}
.gauge-ask {position:absolute; top:0; transform:translateX(-50%); font-weight:700; font-size:.92rem; white-space:nowrap; line-height:1.1}
.gauge-ask::after {content:""; display:block; margin:.12rem auto 0; width:0; border:.42rem solid transparent; border-top-color:#0f2a33; border-bottom:0}
.gauge-end {position:absolute; top:2.75rem; font-size:.88rem; white-space:nowrap}
.verdict {display:flex; gap:.8rem; align-items:flex-start; padding:.85rem 1.1rem; margin-top:0;
  background:color-mix(in srgb, var(--tone) 13%, transparent); border-left:6px solid var(--tone)}
.verdict-icon {flex:none; width:1.6rem; height:1.6rem; border-radius:50%; background:var(--tone); color:#0f2a33; font-weight:800; display:grid; place-items:center; line-height:1}
.verdict b {font-size:1.12rem} .verdict p {margin:0; line-height:1.4}
.tiles {display:grid; grid-template-columns:repeat(auto-fill,minmax(270px,1fr)); gap:1rem}
.tile {border:1px solid color-mix(in srgb, currentColor 20%, transparent); border-radius:4px; display:flex; flex-direction:column}
.tile-body {padding:.9rem 1rem .8rem; flex:1}
.tile-body h3 {font-size:1.1rem !important; margin:0 0 .35rem !important; padding:0 !important; line-height:1.25}
.tile-body p {margin:0; font-size:.95rem; line-height:1.45; opacity:.85}
.tile-foot {background:#ffd23f; color:#0f2a33; padding:.55rem 1rem .5rem; display:flex; justify-content:space-between; align-items:flex-end; gap:.6rem}
.tile-price {font-size:1.75rem; line-height:1} .tile-gap {font-size:.88rem; line-height:1.15; text-align:right}
@media (max-width:640px) {h1 {font-size:2.3rem !important} .shelf {padding:1rem}}
</style>
"""


def rupees(value):
    text = f"{abs(value):.0f}"
    head, tail = text[:-3], text[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ("-" if round(value) < 0 else "") + "₹" + ",".join(groups + [tail])


def signed(value):
    return ("+" if round(value) > 0 else "") + rupees(value)


@st.cache_data
def load_market():
    df = pd.read_csv(CLEAN, index_col="row_id")
    features = LaptopFeatures().fit(df).transform(df)
    view = df.assign(**{c: features[c] for c in features.columns}, segment=named_segments(features))
    view["Memory"] = view["Memory"].fillna("256GB SSD")
    view["Estimate"] = pd.read_csv(REPORTS / "listing_estimates.csv", index_col="row_id")["Estimate"]
    view["gap"] = view["Price"] / view["Estimate"] - 1
    view["name"] = [short_name(to_spec(row)) for row in view.to_dict("records")]
    return view


@st.cache_data
def load_reports():
    return (json.loads((REPORTS / "metrics.json").read_text()), pd.read_csv(REPORTS / "model_comparison.csv"),
            pd.read_csv(REPORTS / "test_predictions.csv"), pd.read_csv(REPORTS / "price_factors_shap.csv"))


@st.cache_resource
def load_model():
    return joblib.load(MODEL)


def start(title, lead):
    st.html(CSS)
    if not (MODEL.exists() and CLEAN.exists() and (REPORTS / "listing_estimates.csv").exists()):
        st.error("The trained model is missing. Run `python train.py` in the project folder, then reload this page.")
        st.stop()
    try:
        load_model()
    except Exception:
        st.error("The saved model was made with different library versions. Run `python train.py` once, then reload this page.")
        st.stop()
    st.title(title, anchor=False)
    st.html(f'<p class="lead">{html.escape(lead)}</p>')


def colors():
    try:
        return DARK if st.context.theme.type == "dark" else LIGHT
    except AttributeError:
        return LIGHT


def tidy(fig, title, height=360, x="", y="", legend=False):
    c = colors()
    font = {"family": "Anek Latin, sans-serif", "size": 14, "color": c["muted"]}
    fig.update_layout(template="none", title={"text": f"<b>{title}</b>", "font": {**font, "size": 18, "color": c["ink"]}, "x": 0, "xref": "container"},
                      height=height, margin={"l": 10, "r": 20, "t": 74 if legend else 48, "b": 46 if x else 12}, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=legend, font=font,
                      hoverlabel={"bgcolor": c["surface"], "bordercolor": c["grid"], "font": {**font, "color": c["ink"]}},
                      legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0, "xanchor": "left"})
    fig.update_xaxes(title=x, gridcolor=c["grid"], zeroline=False, automargin=True, title_standoff=8)
    fig.update_yaxes(title=y, gridcolor=c["grid"], zeroline=False, automargin=True, title_standoff=8, ticklabelstandoff=6)
    return fig


def bars(series, title, color=None, height=360, fmt=rupees, x=""):
    fig = go.Figure(go.Bar(x=series.values, y=series.index.astype(str), orientation="h", marker_color=color or colors()["blue"],
                           text=[fmt(v) for v in series.values], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{text}<extra></extra>"))
    fig = tidy(fig, title, height, x=x)
    fig.update_layout(bargap=0.35)
    fig.update_xaxes(range=[0, float(series.max()) * 1.2], showticklabels=False, showgrid=False)
    fig.update_yaxes(showgrid=False, type="category")
    return fig


def effect_bars(effects, title, x="", height=400):
    c = colors()
    effects = effects.sort_values(key=np.abs)
    fig = go.Figure(go.Bar(x=effects.values, y=effects.index, orientation="h",
                           marker_color=[c["blue"] if v >= 0 else c["orange"] for v in effects],
                           text=[signed(v) for v in effects], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{text}<extra></extra>"))
    fig = tidy(fig, title, height, x=x)
    reach = max(1000.0, float(effects.abs().max()))
    left, right = min(float(effects.min()), 0) - reach * 0.8, max(float(effects.max()), 0) + reach * 0.8
    fig.update_layout(bargap=0.35)
    fig.update_xaxes(range=[left, right], showticklabels=False, showgrid=False, zeroline=True, zerolinecolor=c["grey"])
    fig.update_yaxes(showgrid=False)
    return fig


def show(fig, key=None):
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False})


def shelf(name, price, low, high, used=None, used_label="", asking=None):
    marks = [low, high] + ([asking] if asking else [])
    left, right = min(marks) * 0.9, max(marks) * 1.06
    at = lambda v: f"{(v - left) / (right - left) * 100:.1f}%"
    big, small, second = (used, price, "New, list price") if used is not None else (price, None, "")
    label = used_label if used is not None else "Estimated list price"
    side = (f'<div><p class="shelf-label">{second}</p><p class="shelf-used">{rupees(small)}</p></div>' if small else "")
    ask = (f'<span class="gauge-ask" style="left:clamp(3.2rem,{at(asking)},calc(100% - 3.2rem))">Asking {rupees(asking)}</span>' if asking else "")
    st.html(f"""<div class="shelf"><p class="shelf-name">{html.escape(name)}</p>
      <div class="shelf-row"><div><p class="shelf-label">{html.escape(label)}</p><p class="shelf-price">{rupees(big)}</p></div>{side}</div>
      <div class="gauge" role="img" aria-label="Likely range {rupees(low)} to {rupees(high)}">
        <span class="gauge-line"></span><span class="gauge-range" style="left:{at(low)};right:calc(100% - {at(high)})"></span>
        <span class="gauge-mark" style="left:{at(big)}"></span>{ask}
        <span class="gauge-end" style="left:{at(low)}">{rupees(low)}</span>
        <span class="gauge-end" style="right:calc(100% - {at(high)})">{rupees(high)}</span></div></div>""")


def verdict(title, tone, text):
    color, icon = STATUS[tone]
    st.html(f'<div class="verdict" style="--tone:{color}" role="status"><span class="verdict-icon" aria-hidden="true">{icon}</span>'
            f'<p><b>{html.escape(title)}</b><br>{html.escape(text)}</p></div>')


def open_in_price_page(spec):
    st.session_state["spec"] = dict(spec)
    st.session_state["extra"] = {**st.session_state.get("extra", {}), "asking": None}
    st.session_state["load_spec"] = True
