import html

import plotly.graph_objects as go
import streamlit as st

from common import (colors, effect_bars, bars, load_market, load_model, load_reports, rupees, shelf, show, signed, start,
                    tidy, verdict)
from src.pricing import PRESETS, deal_check, estimate, reasons, short_name, to_row, upgrades, value_over_time
from src.resale import CONDITION, FIRST_YEAR_DROP, LATER_YEAR_DROP, used_price

start("What is this laptop worth?", "Choose the specifications. Add the seller's price to check whether the deal is fair.")

market = load_market()
bundle = load_model()
metrics = load_reports()[0]
state = st.session_state
FIELDS = list(PRESETS["Student"])
EXTRA = {"age": 2.0, "condition": "Good", "asking": None, "first": int(FIRST_YEAR_DROP * 100), "later": int(LATER_YEAR_DROP * 100)}


def fill(spec):
    for field in FIELDS:
        state[f"w_{field}"] = spec[field]


def use_preset():
    if state.get("w_preset"):
        fill(PRESETS[state["w_preset"]])


saved = state.get("spec", PRESETS["Student"])
if state.pop("load_spec", False) or "w_Company" not in state:
    fill(saved)
for name, value in (EXTRA | state.get("extra", {})).items():
    state.setdefault(f"w_{name}", value)


def options(column):
    found = market[column].value_counts().index.tolist()
    current = state[f"w_{column}"]
    return found if current in found else [current] + found


form, answer = st.columns([1, 1.3], gap="large")
with form:
    st.pills("Start from a typical laptop", list(PRESETS), key="w_preset", on_change=use_preset)
    a, b = st.columns(2)
    a.selectbox("Brand", options("Company"), key="w_Company")
    b.selectbox("Laptop type", options("TypeName"), key="w_TypeName")
    st.selectbox("Processor", options("Cpu"), key="w_Cpu", help="Type to search, for example 8250U")
    st.selectbox("Graphics card", options("Gpu"), key="w_Gpu")
    a, b = st.columns([1, 1.6])
    a.selectbox("RAM", sorted({int(r) for r in market["Ram"]} | {state["w_Ram"]}), key="w_Ram", format_func="{} GB".format)
    b.selectbox("Storage", options("Memory"), key="w_Memory")

    st.markdown("**Age, condition and price asked**")
    a, b = st.columns(2)
    a.slider("Age in years", 0.0, 8.0, step=0.5, key="w_age", format="%g")
    b.selectbox("Condition", list(CONDITION), key="w_condition")
    st.number_input("Seller's asking price (₹)", min_value=500, max_value=1000000, step=500, key="w_asking", placeholder="Optional")

    with st.expander("Screen, weight and operating system"):
        a, b = st.columns(2)
        sizes = market["ScreenResolution"].str.extract(r"(\d+x\d+)")[0].value_counts().index.tolist()
        a.selectbox("Resolution", sizes, key="w_resolution")
        b.number_input("Screen size (inches)", 10.0, 18.4, step=0.1, key="w_Inches", format="%.1f")
        a.number_input("Weight (kg)", 0.5, 6.0, step=0.1, key="w_Weight", format="%.2f")
        b.selectbox("Operating system", options("OpSys"), key="w_OpSys")
        a.checkbox("IPS panel", key="w_ips")
        b.checkbox("Touchscreen", key="w_touch")
    with st.expander("Depreciation assumptions"):
        st.caption("The dataset has no age or condition, so these rates are assumptions, not learned from data.")
        st.slider("Value lost in the first year", 0, 60, key="w_first", format="%d%%")
        st.slider("Value lost in each later year", 0, 40, key="w_later", format="%d%%")

spec = {field: state[f"w_{field}"] for field in FIELDS}
extra = {name: state[f"w_{name}"] for name in EXTRA}
state["spec"], state["extra"] = spec, extra

row = to_row(spec)
result = estimate(bundle, row)
first, later = extra["first"] / 100, extra["later"] / 100
used = used_price(result["price"], extra["age"], extra["condition"], first, later)
scale = used / result["price"]
low, high = result["low"] * scale, result["high"] * scale
is_new = extra["age"] == 0 and extra["condition"] == "Like new"
years = "under a year old" if extra["age"] == 0 else f"{extra['age']:g} year{'s' if extra['age'] != 1 else ''} old"

with answer:
    label = f"Used, {years}, {extra['condition'].lower()} condition"
    if is_new:
        shelf(short_name(spec), result["price"], low, high, asking=extra["asking"])
    else:
        shelf(short_name(spec), result["price"], low, high, used, label, extra["asking"])
    if extra["asking"]:
        title, tone, gap, advice = deal_check(extra["asking"], used, low, high)
        side = "above" if gap >= 0 else "below"
        verdict(title, tone, f"{rupees(abs(extra['asking'] - used))} ({abs(gap):.0%}) {side} the estimate. {advice}")
    st.caption(f"The dark bar is the likely range. On test laptops, such ranges held the real list price "
               f"{metrics['interval']['test_coverage']:.0%} of the time. Ageing is an assumption.")

    why, better, over_time, similar_tab = st.tabs(["Why this price", "What upgrades add", "Value over time", "Similar listings"])
    with why:
        begin, effects = reasons(bundle, row)
        show(effect_bars(effects, f"From a typical {rupees(begin)} to {rupees(result['price'])}"), "why")
        st.caption("Effect of each specification on the new list price.")
    with better:
        gains = upgrades(bundle, spec)
        useful = gains[gains > 250].sort_values()
        if len(useful):
            show(bars(useful, "Extra list price of a better version", height=110 + 52 * len(useful), fmt=signed), "gains")
            st.caption("If the seller asks for much more than this for the better version, the upgrade is overpriced.")
        else:
            st.info("The model sees no clear gain from the next RAM or storage step on this laptop.")
        flat = gains[gains <= 250].index.tolist()
        if flat and len(useful):
            st.caption("No clear gain: " + ", ".join(flat) + ".")
    with over_time:
        c = colors()
        curve = value_over_time(result["price"], extra["condition"], first, later)
        fig = go.Figure()
        fig.add_scatter(x=curve.index, y=curve.values, mode="lines", line={"color": c["blue"], "width": 3},
                        hovertemplate="%{x} years: ₹%{y:,.0f}<extra></extra>")
        fig.add_scatter(x=[extra["age"]], y=[used], mode="markers+text", marker={"size": 13, "color": c["ink"]},
                        text=[f"Now {rupees(used)}"], textposition="top right", textfont={"color": c["ink"], "size": 15}, hoverinfo="skip")
        fig = tidy(fig, f"Value in {extra['condition'].lower()} condition", 360, x="Age in years", y="Price (₹)")
        fig.update_yaxes(rangemode="tozero")
        show(fig, "curve")
        after = used_price(result["price"], extra["age"] + 1, extra["condition"], first, later)
        st.caption(f"Waiting one more year to sell costs about {rupees(used - after)} under the current assumptions.")
    with similar_tab:
        family = row["Cpu"].iloc[0].split()[2] if "Core" in spec["Cpu"] else None
        same = market[(market["TypeName"] == spec["TypeName"]) & (market["Ram"] == spec["Ram"])]
        same = same[same["Cpu"].str.contains(family, regex=False)] if family else same[same["Cpu"] == spec["Cpu"]]
        if len(same) < 5:
            st.warning("Fewer than five laptops like this exist in the data, so treat the estimate with care.")
        if len(same):
            near = same.assign(d=(same["Price"] - result["price"]).abs()).sort_values("d").head(8)
            st.dataframe(near[["name", "Price", "Gpu"]].assign(Price=near["Price"].map(rupees)), hide_index=True, width="stretch",
                         column_config={"name": "Laptop", "Gpu": "Graphics", "Price": "List price"})

    lines = {"Laptop": short_name(spec), "Graphics": spec["Gpu"], "Screen": f"{spec['Inches']:g} inch, {spec['resolution']}",
             "New list price": rupees(result["price"]), "Age and condition": f"{years}, {extra['condition'].lower()}",
             "Used price": rupees(used), "Likely range": f"{rupees(low)} to {rupees(high)}",
             "Asking price": rupees(extra["asking"]) if extra["asking"] else "Not given"}
    body = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>" for k, v in lines.items())
    sheet = ("<!doctype html><meta charset='utf-8'><title>Laptop price estimate</title><style>body{font:16px sans-serif;margin:40px;color:#0f2a33}"
             "table{border-collapse:collapse}th,td{text-align:left;padding:8px 20px 8px 0;border-bottom:1px solid #d3dee2}</style>"
             f"<h1>Laptop price estimate</h1><table>{body}</table><p>List price from a model trained on 1,012 listings. "
             f"Used price assumes {extra['first']}% lost in year one and {extra['later']}% in each later year.</p>")
    st.download_button("Download this estimate", sheet, "laptop_estimate.html", "text/html", icon=":material/download:")
