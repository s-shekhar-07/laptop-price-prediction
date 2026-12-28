import streamlit as st

from common import effect_bars, load_market, load_model, open_in_price_page, rupees, shelf, show, start
from src.pricing import PRESETS, compare_reasons, estimate, short_name, to_row, to_spec

start("Which one should you pick?", "Put two laptops side by side to see what the extra money pays for.")

market = load_market()
bundle = load_model()
state = st.session_state

choices = {}
if "spec" in state:
    choices["Your laptop: " + short_name(state["spec"])] = state["spec"]
for name, spec in PRESETS.items():
    choices[f"{name}: {short_name(spec)}"] = spec
for number, listing in zip(market.index, market.to_dict("records")):
    choices[f"{listing['name']} (listing {number})"] = to_spec(listing)
names = list(choices)


def pick(column, side, position):
    key = f"c_{side}"
    if state.get(key) not in choices:
        state[key] = names[position]
    return column.selectbox(f"Laptop {side}", names, key=key, help="Type a brand, processor or RAM to search all listings")


left, right = st.columns(2, gap="large")
first = choices[pick(left, "A", 0)]
second = choices[pick(right, "B", 4 if "spec" in state else 3)]
rows = [to_row(first), to_row(second)]
results = [estimate(bundle, r) for r in rows]
for column, side, spec, result in zip((left, right), "AB", (first, second), results):
    with column:
        shelf(short_name(spec), result["price"], result["low"], result["high"])
        if st.button(f"Check a deal on laptop {side}", key=f"go_{side}", icon=":material/sell:"):
            open_in_price_page(spec)
            st.switch_page("views/price.py")

gap = results[1]["price"] - results[0]["price"]
table_side, chart_side = st.columns([1, 1.15], gap="large")
with table_side:
    st.subheader("Specifications", anchor=False)
    labels = {"Processor": "Cpu", "Graphics": "Gpu", "RAM": "Ram", "Storage": "Memory", "Screen": "Inches",
              "Resolution": "resolution", "Weight": "Weight", "System": "OpSys"}
    show_value = {"Ram": "{} GB".format, "Inches": "{:g} inch".format, "Weight": "{:g} kg".format}
    lines = ["| | Laptop A | Laptop B |", "| --- | --- | --- |"]
    for label, field in labels.items():
        a, b = (show_value.get(field, str)(s[field]) for s in (first, second))
        lines.append(f"| {label} | {a} | {b} |" if a == b else f"| **{label}** | **{a}** | **{b}** |")
    st.markdown("\n".join(lines))
    st.caption("Bold rows are different.")
with chart_side:
    if first == second:
        st.info("Both sides show the same laptop. Choose a different one to see what changes the price.")
    else:
        dearer = "B" if gap >= 0 else "A"
        effects = compare_reasons(bundle, rows[0], rows[1]) * (1 if gap >= 0 else -1)
        effects = effects[effects.abs() >= 100]
        title = f"Why laptop {dearer} is estimated {rupees(abs(gap))} higher"
        if len(effects):
            show(effect_bars(effects, title, height=130 + 34 * len(effects)), "difference")
            st.caption(f"Blue adds to the price of laptop {dearer}, orange takes away from it.")
        else:
            st.info("The model prices these two almost the same.")
