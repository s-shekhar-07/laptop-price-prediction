import html

import streamlit as st

from common import load_market, open_in_price_page, rupees, start
from src.pricing import to_spec

start("What can your budget buy?", "Search the 1,244 laptops in the dataset and see which are listed below their estimated price. "
      "These are past listings to learn from, not live offers.")

market = load_market()
a, b, c, d = st.columns([1.6, 1, 1, 1])
top = int(market["Price"].quantile(0.99) // 5000 * 5000)
budget = a.slider("Budget", 10000, top, (30000, 60000), 5000, format="₹%d")
kind = b.selectbox("Laptop type", ["Any type"] + market["TypeName"].value_counts().index.tolist())
ram = c.selectbox("RAM at least", [2, 4, 8, 16, 32], index=2, format_func="{} GB".format)
order = d.selectbox("Show first", ["Best value", "Lowest price", "Lightest", "Fastest hardware"])
e, f, g = st.columns([1.6, 1, 2])
brands = e.multiselect("Brand", sorted(market["Company"].unique()), placeholder="All brands")
ssd = f.checkbox("Must have an SSD", value=True)
dedicated = g.checkbox("Must have a dedicated graphics card")

found = market[market["Price"].between(*budget) & (market["Ram"] >= ram)]
if kind != "Any type":
    found = found[found["TypeName"] == kind]
if brands:
    found = found[found["Company"].isin(brands)]
if ssd:
    found = found[found["ssd_gb"] > 0]
if dedicated:
    found = found[found["gpu_tier"] >= 2]
    found = found[~found["Gpu"].str.contains("Iris|HD Graphics")]
found = {"Best value": found.sort_values("gap"), "Lowest price": found.sort_values("Price"),
         "Lightest": found.sort_values("Weight"),
         "Fastest hardware": found.sort_values(["cpu_tier", "gpu_tier", "Ram"], ascending=False)}[order]

if found.empty:
    st.info("No laptop matches. Raise the budget, lower the RAM, or remove a filter.")
    st.stop()

st.markdown(f"**{len(found)} laptops match.** Median price {rupees(found['Price'].median())}.")
tiles = []
for item in found.head(9).to_dict("records"):
    side = "below" if item["gap"] < 0 else "above"
    tiles.append(f"""<article class="tile"><div class="tile-body"><h3>{html.escape(item['Company'])} {html.escape(item['TypeName'])}</h3>
      <p>{html.escape(item['Cpu'])}<br>{int(item['Ram'])} GB RAM, {html.escape(item['Memory'])}<br>{html.escape(item['Gpu'])}<br>
      {item['Inches']:g} inch, {item['Weight']:g} kg</p></div>
      <div class="tile-foot"><span class="tile-price">{rupees(item['Price'])}</span>
      <span class="tile-gap">{abs(item['gap']):.0%} {side}<br>its estimate</span></div></article>""")
st.html(f'<div class="tiles">{"".join(tiles)}</div>')
st.caption("Each estimate comes from a model that did not see that laptop family. A very large gap can also mean something the data does not show, "
           "such as a missing charger, an old stock model or a wrong entry. The price page uses the final model, which has learned from "
           "most of these listings, so its estimate can sit closer to the listed price.")

labels = {number: f"{row['name']}, {rupees(row['Price'])}" for number, row in found.head(50).iterrows()}
a, b = st.columns([3, 1], vertical_alignment="bottom")
chosen = a.selectbox("Open one of these in the price page", list(labels), format_func=labels.get)
if b.button("Open", icon=":material/sell:", width="stretch"):
    open_in_price_page(to_spec(found.loc[chosen]))
    st.switch_page("views/price.py")

with st.expander(f"See all {len(found)} as a table"):
    st.dataframe(found[["name", "Gpu", "Inches", "Weight", "Price", "Estimate"]].round(2), hide_index=True, width="stretch",
                 column_config={"name": "Laptop", "Gpu": "Graphics", "Price": st.column_config.NumberColumn(format="₹%d"),
                                "Estimate": st.column_config.NumberColumn(format="₹%d")})
