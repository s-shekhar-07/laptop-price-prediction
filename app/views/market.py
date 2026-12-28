import plotly.graph_objects as go
import streamlit as st

from common import bars, colors, load_market, rupees, show, start, tidy

start("How laptops are priced", "Explore 1,244 cleaned listings. Prices are list prices in rupees, mostly for 6th to 8th generation Intel laptops.")

market, c = load_market(), colors()
a, b, d = st.columns(3)
brands = a.multiselect("Brand", sorted(market["Company"].unique()), placeholder="All brands")
types = b.multiselect("Laptop type", sorted(market["TypeName"].unique()), placeholder="All types")
systems = d.multiselect("Operating system", sorted(market["os_group"].unique()), placeholder="All systems")
data = market
for column, chosen in [("Company", brands), ("TypeName", types), ("os_group", systems)]:
    if chosen:
        data = data[data[column].isin(chosen)]
if data.empty:
    st.info("No laptop matches these filters. Remove one to see results.")
    st.stop()

k = st.columns(5)
k[0].metric("Laptops", f"{len(data):,}")
k[1].metric("Median price", rupees(data["Price"].median()))
k[2].metric("Middle half of prices", f"₹{data['Price'].quantile(.25) / 1000:.0f}k to {data['Price'].quantile(.75) / 1000:.0f}k")
k[3].metric("Typical RAM", f"{data['Ram'].median():.0f} GB")
k[4].metric("With an SSD", f"{(data['ssd_gb'] > 0).mean():.0%}")

left, right = st.columns(2, gap="large")
with left:
    fig = go.Figure(go.Histogram(x=data["Price"], nbinsx=40, marker={"color": c["blue"], "line": {"color": c["surface"], "width": 2}},
                                 hovertemplate="%{x}: %{y} laptops<extra></extra>"))
    show(tidy(fig, "How prices are spread", x="Price (₹)", y="Laptops"), "spread")
with right:
    order = data.groupby("Company")["Price"].agg(["median", "size"])
    order = order[order["size"] >= min(5, order["size"].max())]["median"].sort_values().tail(12)
    show(bars(order, "Median price by brand"), "brands")

left, right = st.columns(2, gap="large")
with left:
    fig = go.Figure()
    for name, mask, color in [("No SSD", data["ssd_gb"] == 0, c["grey"]), ("With SSD", data["ssd_gb"] > 0, c["blue"])]:
        grouped = data[mask].groupby("Ram")["Price"].agg(["median", "size"]).query("size >= 3")
        fig.add_bar(x=[f"{int(r)} GB" for r in grouped.index], y=grouped["median"], name=name, marker_color=color, customdata=grouped["size"],
                    hovertemplate="%{x}, " + name + ": ₹%{y:,.0f} (%{customdata} laptops)<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.06)
    fig = tidy(fig, "Median price by RAM and storage", x="RAM", y="Median price (₹)", legend=True)
    fig.update_xaxes(categoryorder="array", categoryarray=[f"{r} GB" for r in [2, 4, 6, 8, 12, 16, 24, 32, 64]])
    show(fig, "ram")
with right:
    gens = data[data["cpu_gen"].between(6, 8)]
    fig = go.Figure()
    for name, color in [("Core i3", c["blue"]), ("Core i5", c["orange"]), ("Core i7", c["aqua"])]:
        line = gens[gens["cpu_family"] == name].groupby("cpu_gen")["Price"].agg(["median", "size"]).query("size >= 3")
        fig.add_scatter(x=[f"{int(g)}th gen" for g in line.index], y=line["median"], name=name, mode="lines+markers",
                        line={"color": color, "width": 3}, marker={"size": 10}, customdata=line["size"],
                        hovertemplate=name + ", %{x}: ₹%{y:,.0f} (%{customdata} laptops)<extra></extra>")
    fig = tidy(fig, "Median price by Intel generation", x="Processor generation", y="Median price (₹)", legend=True)
    fig.update_xaxes(categoryorder="array", categoryarray=["6th gen", "7th gen", "8th gen"])
    fig.update_yaxes(rangemode="tozero")
    show(fig, "generation")
    if data is market:
        st.caption("A falling i7 line does not mean newer chips are cheaper. About 4 in 10 of the 6th and 7th generation i7 listings "
                   "are gaming laptops; none of the 8th generation ones are.")

st.subheader("Three market segments", anchor=False)
left, right = st.columns(2, gap="large")
with left:
    fig = go.Figure()
    for name, color in [("Everyday", c["blue"]), ("Performance", c["orange"]), ("Thin and light", c["aqua"])]:
        part = data[data["segment"] == name]
        fig.add_scatter(x=part["Weight"], y=part["Price"], mode="markers", name=name, text=part["name"],
                        marker={"color": color, "size": 8, "opacity": 0.7, "line": {"color": c["surface"], "width": 1}},
                        hovertemplate="%{text}<br>%{x:.2f} kg, ₹%{y:,.0f}<extra></extra>")
    show(tidy(fig, "Weight and price", 420, x="Weight (kg)", y="Price (₹)", legend=True), "segments")
with right:
    table = data.groupby("segment")[["Price", "Ram", "ssd_gb", "Weight"]].median()
    table.insert(0, "Laptops", data["segment"].value_counts())
    table["Price"] = table["Price"].map(rupees)
    st.dataframe(table.rename(columns={"Price": "Typical price", "Ram": "RAM (GB)", "ssd_gb": "SSD (GB)", "Weight": "Weight (kg)"}).rename_axis("Segment"), width="stretch")
    st.caption("Grouped by K-Means (k = 3) on hardware only. Price was not used to form the groups.")
with st.expander("See the data"):
    st.dataframe(data[["Company", "TypeName", "Cpu", "Ram", "Memory", "Gpu", "Inches", "Weight", "Price"]], hide_index=True, width="stretch")
