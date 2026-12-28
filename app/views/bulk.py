import pandas as pd
import streamlit as st

from common import load_market, load_model, rupees, start
from src.pricing import INPUTS, price_many
from src.resale import CONDITION

start("Price a whole list", "Upload a CSV of laptops and get a price for every row. Useful for a shop or a college selling old stock.")

LIMIT = 5000
market = load_market()
sample = market[INPUTS].iloc[[2, 4, 10]].copy()
sample["Ram"] = sample["Ram"].map("{:.0f}GB".format)
sample["Weight"] = sample["Weight"].map("{:g}kg".format)
sample["Age"], sample["Condition"] = [1, 2.5, 4], ["Good", "Like new", "Fair"]

steps, upload = st.columns([1, 1.2], gap="large")
with steps:
    st.markdown("1. Download the template.\n2. Replace the sample rows with your laptops.\n3. Upload the file.")
    st.download_button("Download the template", sample.to_csv(index=False), "laptops_template.csv", "text/csv", icon=":material/download:")
    st.caption("Age and Condition are optional. Without them you get the list price only. Condition can be " + ", ".join(CONDITION) + ".")
with upload:
    file = st.file_uploader("Your CSV file", type="csv")
    demo = st.toggle("Try it with the sample rows", disabled=file is not None)

if file is None and not demo:
    st.stop()
try:
    table = pd.read_csv(file) if file is not None else sample.reset_index(drop=True)
    if table.empty:
        raise ValueError("The file has no rows")
    if len(table) > LIMIT:
        raise ValueError(f"The file has {len(table):,} rows. Split it into files of {LIMIT:,} rows or fewer")
    priced = price_many(load_model(), table)
except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as problem:
    st.error(f"This file could not be priced. {problem}. Compare it with the template and upload it again.")
    st.stop()

good = priced["Status"].eq("Priced")
a, b, c = st.columns(3)
a.metric("Rows priced", f"{good.sum()} of {len(priced)}")
b.metric("Total list price", rupees(priced["List price"].sum()))
c.metric("Total used price", rupees(priced["Used price"].sum()) if priced["Used price"].notna().any() else "No age given")
if (~good).any():
    st.warning(f"{(~good).sum()} rows were skipped. The Status column says what to fix in each one.")
first = ["Status", "Company", "TypeName", "List price", "Low", "High", "Used price"]
money = {k: st.column_config.NumberColumn(format="₹%d") for k in first[3:]}
st.dataframe(priced[first + [c for c in priced.columns if c not in first]], hide_index=True, width="stretch", column_config=money)
st.download_button("Download the prices", priced.to_csv(index=False), "laptops_priced.csv", "text/csv", type="primary", icon=":material/download:")
