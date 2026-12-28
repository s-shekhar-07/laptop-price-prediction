import streamlit as st

import common

st.set_page_config(page_title="Laptop Price Prediction", page_icon=str(common.ROOT / "app" / "static" / "logo.svg"), layout="wide")
st.logo(str(common.ROOT / "app" / "static" / "logo.svg"), size="large")

pages = [
    st.Page("views/price.py", title="Price a laptop", icon=":material/sell:", default=True),
    st.Page("views/compare.py", title="Compare two", icon=":material/compare_arrows:"),
    st.Page("views/find.py", title="Find by budget", icon=":material/search:"),
    st.Page("views/bulk.py", title="Price a list", icon=":material/upload_file:"),
    st.Page("views/market.py", title="Market", icon=":material/bar_chart:"),
    st.Page("views/model.py", title="Model", icon=":material/fact_check:"),
]
st.navigation(pages, position="top").run()
