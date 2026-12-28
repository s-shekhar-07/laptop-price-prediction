import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import bars, colors, load_reports, rupees, show, start, tidy

start("Can you trust the estimate?", "Results on laptops from families the model never saw while training, and the places where it struggles.")

metrics, comparison, predictions, factors = load_reports()
c, test, base = colors(), metrics["test"], metrics["baseline_test"]
k = st.columns(4)
k[0].metric("Average error (MAE)", rupees(test["MAE"]))
k[1].metric("R² on test data", f"{test['R2']:.3f}")
k[2].metric("Average % error (MAPE)", f"{test['MAPE']:.1f}%")
k[3].metric("Error cut vs baseline", f"{1 - test['MAE'] / base['MAE']:.0%}")
low, high = metrics["test_MAE_95ci"]
st.caption(f"{metrics['winner']}, tested on {metrics['rows']['test']} laptops. 95% interval for the average error: {rupees(low)} to {rupees(high)}. "
           "The baseline gives every laptop the median price.")

left, right = st.columns(2, gap="large")
with left:
    ranked = comparison.sort_values("MAE", ascending=False)
    shades = [c["blue"] if m == metrics["winner"] else c["grey"] for m in ranked["model"]]
    show(bars(ranked.set_index("model")["MAE"], "Average error in cross-validation", shades, 500), "models")
with right:
    top = float(predictions[["Price", "Predicted"]].max().max()) * 1.03
    fig = go.Figure()
    fig.add_scatter(x=[0, top], y=[0, top], mode="lines", line={"color": c["muted"], "width": 1.5}, hoverinfo="skip")
    fig.add_scatter(x=predictions["Price"], y=predictions["Predicted"], mode="markers",
                    marker={"color": c["blue"], "size": 9, "opacity": 0.65, "line": {"color": c["surface"], "width": 1}},
                    text=predictions["Company"] + " " + predictions["TypeName"],
                    hovertemplate="%{text}<br>Actual ₹%{x:,.0f}<br>Predicted ₹%{y:,.0f}<extra></extra>")
    show(tidy(fig, "Actual and predicted price", 500, x="Actual price (₹)", y="Predicted price (₹)"), "actual")

left, right = st.columns(2, gap="large")
with left:
    share = factors.set_index("factor")["mean_abs_shap"].sort_values()
    share = share / share.sum() * 100
    show(bars(share, "What decides the predicted price", height=430, fmt=lambda v: f"{v:.0f}%"), "factors")
    st.caption("Share of total SHAP impact on test laptops. These are patterns in listings, not proof of cause.")
with right:
    st.subheader("Where it is strong and weak", anchor=False)
    bands = pd.cut(predictions["Price"], [0, 40000, 80000, 120000, np.inf],
                   labels=["Under ₹40k", "₹40k to 80k", "₹80k to 1.2 lakh", "Over ₹1.2 lakh"])
    table = predictions.groupby(bands, observed=True).agg(n=("Price", "size"), mae=("Error", lambda e: e.abs().mean()),
                                                          mape=("ErrorPct", lambda e: e.abs().mean()), bias=("Error", "mean"))
    st.dataframe(pd.DataFrame({"Price band": table.index.astype(str), "Laptops": table["n"].values,
                               "Average error": table["mae"].map(rupees).values,
                               "Average % error": table["mape"].map("{:.1f}%".format).values,
                               "Usually prices": np.where(table["bias"] > 0, "Too high", "Too low")}), hide_index=True, width="stretch")
    st.markdown("- **Most reliable** for common laptops under ₹1.2 lakh.\n"
                "- **Get a second opinion** above ₹1.2 lakh. The model tends to price premium laptops too low.\n"
                "- **Out of range:** laptops with recent processors, which the data does not contain.")
with st.expander("All test predictions"):
    st.dataframe(predictions.drop(columns="row_id"), hide_index=True, width="stretch")
