"""ResortIQ dashboard. Run:  streamlit run app.py   (after python train.py)"""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from resortiq import config

OUT = config.OUTPUT_DIR
st.set_page_config(page_title="ResortIQ — 90-day forecast", layout="wide")


@st.cache_data
def load():
    if not (OUT / "forecast.csv").exists():
        return None
    read = lambda name, **kw: pd.read_csv(OUT / name, **kw)  # noqa: E731
    return {
        "forecast": read("forecast.csv", parse_dates=["date"]),
        "history": read("daily_history.csv", parse_dates=["date"]),
        "comparison": read("model_comparison.csv"),
        "shap": read("shap_global.csv"),
        "drivers": read("shap_drivers.csv", parse_dates=["date"]),
        "actions": read("recommendations.csv", parse_dates=["date"]),
        "metrics": json.loads((OUT / "metrics.json").read_text()),
    }


data = load()
if data is None:
    st.error("No outputs found. Run `python train.py` first.")
    st.stop()

m = data["metrics"]
st.title("ResortIQ — Occupancy & Revenue Forecast")
st.caption(f"Next 90 days: {m['forecast_period'][0]} to {m['forecast_period'][1]} · "
           f"model: **{m['selected_model']}** · 80% prediction intervals")

hotel = st.sidebar.selectbox("Hotel", sorted(data["forecast"]["hotel"].unique()))
history_days = st.sidebar.slider("History to show (days)", 30, 365, 120)
f = data["forecast"][data["forecast"]["hotel"] == hotel]
h = data["history"][data["history"]["hotel"] == hotel].tail(history_days)
a = data["actions"][data["actions"]["hotel"] == hotel]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Avg forecast occupancy", f"{f['predicted_occupancy'].mean():.1f}%")
c2.metric("Forecast revenue (90 days)", f"€{f['predicted_revenue'].sum():,.0f}",
          help=f"80% range €{f['revenue_lower'].sum():,.0f} – €{f['revenue_upper'].sum():,.0f}")
c3.metric("Peak / sell-out days", int(a["demand"].isin(["peak", "sell-out risk"]).sum()))
c4.metric("Occupancy vs last year", f"{a['occ_vs_last_year_pts'].mean():+.1f} pts")


def chart(hist_col: str, name: str, unit: str):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f["date"], y=f[f"{name}_upper"], line=dict(width=0), showlegend=False,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=f["date"], y=f[f"{name}_lower"], fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(31,119,180,0.2)", name="80% range"))
    fig.add_trace(go.Scatter(x=h["date"], y=h[hist_col], name="Actual", line=dict(color="#555")))
    fig.add_trace(go.Scatter(x=f["date"], y=f[f"predicted_{name}"], name="Forecast", line=dict(color="#1f77b4")))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), yaxis_title=unit,
                      legend=dict(orientation="h", y=1.1))
    return fig


tab1, tab2, tab3, tab4, tab5 = st.tabs(["Forecast", "Recommendations", "Why (SHAP)", "Model comparison",
                                        "Data insights (EDA)"])

with tab1:
    st.subheader("Occupancy")
    st.plotly_chart(chart("occupancy_pct", "occupancy", "% of rooms"), width="stretch")
    st.subheader("Revenue")
    st.plotly_chart(chart("revenue", "revenue", "EUR per night"), width="stretch")
    st.download_button("Download forecast CSV", f.to_csv(index=False), f"forecast_{hotel}.csv")

with tab2:
    st.subheader("Recommended actions")
    show = a[a["action"] != "Keep current rates and staffing"] if st.checkbox("Only days needing action", True) else a
    st.dataframe(show[["date", "predicted_occupancy", "occ_vs_last_year_pts", "expected_rooms", "housekeepers_needed",
                       "demand", "action", "review_closer_to_date"]].round({"predicted_occupancy": 1}),
                 width="stretch", hide_index=True)
    st.caption(f"Demand is judged against this hotel's own history: ≥{config.SELLOUT_OCCUPANCY:.0f}% → sell-out risk; "
               f"≥ its {config.HIGH_QUANTILE:.0%} percentile → peak (raise rates); below its "
               f"{config.LOW_QUANTILE:.0%} percentile → soft (promotion); weekly average moving "
               f"±{config.RISING_TREND_PTS:.0f} points → prepare early. 1 housekeeper per "
               f"{config.ROOMS_PER_HOUSEKEEPER} rooms.")

with tab3:
    target = st.radio("Explain", ["occupancy", "revenue"], horizontal=True)
    g = data["shap"][data["shap"]["target"] == target].head(12).iloc[::-1]
    fig = go.Figure(go.Bar(x=g["mean_abs_shap"], y=g["feature"], orientation="h"))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), title="Top drivers (mean |SHAP|)")
    st.plotly_chart(fig, width="stretch")
    day = st.date_input("Why this day?", value=f["date"].min().date(),
                        min_value=f["date"].min().date(), max_value=f["date"].max().date())
    d = data["drivers"][(data["drivers"]["hotel"] == hotel) & (data["drivers"]["target"] == target)
                        & (data["drivers"]["date"] == pd.Timestamp(day))]
    if not d.empty:
        r = d.iloc[0]
        for k in (1, 2, 3):
            effect = r[f"driver_{k}_effect"]
            st.write(f"**{r[f'driver_{k}']}** = {r[f'driver_{k}_value']:.2f} → "
                     f"{'+' if effect >= 0 else ''}{effect:.2f} {'points' if target == 'occupancy' else 'EUR'}")

with tab4:
    st.subheader("Holdout test: last 90 days of history")
    st.caption(f"Holdout {m['holdout_period'][0]} to {m['holdout_period'][1]}. Lower is better. "
               "lightgbm_with_pace uses rooms already booked; shown as a what-if only, because that data "
               "is not available for the future window.")
    comp = data["comparison"]
    st.dataframe(comp[comp["hotel"] == "All"].pivot(index="model", columns="target", values=["WAPE", "MAE", "RMSE"])
                 .round(2), width="stretch")
    st.write(f"80% interval coverage on the holdout: occupancy {m['interval_coverage_pct']['occupancy']}%, "
             f"revenue {m['interval_coverage_pct']['revenue']}%")

with tab5:
    eda_dir = OUT / "eda"
    if not eda_dir.exists():
        st.info("Run `python -m resortiq.eda` to create the EDA charts.")
    else:
        st.caption("Trends, seasonality, anomalies and booking behaviour in the history (2015–2017).")
        for png in sorted(eda_dir.glob("*.png")):
            st.image(str(png), width="stretch")
