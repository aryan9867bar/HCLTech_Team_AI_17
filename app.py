"""ResortIQ dashboard: occupancy & revenue forecast, accuracy, demand drivers, SHAP and actions.

Reads the files written by `python train.py` (outputs/ and outputs/dashboard/).
No model is trained here, so the app starts instantly.
Run:  streamlit run app.py
"""
from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from resortiq import config

OUT = config.OUTPUT_DIR
DASH = OUT / "dashboard"
HOTELS = ["City Hotel", "Resort Hotel"]
HOTEL_COLORS = {"City Hotel": "#257de0", "Resort Hotel": "#f47230"}
HOTEL_FILLS = {"City Hotel": "rgba(37,125,224,0.14)", "Resort Hotel": "rgba(244,114,48,0.16)"}
MODEL_LABELS = {"seasonal_naive": "Seasonal Naive", "random_forest": "Random Forest", "lightgbm": "LightGBM",
                "lightgbm_with_pace": "LightGBM + pace (what-if)"}
MODEL_COLORS = {"Seasonal Naive": "#6a4ce2", "Random Forest": "#ec4647", "LightGBM": "#f2a600",
                "LightGBM + pace (what-if)": "#00b894"}
TIER_COLORS = {"sell-out risk": "#b42318", "peak": "#f2a600", "normal": "#9aa0a8", "soft": "#257de0"}
ACTUAL_COLOR = "#1a1d23"
UP, DOWN = "#006c10", "#b42318"
INK, MUTED, GRID, BORDER = "#1a1d23", "#5f6672", "#eceef1", "#e3e6ea"
FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
TARGET_LABELS = {"occupancy": "Occupancy %", "revenue": "Room revenue"}
FEATURE_LABELS = {
    "hotel_id": "Hotel", "day_of_week": "Day of week", "is_weekend_night": "Weekend night", "month": "Month",
    "week_of_year": "Week of year", "day_of_year": "Day of year", "is_peak_season": "Peak season (Jul–Aug)",
    "is_holiday": "Portuguese public holiday", "days_to_holiday": "Days to next holiday",
    "days_since_holiday": "Days since last holiday", "source_market_holidays": "Holidays in guest countries",
    "occ_lag_357": "Occupancy 51 weeks earlier", "occ_lag_364": "Occupancy same weekday last year",
    "occ_lag_371": "Occupancy 53 weeks earlier", "occ_lag_364_week_mean": "Occupancy same week last year",
    "occ_recent_mean": "Recent occupancy level (28 days)", "occ_recent_mean_last_year": "Same 28 days last year",
    "occ_yoy_trend": "Occupancy year-on-year trend",
    "rev_lag_357": "Revenue 51 weeks earlier", "rev_lag_364": "Revenue same weekday last year",
    "rev_lag_371": "Revenue 53 weeks earlier", "rev_lag_364_week_mean": "Revenue same week last year",
    "rev_recent_mean": "Recent revenue level (28 days)", "rev_recent_mean_last_year": "Same 28 days last year (revenue)",
    "rev_yoy_trend": "Revenue year-on-year trend", "cancel_rate_recent": "Recent cancellation rate",
    "lead_time_recent": "Recent booking lead time", "otb_rooms": "Rooms already booked"}

st.set_page_config(page_title="ResortIQ · Occupancy & Revenue Forecast", page_icon=":material/hotel:",
                   layout="wide", initial_sidebar_state="expanded")

# --------------------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame, button, input {{ font-family: {FONT}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1320px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; color: {INK}; }}
h3 {{ font-size: 1.05rem !important; font-weight: 600 !important; margin-top: .6rem; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1.5rem; }}
.overline {{ font-size: 12px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: {MUTED}; margin-bottom: 2px; }}
.page-title {{ font-size: 28px; font-weight: 700; color: {INK}; margin: 0 0 4px 0; letter-spacing: -0.02em; }}
.page-meta {{ font-size: 14px; color: {MUTED}; margin-bottom: 18px; }}
.page-meta b {{ color: {INK}; font-weight: 500; }}
.kpi {{ border: 1px solid {BORDER}; border-radius: 8px; padding: 16px 18px 14px; background: #fff; height: 100%; }}
.kpi-label {{ font-size: 12px; font-weight: 500; color: {MUTED}; text-transform: uppercase; letter-spacing: .06em; }}
.kpi-value {{ font-size: 28px; font-weight: 600; color: {INK}; margin-top: 6px; font-variant-numeric: tabular-nums; }}
.kpi-sub {{ font-size: 13px; color: {MUTED}; margin-top: 2px; }}
.kpi-sub .up {{ color: {UP}; font-weight: 500; }}
.kpi-sub .down {{ color: {DOWN}; font-weight: 500; }}
.note {{ font-size: 13px; color: {MUTED}; line-height: 1.5; }}
.insight {{ border-left: 3px solid {BORDER}; padding: 2px 0 2px 12px; font-size: 14px; color: #33373f; margin: 4px 0 18px; }}
.action {{ border: 1px solid {BORDER}; border-radius: 8px; padding: 18px 20px; margin-bottom: 14px; background: #fff; }}
.action-num {{ font-size: 12px; font-weight: 600; color: {MUTED}; letter-spacing: .06em; }}
.action-title {{ font-size: 16px; font-weight: 600; color: {INK}; margin: 2px 0 6px; }}
.action-body {{ font-size: 14px; color: #33373f; line-height: 1.55; }}
.action-evidence {{ font-size: 13px; color: {MUTED}; margin-top: 10px; padding-top: 10px; border-top: 1px solid {GRID}; }}
.action-evidence b {{ color: {INK}; font-weight: 600; font-variant-numeric: tabular-nums; }}
.driver {{ border: 1px solid {BORDER}; border-radius: 8px; padding: 14px 16px; margin-bottom: 10px; background: #fff; }}
.driver-name {{ font-size: 14px; font-weight: 600; color: {INK}; }}
.driver-meta {{ font-size: 13px; color: {MUTED}; margin-top: 2px; }}
.driver-effect {{ font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums; float: right; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 26px; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ padding: 10px 0; font-weight: 500; }}
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 6px; }}
footer, #MainMenu {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data() -> dict:
    """Load the pipeline outputs and the dashboard tables."""
    def read(path, dates=False):
        return pd.read_csv(path, parse_dates=["date"] if dates else False)

    d = {
        "forecast": read(OUT / "forecast.csv", True),
        "daily": read(OUT / "daily_history.csv", True),
        "comparison": read(OUT / "model_comparison.csv"),
        "backtest": read(OUT / "backtest.csv", True),
        "shap_global": read(OUT / "shap_global.csv"),
        "shap_drivers": read(OUT / "shap_drivers.csv", True),
        "actions": read(OUT / "recommendations.csv", True),
    }
    for path in DASH.glob("*.csv"):
        d[path.stem] = read(path)
    d["meta"] = json.loads((DASH / "meta.json").read_text())
    return d


if not (DASH / "meta.json").exists():
    st.error("Dashboard data not found. Run `python train.py` first: it creates outputs/ and outputs/dashboard/.")
    st.stop()

D = load_data()
META = D["meta"]
CAPACITY = META["capacity"]
EV = META["evidence"]
BEST = MODEL_LABELS.get(META["selected_model"], META["selected_model"])

# Rooms and ADR derived from the forecast (occupancy % x capacity).
FC_ALL = D["forecast"].copy()
cap = FC_ALL["hotel"].map(CAPACITY)
FC_ALL["predicted_rooms"] = FC_ALL["predicted_occupancy"] / 100 * cap
FC_ALL["rooms_lower"] = FC_ALL["occupancy_lower"] / 100 * cap
FC_ALL["rooms_upper"] = FC_ALL["occupancy_upper"] / 100 * cap
FC_ALL["predicted_adr"] = FC_ALL["predicted_revenue"] / FC_ALL["predicted_rooms"]
DAILY_ALL = D["daily"].copy()
DAILY_ALL["adr"] = DAILY_ALL["revenue"] / DAILY_ALL["rooms_occupied"]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def eur(v: float, compact: bool = True) -> str:
    """Format a euro amount, e.g. €2.23M / €27K."""
    if compact and abs(v) >= 1e6:
        return f"€{v / 1e6:,.2f}M"
    if compact and abs(v) >= 1e4:
        return f"€{v / 1e3:,.0f}K"
    return f"€{v:,.0f}"


def fmt_date(d) -> str:
    return pd.Timestamp(d).strftime("%-d %b %Y")


def style_fig(fig: go.Figure, height: int = 360, y_title: str = "", x_title: str = "",
              hover: str = "x unified", legend: bool = True) -> go.Figure:
    """Apply the dashboard's chart style."""
    fig.update_layout(
        height=height, template="plotly_white", hovermode=hover,
        font=dict(family=FONT, size=13, color=INK),
        margin=dict(l=8, r=8, t=36 if legend else 12, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=12, color=MUTED), title_text=""),
        showlegend=legend,
        hoverlabel=dict(bgcolor="white", bordercolor=BORDER, font=dict(family=FONT, size=12, color=INK)),
        plot_bgcolor="white", paper_bgcolor="white",
    )
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2", ticks="outside", tickcolor="#c2c2c2",
                     title_text=x_title, title_font=dict(size=12, color=MUTED), tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_text=y_title,
                     title_font=dict(size=12, color=MUTED), tickfont=dict(color=MUTED))
    return fig


def kpi(label: str, value: str, sub: str = "") -> str:
    return f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>' \
           f'<div class="kpi-sub">{sub}</div></div>'


def delta_html(pct: float, suffix: str = "vs same period last year", unit: str = "%") -> str:
    cls = "up" if pct >= 0 else "down"
    return f'<span class="{cls}">{pct:+.1f}{unit}</span> {suffix}'


def insight(text: str):
    st.markdown(f'<div class="insight">{text}</div>', unsafe_allow_html=True)


def chart(fig: go.Figure):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="overline">Filters</div>', unsafe_allow_html=True)
    property_choice = st.radio("Property", ["Both properties"] + HOTELS, index=0)
    window = st.select_slider("Forecast window", options=[30, 60, 90], value=90,
                              format_func=lambda d: f"{d} days")
    show_interval = st.toggle(f"Show {META['interval_width']:.0%} prediction interval", value=True)
    st.divider()
    st.markdown(
        f'<div class="note"><b>Data</b><br>{META["clean_rows"]:,} bookings · {META["room_nights"]:,} room-nights'
        f'<br>History {fmt_date(META["history_start"])} – {fmt_date(META["history_end"])}'
        f'<br><br><b>Model</b><br>{BEST}, selected over seasonal naive and LightGBM on the last 90 days '
        f'(lowest average WAPE). Explained with SHAP.'
        f'<br><br>Last refreshed {fmt_date(META["generated_at"])}</div>',
        unsafe_allow_html=True)

hotels = HOTELS if property_choice == "Both properties" else [property_choice]
fc_start = FC_ALL["date"].min()
fc_end = fc_start + pd.Timedelta(days=window - 1)
fc = FC_ALL[(FC_ALL["date"] <= fc_end) & FC_ALL["hotel"].isin(hotels)].copy()
daily = DAILY_ALL[DAILY_ALL["hotel"].isin(hotels)].copy()
acts = D["actions"][(D["actions"]["date"] <= fc_end) & D["actions"]["hotel"].isin(hotels)].copy()

# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------
st.markdown('<div class="overline">ResortIQ · Revenue management · Global Resorts International</div>',
            unsafe_allow_html=True)
st.markdown('<div class="page-title">Occupancy & Revenue Forecast</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="page-meta">{property_choice} · Forecast <b>{fmt_date(fc_start)} – {fmt_date(fc_end)}</b> '
    f'({window} days) · Based on history to {fmt_date(META["history_end"])}</div>', unsafe_allow_html=True)

tab_overview, tab_forecast, tab_accuracy, tab_drivers, tab_shap, tab_actions, tab_method = st.tabs(
    ["Overview", "Forecast detail", "Model accuracy", "Demand drivers", "Explainability (SHAP)",
     "Recommendations", "Methodology"])

# --------------------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------------------
with tab_overview:
    ly = daily[(daily["date"] >= fc_start - pd.Timedelta(days=364)) & (daily["date"] <= fc_end - pd.Timedelta(days=364))]
    rev, rev_ly = fc["predicted_revenue"].sum(), ly["revenue"].sum()
    rooms, rooms_ly = fc["predicted_rooms"].sum(), ly["rooms_occupied"].sum()
    cap_nights = sum(CAPACITY[h] for h in hotels) * window
    occ, occ_ly = rooms / cap_nights * 100, rooms_ly / cap_nights * 100
    adr, adr_ly = rev / rooms, rev_ly / rooms_ly
    high = int(acts["demand"].isin(["sell-out risk", "peak"]).sum())
    soft = int((acts["demand"] == "soft").sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi("Forecast room revenue", eur(rev), delta_html((rev / rev_ly - 1) * 100)), unsafe_allow_html=True)
    c2.markdown(kpi("Average occupancy", f"{occ:.1f}%", delta_html(occ - occ_ly, unit=" pts")),
                unsafe_allow_html=True)
    c3.markdown(kpi("Forecast ADR", f"€{adr:,.2f}", delta_html((adr / adr_ly - 1) * 100)), unsafe_allow_html=True)
    nights_label = "property-nights" if len(hotels) > 1 else "nights"
    c4.markdown(kpi("High-demand nights", f"{high}", f"sell-out risk or peak · {soft} soft {nights_label}"),
                unsafe_allow_html=True)

    st.markdown("### Occupancy: recent history and forecast")
    hist = daily[daily["date"] > daily["date"].max() - pd.Timedelta(days=150)]
    fig = go.Figure()
    for h in hotels:
        hh, ff = hist[hist["hotel"] == h], fc[fc["hotel"] == h]
        if show_interval:
            fig.add_trace(go.Scatter(x=pd.concat([ff["date"], ff["date"][::-1]]),
                                     y=pd.concat([ff["occupancy_upper"], ff["occupancy_lower"][::-1]]),
                                     fill="toself", fillcolor=HOTEL_FILLS[h], line=dict(width=0),
                                     hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=hh["date"], y=hh["occupancy_pct"], name=f"{h} · actual",
                                 line=dict(color=HOTEL_COLORS[h], width=1.2), opacity=0.45,
                                 hovertemplate="%{y:.1f}%"))
        fig.add_trace(go.Scatter(x=ff["date"], y=ff["predicted_occupancy"], name=f"{h} · forecast",
                                 line=dict(color=HOTEL_COLORS[h], width=2.2), hovertemplate="%{y:.1f}%"))
    fig.add_vline(x=fc_start, line=dict(color="#9aa0a8", width=1, dash="dot"))
    fig.add_annotation(x=fc_start, y=0.02, yref="paper", text="Forecast", showarrow=False,
                       xanchor="left", yanchor="bottom", xshift=6, font=dict(size=11, color=MUTED))
    chart(style_fig(fig, 380, "Occupancy (% of capacity)"))

    st.markdown("### Monthly outlook")
    m = D["forecast_monthly"]
    m = m[m["hotel"].isin(hotels)].copy()
    m["month"] = pd.to_datetime(m["month"]).dt.strftime("%B %Y")
    st.dataframe(
        m[["hotel", "month", "fc_avg_occupancy_pct", "fc_room_nights", "fc_revenue", "ly_revenue", "revenue_vs_ly_pct"]]
        .round({"fc_room_nights": 0, "fc_revenue": 0, "ly_revenue": 0}).astype(
            {"fc_room_nights": int, "fc_revenue": int, "ly_revenue": int}),
        hide_index=True, width="stretch",
        column_config={
            "hotel": "Property", "month": "Month",
            "fc_avg_occupancy_pct": st.column_config.NumberColumn("Avg occupancy", format="%.1f%%"),
            "fc_room_nights": st.column_config.NumberColumn("Room-nights", format="localized"),
            "fc_revenue": st.column_config.NumberColumn("Forecast revenue (€)", format="localized"),
            "ly_revenue": st.column_config.NumberColumn("Last year (€)", format="localized"),
            "revenue_vs_ly_pct": st.column_config.NumberColumn("Change", format="%+.1f%%"),
        })
    st.markdown('<div class="note">Monthly rows always cover the full 90-day horizon; last year = the same weekdays '
                '52 weeks earlier. Occupancy is measured against a capacity proxy (busiest night in the history: '
                f'City {CAPACITY["City Hotel"]}, Resort {CAPACITY["Resort Hotel"]} rooms).</div>',
                unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Forecast detail
# --------------------------------------------------------------------------------------
with tab_forecast:
    metric_map = {
        "Room revenue": ("predicted_revenue", "revenue_lower", "revenue_upper", "revenue", "EUR"),
        "Rooms occupied": ("predicted_rooms", "rooms_lower", "rooms_upper", "rooms_occupied", "Rooms"),
        "Occupancy %": ("predicted_occupancy", "occupancy_lower", "occupancy_upper", "occupancy_pct", "% of capacity"),
        "ADR": ("predicted_adr", None, None, "adr", "EUR per room-night"),
    }
    metric = st.segmented_control("Metric", list(metric_map), default="Room revenue",
                                  label_visibility="collapsed") or "Room revenue"
    col, lo_col, hi_col, hist_col, unit = metric_map[metric]
    cols = st.columns(len(hotels))
    for c, h in zip(cols, hotels):
        with c:
            st.markdown(f"### {h}")
            ff = fc[fc["hotel"] == h]
            hh = daily[(daily["hotel"] == h) & (daily["date"] > daily["date"].max() - pd.Timedelta(days=90))]
            fig = go.Figure()
            if show_interval and lo_col:
                fig.add_trace(go.Scatter(x=pd.concat([ff["date"], ff["date"][::-1]]),
                                         y=pd.concat([ff[hi_col], ff[lo_col][::-1]]), fill="toself",
                                         fillcolor=HOTEL_FILLS[h], line=dict(width=0), hoverinfo="skip",
                                         name=f"{META['interval_width']:.0%} interval"))
            fig.add_trace(go.Scatter(x=hh["date"], y=hh[hist_col], name="Actual",
                                     line=dict(color="#9aa0a8", width=1.3)))
            fig.add_trace(go.Scatter(x=ff["date"], y=ff[col], name="Forecast",
                                     line=dict(color=HOTEL_COLORS[h], width=2.2)))
            fig.add_vline(x=fc_start, line=dict(color="#9aa0a8", width=1, dash="dot"))
            chart(style_fig(fig, 340, unit))

    st.markdown("### Daily forecast table")
    table = fc[["date", "hotel", "predicted_occupancy", "occupancy_lower", "occupancy_upper", "predicted_rooms",
                "predicted_revenue", "revenue_lower", "revenue_upper", "predicted_adr", "model_name"]]
    table = table.sort_values(["date", "hotel"]).round(
        {"predicted_revenue": 0, "revenue_lower": 0, "revenue_upper": 0}).astype(
        {"predicted_revenue": int, "revenue_lower": int, "revenue_upper": int})
    st.dataframe(
        table, hide_index=True, width="stretch", height=380,
        column_config={
            "date": st.column_config.DateColumn("Date", format="ddd D MMM YYYY"),
            "hotel": "Property",
            "predicted_occupancy": st.column_config.NumberColumn("Occupancy", format="%.1f%%"),
            "occupancy_lower": st.column_config.NumberColumn("Occ. low", format="%.1f%%"),
            "occupancy_upper": st.column_config.NumberColumn("Occ. high", format="%.1f%%"),
            "predicted_rooms": st.column_config.NumberColumn("Rooms", format="%.0f"),
            "predicted_revenue": st.column_config.NumberColumn("Revenue (€)", format="localized"),
            "revenue_lower": st.column_config.NumberColumn("Revenue low (€)", format="localized"),
            "revenue_upper": st.column_config.NumberColumn("Revenue high (€)", format="localized"),
            "predicted_adr": st.column_config.NumberColumn("ADR (€)", format="%.2f"),
            "model_name": "Model",
        })
    st.download_button("Download forecast (CSV)", table.to_csv(index=False).encode(),
                       file_name=f"forecast_{fc_start:%Y%m%d}_{window}d.csv", mime="text/csv")

# --------------------------------------------------------------------------------------
# Model accuracy
# --------------------------------------------------------------------------------------
with tab_accuracy:
    st.markdown(
        '<div class="note">Accuracy is measured with <b>WAPE</b>: total absolute error as a share of the actual '
        'total (lower is better). Every score is out-of-sample: models are trained only on data up to 2 Jun 2017 '
        'and scored on the last 90 days (3 Jun – 31 Aug 2017).</div>', unsafe_allow_html=True)

    comp = D["comparison"].assign(model=lambda d: d["model"].map(MODEL_LABELS))
    scope = "All" if len(hotels) > 1 else hotels[0]
    sc = comp[comp["hotel"] == scope]

    def wape_of(model: str, target: str) -> float:
        return float(sc[(sc["model"] == model) & (sc["target"] == target)]["WAPE"].iloc[0])

    cov = META["interval_coverage_pct"]
    a1, a2, a3, a4 = st.columns(4)
    a1.markdown(kpi("Revenue accuracy", f"{100 - wape_of(BEST, 'revenue'):.1f}%",
                    f"{BEST} · 100 − WAPE"), unsafe_allow_html=True)
    a2.markdown(kpi("Occupancy accuracy", f"{100 - wape_of(BEST, 'occupancy'):.1f}%",
                    f"{BEST} · 100 − WAPE"), unsafe_allow_html=True)
    a3.markdown(kpi("Revenue error vs baseline",
                    f"−{(1 - wape_of(BEST, 'revenue') / wape_of('Seasonal Naive', 'revenue')) * 100:.0f}%",
                    f"Seasonal naive WAPE {wape_of('Seasonal Naive', 'revenue'):.1f}%"), unsafe_allow_html=True)
    a4.markdown(kpi("Interval coverage", f"{cov['occupancy']:.1f}%",
                    f"of actual days inside the 80% range (revenue {cov['revenue']:.1f}%)"),
                unsafe_allow_html=True)

    left, right = st.columns([1, 1])
    with left:
        st.markdown("### WAPE by model")
        fig = go.Figure()
        for model_name in MODEL_COLORS:
            g = sc[sc["model"] == model_name].set_index("target").reindex(["occupancy", "revenue"])
            fig.add_trace(go.Bar(x=[TARGET_LABELS[t] for t in g.index], y=g["WAPE"], name=model_name,
                                 marker=dict(color=MODEL_COLORS[model_name], line=dict(color="white", width=2)),
                                 hovertemplate="%{y:.2f}%<extra>" + model_name + "</extra>"))
        fig.update_layout(barmode="group", bargap=0.3)
        chart(style_fig(fig, 320, "WAPE (%)", hover="closest"))
        insight("In summer both hotels are close to full every year, so copying last year is hard to beat on "
                f"occupancy. {BEST} wins overall by halving the revenue error and avoiding large occupancy misses "
                "(lower RMSE). The pace model needs rooms already booked, which is not available for the future "
                "window, so it is shown as a what-if only.")
    with right:
        st.markdown(f"### What drives the {BEST} model (SHAP)")
        fi_target = st.segmented_control("Feature target", ["revenue", "occupancy"], default="revenue",
                                         format_func=TARGET_LABELS.get, label_visibility="collapsed",
                                         key="fi_target") or "revenue"
        fi = D["shap_global"]
        fi = fi[fi["target"] == fi_target].set_index("feature")["mean_abs_shap"]
        fi = (100 * fi / fi.sum()).sort_values().tail(10)
        fi.index = fi.index.map(label)
        fig = go.Figure(go.Bar(x=fi.values, y=fi.index, orientation="h", marker=dict(color="#257de0"),
                               hovertemplate="%{x:.1f}% of total SHAP<extra></extra>"))
        chart(style_fig(fig, 300, "", "Share of mean |SHAP| (%)", hover="closest", legend=False))

    st.markdown("### Backtest: last 90 days, actual vs predicted")
    b1, b2 = st.columns([1, 2])
    with b1:
        bt_hotel = st.selectbox("Property", hotels, key="bt_hotel")
        bt_target = st.selectbox("Measure", ["occupancy_pct", "revenue"], key="bt_target",
                                 format_func=lambda t: "Occupancy %" if t == "occupancy_pct" else "Room revenue")
    with b2:
        bt_models = st.multiselect("Models", list(MODEL_COLORS), default=["Seasonal Naive", BEST])
    bt = D["backtest"].assign(model=lambda d: d["model"].map(MODEL_LABELS))
    bt = bt[bt["hotel"] == bt_hotel]
    fig = go.Figure()
    act = bt[bt["model"] == bt["model"].iloc[0]]
    fig.add_trace(go.Scatter(x=act["date"], y=act[f"{bt_target}_actual"], name="Actual",
                             line=dict(color=ACTUAL_COLOR, width=2.4)))
    for model_name in bt_models:
        g = bt[bt["model"] == model_name]
        fig.add_trace(go.Scatter(x=g["date"], y=g[f"{bt_target}_pred"], name=model_name,
                                 line=dict(color=MODEL_COLORS[model_name],
                                           width=2.2 if model_name == BEST else 1.4)))
    chart(style_fig(fig, 360, "EUR" if bt_target == "revenue" else "% of capacity"))

    st.markdown("### Holdout scores (3 Jun – 31 Aug 2017)")
    st.dataframe(comp[comp["hotel"].isin(hotels + ["All"])].sort_values(["hotel", "target", "WAPE"]),
                 hide_index=True, width="stretch",
                 column_config={"hotel": "Property", "target": "Measure", "model": "Model",
                                "WAPE": st.column_config.NumberColumn("WAPE", format="%.2f%%"),
                                "MAPE": st.column_config.NumberColumn("MAPE", format="%.2f%%"),
                                "MAE": st.column_config.NumberColumn("MAE", format="%.1f"),
                                "RMSE": st.column_config.NumberColumn("RMSE", format="%.1f")})
    st.markdown('<div class="note">Occupancy MAE/RMSE are in percentage points; revenue MAE/RMSE in EUR per '
                'hotel-day.</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Demand drivers
# --------------------------------------------------------------------------------------
with tab_drivers:
    def hotel_lines(frame, x, y, y_title, x_title="", tick_vals=None, tick_text=None, suffix=""):
        fig = go.Figure()
        for h in hotels:
            g = frame[frame["hotel"] == h]
            fig.add_trace(go.Scatter(x=g[x], y=g[y], name=h, mode="lines+markers",
                                     line=dict(color=HOTEL_COLORS[h], width=2), marker=dict(size=7),
                                     hovertemplate="%{y:,.1f}" + suffix))
        if tick_vals is not None:
            fig.update_xaxes(tickvals=tick_vals, ticktext=tick_text)
        return style_fig(fig, 300, y_title, x_title)

    def hotel_bars(frame, x, y, y_title, x_title="", suffix="", order=None):
        fig = go.Figure()
        for h in hotels:
            g = frame[frame["hotel"] == h]
            if order is not None:
                g = g.set_index(x).reindex(order).reset_index()
            fig.add_trace(go.Bar(x=g[x], y=g[y], name=h,
                                 marker=dict(color=HOTEL_COLORS[h], line=dict(color="white", width=2)),
                                 hovertemplate="%{y:,.1f}" + suffix + "<extra>" + h + "</extra>"))
        fig.update_layout(barmode="group", bargap=0.3)
        return style_fig(fig, 300, y_title, x_title, hover="closest")

    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    mp = D["monthly_profile"]
    st.markdown("### Seasonality")
    s1, s2 = st.columns(2)
    with s1:
        chart(hotel_lines(mp, "month", "occupancy_pct", "Avg occupancy (%)", "", list(range(1, 13)), months, "%"))
    with s2:
        chart(hotel_lines(mp, "month", "adr", "ADR (EUR per room-night)", "", list(range(1, 13)), months))
    insight("Both properties run close to full from spring to October and fall to roughly half in "
            f"December–January. Resort pricing is highly seasonal (peak-month ADR is "
            f"{EV['Resort Hotel|adr_peak_vs_low_month_pct']:.0f}% above the lowest month); City pricing is far "
            f"steadier ({EV['City Hotel|adr_peak_vs_low_month_pct']:.0f}%).")

    st.markdown("### Growth: year on year")
    yoy = DAILY_ALL[DAILY_ALL["hotel"].isin(hotels)].assign(year=lambda d: d["date"].dt.year,
                                                           month=lambda d: d["date"].dt.month)
    yoy = yoy[yoy["year"].isin([2016, 2017]) & (yoy["month"] <= 8)]
    yoy = yoy.groupby(["hotel", "year", "month"])["occupancy_pct"].mean().reset_index()
    fig = go.Figure()
    for h in hotels:
        for year, dash in [(2016, "dot"), (2017, "solid")]:
            g = yoy[(yoy["hotel"] == h) & (yoy["year"] == year)]
            fig.add_trace(go.Scatter(x=g["month"], y=g["occupancy_pct"], name=f"{h} · {year}", mode="lines+markers",
                                     line=dict(color=HOTEL_COLORS[h], width=2, dash=dash), marker=dict(size=6),
                                     hovertemplate="%{y:.1f}%"))
    fig.update_xaxes(tickvals=list(range(1, 9)), ticktext=months[:8])
    chart(style_fig(fig, 300, "Avg occupancy (%)"))
    insight("Both hotels grew in 2017: occupancy is above the same month of 2016 in almost every month from "
            "January to August. The model captures this through the year-on-year trend features.")

    st.markdown("### Cancellations")
    k1, k2 = st.columns(2)
    with k1:
        chart(hotel_bars(D["cancel_by_lead_time"], "lead_bucket", "cancel_pct", "Cancelled (%)",
                         "Lead time (days between booking and arrival)", "%",
                         order=["0-7", "8-30", "31-90", "91-180", "181-365", "365+"]))
    with k2:
        chart(hotel_bars(D["cancel_by_deposit"], "deposit_type", "cancel_pct", "Cancelled (%)", "Deposit type", "%"))
    insight(f"Cancellation risk rises with lead time: {EV['all|cancel_rate_lead_<=30d_pct']:.1f}% for bookings made "
            f"within 30 days versus {EV['all|cancel_rate_lead_>180d_pct']:.0f}% beyond 180 days. The "
            f"{EV['all|cancel_rate_non_refund_pct']:.0f}% rate for non-refundable bookings is a data anomaly to "
            "verify with the reservations team.")

    st.markdown("### Market segments")
    seg = D["segments"]
    seg = seg[seg["hotel"].isin(hotels) & (seg["revenue"] > 1e5)]
    order = seg.groupby("market_segment")["revenue"].sum().sort_values(ascending=False).index.tolist()
    g1, g2 = st.columns([3, 2])
    with g1:
        chart(hotel_bars(seg.assign(revenue_m=seg["revenue"] / 1e6), "market_segment", "revenue_m",
                         "Realised revenue (EUR million)", order=order))
    with g2:
        seg_tbl = (seg.groupby("market_segment")
                   .agg(revenue=("revenue", "sum"), room_nights=("room_nights", "sum"))
                   .reindex(order).reset_index())
        seg_cancel = (seg.assign(w=seg["cancel_pct"] * seg["room_nights"]).groupby("market_segment")
                      .apply(lambda x: x["w"].sum() / x["room_nights"].sum(), include_groups=False))
        seg_tbl["cancel_pct"] = seg_tbl["market_segment"].map(seg_cancel)
        seg_tbl["adr"] = (seg_tbl["revenue"] / seg_tbl["room_nights"]).round(0).astype(int)
        seg_tbl["revenue"] = seg_tbl["revenue"].round(0).astype(int)
        st.dataframe(seg_tbl[["market_segment", "adr", "cancel_pct", "revenue"]], hide_index=True, width="stretch",
                     column_config={"market_segment": "Segment",
                                    "adr": st.column_config.NumberColumn("ADR (€)", format="localized"),
                                    "cancel_pct": st.column_config.NumberColumn("Cancelled", format="%.1f%%"),
                                    "revenue": st.column_config.NumberColumn("Revenue (€)", format="localized")})
    insight("Online travel agents bring the most revenue but cancel over a third of bookings. Direct bookings "
            "carry the highest ADR and the lowest cancellation rate.")

# --------------------------------------------------------------------------------------
# Explainability (SHAP)
# --------------------------------------------------------------------------------------
with tab_shap:
    st.markdown(
        f'<div class="note"><b>SHAP</b> splits every prediction of the {BEST} model into the contribution of each '
        'feature. Contributions add up exactly to the forecast: <i>forecast = average prediction + sum of SHAP '
        'values</i>. Positive values push the forecast up, negative values push it down.</div>',
        unsafe_allow_html=True)
    shap_target = st.segmented_control("SHAP target", ["occupancy", "revenue"], default="occupancy",
                                       format_func=TARGET_LABELS.get, label_visibility="collapsed",
                                       key="shap_target") or "occupancy"
    unit = "pts" if shap_target == "occupancy" else "€"

    def fmt_effect(v: float) -> str:
        return f"{v:+.1f} pts" if shap_target == "occupancy" else f"{'+' if v >= 0 else '−'}€{abs(v):,.0f}"

    g_left, g_right = st.columns([3, 2])
    with g_left:
        st.markdown("### Global importance: average impact on the forecast")
        sg = D["shap_global"]
        sg = sg[sg["target"] == shap_target].sort_values("mean_abs_shap").tail(12)
        fig = go.Figure(go.Bar(x=sg["mean_abs_shap"], y=sg["feature"].map(label), orientation="h",
                               marker=dict(color="#257de0"),
                               hovertemplate="%{x:,.2f} " + unit + "<extra></extra>"))
        chart(style_fig(fig, 420, "", f"Mean |SHAP| ({'percentage points' if unit == 'pts' else 'EUR'})",
                        hover="closest", legend=False))
    with g_right:
        st.markdown("### What it means")
        top = D["shap_global"][D["shap_global"]["target"] == shap_target].sort_values(
            "mean_abs_shap", ascending=False)
        t1, t2 = top.iloc[0], top.iloc[1]
        st.markdown(
            f'<div class="action"><div class="action-num">TOP DRIVER</div>'
            f'<div class="action-title">{label(t1["feature"])}</div>'
            f'<div class="action-body">Moves the forecast by <b>{t1["mean_abs_shap"]:,.2f} {unit}</b> on average. '
            f'Next: {label(t2["feature"])} ({t2["mean_abs_shap"]:,.2f} {unit}).</div>'
            f'<div class="action-evidence">Last year\'s demand for the same week is the anchor; recent trend, '
            f'calendar and booking behaviour adjust it. This matches the strong seasonality in the data.</div></div>',
            unsafe_allow_html=True)
        st.markdown(
            '<div class="note">Every feature uses only information known at least 90 days before the night it '
            'predicts, so the drivers are things a manager can actually see when the forecast is made.</div>',
            unsafe_allow_html=True)

    st.markdown("### Why this day? Top 3 drivers")
    drv = D["shap_drivers"]
    drv = drv[(drv["target"] == shap_target) & drv["hotel"].isin(hotels) & (drv["date"] <= fc_end)]
    d1, d2 = st.columns([1, 2])
    with d1:
        day_hotel = st.selectbox("Property", hotels, key="shap_hotel")
        days = drv[drv["hotel"] == day_hotel]["date"].sort_values().dt.date.tolist()
        day = st.select_slider("Night", options=days, value=days[0], format_func=lambda d: d.strftime("%a %-d %b"),
                               key="shap_day")
        row = drv[(drv["hotel"] == day_hotel) & (drv["date"].dt.date == day)].iloc[0]
        frow = FC_ALL[(FC_ALL["hotel"] == day_hotel) & (FC_ALL["date"].dt.date == day)].iloc[0]
        value = (f"{frow['predicted_occupancy']:.1f}%" if shap_target == "occupancy"
                 else eur(frow["predicted_revenue"], compact=False))
        st.markdown(kpi(f"Forecast · {TARGET_LABELS[shap_target]}", value,
                        f"{day_hotel} · {pd.Timestamp(day):%a %-d %b %Y}"), unsafe_allow_html=True)
    with d2:
        for k in (1, 2, 3):
            eff = row[f"driver_{k}_effect"]
            color = UP if eff >= 0 else DOWN
            val = row[f"driver_{k}_value"]
            val_txt = f"{val:,.1f}" if abs(val) < 1e4 else f"{val:,.0f}"
            st.markdown(
                f'<div class="driver"><span class="driver-effect" style="color:{color}">{fmt_effect(eff)}</span>'
                f'<div class="driver-name">{k}. {label(row[f"driver_{k}"])}</div>'
                f'<div class="driver-meta">value {val_txt} · pushes the forecast {"up" if eff >= 0 else "down"}'
                f'</div></div>', unsafe_allow_html=True)

    st.markdown("### Strongest single-day effects in the window")
    long = pd.concat([drv[["hotel", "date", f"driver_{k}", f"driver_{k}_effect"]].set_axis(
        ["hotel", "date", "feature", "effect"], axis=1) for k in (1, 2, 3)])
    agg = long.assign(feature=long["feature"].map(label)).groupby(["hotel", "feature"]).agg(
        days_in_top3=("date", "size"), avg_effect=("effect", "mean")).reset_index().sort_values(
        ["hotel", "days_in_top3"], ascending=[True, False])
    st.dataframe(agg, hide_index=True, width="stretch",
                 column_config={"hotel": "Property", "feature": "Feature",
                                "days_in_top3": st.column_config.NumberColumn("Days in top 3"),
                                "avg_effect": st.column_config.NumberColumn(
                                    f"Average effect ({unit})", format="%+.2f" if unit == "pts" else "localized")})
    st.download_button("Download daily SHAP drivers (CSV)", drv.to_csv(index=False).encode(),
                       file_name=f"shap_drivers_{shap_target}.csv", mime="text/csv")

# --------------------------------------------------------------------------------------
# Recommendations
# --------------------------------------------------------------------------------------
with tab_actions:
    def e(key, hotel=None):
        return EV[f"{hotel}|{key}" if hotel else f"all|{key}"]

    tiers = acts.groupby("demand").size()
    r1, r2, r3, r4 = st.columns(4)
    for c, tier in zip((r1, r2, r3, r4), ["sell-out risk", "peak", "normal", "soft"]):
        c.markdown(kpi(f"{tier} nights", f"{int(tiers.get(tier, 0))}",
                       {"sell-out risk": "forecast ≥ 97%", "peak": "top 25% of the hotel's own history",
                        "normal": "between the two", "soft": "bottom 25% of the hotel's own history"}[tier]),
                   unsafe_allow_html=True)
    st.markdown("")

    actions = [
        ("Protect sell-out and peak nights",
         "Raise rates, close discount channels and set two- to three-night minimum stays on sell-out-risk and peak "
         "nights. With cancellations this high, allow controlled overbooking on those nights only.",
         f"City: <b>{e('sell-out risk_days', 'City Hotel')}</b> sell-out-risk and <b>{e('peak_days', 'City Hotel')}"
         f"</b> peak nights; best week {e('best_week', 'City Hotel')}. City is forecast "
         f"<b>{e('occ_vs_last_year_pts', 'City Hotel'):+.1f} pts</b> above last year."),
        ("Fill the November trough",
         "Launch packages and member-stay offers at the Resort and corporate or conference offers at the City "
         "property for mid to late November, aimed at direct and repeat guests.",
         f"Weakest full week starts {e('weakest_week', 'Resort Hotel').split(' (')[0]}: Resort "
         f"<b>{e('weakest_week', 'Resort Hotel').split('(')[1].rstrip(')')}</b>, City "
         f"<b>{e('weakest_week', 'City Hotel').split('(')[1].rstrip(')')}</b> occupancy. Resort has "
         f"<b>{e('soft_days', 'Resort Hotel')}</b> soft nights."),
        ("Staff to the forecast",
         "Plan housekeeping from the daily forecast, tapering seasonal contracts from late October; plan by season "
         "rather than by weekday.",
         f"At {config.ROOMS_PER_HOUSEKEEPER} rooms per housekeeper: City <b>{e('housekeepers_min', 'City Hotel')}–"
         f"{e('housekeepers_max', 'City Hotel')}</b> and Resort <b>{e('housekeepers_min', 'Resort Hotel')}–"
         f"{e('housekeepers_max', 'Resort Hotel')}</b> per day. Weekend uplift is only "
         f"{e('weekend_vs_weekday_rooms_pct', 'City Hotel'):.0f}–{e('weekend_vs_weekday_rooms_pct', 'Resort Hotel'):.0f}%."),
        ("Tighten deposit and re-confirmation rules for high-risk bookings",
         "Require a deposit or re-confirmation 30 days before arrival for bookings made more than 90 days ahead "
         "and for groups.",
         f"Cancellation is <b>{e('cancel_rate_lead_>180d_pct'):.0f}%</b> beyond 180 days' lead time versus "
         f"<b>{e('cancel_rate_lead_<=30d_pct'):.1f}%</b> within 30 days; groups cancel "
         f"<b>{e('cancel_rate_Groups_pct'):.0f}%</b>. Cancelled bookings total "
         f"<b>€{e('lost_revenue_cancellations_EUR_M'):.1f}M</b>."),
        ("Grow the direct channel",
         "Offer a best-rate guarantee and loyalty benefits on the property websites.",
         f"Direct ADR <b>€{e('direct_adr'):.0f}</b> vs Online TA <b>€{e('online_ta_adr'):.0f}</b>; direct "
         f"cancellation <b>{e('cancel_rate_Direct_pct'):.1f}%</b> vs <b>{e('cancel_rate_Online TA_pct'):.1f}%</b>, "
         "with no agency commission."),
        ("Verify the non-refundable cancellation records",
         "Confirm with the reservations team how non-refundable cancellations are recorded before changing "
         "deposit policy.",
         f"Non-refundable bookings show a <b>{e('cancel_rate_non_refund_pct'):.1f}%</b> cancellation rate, the "
         "opposite of what a deposit should achieve."),
    ]
    a_left, a_right = st.columns(2)
    for i, (title, body, ev) in enumerate(actions, start=1):
        (a_left if i % 2 else a_right).markdown(
            f'<div class="action"><div class="action-num">ACTION {i:02d}</div><div class="action-title">{title}</div>'
            f'<div class="action-body">{body}</div><div class="action-evidence">{ev}</div></div>',
            unsafe_allow_html=True)

    st.markdown("### Demand tier by night")
    fig = go.Figure()
    for h in hotels:
        g = acts[acts["hotel"] == h]
        fig.add_trace(go.Scatter(x=g["date"], y=g["predicted_occupancy"], name=h, mode="lines",
                                 line=dict(color=HOTEL_COLORS[h], width=1.6), hovertemplate="%{y:.1f}%"))
    for tier, color in TIER_COLORS.items():
        g = acts[acts["demand"] == tier]
        if len(g):
            fig.add_trace(go.Scatter(x=g["date"], y=g["predicted_occupancy"], name=tier, mode="markers",
                                     marker=dict(color=color, size=7, line=dict(color="white", width=1)),
                                     hovertemplate="%{y:.1f}% · " + tier + "<extra></extra>"))
    chart(style_fig(fig, 320, "Forecast occupancy (%)", hover="closest"))

    st.markdown("### Daily action plan")
    plan = acts[["date", "hotel", "demand", "predicted_occupancy", "occ_vs_last_year_pts", "predicted_revenue",
                 "revenue_vs_last_year_pct", "expected_rooms", "housekeepers_needed", "action",
                 "review_closer_to_date"]].sort_values(["date", "hotel"])
    st.dataframe(
        plan, hide_index=True, width="stretch", height=380,
        column_config={
            "date": st.column_config.DateColumn("Date", format="ddd D MMM YYYY"), "hotel": "Property",
            "demand": "Demand", "predicted_occupancy": st.column_config.NumberColumn("Occupancy", format="%.1f%%"),
            "occ_vs_last_year_pts": st.column_config.NumberColumn("vs LY (pts)", format="%+.1f"),
            "predicted_revenue": st.column_config.NumberColumn("Revenue (€)", format="localized"),
            "revenue_vs_last_year_pct": st.column_config.NumberColumn("vs LY", format="%+.1f%%"),
            "expected_rooms": "Rooms", "housekeepers_needed": "Housekeepers", "action": "Action",
            "review_closer_to_date": st.column_config.CheckboxColumn("Review later")})
    st.download_button("Download action plan (CSV)", plan.to_csv(index=False).encode(),
                       file_name=f"actions_{fc_start:%Y%m%d}_{window}d.csv", mime="text/csv")
    st.markdown('<div class="note">Rules are in resortiq/recommend.py and thresholds in resortiq/config.py. They are '
                'suggestions for a revenue manager to review, not automatic price changes.</div>',
                unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Methodology
# --------------------------------------------------------------------------------------
with tab_method:
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("### How the forecast is built")
        st.markdown(f"""
1. **Clean** {META['raw_rows']:,} bookings with the team's preprocessing (`uc1/preprocessing`): drop invalid
   prices, zero-night and zero-guest stays, fill missing values ({META['clean_rows']:,} remain). Duplicate rows
   are kept as likely group blocks.
2. **Daily series**: each stayed booking fills one room per night; aggregate per hotel and night to rooms
   occupied and room revenue. Occupancy % = rooms ÷ busiest night.
3. **27 features** (`resortiq/features.py`): calendar, Portuguese and source-market holidays, last-year lags
   (357/364/371 days), recent level and year-on-year trend, cancellation rate and lead time. Every feature is
   known 90 days ahead, so nothing leaks from the future (a test proves it).
4. **Backtest** seasonal naive, Random Forest and LightGBM on the last 90 days; pick the lowest average WAPE
   ({BEST}).
5. **Forecast** {fmt_date(META['forecast_start'])} – {fmt_date(META['forecast_end'])} with an 80% interval from
   holdout errors, **validate** it (0–100%, no gaps, lower ≤ forecast ≤ upper), **explain** it with SHAP and
   turn it into **actions**.
""")
    with m2:
        st.markdown("### Assumptions and limitations")
        st.markdown(f"""
- **Occupancy is a proxy.** No room count is available; capacity is the busiest night in the history
  (City {CAPACITY['City Hotel']}, Resort {CAPACITY['Resort Hotel']}).
- **Room revenue only**: ADR × nights for stays that were not cancelled.
- **History ends {fmt_date(META['history_end'])}**, so the forecast covers autumn 2017. Retrain on current
  data before operational use.
- **No rooms on the books** for the forecast period, normally the strongest short-term signal (the pace
  what-if shows the gain).
- **Holdout is summer only** and there are about one year of training rows; a rolling backtest is the next step.
- **No external drivers**: events, competitor prices, flights or weather are not modelled.
""")
