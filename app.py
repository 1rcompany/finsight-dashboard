from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pipeline import DB_PATH, run_pipeline


st.set_page_config(
    page_title="FinSight Market Dashboard",
    page_icon="📈",
    layout="wide",
)


ASSET_ORDER = ["SPY", "QQQ", "GLD", "TLT", "USO"]


@st.cache_data(show_spinner=False)
def load_table(table_name: str) -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
    for column in df.columns:
        if "date" in column:
            df[column] = pd.to_datetime(df[column])
    return df


def database_is_stale() -> bool:
    if not DB_PATH.exists():
        return True
    try:
        metadata = load_table("metadata")
        refresh_value = metadata.loc[metadata["key"] == "last_refresh_utc", "value"].iloc[0]
        refreshed_at = datetime.fromisoformat(refresh_value)
        return datetime.now(timezone.utc) - refreshed_at > timedelta(hours=18)
    except Exception:
        return True


def ensure_database() -> None:
    if database_is_stale():
        with st.spinner("Updating market and macro data..."):
            run_pipeline()
            load_table.clear()


def format_pct(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{value:.1%}"


ensure_database()

prices = load_table("asset_prices")
summary = load_table("asset_summary")
macro = load_table("macro_series")
risk = load_table("risk_regime")
metadata = load_table("metadata")

last_refresh = metadata.loc[metadata["key"] == "last_refresh_utc", "value"].iloc[0]
last_refresh_display = pd.to_datetime(last_refresh).strftime("%Y-%m-%d %H:%M UTC")

st.title("FinSight Market Risk Dashboard")
st.caption(f"Cross-asset prices, volatility, macro signals, and risk regime. Last refresh: {last_refresh_display}")
st.caption(f"Visualization and Modern Data Science, 2026 Spring Final Report, B12703027 An-Heng (Anson) Chen")

top_left, top_right = st.columns([0.78, 0.22])
with top_left:
    selected_assets = st.multiselect(
        "Assets",
        ASSET_ORDER,
        default=["SPY", "QQQ", "GLD", "TLT"],
    )
with top_right:
    if st.button("Refresh data", use_container_width=True):
        with st.spinner("Running ETL pipeline..."):
            run_pipeline()
            load_table.clear()
        st.rerun()

if not selected_assets:
    st.warning("Select at least one asset to display the dashboard.")
    st.stop()

latest_risk = risk.dropna(subset=["risk_score"]).iloc[-1]
latest_summary = summary.set_index("symbol").reindex(selected_assets).reset_index()
best_asset = latest_summary.sort_values("return_21d", ascending=False).iloc[0]
most_volatile = latest_summary.sort_values("volatility_21d", ascending=False).iloc[0]

metric_cols = st.columns(4)
metric_cols[0].metric("Current Regime", str(latest_risk["regime"]), f"Risk score {latest_risk['risk_score']:.0f}/100")
metric_cols[1].metric("VIX", f"{latest_risk['vix']:.1f}", "market fear gauge")
metric_cols[2].metric("Best 21D Asset", best_asset["symbol"], format_pct(best_asset["return_21d"]))
metric_cols[3].metric("Highest 21D Vol", most_volatile["symbol"], format_pct(most_volatile["volatility_21d"]))

filtered_prices = prices[prices["symbol"].isin(selected_assets)].copy()
filtered_prices = filtered_prices.sort_values(["symbol", "date"])

tab_market, tab_risk, tab_macro, tab_data = st.tabs(["Market", "Risk", "Macro", "Data Pipeline"])

with tab_market:
    left, right = st.columns([0.62, 0.38])
    with left:
        fig = px.line(
            filtered_prices,
            x="date",
            y="price_index",
            color="symbol",
            title="Indexed Performance Since First Observation",
            labels={"price_index": "Index = 100", "date": "", "symbol": ""},
            category_orders={"symbol": ASSET_ORDER},
        )
        fig.update_layout(height=430, hovermode="x unified", legend_orientation="h")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        table = latest_summary[
            ["symbol", "name", "last_close", "return_21d", "volatility_21d", "max_drawdown", "sharpe_proxy"]
        ].copy()
        table.columns = ["Asset", "Name", "Close", "21D Return", "21D Vol", "Max Drawdown", "Sharpe Proxy"]
        st.dataframe(
            table,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Close": st.column_config.NumberColumn(format="$%.2f"),
                "21D Return": st.column_config.NumberColumn(format="%.2f"),
                "21D Vol": st.column_config.NumberColumn(format="%.2f"),
                "Max Drawdown": st.column_config.NumberColumn(format="%.2f"),
                "Sharpe Proxy": st.column_config.NumberColumn(format="%.2f"),
            },
        )

    returns = filtered_prices.pivot(index="date", columns="symbol", values="daily_return").dropna()
    corr = returns.corr().reindex(index=selected_assets, columns=selected_assets)
    fig_corr = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        title="Daily Return Correlation",
    )
    fig_corr.update_layout(height=420)
    st.plotly_chart(fig_corr, use_container_width=True)

with tab_risk:
    left, right = st.columns([0.60, 0.40])
    with left:
        fig_risk = go.Figure()
        fig_risk.add_trace(
            go.Scatter(
                x=risk["date"],
                y=risk["risk_score"],
                mode="lines",
                name="Risk score",
                line=dict(color="#dc2626", width=3),
            )
        )
        fig_risk.add_hrect(y0=0, y1=30, fillcolor="#22c55e", opacity=0.10, line_width=0)
        fig_risk.add_hrect(y0=30, y1=60, fillcolor="#f59e0b", opacity=0.12, line_width=0)
        fig_risk.add_hrect(y0=60, y1=100, fillcolor="#ef4444", opacity=0.10, line_width=0)
        fig_risk.update_layout(
            title="Composite Risk Regime",
            yaxis_title="Risk score",
            xaxis_title="",
            height=430,
            yaxis_range=[0, 100],
        )
        st.plotly_chart(fig_risk, use_container_width=True)
    with right:
        drawdowns = filtered_prices.dropna(subset=["drawdown"])
        fig_dd = px.area(
            drawdowns,
            x="date",
            y="drawdown",
            color="symbol",
            title="Drawdowns from Previous Peaks",
            labels={"drawdown": "Drawdown", "date": "", "symbol": ""},
            category_orders={"symbol": ASSET_ORDER},
        )
        fig_dd.update_layout(height=430, hovermode="x unified", legend_orientation="h")
        st.plotly_chart(fig_dd, use_container_width=True)

    vol_fig = px.line(
        filtered_prices,
        x="date",
        y="rolling_vol_21d",
        color="symbol",
        title="Annualized 21-Day Rolling Volatility",
        labels={"rolling_vol_21d": "Volatility", "date": "", "symbol": ""},
        category_orders={"symbol": ASSET_ORDER},
    )
    vol_fig.update_layout(height=390, hovermode="x unified", legend_orientation="h")
    st.plotly_chart(vol_fig, use_container_width=True)

with tab_macro:
    macro_names = macro[["series_id", "series_name"]].drop_duplicates()
    chosen_macro = st.selectbox(
        "Macro signal",
        macro_names["series_name"].tolist(),
        index=0,
    )
    chosen_id = macro_names.loc[macro_names["series_name"] == chosen_macro, "series_id"].iloc[0]
    macro_selected = macro[macro["series_id"] == chosen_id].copy()

    left, right = st.columns([0.62, 0.38])
    with left:
        fig_macro = px.line(
            macro_selected,
            x="date",
            y="value",
            title=chosen_macro,
            labels={"value": "Value", "date": ""},
        )
        fig_macro.update_layout(height=430)
        st.plotly_chart(fig_macro, use_container_width=True)
    with right:
        fig_z = px.line(
            macro_selected,
            x="date",
            y="z_score",
            title="Rolling Z-Score",
            labels={"z_score": "Z-score", "date": ""},
        )
        fig_z.add_hline(y=2, line_dash="dot", line_color="#dc2626")
        fig_z.add_hline(y=-2, line_dash="dot", line_color="#2563eb")
        fig_z.update_layout(height=430)
        st.plotly_chart(fig_z, use_container_width=True)

    risk_macro = risk.dropna(subset=["vix", "ten_year_yield"])
    scatter = px.scatter(
        risk_macro.tail(500),
        x="ten_year_yield",
        y="vix",
        color="risk_score",
        color_continuous_scale="Turbo",
        title="Risk Map: VIX vs. 10-Year Treasury Yield",
        labels={"ten_year_yield": "10Y Treasury Yield", "vix": "VIX", "risk_score": "Risk"},
    )
    scatter.update_layout(height=430)
    st.plotly_chart(scatter, use_container_width=True)

with tab_data:
    st.subheader("Back-End ETL Pipeline")
    st.write(
        "The pipeline extracts public CSV data, standardizes dates and numeric columns, calculates returns, rolling volatility, drawdowns, macro z-scores, and a composite risk regime, then loads all tables into SQLite."
    )
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Price Rows", f"{len(prices):,}")
    col_b.metric("Macro Rows", f"{len(macro):,}")
    col_c.metric("Tables", "5")

    st.code(
        "Extract: Stooq + FRED CSV endpoints\n"
        "Transform: returns, volatility, drawdown, z-score, risk score\n"
        "Load: SQLite database at data/finsight.sqlite\n"
        "Refresh: button + automatic stale-data refresh",
        language="text",
    )
    st.dataframe(filtered_prices.tail(200), use_container_width=True, hide_index=True)

