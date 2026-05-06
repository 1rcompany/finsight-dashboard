# FinSight: Market Risk and Macro Dashboard

**Student:** Anson (An-Heng) Chen, Department of Finance, B12703027  
**Course:** Visualization and Modern Data Science  
**Project Type:** Deployed web dashboard with independent data pipeline

## Executive Summary

FinSight is a finance-oriented web application that helps users monitor market risk across equities, bonds, commodities, volatility, and macroeconomic indicators. The dashboard is designed for investors or finance students who want a fast, interpretable view of whether the current market environment is calm, watchful, or stressed. The project avoids business intelligence tools and is implemented as a custom Streamlit application with a Python ETL pipeline and SQLite database.

The back-end data pipeline extracts daily market prices from Yahoo Finance for SPY, QQQ, GLD, TLT, and USO, and macro indicators from FRED, including VIX, 10-year Treasury yield, CPI, unemployment rate, and Federal Funds rate. The transform stage cleans date formats, converts numeric fields, calculates daily returns, indexed price performance, 21-day rolling volatility, 21-day return, 50-day moving average, drawdown, macro z-scores, and a composite market risk score. The load stage writes normalized output tables to a local SQLite database used by the dashboard.

The front-end dashboard communicates the pipeline output through interactive visualizations: indexed asset performance, return correlation heatmap, drawdown area chart, rolling volatility chart, macro time-series chart, macro z-score chart, and a VIX-versus-yield risk map. The headline metrics summarize the current risk regime, VIX level, strongest recent asset, and most volatile asset. These views allow the user to connect asset behavior with broader macro conditions rather than looking at price charts alone.

The refresh mechanism is built into the application. A user can click **Refresh data** to rerun the ETL pipeline, fetch the newest public data, recompute all indicators, and update the SQLite database. The deployed app also checks whether the database is missing or stale and automatically refreshes it when needed. This creates a complete dashboard system with front-end visualization, back-end data wrangling, stored data, and repeatable data updates.

For deployment, the project can be hosted on Streamlit Community Cloud, Render, or another web platform that provides a public URL. The recommended deployment path is Streamlit Community Cloud because it can run the application directly from GitHub using `app.py` and `requirements.txt`.

## Grading Alignment

**Data Pipeline / ETL:** Multiple public sources are extracted, cleaned, merged, transformed into financial indicators, and loaded into SQLite.  
**Visualization:** The dashboard contains interactive time series, heatmap, area chart, scatter risk map, metrics, and raw data inspection.  
**Data Refresh:** Manual refresh and automatic stale-data refresh rerun the complete ETL process.  
**Communication:** The dashboard and summary explain market risk clearly using finance-specific metrics and visual evidence.
