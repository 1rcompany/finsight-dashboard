from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests


DATA_DIR = Path(__file__).parent / "data"
DB_PATH = DATA_DIR / "finsight.sqlite"


@dataclass(frozen=True)
class Asset:
    symbol: str
    name: str
    group: str


ASSETS = [
    Asset("SPY", "S&P 500 ETF", "Equity"),
    Asset("QQQ", "Nasdaq 100 ETF", "Equity"),
    Asset("GLD", "Gold ETF", "Commodity"),
    Asset("TLT", "20+ Year Treasury ETF", "Bond"),
    Asset("USO", "Oil ETF", "Commodity"),
]

FRED_SERIES = {
    "VIXCLS": "VIX Index",
    "DGS10": "10Y Treasury Yield",
    "CPIAUCSL": "Consumer Price Index",
    "UNRATE": "Unemployment Rate",
    "FEDFUNDS": "Federal Funds Rate",
}


def _download_csv(url: str) -> pd.DataFrame:
    response = requests.get(url, timeout=25)
    response.raise_for_status()
    return pd.read_csv(StringIO(response.text))


def fetch_asset_prices(asset: Asset) -> pd.DataFrame:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{asset.symbol}?range=5y&interval=1d"
    response = requests.get(url, timeout=25, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    payload = response.json()
    result = payload.get("chart", {}).get("result", [])
    if not result:
        raise ValueError(f"No market data returned for {asset.symbol}")

    result = result[0]
    quote = result["indicators"]["quote"][0]
    adjusted = result.get("indicators", {}).get("adjclose", [{}])[0].get("adjclose")
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_localize(None).normalize(),
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": adjusted if adjusted else quote.get("close"),
            "volume": quote.get("volume"),
        }
    ).dropna(subset=["date", "close"])
    df["symbol"] = asset.symbol
    df["name"] = asset.name
    df["group_name"] = asset.group
    return df[["date", "symbol", "name", "group_name", "open", "high", "low", "close", "volume"]]


def fetch_fred_series(series_id: str, label: str) -> pd.DataFrame:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = _download_csv(url)
    df = df.rename(columns={"observation_date": "date", series_id: "value"})
    df["date"] = pd.to_datetime(df["date"])
    df["series_id"] = series_id
    df["series_name"] = label
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df[["date", "series_id", "series_name", "value"]].dropna()


def build_demo_prices() -> pd.DataFrame:
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=650)
    rng = np.random.default_rng(12703027)
    frames = []
    profiles = {
        "SPY": (470, 0.00035, 0.010),
        "QQQ": (400, 0.00045, 0.014),
        "GLD": (185, 0.00020, 0.008),
        "TLT": (92, -0.00005, 0.011),
        "USO": (72, 0.00010, 0.018),
    }
    asset_map = {asset.symbol: asset for asset in ASSETS}
    common_shock = rng.normal(0, 0.006, len(dates))

    for symbol, (start, drift, vol) in profiles.items():
        asset = asset_map[symbol]
        returns = drift + 0.45 * common_shock + rng.normal(0, vol, len(dates))
        close = start * np.exp(np.cumsum(returns))
        open_ = close * (1 + rng.normal(0, 0.003, len(dates)))
        high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.015, len(dates)))
        low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.015, len(dates)))
        volume = rng.integers(1_000_000, 90_000_000, len(dates))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "symbol": symbol,
                    "name": asset.name,
                    "group_name": asset.group,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def build_demo_macro() -> pd.DataFrame:
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=650, freq="B")
    rng = np.random.default_rng(20260505)
    rows = []
    base = {
        "VIXCLS": (18, 4.5),
        "DGS10": (4.2, 0.35),
        "CPIAUCSL": (310, 3.0),
        "UNRATE": (4.0, 0.25),
        "FEDFUNDS": (5.0, 0.18),
    }
    for series_id, name in FRED_SERIES.items():
        center, noise = base[series_id]
        seasonal = np.sin(np.linspace(0, 9, len(dates))) * noise
        value = center + seasonal + rng.normal(0, noise / 3, len(dates))
        if series_id == "VIXCLS":
            value = np.clip(value, 10, 45)
        rows.append(pd.DataFrame({"date": dates, "series_id": series_id, "series_name": name, "value": value}))
    return pd.concat(rows, ignore_index=True)


def transform_prices(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = prices.sort_values(["symbol", "date"]).copy()
    prices["daily_return"] = prices.groupby("symbol")["close"].pct_change()
    prices["price_index"] = prices.groupby("symbol")["close"].transform(lambda x: x / x.iloc[0] * 100)
    prices["rolling_vol_21d"] = (
        prices.groupby("symbol")["daily_return"].rolling(21).std().reset_index(level=0, drop=True) * np.sqrt(252)
    )
    prices["rolling_return_21d"] = prices.groupby("symbol")["close"].pct_change(21)
    prices["moving_avg_50d"] = prices.groupby("symbol")["close"].transform(lambda x: x.rolling(50).mean())
    prices["drawdown"] = prices.groupby("symbol")["close"].transform(lambda x: x / x.cummax() - 1)

    latest_rows = []
    for symbol, group in prices.groupby("symbol"):
        clean = group.dropna(subset=["daily_return"])
        latest = group.iloc[-1]
        latest_rows.append(
            {
                "symbol": symbol,
                "name": latest["name"],
                "group_name": latest["group_name"],
                "last_date": latest["date"],
                "last_close": latest["close"],
                "return_21d": latest["rolling_return_21d"],
                "volatility_21d": latest["rolling_vol_21d"],
                "max_drawdown": group["drawdown"].min(),
                "sharpe_proxy": clean["daily_return"].mean() / clean["daily_return"].std() * np.sqrt(252)
                if clean["daily_return"].std()
                else np.nan,
            }
        )

    return prices, pd.DataFrame(latest_rows)


def transform_macro(macro: pd.DataFrame) -> pd.DataFrame:
    macro = macro.sort_values(["series_id", "date"]).copy()
    macro["change_30d"] = macro.groupby("series_id")["value"].diff(30)
    macro["z_score"] = macro.groupby("series_id")["value"].transform(
        lambda x: (x - x.rolling(252, min_periods=60).mean()) / x.rolling(252, min_periods=60).std()
    )
    return macro


def build_risk_regime(prices: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    spy = prices[prices["symbol"] == "SPY"][["date", "daily_return", "rolling_vol_21d", "drawdown"]].copy()
    vix = macro[macro["series_id"] == "VIXCLS"][["date", "value"]].rename(columns={"value": "vix"})
    rate = macro[macro["series_id"] == "DGS10"][["date", "value"]].rename(columns={"value": "ten_year_yield"})
    df = spy.merge(vix, on="date", how="left").merge(rate, on="date", how="left").ffill()
    df["risk_score"] = (
        df["rolling_vol_21d"].fillna(df["rolling_vol_21d"].median()) * 55
        + (df["vix"].fillna(df["vix"].median()) / 40) * 30
        + df["drawdown"].abs().fillna(0) * 60
        + df["ten_year_yield"].diff(21).fillna(0).clip(lower=0) * 8
    )
    df["risk_score"] = df["risk_score"].clip(0, 100)
    df["regime"] = pd.cut(
        df["risk_score"],
        bins=[-1, 30, 60, 101],
        labels=["Calm", "Watch", "Stress"],
    )
    return df[["date", "vix", "ten_year_yield", "risk_score", "regime"]]


def save_database(prices: pd.DataFrame, summary: pd.DataFrame, macro: pd.DataFrame, risk: pd.DataFrame) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    metadata = pd.DataFrame(
        [
            {
                "key": "last_refresh_utc",
                "value": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            {"key": "pipeline_version", "value": "1.0"},
        ]
    )
    with sqlite3.connect(DB_PATH) as conn:
        prices.to_sql("asset_prices", conn, if_exists="replace", index=False)
        summary.to_sql("asset_summary", conn, if_exists="replace", index=False)
        macro.to_sql("macro_series", conn, if_exists="replace", index=False)
        risk.to_sql("risk_regime", conn, if_exists="replace", index=False)
        metadata.to_sql("metadata", conn, if_exists="replace", index=False)


def run_pipeline() -> Path:
    try:
        price_frames = []
        for asset in ASSETS:
            try:
                price_frames.append(fetch_asset_prices(asset))
            except Exception as exc:
                print(f"Live market download failed for {asset.symbol}: {exc}")
        prices = pd.concat(price_frames, ignore_index=True) if price_frames else build_demo_prices()

        macro_frames = []
        for series_id, label in FRED_SERIES.items():
            try:
                macro_frames.append(fetch_fred_series(series_id, label))
            except Exception as exc:
                print(f"Live macro download failed for {series_id}: {exc}")
        macro = pd.concat(macro_frames, ignore_index=True) if macro_frames else build_demo_macro()
    except Exception as exc:
        print(f"Pipeline fallback activated, using deterministic demo data instead: {exc}")
        prices = build_demo_prices()
        macro = build_demo_macro()

    prices, summary = transform_prices(prices)
    macro = transform_macro(macro)
    risk = build_risk_regime(prices, macro)
    save_database(prices, summary, macro, risk)
    return DB_PATH


if __name__ == "__main__":
    path = run_pipeline()
    print(f"Pipeline complete: {path}")
