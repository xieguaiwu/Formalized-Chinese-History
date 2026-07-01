"""
FRED data fetching for macro SSM experiments.

Uses the fredapi library to download US macroeconomic time series.
Requires FRED API key: https://fred.stlouisfed.org/docs/api/api_key.html
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path

# FRED API key - set via environment or config
FRED_API_KEY = os.environ.get("FRED_API_KEY", "")

SERIES_CATALOG = {
    "GDPC1": "Real Gross Domestic Product (Billions Chained 2017$)",
    "GDPDEF": "Gross Domestic Product: Implicit Price Deflator",
    "UNRATE": "Civilian Unemployment Rate (%)",
    "FEDFUNDS": "Effective Federal Funds Rate (%)",
    "INDPRO": "Industrial Production Index (2017=100)",
    "PAYEMS": "All Employees, Total Nonfarm (Thousands)",
    "T10Y2Y": "10-Year Treasury Constant Maturity Minus 2-Year Treasury",
    "CPIAUCSL": "Consumer Price Index for All Urban Consumers",
    "M2SL": "M2 Money Stock (Billions of $)",
    "TOTBUS": "Nonfinancial Corporate Business; Liabilities (Billions $)",
    "DGDP": "Gross Domestic Product: Chain-type Price Index (2009=100)",
    "RECESSION": "NBER Recession Indicators",
}

def fetch_fred_data(series_ids=None, start="1960-01-01", end=None, freq="QE"):
    """Fetch FRED time series data.
    
    Args:
        series_ids: List of FRED series IDs. Default: key macro indicators.
        start: Start date.
        end: End date (default: today).
        freq: Frequency ('q'=quarterly, 'm'=monthly, 'a'=annual)
    
    Returns:
        pd.DataFrame with columns = series_ids, index = datetime
    """
    if not FRED_API_KEY:
        print("No FRED_API_KEY set. Using synthetic test data.")
        return _make_synthetic_macro_data(T=200)
    
    try:
        from fredapi import Fred
        fred = Fred(api_key=FRED_API_KEY)
    except ImportError:
        print("fredapi not installed. Using synthetic data.")
        return _make_synthetic_macro_data(T=200)
    
    if series_ids is None:
        series_ids = ["GDPC1", "GDPDEF", "UNRATE", "FEDFUNDS", "INDPRO", "T10Y2Y", "M2SL"]
    
    data = {}
    for sid in series_ids:
        try:
            series = fred.get_series(sid, start, end)
            # Convert to quarterly if needed
            if freq == "q":
                series = series.resample("QE").last()
            data[sid] = series
            print(f"  {sid}: {len(series)} obs ({series.index[0]:%Y}–{series.index[-1]:%Y})")
        except Exception as e:
            print(f"  {sid}: FAILED ({e})")
    
    df = pd.DataFrame(data)
    df = df.dropna(how="all")
    return df


def preprocess_macro_data(df):
    """Convert macro data to stationary time series for SSM.
    
    Transformations:
    - GDP: log difference (growth rate)
    - Prices: log difference (inflation rate)
    - Rates: level (already stationary)
    - Industrial production: log difference
    - Money: log difference
    """
    transformed = {}
    
    if "GDPC1" in df.columns:
        gdp = np.log(df["GDPC1"].dropna())
        transformed["gdp_growth"] = gdp.diff().dropna() * 100
    
    if "GDPDEF" in df.columns or "CPIAUCSL" in df.columns:
        price_col = "GDPDEF" if "GDPDEF" in df.columns else "CPIAUCSL"
        prices = np.log(df[price_col].dropna())
        transformed["inflation"] = prices.diff().dropna() * 100
    
    if "FEDFUNDS" in df.columns:
        transformed["fedfunds"] = df["FEDFUNDS"].dropna()
    
    if "UNRATE" in df.columns:
        transformed["unemployment"] = df["UNRATE"].dropna()
    
    if "INDPRO" in df.columns:
        ip = np.log(df["INDPRO"].dropna())
        transformed["indpro_growth"] = ip.diff().dropna() * 100
    
    if "T10Y2Y" in df.columns:
        transformed["t10y2y"] = df["T10Y2Y"].dropna()
    
    if "M2SL" in df.columns:
        m2 = np.log(df["M2SL"].dropna())
        transformed["m2_growth"] = m2.diff().dropna() * 100
    
    result = pd.DataFrame(transformed).dropna()
    return result


def _make_synthetic_macro_data(T=200):
    """Generate synthetic macro-like data for testing."""
    np.random.seed(42)
    dates = pd.date_range("1960-01-01", periods=T, freq="QE")
    
    # GDP growth (around 2-3% annual)
    gdp = np.cumsum(np.random.normal(0.65, 0.8, T)) + 100
    
    # Inflation (around 2-4%, with 1970s spike)
    inflation = np.random.normal(1.0, 0.5, T)
    inflation[40:60] += 3.0  # 1970s oil shock
    
    # Fed funds rate
    fedfunds = inflation * 0.8 + np.random.normal(1.0, 0.5, T)
    
    # Unemployment
    unemp = 5.0 + 0.5 * np.cumsum(np.random.normal(0, 0.2, T))
    unemp = np.clip(unemp, 2.5, 12.0)
    
    # Industrial production growth
    indpro = np.cumsum(np.random.normal(0.5, 0.6, T)) + 100
    
    df = pd.DataFrame({
        "gdp_growth": gdp,
        "inflation": inflation,
        "fedfunds": fedfunds,
        "unemployment": unemp,
        "indpro_growth": indpro,
    }, index=dates)
    
    print(f"Generated synthetic macro data: {len(df)} obs, {list(df.columns)}")
    return df


def get_recession_dates():
    """Return NBER recession periods as list of (start, end) tuples."""
    return [
        ("1960-04-01", "1961-02-01"),
        ("1969-12-01", "1970-11-01"),
        ("1973-11-01", "1975-03-01"),
        ("1980-01-01", "1980-07-01"),
        ("1981-07-01", "1982-11-01"),
        ("1990-07-01", "1991-03-01"),
        ("2001-03-01", "2001-11-01"),
        ("2007-12-01", "2009-06-01"),
        ("2020-02-01", "2020-04-01"),
    ]


if __name__ == "__main__":
    df = fetch_fred_data()
    if len(df) > 10:
        proc = preprocess_macro_data(df)
        print(f"\nPreprocessed: {proc.shape}")
        print(proc.head())
        proc.to_csv(Path(__file__).parent.parent / "results" / "macro_data.csv")
    else:
        print("Using synthetic data. Set FRED_API_KEY for real data.")
