"""S&P 500 (SPX) option chains: download, cleaning, forward extraction and implied volatilities.

Pipeline
--------
1. `download_spx_chain` saves a snapshot of all SPX calls and puts (Yahoo Finance) to data/.
2. `implied_forwards` reads the forward F and discount factor D of every expiry from put-call
   parity, C - P = D (F - K), by a linear regression of C - P on K near the money.
   This avoids any assumption about dividends or the interest rate.
3. `build_surface` keeps liquid out-of-the-money options and computes Black implied vols.

Price used: the bid/ask mid if both quotes are positive (trading hours), otherwise the last
traded price (weekends and holidays, when Yahoo shows zero quotes).
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from derivpricing.black_scholes import implied_vol

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def download_spx_chain(ticker: str = "^SPX", max_expiries: int | None = None) -> pd.DataFrame:
    """Download all calls and puts of the SPX option chain and save them as CSV in data/."""
    import yfinance as yf

    tk = yf.Ticker(ticker)
    spot = float(tk.history(period="5d")["Close"].iloc[-1])
    frames = []
    for expiry in tk.options[:max_expiries]:
        chain = tk.option_chain(expiry)
        for kind, df in (("call", chain.calls), ("put", chain.puts)):
            df = df.assign(expiry=expiry, type=kind)
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["spot"] = spot
    out["snapshot"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    DATA_DIR.mkdir(exist_ok=True)
    out.to_csv(DATA_DIR / f"spx_chain_{datetime.now():%Y%m%d}.csv", index=False)
    return out


def load_chain(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["lastTradeDate"])


def clean_chain(chain: pd.DataFrame, valuation_date: pd.Timestamp, max_trade_age_days: int = 4) -> pd.DataFrame:
    """Add price and time to maturity, drop stale and illiquid quotes."""
    df = chain.copy()
    has_quotes = (df["bid"] > 0) & (df["ask"] > 0)
    df["price"] = np.where(has_quotes, 0.5 * (df["bid"] + df["ask"]), df["lastPrice"])
    # SPX options settle at the 16:00 New York close = 21:00 UTC (Yahoo trade times are in UTC)
    expiry = pd.to_datetime(df["expiry"]) + pd.Timedelta(hours=21)
    df["T"] = (expiry - valuation_date).dt.total_seconds() / (365.25 * 24 * 3600)
    trade_time = pd.to_datetime(df["lastTradeDate"]).dt.tz_localize(None)
    fresh = has_quotes | ((valuation_date - trade_time).dt.days <= max_trade_age_days)
    liquid = (df["volume"].fillna(0) > 0) | (df["openInterest"].fillna(0) > 50)
    keep = fresh & liquid & (df["price"] > 0.05) & (df["T"] > 0)
    return df.loc[keep, ["expiry", "type", "strike", "price", "T", "spot", "volume", "openInterest"]]


def implied_forwards(df: pd.DataFrame, rate: float | None = None, band: float = 0.05) -> pd.DataFrame:
    """Forward F and discount factor D per expiry from put-call parity C - P = D (F - K).

    rate given (recommended): D = exp(-rate * T) and every call/put pair near the money gives
        F_i = K_i + (C_i - P_i) / D;   F = median of the F_i (robust to stale single quotes).
    rate None: regress C - P on K (slope = -D, intercept = D F). This needs synchronous quotes
        (bid/ask during trading hours); with stale last prices it is unreliable.
    Expiries with fewer than 5 call/put pairs within +-band of the spot are dropped.
    """
    rows = []
    for expiry, g in df.groupby("expiry"):
        calls = g[g["type"] == "call"].set_index("strike")["price"]
        puts = g[g["type"] == "put"].set_index("strike")["price"]
        pairs = pd.concat([calls, puts], axis=1, join="inner", keys=["C", "P"])
        spot, T = g["spot"].iloc[0], g["T"].iloc[0]
        pairs = pairs[(pairs.index > spot * (1 - band)) & (pairs.index < spot * (1 + band))]
        if len(pairs) < 5 or T <= 0:
            continue
        K = pairs.index.to_numpy()
        diff = (pairs["C"] - pairs["P"]).to_numpy()
        if rate is not None:
            D = np.exp(-rate * T)
            F = float(np.median(K + diff / D))
        else:
            slope, intercept = np.polyfit(K, diff, 1)
            D, F = -slope, intercept / -slope
            if not (0.85 < D <= 1.001):
                continue
        rows.append({"expiry": expiry, "T": T, "D": D, "F": F, "pairs": len(pairs),
                     "carry": np.log(F / spot) / T})
    return pd.DataFrame(rows).set_index("expiry")


def build_surface(df: pd.DataFrame, fwd: pd.DataFrame, moneyness: tuple[float, float] = (0.75, 1.25),
                  min_T: float = 14 / 365, max_T: float = 2.5) -> pd.DataFrame:
    """Implied-vol surface from out-of-the-money options (puts below F, calls above F)."""
    df = df.join(fwd[["F", "D"]], on="expiry", how="inner")
    df["k"] = df["strike"] / df["F"]
    otm = ((df["type"] == "put") & (df["k"] < 1)) | ((df["type"] == "call") & (df["k"] >= 1))
    df = df[otm & df["k"].between(*moneyness) & df["T"].between(min_T, max_T)].copy()
    df["iv"] = [implied_vol(p, F, K, T, D, call=(t == "call"))
                for p, F, K, T, D, t in zip(df["price"], df["F"], df["strike"], df["T"], df["D"], df["type"])]
    df = df.dropna(subset=["iv"])
    return df[(df["iv"] > 0.02) & (df["iv"] < 1.5)].sort_values(["T", "strike"])


def latest_rate() -> float:
    """13-week T-bill yield (Yahoo ^IRX) as the risk-free rate."""
    import yfinance as yf

    irx = yf.download("^IRX", period="10d", progress=False, auto_adjust=True)["Close"].squeeze().dropna()
    return float(irx.iloc[-1]) / 100


def load_latest_surface(download: bool = False, min_options: int = 15):
    """Latest snapshot in data/ -> cleaned implied-vol surface.

    Returns (surface, chain, valuation time, rate). Used by all scripts that need market data.
    """
    snapshots = sorted(DATA_DIR.glob("spx_chain_*.csv"))
    if download or not snapshots:
        download_spx_chain()
        snapshots = sorted(DATA_DIR.glob("spx_chain_*.csv"))
    chain = load_chain(snapshots[-1])
    valuation = pd.to_datetime(chain["lastTradeDate"]).dt.tz_localize(None).max()
    rate = latest_rate()
    df = clean_chain(chain, valuation)
    fwd = implied_forwards(df, rate=rate)
    surface = build_surface(df, fwd, moneyness=(0.75, 1.25), min_T=30 / 365, max_T=2.5)
    counts = surface.groupby("expiry").size()
    surface = surface[surface["expiry"].isin(counts[counts >= min_options].index)].reset_index(drop=True)
    return surface, chain, valuation, rate
