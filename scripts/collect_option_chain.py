"""Save one snapshot of the full SPX option chain to data/ (run once per trading day).

Free option data only exists as a current snapshot. Running this script daily (e.g. with cron
on a server, after the US close at 22:15 UTC) builds an own history, which makes it possible to
study how stable the calibrated Heston parameters are over time.

    15 22 * * 1-5  cd /path/to/derivatives-pricing && .venv/bin/python scripts/collect_option_chain.py
"""

from derivpricing.market_data import download_spx_chain

if __name__ == "__main__":
    chain = download_spx_chain()
    print(f"Saved {len(chain)} contracts, {chain['expiry'].nunique()} expiries, spot {chain['spot'].iloc[0]:,.2f}")
