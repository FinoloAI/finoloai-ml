"""Candidate universe for recommendations: NIFTY 50 constituents with sectors.

Index constituents change periodically - review this list against NSE's published
NIFTY 50 list. Symbols that fail to download are skipped automatically.
"""

NIFTY50: dict[str, str] = {
    "ADANIENT": "Metals & Mining",
    "ADANIPORTS": "Services",
    "APOLLOHOSP": "Healthcare",
    "ASIANPAINT": "Consumer Durables",
    "AXISBANK": "Financial Services",
    "BAJAJ-AUTO": "Automobile",
    "BAJAJFINSV": "Financial Services",
    "BAJFINANCE": "Financial Services",
    "BEL": "Capital Goods",
    "BHARTIARTL": "Telecom",
    "CIPLA": "Healthcare",
    "COALINDIA": "Oil Gas & Energy",
    "DRREDDY": "Healthcare",
    "EICHERMOT": "Automobile",
    "ETERNAL": "Consumer Services",
    "GRASIM": "Construction Materials",
    "HCLTECH": "Information Technology",
    "HDFCBANK": "Financial Services",
    "HDFCLIFE": "Financial Services",
    "HINDALCO": "Metals & Mining",
    "HINDUNILVR": "FMCG",
    "ICICIBANK": "Financial Services",
    "INDIGO": "Services",
    "INFY": "Information Technology",
    "ITC": "FMCG",
    "JIOFIN": "Financial Services",
    "JSWSTEEL": "Metals & Mining",
    "KOTAKBANK": "Financial Services",
    "LT": "Construction",
    "M&M": "Automobile",
    "MARUTI": "Automobile",
    "MAXHEALTH": "Healthcare",
    "NESTLEIND": "FMCG",
    "NTPC": "Power",
    "ONGC": "Oil Gas & Energy",
    "POWERGRID": "Power",
    "RELIANCE": "Oil Gas & Energy",
    "SBILIFE": "Financial Services",
    "SBIN": "Financial Services",
    "SHRIRAMFIN": "Financial Services",
    "SUNPHARMA": "Healthcare",
    "TATACONSUM": "FMCG",
    "TATASTEEL": "Metals & Mining",
    "TCS": "Information Technology",
    "TECHM": "Information Technology",
    "TITAN": "Consumer Durables",
    "TMPV": "Automobile",
    "TRENT": "Consumer Services",
    "ULTRACEMCO": "Construction Materials",
    "WIPRO": "Information Technology",
}


def to_yahoo(trading_symbol: str) -> str:
    """Groww NSE trading symbol -> Yahoo Finance ticker."""
    s = trading_symbol.strip().upper()
    if s.startswith("^") or s.endswith((".NS", ".BO")):
        return s
    return f"{s}.NS"


def from_yahoo(ticker: str) -> str:
    return ticker.removesuffix(".NS").removesuffix(".BO")


def sector_of(trading_symbol: str) -> str:
    return NIFTY50.get(trading_symbol.upper(), "Other")
