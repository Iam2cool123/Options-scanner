"""
Options Live Scanner (lean version, Python / yfinance)

Install once:
    python -m pip install yfinance pandas openpyxl
    python -m pip install xlwings          # optional: live updates into an OPEN Excel window

Run:
    python options_live_scanner.py           # refresh forever
    python options_live_scanner.py --once    # one refresh, then exit

Data is from Yahoo Finance: free, delayed ~15 min, not for order execution.
"""
import math
import os
import sys
import time
from datetime import datetime, date
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
TICKERS = ["AMD", "MSFT", "PLTR", "AAPL", "TSM", "META", "TSLA", "NFLX", "GOOGL", "BABA",
           "NVDA", "MU", "NOW", "AMZN", "SPCX", "KO", "SOFI", "MRVL", "XOM", "CVX",
           "GM", "F", "RIVN", "RKLB", "BA", "LMT", "PEP", "PG", "WMT", "JPM", "BAC", "HOOD"]
SECTOR = {
    "AMD": "Semiconductors", "TSM": "Semiconductors", "NVDA": "Semiconductors",
    "MU": "Semiconductors", "MRVL": "Semiconductors",
    "MSFT": "Software", "NOW": "Software", "PLTR": "Software",
    "AAPL": "Internet & Platforms", "GOOGL": "Internet & Platforms", "META": "Internet & Platforms",
    "AMZN": "Internet & Platforms", "NFLX": "Internet & Platforms", "BABA": "Internet & Platforms",
    "TSLA": "Autos / EV", "GM": "Autos / EV", "F": "Autos / EV", "RIVN": "Autos / EV",
    "SPCX": "Aerospace / Space", "RKLB": "Aerospace / Space", "BA": "Aerospace / Space",
    "LMT": "Aerospace / Space", "KO": "Consumer Staples", "PEP": "Consumer Staples",
    "PG": "Consumer Staples", "WMT": "Consumer Staples", "SOFI": "Financials",
    "JPM": "Financials", "BAC": "Financials", "HOOD": "Financials",
    "XOM": "Energy", "CVX": "Energy",
}

MIN_DTE, MAX_DTE, TARGET_DTE = 20, 30, 25
OPTION_TYPES = ["Call", "Put"]
DELTA_MIN, DELTA_MAX, TARGET_DELTA = 0.60, 0.85, None
MAX_THETA_PCT = 0.03
MAX_THETA_DOLLARS = None
MAX_PREMIUM_PCT = 0.10
MAX_PREMIUM_DOLLARS = None
GATE_STRONG, GATE_WEAK = 65, 35
CONVICTION_HIGH, CONVICTION_MEDIUM = 40, 20
ENTRY_MIN_CONVICTION = "Medium"
MAX_SPREAD_PCT = 0.10
MIN_OPEN_INTEREST = 100
MAX_EXTENSION_ATR = 3
CHAIN_STRIKES_EACH_SIDE = 8
STRIKE_BAND = 0.30        # only look at strikes within +/-30% of the stock price (faster)
RISK_FREE_RATE = 0.04
AUTO_RISK_FREE = True

USE_MARKET_REGIME = True
VIX_CAUTION, VIX_RISK_OFF = 20, 25
MAX_IV_HV = 1.5
EVENT_BUFFER_DAYS = 1
MACRO_EVENTS = {"2026-12-09": "FOMC decision", "2026-12-10": "CPI (Nov data)"}

USE_ML = True
ML_FILE = "ml_predictions.csv"
ML_MODE = "show"          # "show", "confirm" or "replace"
ML_THRESHOLD = 0.55
ML_MAX_AGE_DAYS = 3

REFRESH_SECONDS = 300           # was 90; Yahoo data is delayed anyway
CLOSED_REFRESH_SECONDS = 1800   # market closed: nothing changes, so check rarely
OUTPUT_FILE = "options_live_scanner.xlsx"
USE_XLWINGS = True
WRITE_CHAIN = False             # ChainData sheet is ~1,000 rows; turn on only if you use it

MIN_SECTOR_SIZE, SECTOR_WEIGHT = 3, 0.7
SECTOR_METRICS = ["P/E", "P/B", "ROE", "Debt/Equity"]
ET = ZoneInfo("America/New_York")
REGIME = {"label": "UNKNOWN", "text": "regime off"}
ML_PREDS = {}
_CONV_RANK = {"Low": 0, "Medium": 1, "High": 2}


def _target_delta():
    t = TARGET_DELTA if TARGET_DELTA is not None else (DELTA_MIN + DELTA_MAX) / 2
    return min(max(abs(t), DELTA_MIN), DELTA_MAX)


def _in_delta_range(d):
    return d is not None and DELTA_MIN <= abs(d) <= DELTA_MAX


# ----------------------------------------------------------------------------
# Caches: the big speed-up. Daily bars only need re-downloading every ~30 min.
# ----------------------------------------------------------------------------
_tickers, _hist_cache, _fund_cache = {}, {}, {}


def _tk(symbol):
    if symbol not in _tickers:
        _tickers[symbol] = yf.Ticker(symbol)
    return _tickers[symbol]


def _hist(symbol, period="7mo", ttl=1800):
    key, now = (symbol, period), time.time()
    if key in _hist_cache and now - _hist_cache[key][0] < ttl:
        return _hist_cache[key][1]
    h = _tk(symbol).history(period=period, interval="1d", auto_adjust=True)
    if not h.empty:
        _hist_cache[key] = (now, h)
    return h


# ----------------------------------------------------------------------------
# Black-Scholes Greeks
# ----------------------------------------------------------------------------
def _cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_greeks(S, K, days, iv, r=None, kind="Call"):
    """delta, gamma, theta (per day), vega (per vol point)."""
    r = RISK_FREE_RATE if r is None else r
    if not all(v and v > 0 for v in (S, K, days, iv)):
        return None, None, None, None
    T = days / 365.0
    sqT = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * iv * iv) * T) / (iv * sqT)
    d2 = d1 - iv * sqT
    gamma = _pdf(d1) / (S * iv * sqT)
    vega = S * _pdf(d1) * sqT / 100.0
    base = -S * _pdf(d1) * iv / (2 * sqT)
    if kind == "Call":
        return _cdf(d1), gamma, (base - r * K * math.exp(-r * T) * _cdf(d2)) / 365.0, vega
    return _cdf(d1) - 1.0, gamma, (base + r * K * math.exp(-r * T) * _cdf(-d2)) / 365.0, vega


# ----------------------------------------------------------------------------
# Market regime
# ----------------------------------------------------------------------------
def _last_and_ma(symbol, ma_days=50):
    h = _hist(symbol, "6mo", ttl=900)
    if h.empty:
        return None, None, None
    c = h["Close"]
    ma = float(c.rolling(ma_days).mean().iloc[-1]) if len(c) >= ma_days else None
    chg = float(c.iloc[-1] - c.iloc[-21]) if len(c) > 21 else None
    return float(c.iloc[-1]), ma, chg


def next_events(within_days=None):
    today = datetime.now(ET).date()
    out = []
    for d, name in sorted(MACRO_EVENTS.items()):
        dd = datetime.strptime(d, "%Y-%m-%d").date()
        days = (dd - today).days
        if days >= 0 and (within_days is None or days <= within_days):
            out.append((dd, name, days))
    return out


def update_market_regime():
    global RISK_FREE_RATE
    if AUTO_RISK_FREE:
        try:
            irx = _last_and_ma("^IRX")[0]
            if irx and 0 < irx < 20:
                RISK_FREE_RATE = irx / 100.0
        except Exception as e:
            print(f"  (T-bill rate unavailable, using {RISK_FREE_RATE:.2%}: {e})")
    if not USE_MARKET_REGIME:
        REGIME.update(label="OFF", text="regime filter off")
        return
    try:
        spy, spy50, _ = _last_and_ma("SPY")
        qqq, qqq50, _ = _last_and_ma("QQQ")
        vix = _last_and_ma("^VIX")[0]
        tnx, _, tnx_chg = _last_and_ma("^TNX")
    except Exception as e:
        REGIME.update(label="UNKNOWN", text=f"regime data unavailable ({e})")
        return
    spy_below = spy is not None and spy50 is not None and spy < spy50
    qqq_below = qqq is not None and qqq50 is not None and qqq < qqq50
    if (vix is not None and vix >= VIX_RISK_OFF) or (spy_below and qqq_below):
        label = "RISK-OFF"
    elif (vix is not None and vix >= VIX_CAUTION) or spy_below or qqq_below:
        label = "CAUTION"
    else:
        label = "RISK-ON"
    bits = [f"VIX {vix:.1f}" if vix is not None else "VIX n/a",
            f"SPY {'below' if spy_below else 'above'} 50d",
            f"QQQ {'below' if qqq_below else 'above'} 50d"]
    if tnx is not None:
        y = tnx / 10 if tnx > 20 else tnx
        bits.append(f"10Y {y:.2f}%")
    ev = next_events()
    if ev:
        bits.append(f"next: {ev[0][1]} {ev[0][0]:%b %d} ({ev[0][2]}d)")
    REGIME.update(label=label, text=f"{label} | " + ", ".join(bits) + f" | r={RISK_FREE_RATE:.2%}")


# ----------------------------------------------------------------------------
# Data fetching
# ----------------------------------------------------------------------------
def get_fundamentals(symbol):
    today = date.today()
    cached = _fund_cache.get(symbol)
    if cached and cached["_date"] == today:
        return cached
    try:
        info = _tk(symbol).info or {}
    except Exception as e:
        print(f"  [{symbol}] fundamentals unavailable: {e}")
        info = {}
    rate, px = info.get("dividendRate"), info.get("currentPrice") or info.get("regularMarketPrice")
    de = info.get("debtToEquity")
    data = {"_date": today, "pe": info.get("trailingPE"), "pb": info.get("priceToBook"),
            "roe": info.get("returnOnEquity"), "de": de / 100.0 if de is not None else None,
            "dy": rate / px if rate and px else (0.0 if px else None)}
    _fund_cache[symbol] = data
    return data


def fetch_stock(symbol):
    hist = _hist(symbol)
    if hist.empty:
        raise ValueError("no price history returned")
    closes = hist["Close"]
    try:
        price = float(_tk(symbol).fast_info["last_price"])
    except Exception:
        price = None
    if not price or math.isnan(price):
        price = float(closes.iloc[-1])
    tr = pd.concat([hist["High"] - hist["Low"], (hist["High"] - closes.shift()).abs(),
                    (hist["Low"] - closes.shift()).abs()], axis=1).max(axis=1)
    atr14 = float(tr.rolling(14).mean().iloc[-1])
    ma20 = float(closes.rolling(20).mean().iloc[-1])
    hv20 = float(closes.pct_change().apply(lambda x: math.log1p(x) if x > -1 else float("nan"))
                 .tail(20).std() * math.sqrt(252))
    f = get_fundamentals(symbol)
    return {
        "Ticker": symbol, "Sector": SECTOR.get(symbol, "Other"), "Current Price": price,
        "P/E": f["pe"], "P/B": f["pb"], "ROE": f["roe"], "Debt/Equity": f["de"],
        "Dividend Yield": f["dy"],
        "3M Momentum": price / float(closes.iloc[-63]) - 1 if len(closes) > 63 else None,
        "6M Momentum": price / float(closes.iloc[-126]) - 1 if len(closes) > 126 else None,
        "MA20": ma20, "MA50": float(closes.rolling(50).mean().iloc[-1]) if len(closes) >= 50 else None,
        "HV20": hv20, "Extension (ATR)": (price - ma20) / atr14 if atr14 else None,
    }


def _pick_contract(df, symbol, expiry, dte, price, kind, stamp, hv):
    df = df.fillna(0)
    df = df[(df["strike"] >= price * (1 - STRIKE_BAND)) & (df["strike"] <= price * (1 + STRIKE_BAND))]
    df = df.sort_values("strike").reset_index(drop=True)
    if df.empty:
        return None, []

    def _delta(row):
        if row["impliedVolatility"] < 0.01:
            return float("nan")
        d = bs_greeks(price, float(row["strike"]), max(dte, 1), float(row["impliedVolatility"]), kind=kind)[0]
        return float("nan") if d is None else d

    df["calc_delta"] = df.apply(_delta, axis=1)
    if df["calc_delta"].notna().any():
        dist = (df["calc_delta"].abs() - _target_delta()).abs()
        in_range = df["calc_delta"].abs().between(DELTA_MIN, DELTA_MAX)
        mid = (df["bid"] + df["ask"]) / 2
        liquid = ((df["bid"] > 0) & (df["ask"] > 0) & (mid > 0)
                  & ((df["ask"] - df["bid"]) / mid.where(mid > 0) <= MAX_SPREAD_PCT)
                  & (df["openInterest"] >= MIN_OPEN_INTEREST))
        if (in_range & liquid).any():
            dist = dist.where(in_range & liquid)
        elif in_range.any():
            dist = dist.where(in_range)
        pick = int(dist.idxmin())
    else:
        pick = int((df["strike"] - price).abs().idxmin())

    chain_rows = []
    if WRITE_CHAIN:
        lo, hi = max(0, pick - CHAIN_STRIKES_EACH_SIDE), pick + CHAIN_STRIKES_EACH_SIDE + 1
        chain_rows = [{"Ticker": symbol, "Expiry": expiry, "Strike": r.strike, "Type": kind,
                       "Bid": r.bid, "Ask": r.ask, "Last": r.lastPrice, "Vol": int(r.volume),
                       "OI": int(r.openInterest), "IV %": round(r.impliedVolatility * 100, 2),
                       "Delta": None if math.isnan(r.calc_delta) else round(r.calc_delta, 3),
                       "Timestamp": stamp} for r in df.iloc[lo:hi].itertuples()]

    r = df.iloc[pick]
    bid, ask = float(r["bid"]), float(r["ask"])
    if bid > 0 and ask > 0:
        premium, spread = (bid + ask) / 2, (ask - bid) / ((bid + ask) / 2)
    else:
        premium, spread = float(r["lastPrice"]), None
    iv = float(r["impliedVolatility"])
    delta, gamma, theta, vega = bs_greeks(price, float(r["strike"]), max(dte, 1), iv, kind=kind)
    return {
        "Expiry": expiry, "Days": dte, "Type": kind, "Strike": float(r["strike"]),
        "Bid": bid, "Ask": ask, "Premium": premium,
        "Delta": delta, "Gamma": gamma, "Theta": theta, "Vega": vega,
        "Theta %/day": abs(theta) / premium if theta is not None and premium else None,
        "Theta $/day": abs(theta) * 100 if theta is not None else None,
        "IV": iv * 100, "IV/HV": iv / hv if hv else None,
        "Events Before Expiry": ", ".join(f"{n} {d:%b %d}" for d, n, _ in next_events(dte)),
        "Volume": int(r["volume"]), "Open Interest": int(r["openInterest"]),
        "Spread": spread, "Source Timestamp": stamp,
    }, chain_rows


def fetch_options(symbol, price, hv):
    tk, today = _tk(symbol), datetime.now(ET).date()
    window = []
    for e in tk.options:
        d = (datetime.strptime(e, "%Y-%m-%d").date() - today).days
        if MIN_DTE <= d <= MAX_DTE:
            window.append((e, d))
    picks = {k: None for k in OPTION_TYPES}
    if not window:
        return picks, []
    if TARGET_DTE is None:
        expiry, dte = window[0]
    else:
        def monthly(e):
            dd = datetime.strptime(e, "%Y-%m-%d").date()
            return dd.weekday() == 4 and 15 <= dd.day <= 21
        expiry, dte = min(window, key=lambda x: (abs(x[1] - TARGET_DTE), not monthly(x[0])))
    chain = tk.option_chain(expiry)
    stamp = datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S ET")
    rows = []
    for kind in OPTION_TYPES:
        side = chain.calls if kind == "Call" else chain.puts
        picks[kind], r = _pick_contract(side, symbol, expiry, dte, price, kind, stamp, hv)
        rows.extend(r)
    return picks, rows


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
def zscore(series, higher_is_better=True):
    s = pd.to_numeric(series, errors="coerce")
    if s.count() < 2 or s.std() == 0:
        return pd.Series(float("nan"), index=s.index)
    z = (s - s.mean()) / s.std()
    return z if higher_is_better else -z


def sector_zscore(df, col, higher_is_better=True):
    overall = zscore(df[col], higher_is_better)
    if col not in SECTOR_METRICS:
        return overall
    out = overall.copy()
    for _, idx in df.groupby("Sector").groups.items():
        vals = pd.to_numeric(df.loc[idx, col], errors="coerce")
        if vals.count() >= MIN_SECTOR_SIZE and vals.std() > 0:
            z = (vals - vals.mean()) / vals.std()
            z = z if higher_is_better else -z
            out.loc[idx] = SECTOR_WEIGHT * z + (1 - SECTOR_WEIGHT) * overall.loc[idx]
    return out


def score_stocks(df):
    specs = [("P/E", False), ("P/B", False), ("3M Momentum", True),
             ("6M Momentum", True), ("ROE", True), ("Debt/Equity", False)]
    z = pd.concat([sector_zscore(df, c, h) for c, h in specs], axis=1)
    df["Stock Score"] = (50 + 20 * z.mean(axis=1).fillna(0)).clip(0, 100).round(1)
    df["Stock Rank"] = df["Stock Score"].rank(ascending=False, method="min").astype(int)
    pe = pd.to_numeric(df["P/E"], errors="coerce")
    df["P/E vs Sector"] = pe / pe.groupby(df["Sector"]).transform(
        lambda x: x.median() if x.count() >= 2 else float("nan"))
    df["Option Gate"] = df["Stock Score"].apply(
        lambda s: "Strong: calls favored" if s >= GATE_STRONG
        else ("Weak: puts favored / exit calls" if s <= GATE_WEAK else "Neutral: wait for confirmation"))

    def bias(r):
        m3, m6 = r["3M Momentum"], r["6M Momentum"]
        if pd.notna(m3) and pd.notna(m6):
            if m3 > 0 and m6 > 0:
                return "Bullish"
            if m3 < 0 and m6 < 0:
                return "Bearish"
        return "Mixed / Range-bound"
    df["Trend Bias"] = df.apply(bias, axis=1)
    return df


def option_score(o):
    if not o:
        return 0.0
    pts = 0.0
    if o["Delta"] is not None:
        d = abs(o["Delta"])
        if _in_delta_range(d):
            pts += max(0, 25 - abs(d - _target_delta()) * 50)
        else:
            gap = DELTA_MIN - d if d < DELTA_MIN else d - DELTA_MAX
            pts += max(0, 15 - gap * 150)
    if o["Spread"] is not None:
        pts += max(0, 25 - o["Spread"] * 250)
    pts += min(15, math.log10(o["Open Interest"] + 1) * 5)
    pts += min(10, math.log10(o["Volume"] + 1) * 3.5)
    burn = o.get("Theta %/day")
    if burn is not None and MAX_THETA_PCT:
        pts += max(0, 15 * (1 - burn / MAX_THETA_PCT))
    if MAX_PREMIUM_PCT is None:
        pts += 10
    elif o["Premium"] and o.get("_price"):
        pct = o["Premium"] / o["_price"]
        pts += 10 if pct <= MAX_PREMIUM_PCT else max(0, 10 - (pct - MAX_PREMIUM_PCT) * 400)
    return round(min(pts, 100), 1)


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def direction_score(stock):
    d = 0.0
    m3, m6 = stock.get("3M Momentum"), stock.get("6M Momentum")
    if pd.notna(m3):
        d += _clip(m3 * 100, -30, 30)
    if pd.notna(m6):
        d += _clip(m6 * 50, -15, 15)
    px = stock["Current Price"]
    for ma in ("MA20", "MA50"):
        if pd.notna(stock.get(ma)):
            d += 10 if px > stock[ma] else -10
    d += (stock["Stock Score"] - 50) * 0.6
    d += {"RISK-ON": 5, "CAUTION": -5, "RISK-OFF": -15}.get(REGIME["label"], 0)
    return round(_clip(d, -100, 100), 1)


def _conviction(d):
    return "High" if abs(d) >= CONVICTION_HIGH else "Medium" if abs(d) >= CONVICTION_MEDIUM else "Low"


def load_ml_predictions():
    ML_PREDS.clear()
    if not USE_ML:
        return
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ML_FILE)
    if not os.path.exists(path):
        return
    try:
        age = (datetime.now() - datetime.fromtimestamp(os.path.getmtime(path))).days
        if age > ML_MAX_AGE_DAYS:
            print(f"  (ML: predictions are {age} days old, ignoring)")
            return
        df = pd.read_csv(path)
        ML_PREDS.update(dict(zip(df["Ticker"], df["P_Up"])))
    except Exception as e:
        print(f"  (ML: couldn't read {ML_FILE}: {e})")


def lean_and_conviction(stock):
    d = direction_score(stock)
    p = ML_PREDS.get(stock["Ticker"])
    if ML_MODE == "replace" and p is not None:
        gap = abs(p - 0.5)
        return d, ("Call" if p >= 0.5 else "Put"), ("High" if gap >= 0.10 else "Medium" if gap >= 0.05 else "Low")
    return d, ("Call" if d >= 0 else "Put"), _conviction(d)


def signal_text(stock, o):
    def gray(m):
        return f"GRAY | {m}"
    if not o:
        return gray("No expiry in the target DTE range")
    kind, px = o["Type"], stock["Current Price"]
    if o["Spread"] is None:
        return gray("No live quotes (market closed or pre-market)")
    if o["Spread"] > MAX_SPREAD_PCT or o["Open Interest"] < MIN_OPEN_INTEREST:
        return gray(f"Low liquidity: spread {o['Spread']:.0%} (max {MAX_SPREAD_PCT:.0%}), "
                    f"OI {o['Open Interest']} (min {MIN_OPEN_INTEREST}); no liquid strike in delta range")
    if not _in_delta_range(o["Delta"]):
        d = "n/a" if o["Delta"] is None else f"{abs(o['Delta']):.2f}"
        return gray(f"No strike in delta range {DELTA_MIN:.2f}-{DELTA_MAX:.2f} (closest: {d})")
    burn = o.get("Theta %/day")
    if burn is not None and MAX_THETA_PCT and burn > MAX_THETA_PCT:
        return gray(f"Theta too high: losing {burn:.1%}/day of premium (max {MAX_THETA_PCT:.1%})")
    if MAX_THETA_DOLLARS and o.get("Theta $/day") and o["Theta $/day"] > MAX_THETA_DOLLARS:
        return gray(f"Theta too high: ${o['Theta $/day']:.0f}/day per contract (max ${MAX_THETA_DOLLARS:.0f})")
    ivhv = o.get("IV/HV")
    if MAX_IV_HV and ivhv is not None and ivhv > MAX_IV_HV:
        return gray(f"Options expensive: IV {o['IV']:.0f}% is {ivhv:.1f}x realized vol; wait or consider a spread")
    ext = stock.get("Extension (ATR)")
    if ext is not None and kind == "Call" and ext > MAX_EXTENSION_ATR:
        return gray(f"TOO EXTENDED: {ext:.2f} ATR above MA20; don't chase")
    if ext is not None and kind == "Put" and ext < -MAX_EXTENSION_ATR:
        return gray(f"TOO EXTENDED: {abs(ext):.2f} ATR below MA20; don't chase")
    if MAX_PREMIUM_DOLLARS and o["Premium"] * 100 > MAX_PREMIUM_DOLLARS:
        return gray(f"Contract costs ${o['Premium'] * 100:,.0f} (max ${MAX_PREMIUM_DOLLARS:,.0f}); over budget")
    if MAX_PREMIUM_PCT is not None and o["Premium"] / px > MAX_PREMIUM_PCT:
        return gray(f"Premium {o['Premium'] / px:.1%} of stock price (max {MAX_PREMIUM_PCT:.1%}); don't chase")
    regime = REGIME["label"]
    d, lean, conv = lean_and_conviction(stock)
    if kind != lean:
        if conv == "High":
            return f"RED | Against the trend: stock strongly leans {lean.upper()} (score {d:+.0f})"
        return gray(f"Opposite side: stock leans {lean.upper()} (score {d:+.0f})")
    if _CONV_RANK[conv] < _CONV_RANK.get(ENTRY_MIN_CONVICTION, 1):
        return gray(f"{kind} lean but conviction {conv} (score {d:+.0f}; needs {ENTRY_MIN_CONVICTION})")
    p = ML_PREDS.get(stock["Ticker"])
    if ML_MODE == "confirm" and p is not None:
        need = ML_THRESHOLD if kind == "Call" else 1 - ML_THRESHOLD
        if (p < need) if kind == "Call" else (p > need):
            return gray(f"ML doesn't confirm: P(up) {p:.0%} (needs {'>=' if kind == 'Call' else '<='} {need:.0%})")
    if kind == "Call" and regime == "RISK-OFF":
        return gray("Setup OK but market is RISK-OFF: calls on hold")
    soon = next_events(EVENT_BUFFER_DAYS)
    if soon:
        return gray(f"Setup OK, but {soon[0][1]} in {soon[0][2]}d: wait for the release")
    note = (" (CAUTION market: size down)" if kind == "Call" and regime == "CAUTION"
            else " (RISK-OFF market supports puts)" if kind == "Put" and regime == "RISK-OFF" else "")
    ev = f" | {o['Events Before Expiry']} before expiry" if o.get("Events Before Expiry") else ""
    ml = f", ML P(up) {p:.0%}" if p is not None else ""
    return f"GREEN | {kind} conditions met ({conv} conviction, score {d:+.0f}{ml}): review for entry{note}{ev}"


def suggestion(stock, picks, signals):
    d, side, conviction = lean_and_conviction(stock)
    if side not in picks:
        side = next(iter(picks))
    o, sig = picks.get(side), signals.get(side, "")
    contract = f"{o['Expiry']} {o['Strike']:g}{side[0]}" if o else "no contract found"
    reason = sig.split("| ", 1)[1] if "| " in sig else sig
    if not o:
        action = f"GRAY | {side.upper()} lean, but no contract in your DTE range"
    elif sig.startswith("GREEN"):
        action = f"GREEN | BUY {side.upper()}: {reason}"
    elif conviction == "Low":
        action = f"GRAY | Slight {side.upper()} lean only (low conviction): consider skipping"
    elif sig.startswith("RED"):
        action = f"GRAY | {side.upper()} lean: {reason}"
    else:
        action = f"GRAY | {side.upper()} lean ({conviction}), not yet. {reason}"
    return d, side.upper(), conviction, contract, action


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
STOCK_COLS = (["Ticker", "Sector", "Current Price", "P/E", "P/E vs Sector", "P/B", "ROE", "Debt/Equity",
               "Dividend Yield", "3M Momentum", "6M Momentum", "Stock Score", "Stock Rank", "Option Gate",
               "Trend Bias", "Direction Score", "ML P(Up)", "Suggested", "Conviction", "Suggested Contract",
               "Suggested Signal"]
              + [c for k in OPTION_TYPES for c in (f"{k} Contract", f"{k} Score", f"{k} Signal")])
OPTION_COLS = ["Rank", "Ticker", "Sector", "Lean", "Stock Score", "Option Score", "Stock Price", "Expiry", "Days",
               "Type", "Strike", "Bid", "Ask", "Premium", "Cost / Contract", "Premium % of Stock", "Delta",
               "Gamma", "Theta", "Theta %/day", "Theta $/day", "Vega", "IV", "IV/HV", "Volume", "Open Interest",
               "Spread", "Extension (ATR)", "Events Before Expiry", "Signal / Reason", "Source Timestamp"]
PCT_COLS = {"ML P(Up)", "Premium % of Stock", "Avg 3M Momentum", "Avg 6M Momentum", "Theta %/day",
            "ROE", "Dividend Yield", "3M Momentum", "6M Momentum", "Spread", "Median ROE"}
FILLS = {"GREEN": "C6EFCE", "RED": "FFC7CE", "GRAY": "EDEDED"}


def _col_format(col):
    if col in PCT_COLS:
        return "0.0%"
    if col == "Theta $/day":
        return "$0.00"
    if col == "Cost / Contract":
        return "$#,##0"
    if col in {"Delta", "Gamma", "Theta", "Vega"}:
        return "0.000"
    if col == "IV/HV":
        return "0.00"
    if col == "P/E vs Sector":
        return '0.00"x"'
    if col.startswith("Median ") or col in {"P/E", "P/B", "Debt/Equity"}:
        return "0.0"
    return None


def _signal_color(v):
    return FILLS.get(v.split(" |")[0]) if isinstance(v, str) else None


def market_status():
    now = datetime.now(ET)
    is_open = now.weekday() < 5 and (9, 30) <= (now.hour, now.minute) < (16, 0)
    return now, is_open, ("OPEN" if is_open else "CLOSED (quotes may be stale / bid-ask 0)")


def sector_summary(stocks):
    rows = []
    for sector, g in stocks.groupby("Sector"):
        num = lambda c: pd.to_numeric(g[c], errors="coerce")
        rows.append({
            "Sector": sector, "Stocks": len(g), "Tickers": ", ".join(g["Ticker"]),
            "Median P/E": num("P/E").median(), "Median P/B": num("P/B").median(),
            "Median ROE": num("ROE").median(), "Median Debt/Equity": num("Debt/Equity").median(),
            "Avg 3M Momentum": num("3M Momentum").mean(), "Avg 6M Momentum": num("6M Momentum").mean(),
            "Avg Stock Score": round(num("Stock Score").mean(), 1),
            "Avg Direction Score": round(num("Direction Score").mean(), 1),
            "Call Leans": int((g["Suggested"] == "CALL").sum()),
            "Put Leans": int((g["Suggested"] == "PUT").sum()),
        })
    return pd.DataFrame(rows).sort_values("Avg Direction Score", ascending=False)


def build_tables():
    stock_rows, options, chain_rows = [], {}, []
    for sym in TICKERS:
        try:
            s = fetch_stock(sym)
            picks, rows = fetch_options(sym, s["Current Price"], s.get("HV20"))
            for o in picks.values():
                if o:
                    o["_price"] = s["Current Price"]
            stock_rows.append(s)
            options[sym] = picks
            chain_rows.extend(rows)
        except Exception as e:
            print(f"  {sym:6s} ERROR: {type(e).__name__}: {e}")
        time.sleep(0.2)
    if not stock_rows:
        raise RuntimeError("No data fetched for any ticker (rate-limited or offline?)")

    stocks = score_stocks(pd.DataFrame(stock_rows))
    stocks["ML P(Up)"] = stocks["Ticker"].map(ML_PREDS) if ML_PREDS else None
    extra, opt_rows = [], []
    for _, s in stocks.iterrows():
        picks = options.get(s["Ticker"], {})
        signals = {k: signal_text(s, o) for k, o in picks.items()}
        d, side, conv, contract, action = suggestion(s, picks, signals)
        e = {"Direction Score": d, "Suggested": side, "Conviction": conv,
             "Suggested Contract": contract, "Suggested Signal": action}
        for kind, o in picks.items():
            sc, px = option_score(o), s["Current Price"]
            e[f"{kind} Contract"] = f"{o['Expiry']} {o['Strike']:g}{kind[0]}" if o else ""
            e[f"{kind} Score"], e[f"{kind} Signal"] = sc, signals[kind]
            if o:
                row = {k: v for k, v in o.items() if not k.startswith("_")}
                row.update({"Ticker": s["Ticker"], "Sector": s["Sector"], "Stock Score": s["Stock Score"],
                            "Lean": "<< suggested" if kind.upper() == side else "", "Option Score": sc,
                            "Stock Price": px, "Cost / Contract": o["Premium"] * 100,
                            "Premium % of Stock": o["Premium"] / px if px else None,
                            "Extension (ATR)": s["Extension (ATR)"], "Signal / Reason": signals[kind]})
                opt_rows.append(row)
        extra.append(e)
    stocks = pd.concat([stocks.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    sectors = sector_summary(stocks)
    order = {sec: i for i, sec in enumerate(sectors["Sector"])}
    stocks = (stocks.assign(_o=stocks["Sector"].map(order))
                    .sort_values(["_o", "Direction Score"], ascending=[True, False]))
    stocks = stocks[[c for c in STOCK_COLS if c in stocks.columns]]

    sigs = [r["Signal / Reason"] for r in opt_rows]
    print(f"  Contracts: {sum(x.startswith('GREEN') for x in sigs)} green, "
          f"{sum(x.startswith('RED') for x in sigs)} red, {sum(x.startswith('GRAY') for x in sigs)} gray")
    opts = pd.DataFrame(opt_rows)
    if not opts.empty:
        opts = opts.sort_values("Option Score", ascending=False).reset_index(drop=True)
        opts["Rank"] = opts.index + 1
        opts = opts[OPTION_COLS]
    return stocks, opts, pd.DataFrame(chain_rows), sectors


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def _sheets(stocks, opts, chain, sectors):
    s = {"Stock Analysis": ("Stock Analysis: Stock Scores & Trend", stocks),
         "Option Analysis": ("Option Analysis: Option Scores & Contract Signals", opts),
         "Sector Summary": ("Sector Summary: Medians & Leans by Sector", sectors)}
    if WRITE_CHAIN:
        s["ChainData"] = ("ChainData: Option Chain Snapshot", chain)
    return s


def _subtitle(now, status):
    return (f"Last Refresh: {now:%Y-%m-%d %H:%M:%S} ET   |   Market: {status}   |   "
            f"Regime: {REGIME['text']}   |   Source: Yahoo Finance (delayed ~15 min)")


def _plain_cell(v):
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, (int, float, str, bool)):
        return v
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def _plain_rows(df):
    rows = [[str(c) for c in df.columns]]
    rows += [[_plain_cell(v) for v in rec] for rec in df.itertuples(index=False, name=None)]
    return rows


def write_with_openpyxl(sheets, now, status):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    wb = Workbook()
    wb.remove(wb.active)
    for name, (title, df) in sheets.items():
        ws = wb.create_sheet(name)
        ws.append([title])
        ws.append([_subtitle(now, status)])
        ws.append([])
        for r in _plain_rows(df):
            ws.append(r)
        ws["A1"].font = Font(bold=True, size=13)
        for c in ws[4]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="305496")
        for ci, col in enumerate(df.columns, 1):
            letter = get_column_letter(ci)
            ws.column_dimensions[letter].width = 50 if "Signal" in col else max(10, min(len(col) + 3, 22))
            fmt = _col_format(col)
            for cell in ws[letter][4:]:
                if fmt and isinstance(cell.value, (int, float)):
                    cell.number_format = fmt
                if _signal_color(cell.value):
                    cell.fill = PatternFill("solid", fgColor=_signal_color(cell.value))
        ws.freeze_panes = "B5"
    try:
        wb.save(OUTPUT_FILE)
        return OUTPUT_FILE
    except PermissionError:
        print(f"  ! {OUTPUT_FILE} is locked (open in Excel?). Skipped. Install xlwings for live updates.")
        return None


_formatted = set()   # sheets whose header and number formats are already applied


def _format_live(sh, rows, name):
    ncols, n = len(rows[0]), len(rows)
    if name not in _formatted:          # formats survive clear_contents, so do this only once
        hdr = sh.range((4, 1), (4, ncols))
        hdr.color, hdr.font.bold, hdr.font.color = (48, 84, 150), True, (255, 255, 255)
        sh.range("A1").font.bold = True
        for j, col in enumerate(rows[0], 1):
            fmt = _col_format(col)
            if fmt:
                sh.range((5, j), (2000, j)).number_format = fmt
        _formatted.add(name)
    for j, col in enumerate(rows[0], 1):   # signal colours change every refresh
        if "Signal" in col:
            sh.range((5, j), (2000, j)).color = None
            for i, row in enumerate(rows[1:], 5):
                c = _signal_color(row[j - 1])
                if c:
                    sh.range((i, j)).color = tuple(int(c[k:k + 2], 16) for k in (0, 2, 4))


def write_with_xlwings(sheets, now, status):
    """True = updated live, False = workbook not open, 'busy' = Excel refused (cell being edited)."""
    try:
        import xlwings as xw
    except Exception as e:
        print(f"  (xlwings not available: {type(e).__name__}: {e})")
        return False
    target = os.path.basename(OUTPUT_FILE).lower()
    try:
        book = next((b for app in xw.apps for b in app.books if b.name.lower() == target), None)
    except Exception as e:
        print(f"  (xlwings couldn't talk to Excel: {e})")
        return False
    if book is None:
        print(f"  ({OUTPUT_FILE} isn't open in Excel)")
        return False
    app = book.app
    try:
        app.screen_updating = False     # Excel stops redrawing during the write: much faster
        app.calculation = "manual"
        for name, (title, df) in sheets.items():
            sh = book.sheets[name] if name in [s.name for s in book.sheets] else book.sheets.add(name)
            sh.used_range.clear_contents()
            sh.range("A1").value = title
            sh.range("A2").value = _subtitle(now, status)
            if not df.empty:
                rows = _plain_rows(df)
                sh.range("A4").value = rows
                _format_live(sh, rows, name)
    except Exception as e:
        print(f"  (xlwings write failed: {type(e).__name__}: {e}. If a cell is being edited, press Esc.)")
        return "busy"
    finally:
        try:
            app.calculation = "automatic"
            app.screen_updating = True
        except Exception:
            pass
    return True


def refresh():
    now, _, status = market_status()
    print(f"\n[{now:%H:%M:%S} ET] Refreshing {len(TICKERS)} tickers, market {status}")
    update_market_regime()
    print(f"  Regime: {REGIME['text']}")
    load_ml_predictions()
    stocks, opts, chain, sectors = build_tables()
    sheets = _sheets(stocks, opts, chain, sectors)
    result = write_with_xlwings(sheets, now, status) if USE_XLWINGS else False
    if result is True:
        print("  -> updated open Excel workbook live")
    elif result == "busy":
        print("  -> skipped this refresh; will retry next time")
    else:
        path = write_with_openpyxl(sheets, now, status)
        if path:
            print(f"  -> wrote {path}")


def main():
    once = "--once" in sys.argv
    while True:
        try:
            refresh()
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"  Refresh failed: {type(e).__name__}: {e}")
        if once:
            break
        time.sleep(REFRESH_SECONDS if market_status()[1] else CLOSED_REFRESH_SECONDS)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")