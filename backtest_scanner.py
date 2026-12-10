"""
Backtest for options_live_scanner.py

Replays the scanner's CALL/PUT rules on past stock prices and estimates what the
suggested options would have made.

Put this file in the SAME folder as options_live_scanner.py, then run:
    python backtest_scanner.py

It reuses your scanner's settings (tickers, delta range, DTE, conviction, caps, regime
thresholds), so if you change a setting there, the backtest follows.

IMPORTANT - what this can and can't tell you:
  * Option prices are MODELED with Black-Scholes, because free historical option prices
    don't exist. Implied vol is estimated as 20-day realized vol x IV_MARKUP. Real fills,
    real IV spikes (earnings, CPI) and real bid-ask spreads will differ.
  * Stock Score uses momentum only by default. Historical P/E, P/B, ROE and debt aren't
    available, so using today's values would leak future information.
  * Liquidity, IV/HV and macro-event checks can't be replayed (no historical chains), so
    they are skipped. Trend, conviction, regime, extension, theta and premium cap ARE replayed.
  * Your ticker list was chosen with hindsight (today's popular names), which flatters results.
  * Past results don't predict future results.
"""

import math
import sys
from datetime import date, timedelta
from statistics import NormalDist

import pandas as pd
import yfinance as yf

import options_live_scanner as scan

# ----------------------------------------------------------------------------
# BACKTEST SETTINGS
# ----------------------------------------------------------------------------
BACKTEST_DAYS = 365          # how far back to start entering trades (calendar days)
ENTRY_EVERY_N_DAYS = 5       # enter a new set of trades every N trading days (5 = weekly)
IV_MARKUP = 1.10             # modeled IV = 20-day realized vol x this (options usually price above realized)
SLIPPAGE_PCT = 0.02          # cost of crossing the bid-ask, as a share of premium, on entry AND exit
TAKE_PROFIT = 0.50           # alternate exit: close when the option is up 50% ...
STOP_LOSS = 0.50             # ... or down 50% (the main result holds to expiry)
USE_CURRENT_FUNDAMENTALS = False   # True = include today's P/E etc. in Stock Score (look-ahead bias!)
OUTPUT_FILE = "backtest_results.xlsx"

N = NormalDist()


# ----------------------------------------------------------------------------
# Option math
# ----------------------------------------------------------------------------
def bs_price(S, K, T, sigma, r, kind):
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0) if kind == "Call" else max(K - S, 0.0)
    sq = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sq)
    d2 = d1 - sigma * sq
    if kind == "Call":
        return S * N.cdf(d1) - K * math.exp(-r * T) * N.cdf(d2)
    return K * math.exp(-r * T) * N.cdf(-d2) - S * N.cdf(-d1)


def strike_for_delta(S, T, sigma, r, target, kind):
    """Strike whose |delta| equals target, rounded to a realistic strike increment."""
    nd1 = target if kind == "Call" else 1 - target
    d1 = N.inv_cdf(nd1)
    K = S * math.exp(-(d1 * sigma * math.sqrt(T) - (r + 0.5 * sigma ** 2) * T))
    step = 0.5 if S < 25 else 1.0 if S < 200 else 5.0
    return max(step, round(K / step) * step)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_history(symbols, days):
    period = f"{int((days + 420) / 365) + 1}y"     # extra history for 6-month momentum and MAs
    data = {}
    for sym in symbols:
        try:
            h = yf.Ticker(sym).history(period=period, interval="1d", auto_adjust=True)
            if h.empty:
                print(f"  {sym:6s} no history")
                continue
            h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
            data[sym] = h[["High", "Low", "Close"]].dropna()
            print(f"  {sym:6s} {len(h)} days")
        except Exception as e:
            print(f"  {sym:6s} ERROR {type(e).__name__}: {e}")
    return data


def features(h, i):
    """Point-in-time indicators for one stock at row i (no future data)."""
    c = h["Close"].iloc[: i + 1]
    if len(c) < 60:
        return None
    px = float(c.iloc[-1])
    tr = pd.concat([h["High"].iloc[: i + 1] - h["Low"].iloc[: i + 1],
                    (h["High"].iloc[: i + 1] - c.shift()).abs(),
                    (h["Low"].iloc[: i + 1] - c.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.tail(14).mean())
    logret = (c / c.shift()).apply(lambda x: math.log(x) if x > 0 else float("nan"))
    hv = float(logret.tail(20).std() * math.sqrt(252))
    ma20 = float(c.tail(20).mean())
    return {
        "Current Price": px,
        "3M Momentum": px / float(c.iloc[-64]) - 1 if len(c) > 63 else None,
        "6M Momentum": px / float(c.iloc[-127]) - 1 if len(c) > 126 else None,
        "MA20": ma20, "MA50": float(c.tail(50).mean()), "HV20": hv,
        "Extension (ATR)": (px - ma20) / atr if atr else None,
    }


def regime_on(day, idx_data):
    def last(sym):
        h = idx_data.get(sym)
        if h is None:
            return None, None
        c = h["Close"].loc[:day]
        if c.empty:
            return None, None
        return float(c.iloc[-1]), float(c.tail(50).mean()) if len(c) >= 50 else None
    spy, spy50 = last("SPY")
    qqq, qqq50 = last("QQQ")
    vix, _ = last("^VIX")
    irx, _ = last("^IRX")
    spy_below = spy is not None and spy50 is not None and spy < spy50
    qqq_below = qqq is not None and qqq50 is not None and qqq < qqq50
    if not scan.USE_MARKET_REGIME:
        label = "OFF"
    elif (vix is not None and vix >= scan.VIX_RISK_OFF) or (spy_below and qqq_below):
        label = "RISK-OFF"
    elif (vix is not None and vix >= scan.VIX_CAUTION) or spy_below or qqq_below:
        label = "CAUTION"
    else:
        label = "RISK-ON"
    r = irx / 100 if irx and 0 < irx < 20 else scan.RISK_FREE_RATE
    return label, r


# ----------------------------------------------------------------------------
# Trade simulation
# ----------------------------------------------------------------------------
def simulate(h, entry_i, kind, r, sigma):
    """Returns a trade dict, or None if the expiry is past the end of the data."""
    entry_day = h.index[entry_i]
    S0 = float(h["Close"].iloc[entry_i])
    expiry = entry_day + timedelta(days=scan.TARGET_DTE or scan.MIN_DTE)
    after = h.index[h.index <= expiry]
    exit_i = len(after) - 1
    if h.index[-1] < expiry or exit_i <= entry_i:
        return None                                   # trade not finished yet
    T0 = (expiry - entry_day).days / 365
    K = strike_for_delta(S0, T0, sigma, r, scan._target_delta(), kind)
    prem = bs_price(S0, K, T0, sigma, r, kind)
    if prem <= 0.01:
        return None
    delta, _, theta, _ = scan.bs_greeks(S0, K, max((expiry - entry_day).days, 1), sigma, r=r, kind=kind)
    cost = prem * (1 + SLIPPAGE_PCT)

    # hold to expiry
    S_exp = float(h["Close"].iloc[exit_i])
    intrinsic = max(S_exp - K, 0) if kind == "Call" else max(K - S_exp, 0)
    hold_value = intrinsic * (1 - SLIPPAGE_PCT) if intrinsic > 0 else 0.0

    # take-profit / stop-loss path (IV held at entry level)
    tp_value, tp_day = hold_value, h.index[exit_i]
    for j in range(entry_i + 1, exit_i + 1):
        d = h.index[j]
        v = bs_price(float(h["Close"].iloc[j]), K, max((expiry - d).days, 0) / 365, sigma, r, kind)
        if v >= cost * (1 + TAKE_PROFIT) or v <= cost * (1 - STOP_LOSS):
            tp_value, tp_day = v * (1 - SLIPPAGE_PCT), d
            break

    stock_move = S_exp / S0 - 1
    return {
        "Entry Date": entry_day.date(), "Expiry": h.index[exit_i].date(), "Type": kind,
        "Stock at Entry": S0, "Stock at Expiry": S_exp, "Stock Move": stock_move,
        "Strike": K, "Modeled IV": sigma, "Delta": delta,
        "Theta %/day": abs(theta) / prem if theta is not None else None,
        "Premium % of Stock": prem / S0, "Cost / Contract": cost * 100,
        "Return (Hold)": hold_value / cost - 1, "P&L $ (Hold)": (hold_value - cost) * 100,
        "Return (TP/SL)": tp_value / cost - 1, "P&L $ (TP/SL)": (tp_value - cost) * 100,
        "TP/SL Exit Date": tp_day.date(),
        "Stock Went Right Way": (stock_move > 0) if kind == "Call" else (stock_move < 0),
    }


def run():
    tickers = list(scan.TICKERS)
    print(f"Loading history for {len(tickers)} tickers + market data...")
    data = load_history(tickers, BACKTEST_DAYS)
    idx_data = load_history(["SPY", "QQQ", "^VIX", "^IRX"], BACKTEST_DAYS)
    if not data or "SPY" not in idx_data:
        sys.exit("Not enough data downloaded (offline or rate-limited?). Try again in a few minutes.")

    fundamentals = {}
    if USE_CURRENT_FUNDAMENTALS:
        print("Loading current fundamentals (note: look-ahead bias)...")
        for sym in data:
            f = scan.get_fundamentals(yf.Ticker(sym), sym)
            fundamentals[sym] = {"P/E": f["pe"], "P/B": f["pb"], "ROE": f["roe"], "Debt/Equity": f["de"]}

    cal = idx_data["SPY"].index
    start = cal[cal >= pd.Timestamp(date.today() - timedelta(days=BACKTEST_DAYS))]
    entry_days = list(start[::ENTRY_EVERY_N_DAYS])
    print(f"Replaying {len(entry_days)} entry dates from {entry_days[0].date()} ...")

    trades = []
    for n, day in enumerate(entry_days, 1):
        regime, r = regime_on(day, idx_data)
        scan.REGIME["label"] = regime
        rows, pos = [], {}
        for sym, h in data.items():
            if day not in h.index:
                continue
            i = h.index.get_loc(day)
            f = features(h, i)
            if not f:
                continue
            f.update({"Ticker": sym, "Sector": scan.SECTOR.get(sym, "Other"),
                      "P/E": None, "P/B": None, "ROE": None, "Debt/Equity": None})
            f.update(fundamentals.get(sym, {}))
            rows.append(f)
            pos[sym] = i
        if len(rows) < 3:
            continue
        df = scan.score_stocks(pd.DataFrame(rows))
        for _, s in df.iterrows():
            d = scan.direction_score(s)
            lean = "Call" if d >= 0 else "Put"
            conv = scan._conviction(d)
            sigma = max((s["HV20"] or 0.3) * IV_MARKUP, 0.05)
            for kind in scan.OPTION_TYPES:
                t = simulate(data[s["Ticker"]], pos[s["Ticker"]], kind, r, sigma)
                if not t:
                    continue
                ext = s["Extension (ATR)"]
                reasons = []
                if kind != lean:
                    reasons.append("opposite side")
                if scan._CONV_RANK[conv] < scan._CONV_RANK.get(scan.ENTRY_MIN_CONVICTION, 1):
                    reasons.append("low conviction")
                if ext is not None and ((kind == "Call" and ext > scan.MAX_EXTENSION_ATR)
                                        or (kind == "Put" and ext < -scan.MAX_EXTENSION_ATR)):
                    reasons.append("too extended")
                if kind == "Call" and regime == "RISK-OFF":
                    reasons.append("risk-off")
                if scan.MAX_PREMIUM_PCT is not None and t["Premium % of Stock"] > scan.MAX_PREMIUM_PCT:
                    reasons.append("premium cap")
                if scan.MAX_PREMIUM_DOLLARS and t["Cost / Contract"] > scan.MAX_PREMIUM_DOLLARS:
                    reasons.append("over budget")
                if scan.MAX_THETA_PCT and t["Theta %/day"] and t["Theta %/day"] > scan.MAX_THETA_PCT:
                    reasons.append("theta")
                t.update({"Ticker": s["Ticker"], "Sector": s["Sector"], "Regime": regime,
                          "Direction Score": d, "Lean": lean, "Conviction": conv,
                          "Stock Score": s["Stock Score"],
                          "On Lean Side": kind == lean,
                          "Scanner Signal": "GREEN" if not reasons else "GRAY",
                          "Blocked By": ", ".join(reasons)})
                trades.append(t)
        if n % 10 == 0:
            print(f"  ...{n}/{len(entry_days)} dates")
    return pd.DataFrame(trades)


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def stats(df, label):
    if df.empty:
        return {"Group": label, "Trades": 0}
    return {
        "Group": label, "Trades": len(df),
        "Win Rate (Hold)": (df["P&L $ (Hold)"] > 0).mean(),
        "Avg Return (Hold)": df["Return (Hold)"].mean(),
        "Median Return (Hold)": df["Return (Hold)"].median(),
        "Total P&L $ (Hold)": df["P&L $ (Hold)"].sum(),
        "Win Rate (TP/SL)": (df["P&L $ (TP/SL)"] > 0).mean(),
        "Avg Return (TP/SL)": df["Return (TP/SL)"].mean(),
        "Total P&L $ (TP/SL)": df["P&L $ (TP/SL)"].sum(),
        "Stock Went Right Way": df["Stock Went Right Way"].mean(),
        "Avg Cost / Contract": df["Cost / Contract"].mean(),
    }


def summarize(t):
    green = t[t["Scanner Signal"] == "GREEN"]
    summary = pd.DataFrame([
        stats(green, "SCANNER GREEN (what it would have told you to buy)"),
        stats(green[green["Type"] == "Call"], "  Green calls"),
        stats(green[green["Type"] == "Put"], "  Green puts"),
        stats(green[green["Conviction"] == "High"], "  Green, High conviction"),
        stats(green[green["Conviction"] == "Medium"], "  Green, Medium conviction"),
        stats(t[t["On Lean Side"]], "All lean-side trades (no filters)"),
        stats(t[~t["On Lean Side"]], "Opposite side (control: should do worse)"),
        stats(t[t["Type"] == "Call"], "Baseline: always buy calls"),
        stats(t[t["Type"] == "Put"], "Baseline: always buy puts"),
    ])
    by = lambda col: pd.DataFrame([stats(g, k) for k, g in green.groupby(col)]).sort_values(
        "Total P&L $ (Hold)", ascending=False) if not green.empty else pd.DataFrame()
    return summary, green, by("Ticker"), by("Sector"), by("Regime")


def equity_curve(green):
    if green.empty:
        return pd.DataFrame()
    hold = green.groupby("Expiry")["P&L $ (Hold)"].sum().cumsum()
    tp = green.groupby("TP/SL Exit Date")["P&L $ (TP/SL)"].sum().cumsum()
    days = sorted(set(hold.index) | set(tp.index))
    out = pd.DataFrame({"Date": days})
    out["Cumulative P&L $ (Hold)"] = hold.reindex(days).ffill().fillna(0).values
    out["Cumulative P&L $ (TP/SL)"] = tp.reindex(days).ffill().fillna(0).values
    return out


PCT = {"Win Rate (Hold)", "Avg Return (Hold)", "Median Return (Hold)", "Win Rate (TP/SL)",
       "Avg Return (TP/SL)", "Stock Went Right Way", "Stock Move", "Return (Hold)",
       "Return (TP/SL)", "Theta %/day", "Premium % of Stock", "Modeled IV"}
MONEY = {"Total P&L $ (Hold)", "Total P&L $ (TP/SL)", "Avg Cost / Contract", "Cost / Contract",
         "P&L $ (Hold)", "P&L $ (TP/SL)", "Cumulative P&L $ (Hold)", "Cumulative P&L $ (TP/SL)"}


def write_excel(sheets, notes):
    from openpyxl import Workbook
    from openpyxl.chart import LineChart, Reference
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    wb.remove(wb.active)
    for name, df in sheets:
        ws = wb.create_sheet(name)
        start = 1
        if name == "Summary":
            for line in notes:
                ws.append([line])
            ws["A1"].font = Font(name="Arial", bold=True, size=13)
            ws.append([])
            start = len(notes) + 2
        if df is None or df.empty:
            ws.cell(row=start, column=1, value="No trades in this group.")
            continue
        ws.append(list(df.columns))
        for c in ws[start]:
            c.font = Font(name="Arial", bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="305496")
            c.alignment = Alignment(wrap_text=True, vertical="center")
        for row in df.itertuples(index=False):
            ws.append([None if isinstance(v, float) and math.isnan(v) else
                       (v.item() if hasattr(v, "item") else v) for v in row])
        for ci, col in enumerate(df.columns, 1):
            L = get_column_letter(ci)
            ws.column_dimensions[L].width = 52 if col == "Group" else max(11, min(len(str(col)) + 3, 24))
            fmt = "0.0%" if col in PCT else "$#,##0;[Red]-$#,##0" if col in MONEY else \
                  "0.00" if col in {"Strike", "Stock at Entry", "Stock at Expiry", "Delta"} else None
            for cell in ws[L][start:]:
                cell.font = Font(name="Arial")
                if fmt and isinstance(cell.value, (int, float)):
                    cell.number_format = fmt
        ws.freeze_panes = ws.cell(row=start + 1, column=2)
        if name == "Equity Curve" and len(df) > 1:
            ch = LineChart()
            ch.title = "Cumulative P&L of green trades (1 contract each)"
            ch.y_axis.title = "P&L ($)"
            ch.height, ch.width = 9, 20
            ch.add_data(Reference(ws, min_col=2, max_col=3, min_row=start, max_row=start + len(df)),
                        titles_from_data=True)
            ch.set_categories(Reference(ws, min_col=1, min_row=start + 1, max_row=start + len(df)))
            ws.add_chart(ch, "E2")
    wb.save(OUTPUT_FILE)


def main():
    t = run()
    if t.empty:
        sys.exit("No completed trades. Try a larger BACKTEST_DAYS.")
    summary, green, by_ticker, by_sector, by_regime = summarize(t)
    curve = equity_curve(green)

    pd.set_option("display.width", 200)
    cols = ["Group", "Trades", "Win Rate (Hold)", "Avg Return (Hold)", "Total P&L $ (Hold)",
            "Win Rate (TP/SL)", "Total P&L $ (TP/SL)", "Stock Went Right Way"]
    show = summary[cols].copy()
    for c in ["Win Rate (Hold)", "Avg Return (Hold)", "Win Rate (TP/SL)", "Stock Went Right Way"]:
        show[c] = show[c].map(lambda x: f"{x:.0%}" if pd.notna(x) else "")
    for c in ["Total P&L $ (Hold)", "Total P&L $ (TP/SL)"]:
        show[c] = show[c].map(lambda x: f"${x:,.0f}" if pd.notna(x) else "")
    print("\n" + show.to_string(index=False))

    notes = [
        f"Backtest of options_live_scanner.py rules: {t['Entry Date'].min()} to {t['Expiry'].max()}",
        f"Entries every {ENTRY_EVERY_N_DAYS} trading days, {scan.TARGET_DTE or scan.MIN_DTE}-day options, "
        f"delta target {scan._target_delta():.2f}, 1 contract per trade, {SLIPPAGE_PCT:.0%} slippage each way.",
        f"Option prices MODELED (Black-Scholes, IV = 20-day realized vol x {IV_MARKUP}); real prices differ.",
        "Stock Score = " + ("momentum + TODAY's fundamentals (look-ahead bias)" if USE_CURRENT_FUNDAMENTALS
                            else "momentum only (no historical fundamentals)") +
        ". Liquidity, IV/HV and macro-event checks not replayed.",
        "Hold = held to expiry. TP/SL = closed at +" + f"{TAKE_PROFIT:.0%} / -{STOP_LOSS:.0%}."
        " Ticker list chosen with hindsight. Past results don't predict future results.",
    ]
    order = ["Ticker", "Sector", "Type", "Lean", "Conviction", "Direction Score", "Regime",
             "Scanner Signal", "Blocked By", "Entry Date", "Expiry", "Stock at Entry", "Stock at Expiry",
             "Stock Move", "Strike", "Delta", "Modeled IV", "Cost / Contract", "Premium % of Stock",
             "Theta %/day", "Return (Hold)", "P&L $ (Hold)", "Return (TP/SL)", "P&L $ (TP/SL)",
             "TP/SL Exit Date", "Stock Went Right Way", "Stock Score", "On Lean Side"]
    write_excel([("Summary", summary), ("By Ticker", by_ticker), ("By Sector", by_sector),
                 ("By Regime", by_regime), ("Equity Curve", curve),
                 ("Green Trades", green[order].sort_values("Entry Date")),
                 ("All Trades", t[order].sort_values(["Entry Date", "Ticker"]))], notes)
    print(f"\nSaved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()