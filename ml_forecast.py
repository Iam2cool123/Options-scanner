"""
Machine-learning direction forecast for options_live_scanner.py

Put this file in the SAME folder as options_live_scanner.py and backtest_scanner.py.

Install once:
    python -m pip install scikit-learn

Run:
    python ml_forecast.py              # walk-forward backtest + today's predictions (a few minutes)
    python ml_forecast.py --live-only  # just refresh today's predictions (fast; run once a day)

What it does
  1. Builds ~25 features per stock per day from prices only (returns over several horizons,
     distance from moving averages, volatility, RSI, 52-week range, market/VIX/rates,
     rank vs. your other tickers, strength vs. sector).
  2. Target: will the stock be higher or lower when a TARGET_DTE-day option expires?
  3. WALK-FORWARD test: retrains every RETRAIN_EVERY entries using only data that was
     available at the time (with a gap so the answer can't leak in), then predicts weeks
     it has never seen. This is the honest way to test a model.
  4. Trades the predictions with the same modeled options as backtest_scanner.py and
     compares them to your scanner's green signals and to "always buy calls/puts".
  5. Trains on all data and writes ml_predictions.csv, which the live scanner reads.

Read the results before using it: if the model's out-of-sample accuracy isn't clearly above
the "always up" base rate, it has no edge and you shouldn't trade on it.
"""

import math
import sys
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

import options_live_scanner as scan
import backtest_scanner as bt

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
HISTORY = "5y"              # price history to download (more = more training data)
BACKTEST_DAYS = 365         # out-of-sample test period (same as backtest_scanner)
RETRAIN_EVERY = 4           # retrain after this many weekly entry dates (4 = ~monthly)
MIN_TRAIN_ROWS = 3000       # don't predict until there's at least this much training data
MODEL = "gbm"               # "gbm" (gradient boosting) or "logit" (logistic regression)
ML_THRESHOLD = 0.55         # trade CALL if P(up) >= this, PUT if P(up) <= 1 - this, else skip
OUTPUT_FILE = "ml_results.xlsx"
PREDICTIONS_FILE = "ml_predictions.csv"

H = max(5, round((scan.TARGET_DTE or scan.MIN_DTE) * 252 / 365))   # trading days until expiry
INDEX_SYMBOLS = ["SPY", "QQQ", "^VIX", "^IRX"]


# ----------------------------------------------------------------------------
# Data and features
# ----------------------------------------------------------------------------
def download(symbols):
    out = {}
    for sym in symbols:
        try:
            h = yf.Ticker(sym).history(period=HISTORY, interval="1d", auto_adjust=True)
            if h.empty:
                print(f"  {sym:6s} no history")
                continue
            h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
            out[sym] = h[["High", "Low", "Close"]].dropna()
            print(f"  {sym:6s} {len(out[sym])} days")
        except Exception as e:
            print(f"  {sym:6s} ERROR {type(e).__name__}: {e}")
    return out


def stock_features(h):
    c, hi, lo = h["Close"], h["High"], h["Low"]
    f = pd.DataFrame(index=h.index)
    for k in (1, 5, 10, 21, 63, 126):
        f[f"ret_{k}d"] = c / c.shift(k) - 1
    ma20, ma50, ma200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    f["dist_ma20"] = c / ma20 - 1
    f["dist_ma50"] = c / ma50 - 1
    f["dist_ma200"] = c / ma200 - 1
    tr = pd.concat([hi - lo, (hi - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    f["ext_atr"] = (c - ma20) / atr
    lr = np.log(c / c.shift())
    f["hv10"] = lr.rolling(10).std() * math.sqrt(252)
    f["hv20"] = lr.rolling(20).std() * math.sqrt(252)
    f["hv60"] = lr.rolling(60).std() * math.sqrt(252)
    f["hv_ratio"] = f["hv10"] / f["hv60"]
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    f["from_52w_high"] = c / c.rolling(252, min_periods=60).max() - 1
    f["from_52w_low"] = c / c.rolling(252, min_periods=60).min() - 1
    f["fwd_ret"] = c.shift(-H) / c - 1                     # target (future; never a feature)
    return f


def market_features(idx):
    m = pd.DataFrame(index=idx["SPY"].index)
    spy = idx["SPY"]["Close"]
    m["spy_ret5"] = spy / spy.shift(5) - 1
    m["spy_ret21"] = spy / spy.shift(21) - 1
    m["spy_dist_ma50"] = spy / spy.rolling(50).mean() - 1
    if "QQQ" in idx:
        q = idx["QQQ"]["Close"].reindex(m.index)
        m["qqq_ret21"] = q / q.shift(21) - 1
    if "^VIX" in idx:
        v = idx["^VIX"]["Close"].reindex(m.index).ffill()
        m["vix"] = v
        m["vix_chg5"] = v / v.shift(5) - 1
    if "^IRX" in idx:
        m["tbill"] = idx["^IRX"]["Close"].reindex(m.index).ffill()
    return m


def build_panel(data, idx):
    mkt = market_features(idx)
    parts = []
    for sym, h in data.items():
        f = stock_features(h).join(mkt, how="left")
        f["ticker"] = sym
        f["sector"] = scan.SECTOR.get(sym, "Other")
        parts.append(f)
    p = pd.concat(parts).reset_index().rename(columns={"index": "date", "Date": "date"})
    # cross-sectional: rank vs. your other tickers on the same day, and strength vs. sector
    g = p.groupby("date")
    p["rank_ret21"] = g["ret_21d"].rank(pct=True)
    p["rank_ret5"] = g["ret_5d"].rank(pct=True)
    p["rank_ret63"] = g["ret_63d"].rank(pct=True)
    p["vs_sector_21d"] = p["ret_21d"] - p.groupby(["date", "sector"])["ret_21d"].transform("mean")
    p["vs_spy_21d"] = p["ret_21d"] - p["spy_ret21"]
    p["y"] = np.where(p["fwd_ret"].notna(), (p["fwd_ret"] > 0).astype(float), np.nan)
    dates = sorted(p["date"].unique())
    p["date_i"] = p["date"].map({d: i for i, d in enumerate(dates)})
    return p, dates


FEATURES = ["ret_1d", "ret_5d", "ret_10d", "ret_21d", "ret_63d", "ret_126d",
            "dist_ma20", "dist_ma50", "dist_ma200", "ext_atr", "hv10", "hv20", "hv60", "hv_ratio",
            "rsi14", "from_52w_high", "from_52w_low",
            "spy_ret5", "spy_ret21", "spy_dist_ma50", "qqq_ret21", "vix", "vix_chg5", "tbill",
            "rank_ret21", "rank_ret5", "rank_ret63", "vs_sector_21d", "vs_spy_21d"]


def make_model(name=MODEL):
    if name == "logit":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.1, max_iter=2000))
    from sklearn.ensemble import HistGradientBoostingClassifier
    # deliberately conservative (shallow trees, big leaves) to limit overfitting
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3,
                                          min_samples_leaf=100, l2_regularization=1.0, random_state=0)


# ----------------------------------------------------------------------------
# Walk-forward test
# ----------------------------------------------------------------------------
def walk_forward(panel, dates, entry_days, model_name):
    feats = [f for f in FEATURES if f in panel.columns]
    pos = {d: i for i, d in enumerate(dates)}
    out = []
    blocks = [entry_days[i:i + RETRAIN_EVERY] for i in range(0, len(entry_days), RETRAIN_EVERY)]
    for b in blocks:
        cutoff = pos[b[0]] - H        # purge: training labels must be fully known before b[0]
        train = panel[(panel["date_i"] <= cutoff) & panel["y"].notna()]
        if len(train) < MIN_TRAIN_ROWS:
            continue
        model = make_model(model_name).fit(train[feats], train["y"])
        test = panel[panel["date"].isin(b)].copy()
        test["p_up"] = model.predict_proba(test[feats])[:, 1]
        test["model"] = model_name
        out.append(test)
    return pd.concat(out) if out else pd.DataFrame()


def accuracy_table(pred):
    from sklearn.metrics import roc_auc_score
    rows = []
    for name, g in pred.groupby("model"):
        g = g[g["y"].notna()]
        if g.empty:
            continue
        acc = ((g["p_up"] >= 0.5) == (g["y"] == 1)).mean()
        base = max(g["y"].mean(), 1 - g["y"].mean())
        try:
            auc = roc_auc_score(g["y"], g["p_up"])
        except ValueError:
            auc = float("nan")
        conf = g[(g["p_up"] >= ML_THRESHOLD) | (g["p_up"] <= 1 - ML_THRESHOLD)]
        conf_acc = ((conf["p_up"] >= 0.5) == (conf["y"] == 1)).mean() if len(conf) else float("nan")
        rows.append({"Model": name, "Predictions": len(g), "Accuracy": acc,
                     "Base Rate (Always Up)": base, "Edge vs Base": acc - base, "AUC": auc,
                     f"Accuracy when confident (>= {ML_THRESHOLD:.0%})": conf_acc,
                     "Confident Predictions": len(conf)})
    return pd.DataFrame(rows)


def calibration_table(pred):
    g = pred[(pred["model"] == MODEL) & pred["y"].notna()].copy()
    bins = [0, 0.40, 0.45, 0.50, 0.55, 0.60, 1.0]
    g["bucket"] = pd.cut(g["p_up"], bins, include_lowest=True)
    rows = []
    for b, x in g.groupby("bucket", observed=True):
        rows.append({"Predicted P(Up)": str(b), "Count": len(x),
                     "Avg P(Up)": x["p_up"].mean(), "Actual Up Rate": x["y"].mean()})
    return pd.DataFrame(rows)


def feature_importance(panel):
    from sklearn.inspection import permutation_importance
    feats = [f for f in FEATURES if f in panel.columns]
    lab = panel[panel["y"].notna()].sort_values("date")
    split = int(len(lab) * 0.8)
    tr, te = lab.iloc[:split], lab.iloc[split + H * len(panel["ticker"].unique()):]
    if len(te) < 500:
        return pd.DataFrame()
    m = make_model().fit(tr[feats], tr["y"])
    te = te.sample(min(len(te), 6000), random_state=0)
    r = permutation_importance(m, te[feats], te["y"], n_repeats=5, random_state=0, scoring="roc_auc")
    return (pd.DataFrame({"Feature": feats, "Importance (AUC drop)": r.importances_mean})
            .sort_values("Importance (AUC drop)", ascending=False))


# ----------------------------------------------------------------------------
# Trading the predictions with modeled options
# ----------------------------------------------------------------------------
def trade_predictions(pred, data, idx):
    trades = []
    for _, row in pred[pred["model"] == MODEL].iterrows():
        h = data[row["ticker"]]
        if row["date"] not in h.index or pd.isna(row["hv20"]):
            continue
        i = h.index.get_loc(row["date"])
        _, r = bt.regime_on(row["date"], idx)
        sigma = max(row["hv20"] * bt.IV_MARKUP, 0.05)
        ml_side = ("Call" if row["p_up"] >= ML_THRESHOLD else
                   "Put" if row["p_up"] <= 1 - ML_THRESHOLD else None)
        for kind in scan.OPTION_TYPES:
            t = bt.simulate(h, i, kind, r, sigma)
            if not t:
                continue
            blocked = []
            if scan.MAX_PREMIUM_PCT is not None and t["Premium % of Stock"] > scan.MAX_PREMIUM_PCT:
                blocked.append("premium cap")
            if scan.MAX_PREMIUM_DOLLARS and t["Cost / Contract"] > scan.MAX_PREMIUM_DOLLARS:
                blocked.append("over budget")
            if scan.MAX_THETA_PCT and t["Theta %/day"] and t["Theta %/day"] > scan.MAX_THETA_PCT:
                blocked.append("theta")
            conf = abs(row["p_up"] - 0.5)
            t.update({"Ticker": row["ticker"], "Sector": row["sector"], "P(Up)": row["p_up"],
                      "ML Side": ml_side or "None",
                      "ML Trade": (kind == ml_side) and not blocked,
                      "Confidence": "High" if conf >= 0.10 else "Medium" if conf >= 0.05 else "Low",
                      "Blocked By": ", ".join(blocked)})
            trades.append(t)
    return pd.DataFrame(trades)


def scanner_green(data, idx):
    """Re-run backtest_scanner on the same cached data so results line up."""
    cache = {**data, **idx}
    bt.load_history = lambda syms, days: {s: cache[s] for s in syms if s in cache}
    bt.BACKTEST_DAYS = BACKTEST_DAYS
    t = bt.run()
    return t[t["Scanner Signal"] == "GREEN"] if not t.empty else t


# ----------------------------------------------------------------------------
# Live predictions for the scanner
# ----------------------------------------------------------------------------
def live_predictions(panel):
    feats = [f for f in FEATURES if f in panel.columns]
    train = panel[panel["y"].notna()]
    model = make_model().fit(train[feats], train["y"])
    latest = panel.sort_values("date").groupby("ticker").tail(1).copy()
    latest["p_up"] = model.predict_proba(latest[feats])[:, 1]
    out = pd.DataFrame({
        "Ticker": latest["ticker"], "Date": latest["date"].dt.date, "P_Up": latest["p_up"].round(4),
        "ML Lean": np.where(latest["p_up"] >= ML_THRESHOLD, "CALL",
                            np.where(latest["p_up"] <= 1 - ML_THRESHOLD, "PUT", "NONE")),
        "Model": MODEL, "Horizon (trading days)": H,
        "Generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }).sort_values("P_Up", ascending=False)
    out.to_csv(PREDICTIONS_FILE, index=False)
    return out


# ----------------------------------------------------------------------------
def main():
    live_only = "--live-only" in sys.argv
    tickers = list(scan.TICKERS)
    print(f"Downloading {HISTORY} of history for {len(tickers)} tickers + market data...")
    data = download(tickers)
    idx = download(INDEX_SYMBOLS)
    if not data or "SPY" not in idx:
        sys.exit("Not enough data downloaded (offline or rate-limited?). Try again in a few minutes.")
    panel, dates = build_panel(data, idx)
    print(f"Built {len(panel):,} stock-days x {len(FEATURES)} features; predicting {H} trading days ahead.")

    if not live_only:
        cal = pd.DatetimeIndex(dates)
        test_days = cal[cal >= pd.Timestamp(date.today() - timedelta(days=BACKTEST_DAYS))]
        entry_days = list(test_days[::bt.ENTRY_EVERY_N_DAYS])
        print(f"Walk-forward test on {len(entry_days)} weekly dates (retrain every {RETRAIN_EVERY})...")
        pred = pd.concat([walk_forward(panel, dates, entry_days, "gbm"),
                          walk_forward(panel, dates, entry_days, "logit")])
        if pred.empty:
            sys.exit("Not enough training data. Try HISTORY = '10y' or a smaller MIN_TRAIN_ROWS.")
        acc = accuracy_table(pred)
        calib = calibration_table(pred)

        print("Simulating option trades on the predictions...")
        tr = trade_predictions(pred, data, idx)
        ml = tr[tr["ML Trade"]] if not tr.empty else tr
        print("Re-running your scanner rules on the same data for comparison...")
        green = scanner_green(data, idx)

        summary = pd.DataFrame([
            bt.stats(ml, f"ML TRADES ({MODEL}, P(up) >= {ML_THRESHOLD:.0%} or <= {1 - ML_THRESHOLD:.0%})"),
            bt.stats(ml[ml["Type"] == "Call"], "  ML calls"),
            bt.stats(ml[ml["Type"] == "Put"], "  ML puts"),
            bt.stats(ml[ml["Confidence"] == "High"], "  ML high confidence (P >= 60% or <= 40%)"),
            bt.stats(green, "Your scanner's GREEN signals (same period)"),
            bt.stats(tr[tr["Type"] == "Call"], "Baseline: always buy calls"),
            bt.stats(tr[tr["Type"] == "Put"], "Baseline: always buy puts"),
        ])
        print("\nOUT-OF-SAMPLE MODEL ACCURACY")
        print(acc.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        cols = ["Group", "Trades", "Win Rate (Hold)", "Avg Return (Hold)", "Total P&L $ (Hold)",
                "Avg Return (TP/SL)", "Stock Went Right Way"]
        show = summary[[c for c in cols if c in summary.columns]].copy()
        for c in ["Win Rate (Hold)", "Avg Return (Hold)", "Avg Return (TP/SL)", "Stock Went Right Way"]:
            if c in show:
                show[c] = show[c].map(lambda x: f"{x:.0%}" if pd.notna(x) else "")
        if "Total P&L $ (Hold)" in show:
            show["Total P&L $ (Hold)"] = show["Total P&L $ (Hold)"].map(
                lambda x: f"${x:,.0f}" if pd.notna(x) else "")
        print("\nOPTION RESULTS (modeled)")
        print(show.to_string(index=False))

        print("\nRanking which features mattered...")
        imp = feature_importance(panel)

        for col in ["P(Up)", "Accuracy", "Base Rate (Always Up)", "Edge vs Base", "Avg P(Up)",
                    "Actual Up Rate", f"Accuracy when confident (>= {ML_THRESHOLD:.0%})"]:
            bt.PCT.add(col)
        notes = [
            "Machine-learning forecast: walk-forward (out-of-sample) results",
            f"Model: {MODEL}, retrained every {RETRAIN_EVERY} weekly dates on past data only, "
            f"{H}-trading-day gap so future prices can't leak in. Predicts up/down {H} trading days ahead.",
            "If 'Edge vs Base' is near zero or negative, the model has no real edge. Don't trade it.",
            f"Option prices modeled like backtest_scanner.py (IV = realized vol x {bt.IV_MARKUP}, "
            f"{bt.SLIPPAGE_PCT:.0%} slippage). Ticker list chosen with hindsight. Past results don't predict the future.",
        ]
        order = ["Ticker", "Sector", "Type", "P(Up)", "ML Side", "Confidence", "Entry Date", "Expiry",
                 "Stock at Entry", "Stock at Expiry", "Stock Move", "Strike", "Delta", "Cost / Contract",
                 "Return (Hold)", "P&L $ (Hold)", "Return (TP/SL)", "P&L $ (TP/SL)", "Stock Went Right Way"]
        bt.OUTPUT_FILE = OUTPUT_FILE
        bt.write_excel([("Summary", summary), ("Model Accuracy", acc), ("Calibration", calib),
                        ("Feature Importance", imp), ("Equity Curve", bt.equity_curve(ml)),
                        ("ML Trades", ml[order].sort_values("Entry Date") if not ml.empty else ml)], notes)
        print(f"\nSaved {OUTPUT_FILE}")

    print("Training on all data for today's predictions...")
    live = live_predictions(panel)
    print(f"Saved {PREDICTIONS_FILE}:")
    print(live[["Ticker", "Date", "P_Up", "ML Lean"]].to_string(index=False))


if __name__ == "__main__":
    main()