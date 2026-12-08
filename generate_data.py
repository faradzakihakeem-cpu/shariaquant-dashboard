import json
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import skew, kurtosis

W0 = 100_000_000   # Modal awal Rp100.000.000
START_DATE = "2021-01-01"
WINDOW = 250       # 250-day rolling backtest
ALPHA = 0.01       # 99% Confidence Level
CHI2_CRIT = 3.841  # Nilai kritis Chi-square (df=1, alpha=0.05)

TICKER_META = {
    "PNBS": {"yf": "PNBS.JK", "name": "Bank Panin Dubai Syariah Tbk", "color": "#38BDF8"},
    "BTPS": {"yf": "BTPS.JK", "name": "Bank BTPN Syariah Tbk", "color": "#A78BFA"},
    "BRIS": {"yf": "BRIS.JK", "name": "Bank Syariah Indonesia Tbk", "color": "#10B981"},
    "BANK": {"yf": "BANK.JK", "name": "Bank Aladin Syariah Tbk", "color": "#F59E0B"},
}

def format_idr(val: float) -> str:
    sign = "-" if val < 0 else ""
    abs_val = f"{round(abs(val)):,}".replace(",", ".")
    return f"{sign}Rp{abs_val}"

def kupiec_pof(n_viol: int, total_days: int, p: float = 0.01) -> float:
    if total_days == 0:
        return 0.0
    p_hat = n_viol / total_days
    if n_viol == 0:
        return float(-2 * total_days * np.log(1 - p))
    if n_viol == total_days:
        return float(-2 * total_days * np.log(p))
    ll_null = (total_days - n_viol) * np.log(1 - p) + n_viol * np.log(p)
    ll_alt = (total_days - n_viol) * np.log(1 - p_hat) + n_viol * np.log(p_hat)
    return float(-2 * (ll_null - ll_alt))

def analyze_stock(ticker: str, meta: dict) -> dict:
    print(f"Menarik data {ticker} ({meta['yf']})...")
    df = yf.download(meta["yf"], start=START_DATE, progress=False)
    if df.empty:
        raise ValueError(f"Data kosong untuk {meta['yf']}")

    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna()

    returns = np.log(close / close.shift(1)).dropna()

    # Harga Close & Tanggal Perdagangan Terakhir
    last_price = float(close.iloc[-1])
    prev_price = float(close.iloc[-2]) if len(close) >= 2 else last_price
    daily_change_pct = ((last_price - prev_price) / prev_price) * 100 if prev_price > 0 else 0.0
    last_date_str = close.index[-1].strftime("%d %b %Y")
    last_date_iso = close.index[-1].strftime("%Y-%m-%d")

    # Pembulatan lot IDX (1 lot = 100 lembar)
    lot_price = last_price * 100
    num_lots = int(W0 // lot_price)
    v0 = float(num_lots * lot_price) if num_lots > 0 else float(W0)

    # VaR 99%, ES 99%, dan Historical Worst-Case
    q01 = float(np.percentile(returns, ALPHA * 100))
    es_val = float(returns[returns <= q01].mean())
    worst_val = float(returns.min())

    # 250-Day Rolling Backtest
    r_vals = returns.values
    dates = returns.index.strftime("%Y-%m-%d").tolist()
    test_days = len(r_vals) - WINDOW

    violations = 0
    lopez_total = 0.0
    backtest_series = []

    for i in range(WINDOW, len(r_vals)):
        window_slice = r_vals[i - WINDOW : i]
        rolling_var = float(np.percentile(window_slice, ALPHA * 100))
        actual_r = float(r_vals[i])

        is_viol = actual_r < rolling_var
        if is_viol:
            violations += 1
            lopez_total += 1.0 + (actual_r - rolling_var) ** 2

        backtest_series.append({
            "date": dates[i],
            "lossPct": round(max(0.0, -actual_r * 100), 3),
            "varPct": round(-rolling_var * 100, 3),
            "violation": bool(is_viol),
        })

    p_hat = (violations / test_days) * 100 if test_days > 0 else 0.0
    lr_pof = kupiec_pof(violations, test_days, ALPHA)
    lopez_avg = lopez_total / test_days if test_days > 0 else 0.0

    return {
        "ticker": ticker,
        "name": meta["name"],
        "color": meta["color"],
        "lastClose": round(last_price, 2),
        "lastCloseFormatted": format_idr(last_price),
        "lastDate": last_date_str,
        "lastDateIso": last_date_iso,
        "dailyChangePct": round(daily_change_pct, 2),
        "v0": round(v0),
        "v0Formatted": format_idr(v0),
        "varPct": round(q01 * 100, 2),
        "varIdr": round(v0 * q01),
        "esPct": round(es_val * 100, 2),
        "esIdr": round(v0 * es_val),
        "worstPct": round(worst_val * 100, 2),
        "worstIdr": round(v0 * worst_val),
        "skew": round(float(skew(r_vals)), 2),
        "kurtosis": round(float(kurtosis(r_vals, fisher=True)), 2),
        "testDays": test_days,
        "violations": violations,
        "pHat": round(p_hat, 2),
        "lrPof": round(lr_pof, 3),
        "pass": bool(lr_pof <= CHI2_CRIT),
        "lopezTotal": round(lopez_total, 3),
        "lopezAvg": round(lopez_avg, 4),
        "sigma": round(float(np.std(r_vals)), 4),
        "backtestSeries": backtest_series,
    }

def main():
    stocks_data = {t: analyze_stock(t, m) for t, m in TICKER_META.items()}
    vals = list(stocks_data.values())
    pass_count = sum(1 for s in vals if s["pass"])
    avg_viol = np.mean([s["violations"] for s in vals])
    latest_date = max(s["lastDateIso"] for s in vals)
    latest_date_display = max(vals, key=lambda s: s["lastDateIso"])["lastDate"]

    all_summary = {
        "ticker": "ALL",
        "name": "Equal-Weighted 4-Bank Portfolio",
        "latestDate": latest_date_display,
        "latestDateIso": latest_date,
        "varPct": round(float(np.mean([s["varPct"] for s in vals])), 2),
        "varIdr": round(float(np.mean([s["varIdr"] for s in vals]))),
        "esPct": round(float(np.mean([s["esPct"] for s in vals])), 2),
        "esIdr": round(float(np.mean([s["esIdr"] for s in vals]))),
        "worstPct": round(float(min(s["worstPct"] for s in vals)), 2),
        "worstIdr": round(float(min(s["worstIdr"] for s in vals))),
        "skew": round(float(np.mean([s["skew"] for s in vals])), 2),
        "kurtosis": round(float(np.mean([s["kurtosis"] for s in vals])), 2),
        "violationsAvg": f"{avg_viol:.1f} avg",
        "pHat": round(float(np.mean([s["pHat"] for s in vals])), 2),
        "passLabel": f"{pass_count}/{len(vals)} PASS",
    }

    output = {
        "generatedAt": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "allSummary": all_summary,
        "stocks": stocks_data,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("Berhasil! File data.json siap dipakai di web.")

if __name__ == "__main__":
    main()