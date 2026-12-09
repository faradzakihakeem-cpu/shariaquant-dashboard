import json
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import yfinance as yf

INITIAL_CAPITAL = 100_000_000  # Modal Awal Rp100.000.000
START_DATE = "2021-04-06"      # Awal periode: 6 April 2021
END_DATE = "2026-09-30"        # Akhir periode: 30 September 2026
WINDOW = 250                   # Rolling window 250 hari bursa
ALPHA = 0.01                   # 99% Confidence Level
WIB = timezone(timedelta(hours=7))

STOCKS = [
    {"ticker": "PNBS", "symbol": "PNBS.JK", "name": "Bank Panin Dubai Syariah Tbk", "color": "#10B981"},
    {"ticker": "BTPS", "symbol": "BTPS.JK", "name": "Bank BTPN Syariah Tbk", "color": "#38BDF8"},
    {"ticker": "BRIS", "symbol": "BRIS.JK", "name": "Bank Syariah Indonesia Tbk", "color": "#F59E0B"},
    {"ticker": "BANK", "symbol": "BANK.JK", "name": "Bank Aladin Syariah Tbk", "color": "#A855F7"},
]


def format_idr(amount: float) -> str:
    sign = "-" if amount < 0 else ""
    val = int(round(abs(amount)))
    return f"{sign}Rp{val:,}".replace(",", ".")


def kupiec_pof_test(violations: int, total_days: int, p: float = 0.01):
    if total_days == 0:
        return 0.0, 0.0, True
    p_hat = violations / total_days
    if violations == 0:
        lr = -2.0 * (total_days * np.log(1.0 - p))
    elif violations == total_days:
        lr = -2.0 * (total_days * np.log(p))
    else:
        log_l0 = (total_days - violations) * np.log(1.0 - p) + violations * np.log(p)
        log_l1 = (total_days - violations) * np.log(1.0 - p_hat) + violations * np.log(p_hat)
        lr = -2.0 * (log_l0 - log_l1)
    return round(float(lr), 3), round(p_hat * 100.0, 2), bool(lr < 3.841)


def fetch_yahoo_close(symbol: str) -> pd.Series:
    tk = yf.Ticker(symbol)
    # end bersifat eksklusif di yfinance, gunakan 2026-10-01 agar 2026-09-30 ikut terambil penuh
    hist = tk.history(start=START_DATE, end="2026-10-01", auto_adjust=False)

    if hist.empty or "Close" not in hist.columns:
        raise RuntimeError(f"Data historis Yahoo Finance kosong untuk {symbol}")

    close = hist["Close"].dropna().copy()
    hist_idx = pd.to_datetime(close.index)
    if hist_idx.tz is not None:
        hist_idx = hist_idx.tz_convert("Asia/Jakarta")
    close.index = hist_idx.strftime("%Y-%m-%d")
    close = close[~close.index.duplicated(keep="last")].sort_index()

    # Kunci ketat rentang tanggal 2021-04-06 s.d. 2026-09-30
    close = close[(close.index >= START_DATE) & (close.index <= END_DATE)]
    if close.empty:
        raise RuntimeError(f"Tidak ada data penutupan pada rentang {START_DATE} s.d. {END_DATE} untuk {symbol}")
    return close


def build_stock_metrics(meta: dict) -> dict:
    ticker = meta["ticker"]
    symbol = meta["symbol"]
    close = fetch_yahoo_close(symbol)

    first_date = str(close.index[0])
    last_date = str(close.index[-1])
    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else last_close
    daily_change_pct = ((last_close - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

    # Rumus Market Value (V0) dihitung dari Modal Awal dengan pembulatan lot (1 lot = 100 lembar)
    price_per_lot = last_close * 100.0
    num_lots = int(INITIAL_CAPITAL // price_per_lot)
    market_value_v0 = float(num_lots * price_per_lot)

    # Return harian & Rolling Backtest VaR 99% (window 250 hari bursa)
    returns = close.pct_change().dropna()
    backtest_series = []

    for i in range(WINDOW, len(returns)):
        win = returns.iloc[i - WINDOW : i]
        var_thresh = abs(float(np.quantile(win, ALPHA)))
        realized_ret = float(returns.iloc[i])
        realized_loss = -realized_ret
        is_violation = bool(realized_loss > var_thresh)

        backtest_series.append({
            "date": str(returns.index[i]),
            "lossPct": round(realized_loss * 100.0, 2),
            "varPct": round(var_thresh * 100.0, 2),
            "violation": is_violation,
        })

    # Perhitungan tail-risk pada 250 hari bursa terakhir menjelang 30 September 2026
    recent_returns = returns.tail(WINDOW)
    var_99 = abs(float(np.quantile(recent_returns, ALPHA)))
    tail_losses = recent_returns[recent_returns <= -var_99]
    es_99 = abs(float(tail_losses.mean())) if len(tail_losses) > 0 else var_99
    worst_loss = abs(float(returns.min()))
    sigma = float(recent_returns.std())

    violations_count = sum(1 for item in backtest_series if item["violation"])
    test_days = len(backtest_series)
    lr_pof, p_hat, passed = kupiec_pof_test(violations_count, test_days, ALPHA)

    # Skenario Market Crash Stress Testing (-5%, -10%, -15%, -20%) berbasis Market Value (V0)
    stress_scenarios = {}
    for shock in [5, 10, 15, 20]:
        shock_pct = -float(shock)
        loss_idr = -round(market_value_v0 * (shock / 100.0))
        stress_scenarios[f"shock_{shock}"] = {
            "shockPct": shock_pct,
            "lossIdr": int(loss_idr),
            "lossIdrFormatted": format_idr(loss_idr),
        }

    # Nilai Rupiah VaR, ES, dan Max Historical Loss berbasis Market Value (V0)
    var_idr = -round(market_value_v0 * var_99)
    es_idr = -round(market_value_v0 * es_99)
    worst_idr = -round(market_value_v0 * worst_loss)

    print(
        f"  -> {ticker} ({first_date} s.d. {last_date}): "
        f"Close = {format_idr(last_close)} | Lot = {num_lots:,} | "
        f"Market Value (V0) = {format_idr(market_value_v0)} | "
        f"VaR 99% = {var_99*100:.2f}% ({format_idr(var_idr)})"
    )

    return {
        "ticker": ticker,
        "name": meta["name"],
        "color": meta["color"],
        "dataSource": "Yahoo Finance (IDX)",
        "periodStart": first_date,
        "periodEnd": last_date,
        "lastDate": last_date,
        "lastClose": last_close,
        "lastCloseFormatted": format_idr(last_close),
        "dailyChangePct": round(daily_change_pct, 2),
        "initialCapital": INITIAL_CAPITAL,
        "numLots": num_lots,
        "v0": int(market_value_v0),
        "v0Formatted": format_idr(market_value_v0),
        "varPct": round(var_99 * 100.0, 2),
        "varIdr": int(var_idr),
        "esPct": round(es_99 * 100.0, 2),
        "esIdr": int(es_idr),
        "worstPct": round(worst_loss * 100.0, 2),
        "worstIdr": int(worst_idr),
        "violations": violations_count,
        "testDays": test_days,
        "lrPof": lr_pof,
        "pHat": p_hat,
        "pass": passed,
        "sigma": round(sigma, 6),
        "stressScenarios": stress_scenarios,
        "backtestSeries": backtest_series,
    }


def main():
    now_wib_str = datetime.now(WIB).strftime("%Y-%m-%d %H:%M WIB")
    stocks_data = {}
    latest_dates = []

    print(f"Menghitung ShariaQuant IDX periode {START_DATE} s.d. {END_DATE} (Modal {format_idr(INITIAL_CAPITAL)})...")
    for meta in STOCKS:
        stock_entry = build_stock_metrics(meta)
        stocks_data[meta["ticker"]] = stock_entry
        latest_dates.append(stock_entry["lastDate"])

    output = {
        "generatedAt": now_wib_str,
        "source": "Yahoo Finance (IDX)",
        "period": {"start": START_DATE, "end": END_DATE},
        "allSummary": {
            "latestDate": max(latest_dates) if latest_dates else "-",
        },
        "stocks": stocks_data,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"Selesai! data.json diperbarui untuk periode {START_DATE} s.d. {output['allSummary']['latestDate']}.")


if __name__ == "__main__":
    main()
    