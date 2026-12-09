
import json
import urllib.request
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import yfinance as yf

INITIAL_CAPITAL = 100_000_000  # Rp100 Juta
START_DATE = "2021-01-01"
WINDOW = 250
ALPHA = 0.01  # 99% Confidence Level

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


def fetch_yahoo_chart_meta(symbol: str, wib: timezone):
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            url = f"https://{host}/v8/finance/chart/{symbol}?interval=1d&range=5d"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            result = payload.get("chart", {}).get("result", [])
            if not result:
                continue
            meta = result[0].get("meta", {})
            reg_price = meta.get("regularMarketPrice")
            reg_time = meta.get("regularMarketTime")
            market_date = None
            if reg_time is not None:
                market_date = datetime.fromtimestamp(int(reg_time), tz=wib).strftime("%Y-%m-%d")
            if reg_price is not None and float(reg_price) > 0:
                return float(reg_price), market_date
        except Exception:
            continue
    return None, None


def fetch_clean_close(symbol: str) -> pd.Series:
    wib = timezone(timedelta(hours=7))
    now_wib = datetime.now(wib)
    today_str = now_wib.strftime("%Y-%m-%d")

    tk = yf.Ticker(symbol)
    hist = tk.history(start=START_DATE, auto_adjust=False)

    if hist.empty or "Close" not in hist.columns:
        raise RuntimeError(f"Data historis kosong untuk {symbol}")

    close = hist["Close"].dropna().copy()
    hist_idx = pd.to_datetime(close.index)
    if hist_idx.tz is not None:
        hist_idx = hist_idx.tz_convert("Asia/Jakarta")
    close.index = hist_idx.strftime("%Y-%m-%d")
    close = close[~close.index.duplicated(keep="last")].sort_index()

    # 1. Cek data intraday 15m WIB jika tanggal hari ini belum masuk ke tabel harian
    if str(close.index[-1]) < today_str:
        try:
            intra = tk.history(period="5d", interval="15m", prepost=True, auto_adjust=False)
            if not intra.empty and "Close" in intra.columns:
                intra_close = intra["Close"].dropna()
                if not intra_close.empty:
                    intra_idx = pd.to_datetime(intra_close.index)
                    if intra_idx.tz is not None:
                        intra_idx = intra_idx.tz_convert("Asia/Jakarta")
                    intra_close.index = intra_idx.strftime("%Y-%m-%d")
                    latest_intra_date = str(intra_close.index[-1])
                    latest_intra_price = float(intra_close.iloc[-1])
                    if latest_intra_price > 0 and latest_intra_date > str(close.index[-1]):
                        close.loc[latest_intra_date] = latest_intra_price
                        close = close.sort_index()
        except Exception:
            pass

    # 2. Cek langsung ke Yahoo Chart API (query1 & query2) dan fast_info
    if str(close.index[-1]) < today_str:
        latest_price, market_date = fetch_yahoo_chart_meta(symbol, wib)

        if latest_price is None:
            try:
                fast = tk.fast_info
                lp = fast.get("lastPrice") if hasattr(fast, "get") else getattr(fast, "last_price", None)
                if lp is not None and not np.isnan(lp) and float(lp) > 0:
                    latest_price = float(lp)
            except Exception:
                pass

        if latest_price is not None and latest_price > 0:
            prev_val = float(close.iloc[-1])
            if market_date and market_date > str(close.index[-1]):
                close.loc[market_date] = latest_price
                close = close.sort_index()
            elif now_wib.weekday() < 5 and now_wib.hour >= 16 and abs(latest_price - prev_val) > 1e-6:
                close.loc[today_str] = latest_price
                close = close.sort_index()

    return close


def build_stock_metrics(meta: dict) -> dict:
    ticker = meta["ticker"]
    symbol = meta["symbol"]
    close = fetch_clean_close(symbol)

    last_date = str(close.index[-1])
    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else last_close
    daily_change_pct = ((last_close - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

    # Posisi portofolio efektif berdasarkan lot (1 lot = 100 lembar)
    num_lots = int(INITIAL_CAPITAL // (last_close * 100))
    v0 = float(num_lots * last_close * 100)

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

    recent_returns = returns.tail(WINDOW)
    var_99 = abs(float(np.quantile(recent_returns, ALPHA)))
    tail_losses = recent_returns[recent_returns <= -var_99]
    es_99 = abs(float(tail_losses.mean())) if len(tail_losses) > 0 else var_99
    worst_loss = abs(float(returns.min()))
    sigma = float(recent_returns.std())

    violations_count = sum(1 for item in backtest_series if item["violation"])
    test_days = len(backtest_series)
    lr_pof, p_hat, passed = kupiec_pof_test(violations_count, test_days, ALPHA)

    # Pure direct market drop scenarios (-5%, -10%, -15%, -20%) dari posisi efektif V0
    stress_scenarios = {}
    for shock in [5, 10, 15, 20]:
        shock_pct = -float(shock)
        loss_idr = -round(v0 * (shock / 100.0))
        stress_scenarios[f"shock_{shock}"] = {
            "shockPct": shock_pct,
            "lossIdr": int(loss_idr),
            "lossIdrFormatted": format_idr(loss_idr),
        }

    var_idr = -round(v0 * var_99)
    es_idr = -round(v0 * es_99)
    worst_idr = -round(v0 * worst_loss)

    print(f"  -> {ticker}: Close = {format_idr(last_close)} pada {last_date} ({daily_change_pct:+.2f}%)")

    return {
        "ticker": ticker,
        "name": meta["name"],
        "color": meta["color"],
        "lastDate": last_date,
        "lastClose": last_close,
        "lastCloseFormatted": format_idr(last_close),
        "dailyChangePct": round(daily_change_pct, 2),
        "numLots": num_lots,
        "v0": int(v0),
        "v0Formatted": format_idr(v0),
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
    wib = timezone(timedelta(hours=7))
    now_wib = datetime.now(wib).strftime("%Y-%m-%d %H:%M WIB")

    stocks_data = {}
    latest_dates = []

    for meta in STOCKS:
        print(f"Memproses {meta['ticker']} ({meta['symbol']})...")
        stock_entry = build_stock_metrics(meta)
        stocks_data[meta["ticker"]] = stock_entry
        latest_dates.append(stock_entry["lastDate"])

    output = {
        "generatedAt": now_wib,
        "allSummary": {
