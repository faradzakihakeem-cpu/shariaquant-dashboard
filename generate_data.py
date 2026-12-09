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


def fetch_tradingview_idx_quotes() -> dict:
    """Mengambil harga close & tanggal bursa resmi terbaru dari TradingView IDX Scanner (bebas blokir IP server)."""
    url = "https://scanner.tradingview.com/indonesia/scan"
    tickers = [f"IDX:{s['ticker']}" for s in STOCKS]
    payload = {
        "symbols": {
            "tickers": tickers,
            "query": {"types": []},
        },
        "columns": ["name", "close", "change", "time"],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "User-Agent": "Mozilla/5.0",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    quotes = {}
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    for row in data.get("data", []):
        sym = str(row.get("s", ""))
        ticker = sym.split(":")[-1].upper()
        cols = row.get("d", [])
        if len(cols) >= 2 and cols[1] is not None:
            close_price = float(cols[1])
            bar_date = None
            if len(cols) >= 4 and cols[3] is not None:
                ts = int(cols[3])
                if ts > 10_000_000_000:
                    ts //= 1000
                bar_date = datetime.fromtimestamp(ts, tz=WIB).strftime("%Y-%m-%d")
            if close_price > 0:
                quotes[ticker] = {"price": close_price, "date": bar_date}

    return quotes


def fetch_clean_close(symbol: str, ticker: str, tv_quotes: dict) -> tuple[pd.Series, str]:
    now_wib = datetime.now(WIB)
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
    source_label = "Yahoo Finance"

    # Suntikkan harga penutupan resmi hari ini dari TradingView IDX jika Yahoo Finance masih tertahan di hari kemarin
    tv_info = tv_quotes.get(ticker)
    if tv_info:
        tv_price = tv_info["price"]
        tv_date = tv_info["date"]
        last_hist_date = str(close.index[-1])

        if tv_date and tv_date >= last_hist_date:
            close.loc[tv_date] = tv_price
            close = close.sort_index()
            source_label = "Yahoo + TradingView IDX"
        elif last_hist_date < today_str and now_wib.weekday() < 5 and now_wib.hour >= 16:
            close.loc[today_str] = tv_price
            close = close.sort_index()
            source_label = "Yahoo + TradingView IDX"

    return close, source_label


def build_stock_metrics(meta: dict, tv_quotes: dict) -> dict:
    ticker = meta["ticker"]
    symbol = meta["symbol"]
    close, data_source = fetch_clean_close(symbol, ticker, tv_quotes)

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

    print(f"  -> [{data_source}] {ticker}: Close = {format_idr(last_close)} pada {last_date} ({daily_change_pct:+.2f}%)")

    return {
        "ticker": ticker,
        "name": meta["name"],
        "color": meta["color"],
        "dataSource": data_source,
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
    now_wib = datetime.now(WIB).strftime("%Y-%m-%d %H:%M WIB")

    try:
        tv_quotes = fetch_tradingview_idx_quotes()
        print(f"Berhasil mengambil {len(tv_quotes)} quote terbaru dari TradingView IDX.")
    except Exception as e:
        print(f"Peringatan TradingView IDX: {e}")
        tv_quotes = {}

    stocks_data = {}
    latest_dates = []

    for meta in STOCKS:
        print(f"Memproses {meta['ticker']} ({meta['symbol']})...")
        stock_entry = build_stock_metrics(meta, tv_quotes)
        stocks_data[meta["ticker"]] = stock_entry
        latest_dates.append(stock_entry["lastDate"])

    output = {
        "generatedAt": now_wib,
        "source": "IDX (TradingView + Yahoo Finance)",
        "allSummary": {
            "latestDate": max(latest_dates) if latest_dates else "-",
        },
        "stocks": stocks_data,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"Selesai! data.json berhasil diperbarui (Close terbaru: {output['allSummary']['latestDate']}).")


if __name__ == "__main__":
    main()
