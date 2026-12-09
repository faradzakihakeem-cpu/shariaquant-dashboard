import json
import re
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
    """Sumber 1: TradingView Indonesia Scanner API."""
    url = "https://scanner.tradingview.com/indonesia/scan"
    payload = {
        "symbols": {
            "tickers": [f"IDX:{s['ticker']}" for s in STOCKS],
            "query": {"types": []},
        },
        "columns": ["name", "close", "change"],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Content-Type": "application/json",
            "Origin": "https://www.tradingview.com",
            "Referer": "https://www.tradingview.com/",
        },
        method="POST",
    )
    quotes = {}
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for row in data.get("data", []):
        ticker = str(row.get("s", "")).split(":")[-1].upper()
        cols = row.get("d", [])
        if len(cols) >= 2 and cols[1] is not None and float(cols[1]) > 0:
            quotes[ticker] = {"price": float(cols[1]), "source": "TradingView IDX"}
    return quotes


def fetch_google_finance_quote(ticker: str) -> dict | None:
    """Sumber 2: Google Finance IDX quote page."""
    url = f"https://www.google.com/finance/quote/{ticker}:IDX"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    m = re.search(r'data-last-price="([0-9.]+)"', html)
    if m:
        val = float(m.group(1))
        if val > 0:
            return {"price": val, "source": "Google Finance IDX"}
    return None


def fetch_yahoo_chart_quote(symbol: str) -> dict | None:
    """Sumber 3: Yahoo Finance v8 Chart API."""
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            url = f"https://{host}/v8/finance/chart/{symbol}?interval=1d&range=5d"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            res = payload.get("chart", {}).get("result", [])
            if not res:
                continue
            meta = res[0].get("meta", {})
            reg_price = meta.get("regularMarketPrice")
            reg_time = meta.get("regularMarketTime")
            m_date = (
                datetime.fromtimestamp(int(reg_time), tz=WIB).strftime("%Y-%m-%d")
                if reg_time is not None
                else None
            )
            if reg_price is not None and float(reg_price) > 0:
                return {"price": float(reg_price), "date": m_date, "source": "Yahoo Chart API"}
        except Exception:
            continue
    return None


def collect_latest_quotes() -> dict:
    quotes = {}
    try:
        quotes.update(fetch_tradingview_idx_quotes())
    except Exception as e:
        print(f"Info TradingView: {e}")

    for meta in STOCKS:
        t = meta["ticker"]
        if t not in quotes:
            try:
                gf = fetch_google_finance_quote(t)
                if gf:
                    quotes[t] = gf
            except Exception:
                pass
        if t not in quotes:
            yh = fetch_yahoo_chart_quote(meta["symbol"])
            if yh:
                quotes[t] = yh

    return quotes


def fetch_historical_series() -> dict[str, pd.Series]:
    series_map = {}
    for meta in STOCKS:
        tk = yf.Ticker(meta["symbol"])
        hist = tk.history(start=START_DATE, auto_adjust=False)
        if hist.empty or "Close" not in hist.columns:
            raise RuntimeError(f"Data historis kosong untuk {meta['symbol']}")
        close = hist["Close"].dropna().copy()
        hist_idx = pd.to_datetime(close.index)
        if hist_idx.tz is not None:
            hist_idx = hist_idx.tz_convert("Asia/Jakarta")
        close.index = hist_idx.strftime("%Y-%m-%d")
        close = close[~close.index.duplicated(keep="last")].sort_index()
        series_map[meta["ticker"]] = close
    return series_map


def build_stock_metrics(meta: dict, close: pd.Series, source_label: str) -> dict:
    ticker = meta["ticker"]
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

    print(f"  -> [{source_label}] {ticker}: Close = {format_idr(last_close)} pada {last_date} ({daily_change_pct:+.2f}%)")

    return {
        "ticker": ticker,
        "name": meta["name"],
        "color": meta["color"],
        "dataSource": source_label,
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
