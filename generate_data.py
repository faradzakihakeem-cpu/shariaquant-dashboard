import json
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd

try:
    from curl_cffi import requests as cffi_requests
    HAS_CFFI = True
except ImportError:
    HAS_CFFI = False

INITIAL_CAPITAL = 100_000_000  # Rp100 Juta
START_DATE = "2021-01-01"
WINDOW = 250
ALPHA = 0.01  # 99% Confidence Level
WIB = timezone(timedelta(hours=7))

STOCKS = [
    {
        "ticker": "PNBS",
        "symbol": "PNBS.JK",
        "inv_slug": "/equities/bank-panin-syariah-tbk",
        "name": "Bank Panin Dubai Syariah Tbk",
        "color": "#10B981",
    },
    {
        "ticker": "BTPS",
        "symbol": "BTPS.JK",
        "inv_slug": "/equities/bank-tabungan-pensiunan-nasional",
        "name": "Bank BTPN Syariah Tbk",
        "color": "#38BDF8",
    },
    {
        "ticker": "BRIS",
        "symbol": "BRIS.JK",
        "inv_slug": "/equities/bank-brisyariah-tbk",
        "name": "Bank Syariah Indonesia Tbk",
        "color": "#F59E0B",
    },
    {
        "ticker": "BANK",
        "symbol": "BANK.JK",
        "inv_slug": "/equities/bank-net-indonesia-syariah",
        "name": "Bank Aladin Syariah Tbk",
        "color": "#A855F7",
    },
]

BASE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9,id;q=0.8",
    "Referer": "https://www.investing.com/",
    "Origin": "https://www.investing.com",
    "domain-id": "www",
}


def http_get_text(url: str, extra_headers: dict | None = None, timeout: int = 15) -> str:
    headers = dict(BASE_HEADERS)
    if extra_headers:
        headers.update(extra_headers)

    if HAS_CFFI:
        resp = cffi_requests.get(url, headers=headers, impersonate="chrome", timeout=timeout)
        resp.raise_for_status()
        return resp.text

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def http_post_form_text(url: str, form_data: dict, extra_headers: dict | None = None, timeout: int = 15) -> str:
    headers = dict(BASE_HEADERS)
    headers["Content-Type"] = "application/x-www-form-urlencoded"
    headers["X-Requested-With"] = "XMLHttpRequest"
    if extra_headers:
        headers.update(extra_headers)

    if HAS_CFFI:
        resp = cffi_requests.post(url, data=form_data, headers=headers, impersonate="chrome", timeout=timeout)
        resp.raise_for_status()
        return resp.text

    encoded = urllib.parse.urlencode(form_data).encode("utf-8")
    req = urllib.request.Request(url, data=encoded, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def parse_price(raw_val) -> float | None:
    if raw_val is None:
        return None
    if isinstance(raw_val, (int, float)):
        val = float(raw_val)
        return val if val > 0 and not np.isnan(val) else None
    cleaned = str(raw_val).strip().replace(",", "")
    if not cleaned:
        return None
    try:
        val = float(cleaned)
        return val if val > 0 and not np.isnan(val) else None
    except ValueError:
        return None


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


def resolve_investing_instrument(meta: dict) -> tuple[int | None, float | None, str | None]:
    """Mencari pair_id resmi Investing.com serta harga/tanggal terakhir dari halaman emiten."""
    ticker = meta["ticker"].upper()
    slug = meta.get("inv_slug", "")
    pair_id = None
    latest_price = None
    latest_date = None

    # 1. Investing.com Search API v2
    try:
        url = f"https://api.investing.com/api/search/v2/search?q={ticker}"
        data = json.loads(http_get_text(url))
        for item in data.get("quotes", []):
            sym = str(item.get("symbol", "")).upper()
            exch = str(item.get("exchange", "")).lower()
            country = str(item.get("country", "")).lower()
            flag = str(item.get("flag", "")).upper()
            if sym == ticker and ("jakarta" in exch or "idx" in exch or "indonesia" in country or flag == "ID"):
                pid = item.get("id") or item.get("pairId")
                if pid:
                    pair_id = int(pid)
                    break
    except Exception:
        pass

    # 2. Investing.com SearchTopBar endpoint
    if pair_id is None:
        try:
            url = "https://www.investing.com/search/service/searchTopBar"
            data = json.loads(http_post_form_text(url, {"search_text": ticker}))
            for item in data.get("quotes", []):
                sym = str(item.get("symbol", "")).upper()
                exch = str(item.get("exchange", "")).lower()
                if sym == ticker and ("jakarta" in exch or "idx" in exch):
                    pid = item.get("pairId") or item.get("id")
                    if pid:
                        pair_id = int(pid)
                        break
        except Exception:
            pass

    # 3. Ekstrak pair_id & quote penutupan terbaru dari halaman Investing.com
    if slug:
        for domain in ("https://www.investing.com", "https://id.investing.com"):
            try:
                html = http_get_text(f"{domain}{slug}", extra_headers={"Accept": "text/html,*/*"})
                m_next = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', html, re.S)
                if m_next:
                    nd = json.loads(m_next.group(1))
                    nd_str = json.dumps(nd)

                    if pair_id is None:
                        m_pid = re.search(r'"(?:pairId|instrumentId|pair_id)"\s*:\s*"?(\d+)"?', nd_str)
                        if m_pid:
                            pair_id = int(m_pid.group(1))

                    m_last = re.search(r'"(?:last|last_close|lastClose|close)"\s*:\s*"?([0-9.,]+)"?', nd_str)
                    if m_last:
                        p_val = parse_price(m_last.group(1))
                        if p_val:
                            latest_price = p_val

                    m_time = re.search(r'"(?:last_timestamp|timestamp|lastUpdate)"\s*:\s*(\d{10})', nd_str)
                    if m_time:
                        latest_date = datetime.fromtimestamp(int(m_time.group(1)), tz=WIB).strftime("%Y-%m-%d")
                if pair_id is not None:
                    break
            except Exception:
                continue

    return pair_id, latest_price, latest_date


def fetch_investing_historical_api(pair_id: int, end_date_str: str) -> pd.Series:
    url = (
        f"https://api.investing.com/api/financialdata/historical/{pair_id}"
        f"?start-date={START_DATE}&end-date={end_date_str}&time-frame=Daily&add-missing-rows=false"
    )
    payload = json.loads(http_get_text(url))
    rows = payload.get("data", [])
    records = {}

    for r in rows:
        dt_str = None
        if r.get("rowDateTimestamp"):
            dt_str = pd.to_datetime(r["rowDateTimestamp"]).strftime("%Y-%m-%d")
        elif r.get("rowDate"):
            dt_str = pd.to_datetime(r["rowDate"]).strftime("%Y-%m-%d")

        price = parse_price(r.get("last_closeRaw")) or parse_price(r.get("last_close"))
        if dt_str and price is not None:
            records[dt_str] = price

    if not records:
        return pd.Series(dtype=float)
    return pd.Series(records).sort_index()


def fetch_investing_tvc_chart(pair_id: int) -> pd.Series:
    start_ts = int(datetime.strptime(START_DATE, "%Y-%m-%d").replace(tzinfo=WIB).timestamp())
    end_ts = int(datetime.now(WIB).timestamp()) + 86400

    for host in ("tvc4.investing.com", "tvc6.investing.com"):
        try:
            url = f"https://{host}/0/0/1/1/8/history?symbol={pair_id}&resolution=D&from={start_ts}&to={end_ts}"
            payload = json.loads(http_get_text(url))
            if payload.get("s") != "ok":
                continue
            timestamps = payload.get("t", [])
            closes = payload.get("c", [])
            records = {}
            for ts, c_val in zip(timestamps, closes):
                price = parse_price(c_val)
                if price is not None:
                    dt_str = datetime.fromtimestamp(int(ts), tz=WIB).strftime("%Y-%m-%d")
                    records[dt_str] = price
            if records:
                return pd.Series(records).sort_index()
        except Exception:
            continue

    return pd.Series(dtype=float)


def fetch_investing_intraday_latest(pair_id: int) -> tuple[str | None, float | None]:
    url = f"https://api.investing.com/api/financialdata/{pair_id}/historical/chart/?interval=PT15M&pointscount=60"
    payload = json.loads(http_get_text(url))
    points = payload.get("data", [])
    if not points:
        return None, None
    last_pt = points[-1]
    if isinstance(last_pt, list) and len(last_pt) >= 5:
        ts_ms = int(last_pt[0])
        ts_sec = ts_ms // 1000 if ts_ms > 10_000_000_000 else ts_ms
        dt_str = datetime.fromtimestamp(ts_sec, tz=WIB).strftime("%Y-%m-%d")
        price = parse_price(last_pt[4])
        return dt_str, price
    return None, None


def fetch_clean_close(meta: dict) -> tuple[pd.Series, str]:
    now_wib = datetime.now(WIB)
    today_str = now_wib.strftime("%Y-%m-%d")
    close = pd.Series(dtype=float)
    data_source = "Investing.com"

    pair_id, page_price, page_date = resolve_investing_instrument(meta)

    if pair_id is not None:
        # 1. Tarik data historis harian dari Investing.com Historical API
        try:
            close = fetch_investing_historical_api(pair_id, today_str)
        except Exception:
            pass

        # 2. Alternatif dari Investing.com Chart UDF (tvc4/tvc6)
        if len(close) <= WINDOW:
            try:
                tvc_series = fetch_investing_tvc_chart(pair_id)
                if len(tvc_series) > len(close):
                    close = tvc_series
            except Exception:
                pass

        # 3. Sinkronisasi harga penutupan sesi terakhir hari ini dari intraday Investing.com
        if not close.empty and str(close.index[-1]) < today_str:
            try:
                intra_date, intra_price = fetch_investing_intraday_latest(pair_id)
                if intra_date and intra_price and intra_date >= str(close.index[-1]):
                    close.loc[intra_date] = intra_price
                    close = close.sort_index()
            except Exception:
                pass

        # 4. Sinkronisasi dari quote halaman Investing.com jika lebih baru
        if not close.empty and page_price is not None:
            if page_date and page_date >= str(close.index[-1]):
                close.loc[page_date] = page_price
                close = close.sort_index()
            elif str(close.index[-1]) < today_str and now_wib.weekday() < 5 and now_wib.hour >= 16:
                if abs(page_price - float(close.iloc[-1])) > 1e-6:
                    close.loc[today_str] = page_price
                    close = close.sort_index()

    # Fallback darurat ke Yahoo Finance hanya jika endpoint Investing.com terblokir jaringan
    if len(close) <= WINDOW:
        import yfinance as yf

        tk = yf.Ticker(meta["symbol"])
        hist = tk.history(start=START_DATE, auto_adjust=False)
        if hist.empty or "Close" not in hist.columns:
            raise RuntimeError(f"Data historis kosong untuk {meta['ticker']}")
        close = hist["Close"].dropna().copy()
        hist_idx = pd.to_datetime(close.index)
        if hist_idx.tz is not None:
            hist_idx = hist_idx.tz_convert("Asia/Jakarta")
        close.index = hist_idx.strftime("%Y-%m-%d")
        close = close[~close.index.duplicated(keep="last")].sort_index()
        data_source = "Yahoo Finance (Fallback)"

    close = close[close.index >= START_DATE]
    close = close[~close.index.duplicated(keep="last")].sort_index()
    return close, data_source


def build_stock_metrics(meta: dict) -> dict:
    ticker = meta["ticker"]
    close, data_source = fetch_clean_close(meta)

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

    stocks_data = {}
    latest_dates = []

    for meta in STOCKS:
        print(f"Memproses {meta['ticker']} dari Investing.com...")
        stock_entry = build_stock_metrics(meta)
        stocks_data[meta["ticker"]] = stock_entry
        latest_dates.append(stock_entry["lastDate"])

    output = {
        "generatedAt": now_wib,
        "source": "Investing.com (IDX)",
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
