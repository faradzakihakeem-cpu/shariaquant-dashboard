import concurrent.futures
import http.cookiejar
import json
import os
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd

INITIAL_CAPITAL = 100_000_000  # Rp100 Juta
START_DATE = "2021-01-01"
WINDOW = 250
ALPHA = 0.01  # 99% Confidence Level
WIB = timezone(timedelta(hours=7))

STOCKS = [
    {"ticker": "PNBS", "name": "Bank Panin Dubai Syariah Tbk", "color": "#10B981"},
    {"ticker": "BTPS", "name": "Bank BTPN Syariah Tbk", "color": "#38BDF8"},
    {"ticker": "BRIS", "name": "Bank Syariah Indonesia Tbk", "color": "#F59E0B"},
    {"ticker": "BANK", "name": "Bank Aladin Syariah Tbk", "color": "#A855F7"},
]

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
}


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


def _extract_date_price_points(node, out: dict[str, float]):
    """Mengekstrak titik harga penutupan harian dari respons RPC AiCwsd Google Finance."""
    if isinstance(node, list):
        if len(node) >= 2:
            date_str = None
            price_val = None

            # Format 1: [[Year, Month, Day, ...], [ClosePrice, ...]]
            if (
                isinstance(node[0], list)
                and len(node[0]) >= 3
                and isinstance(node[0][0], int)
                and isinstance(node[0][1], int)
                and isinstance(node[0][2], int)
                and 2018 <= node[0][0] <= 2035
                and 1 <= node[0][1] <= 12
                and 1 <= node[0][2] <= 31
            ):
                try:
                    date_str = datetime(node[0][0], node[0][1], node[0][2]).strftime("%Y-%m-%d")
                except ValueError:
                    date_str = None

            # Format 2: [unix_seconds / unix_ms, [ClosePrice, ...]]
            elif isinstance(node[0], (int, float)):
                raw_ts = int(node[0])
                if 1_550_000_000 <= raw_ts <= 2_100_000_000:
                    date_str = datetime.fromtimestamp(raw_ts, tz=WIB).strftime("%Y-%m-%d")
                elif 1_550_000_000_000 <= raw_ts <= 2_100_000_000_000:
                    date_str = datetime.fromtimestamp(raw_ts // 1000, tz=WIB).strftime("%Y-%m-%d")

            if date_str:
                if isinstance(node[1], list) and node[1] and isinstance(node[1][0], (int, float)):
                    price_val = float(node[1][0])
                elif isinstance(node[1], (int, float)):
                    price_val = float(node[1])

                if price_val is not None and 0.5 <= price_val <= 1_000_000.0 and date_str >= START_DATE:
                    out[date_str] = price_val
                    return

        for item in node:
            _extract_date_price_points(item, out)
    elif isinstance(node, dict):
        for v in node.values():
            _extract_date_price_points(v, out)


def _find_gf_quote_in_node(node, ticker: str) -> dict | None:
    """Mencari tuple quote utama yang terkunci tepat pada [ticker, 'IDX']."""
    if isinstance(node, list):
        if (
            len(node) >= 6
            and node[1] == [ticker, "IDX"]
            and isinstance(node[2], str)
            and isinstance(node[3], int)
            and node[4] == "IDR"
            and isinstance(node[5], list)
            and len(node[5]) >= 3
            and isinstance(node[5][0], (int, float))
            and isinstance(node[5][1], (int, float))
            and isinstance(node[5][2], (int, float))
            and float(node[5][0]) > 0
            and abs(float(node[5][2])) <= 50.0
        ):
            last_price = float(node[5][0])
            change_pct = float(node[5][2])
            prev_close = (
                float(node[7])
                if len(node) >= 8 and isinstance(node[7], (int, float)) and float(node[7]) > 0
                else None
            )

            market_date = None
            for elem in node[6:]:
                if isinstance(elem, list) and elem and isinstance(elem[0], (int, float)):
                    ts = int(elem[0])
                    if 1_600_000_000 <= ts <= 2_100_000_000:
                        market_date = datetime.fromtimestamp(ts, tz=WIB).strftime("%Y-%m-%d")
                        break
                elif isinstance(elem, (int, float)):
                    ts = int(elem)
                    if 1_600_000_000 <= ts <= 2_100_000_000:
                        market_date = datetime.fromtimestamp(ts, tz=WIB).strftime("%Y-%m-%d")
                        break

            return {
                "price": last_price,
                "prevClose": prev_close,
                "changePct": change_pct,
                "date": market_date,
            }

        for item in node:
            res = _find_gf_quote_in_node(item, ticker)
            if res is not None:
                return res
    elif isinstance(node, dict):
        for v in node.values():
            res = _find_gf_quote_in_node(v, ticker)
            if res is not None:
                return res
    return None


def fetch_gf_page_and_tokens(ticker: str, opener) -> tuple[dict | None, dict[str, str]]:
    """Mengambil quote EOD resmi ticker & token sesi dari halaman Google Finance tanpa menyentuh chart emiten lain."""
    url = f"https://www.google.com/finance/quote/{ticker}:IDX?hl=en"
    req = urllib.request.Request(url, headers=BROWSER_HEADERS)
    with opener.open(req, timeout=15) as resp:
        html = resp.read().decode("utf-8", errors="ignore")

    tokens = {}
    m_sid = re.search(r'"FdrFJe":"(-?\d+)"', html)
    m_bl = re.search(r'"cfb2h":"([^"]+)"', html)
    m_at = re.search(r'"SNlM0e":"([^"]+)"', html)
    if m_sid:
        tokens["f.sid"] = m_sid.group(1)
    if m_bl:
        tokens["bl"] = m_bl.group(1)
    if m_at:
        tokens["at"] = m_at.group(1)

    decoder = json.JSONDecoder()
    quote = None

    for m in re.finditer(r"AF_initDataCallback\(\{[^}]*?data:\s*", html):
        try:
            obj, _ = decoder.raw_decode(html, m.end())
            quote = _find_gf_quote_in_node(obj, ticker)
            if quote is not None:
                break
        except Exception:
            continue

    if quote is None:
        m_fb = re.search(
            rf'\["/[gm]/[^"]+",\["{ticker}","IDX"\],"[^"]+",\d+,"IDR",\[([0-9.]+),(-?[0-9.]+),(-?[0-9.]+)',
            html,
        )
        if m_fb:
            quote = {
                "price": float(m_fb.group(1)),
                "prevClose": None,
                "changePct": float(m_fb.group(3)),
                "date": None,
            }

    return quote, tokens


def fetch_gf_daily_history_rpc(ticker: str, tokens: dict[str, str], opener) -> dict[str, float]:
    """Mengunduh riwayat penutupan HARIAN (1Y=6, YTD=5, 6M=4) via batchexecute AiCwsd khusus untuk ticker target."""
    query_params = {
        "rpcids": "AiCwsd",
        "source-path": f"/finance/quote/{ticker}:IDX",
        "hl": "en",
        "_reqid": "246810",
        "rt": "c",
    }
    if "f.sid" in tokens:
        query_params["f.sid"] = tokens["f.sid"]
    if "bl" in tokens:
        query_params["bl"] = tokens["bl"]

    url = "https://www.google.com/finance/_/GoogleFinanceUi/data/batchexecute?" + urllib.parse.urlencode(query_params)

    # Range 6 (1Y), 5 (YTD), dan 4 (6M) mengembalikan candle HARIAN murni (~245-250 hari bursa)
    f_req = json.dumps([
        [
            ["AiCwsd", json.dumps([[[None, [ticker, "IDX"]]], 6]), None, "1"],
            ["AiCwsd", json.dumps([[[None, [ticker, "IDX"]]], 5]), None, "2"],
            ["AiCwsd", json.dumps([[[None, [ticker, "IDX"]]], 4]), None, "3"],
        ]
    ])

    form_data = {"f.req": f_req}
    if "at" in tokens:
        form_data["at"] = tokens["at"]

    body = urllib.parse.urlencode(form_data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            **BROWSER_HEADERS,
            "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
            "Origin": "https://www.google.com",
            "Referer": f"https://www.google.com/finance/quote/{ticker}:IDX?hl=en",
            "X-Same-Domain": "1",
        },
    )

    points: dict[str, float] = {}
    try:
        with opener.open(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")

        for line in raw.splitlines():
            line = line.strip()
            if not line.startswith("["):
                continue
            try:
                chunk = json.loads(line)
                for entry in chunk:
                    if isinstance(entry, list) and len(entry) >= 3 and entry[0] == "wrb.fr" and entry[1] == "AiCwsd":
                        if isinstance(entry[2], str):
                            inner_json = json.loads(entry[2])
                            _extract_date_price_points(inner_json, points)
            except Exception:
                continue
    except Exception as e:
        print(f"Info RPC AiCwsd ({ticker}): {e}")

    return points


def load_existing_daily_closes() -> dict[str, dict[str, float]]:
    """Membaca arsip dailyCloses harian dari data.json (otomatis membuang arsip jika terdeteksi interval mingguan)."""
    if not os.path.exists("data.json"):
        return {}
    try:
        with open("data.json", "r", encoding="utf-8") as f:
            old = json.load(f)
        result = {}
        for ticker, info in old.get("stocks", {}).items():
            raw_closes = info.get("dailyCloses")
            if isinstance(raw_closes, dict) and len(raw_closes) >= 5:
                cleaned = {str(k): float(v) for k, v in raw_closes.items() if float(v) > 0}
                sorted_dates = sorted(cleaned.keys())
                dt_idx = pd.to_datetime(sorted_dates)
                median_gap = pd.Series(dt_idx).diff().dt.days.dropna().median()
                # Hanya pertahankan jika jarak antar tanggal adalah harian (median <= 2 hari)
                if median_gap is not None and median_gap <= 2.5:
                    result[ticker] = cleaned
        return result
    except Exception:
        return {}


def get_last_idx_session(now_wib: datetime) -> str:
    if now_wib.weekday() == 5:
        return (now_wib - timedelta(days=1)).strftime("%Y-%m-%d")
    if now_wib.weekday() == 6:
        return (now_wib - timedelta(days=2)).strftime("%Y-%m-%d")
    if now_wib.hour < 16:
        days_back = 3 if now_wib.weekday() == 0 else 1
        return (now_wib - timedelta(days=days_back)).strftime("%Y-%m-%d")
    return now_wib.strftime("%Y-%m-%d")


def fetch_stock_from_google_finance(
    ticker: str, cached_closes: dict[str, float], last_session_str: str
) -> tuple[pd.Series, dict | None]:
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

    quote, tokens = fetch_gf_page_and_tokens(ticker, opener)
    rpc_points = fetch_gf_daily_history_rpc(ticker, tokens, opener)

    merged: dict[str, float] = dict(cached_closes)
    merged.update(rpc_points)

    if quote and quote.get("price"):
        q_price = float(quote["price"])
        q_date = quote.get("date")
        last_known_date = max(merged.keys()) if merged else ""

        if q_date and q_date >= last_known_date:
            target_date = q_date
        elif last_session_str > last_known_date:
            target_date = last_session_str
        elif last_known_date:
            target_date = last_known_date
        else:
            target_date = last_session_str

        merged[target_date] = q_price

    if len(merged) < 2:
        raise RuntimeError(f"Data harian Google Finance tidak mencukupi untuk {ticker}: hanya {len(merged)} hari.")

    s = pd.Series(merged, dtype=float).sort_index()
    s = s[s > 0]
    return s, quote


def build_stock_metrics(meta: dict, close: pd.Series, quote: dict | None) -> dict:
    ticker = meta["ticker"]
    last_date = str(close.index[-1])
    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else last_close

    if quote and quote.get("changePct") is not None and abs(float(quote["price"]) - last_close) < 1e-6:
        daily_change_pct = float(quote["changePct"])
    else:
        daily_change_pct = ((last_close - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

    num_lots = int(INITIAL_CAPITAL // (last_close * 100))
    v0 = float(num_lots * last_close * 100)

    returns = close.pct_change().dropna()
    eff_window = min(WINDOW, max(30, len(returns) - 1)) if len(returns) > 30 else max(1, len(returns) - 1)
    backtest_series = []

    if len(returns) > eff_window:
        for i in range(eff_window, len(returns)):
            win = returns.iloc[i - eff_window : i]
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
    var_99 = abs(float(np.quantile(recent_returns, ALPHA))) if len(recent_returns) > 0 else 0.0
    tail_losses = recent_returns[recent_returns <= -var_99] if len(recent_returns) > 0 else pd.Series(dtype=float)
    es_99 = abs(float(tail_losses.mean())) if len(tail_losses) > 0 else var_99
    worst_loss = abs(float(returns.min())) if len(returns) > 0 else 0.0
    sigma = float(recent_returns.std()) if len(recent_returns) > 1 else 0.0

    violations_count = sum(1 for item in backtest_series if item["violation"])
    test_days = len(backtest_series)
    lr_pof, p_hat, passed = kupiec_pof_test(violations_count, test_days, ALPHA)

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

    print(
        f"  -> [Google Finance] {ticker}: Close = {format_idr(last_close)} "
        f"pada {last_date} ({daily_change_pct:+.2f}%) | Total hari: {len(close)}"
    )

    return {
        "ticker": ticker,
        "name": meta["name"],
        "color": meta["color"],
        "dataSource": "Google Finance (IDX)",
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
        "dailyCloses": {str(k): float(v) for k, v in close.items()},
        "backtestSeries": backtest_series,
    }


def main():
    now_wib = datetime.now(WIB)
    now_wib_str = now_wib.strftime("%Y-%m-%d %H:%M WIB")
    last_session_str = get_last_idx_session(now_wib)
    cached_map = load_existing_daily_closes()

    stocks_data = {}
    latest_dates = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(STOCKS)) as pool:
        future_map = {
            pool.submit(
                fetch_stock_from_google_finance,
                meta["ticker"],
                cached_map.get(meta["ticker"], {}),
                last_session_str,
            ): meta
            for meta in STOCKS
        }
        results_by_ticker = {}
        for fut in concurrent.futures.as_completed(future_map):
            meta = future_map[fut]
            close_series, quote = fut.result()
            results_by_ticker[meta["ticker"]] = build_stock_metrics(meta, close_series, quote)

    for meta in STOCKS:
        t = meta["ticker"]
        stocks_data[t] = results_by_ticker[t]
        latest_dates.append(results_by_ticker[t]["lastDate"])

    output = {
        "generatedAt": now_wib_str,
        "source": "Google Finance (IDX)",
        "allSummary": {
            "latestDate": max(latest_dates) if latest_dates else "-",
        },
        "stocks": stocks_data,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"Selesai! data.json diperbarui dari Google Finance (Close terbaru: {output['allSummary']['latestDate']}).")


if __name__ == "__main__":
    main()
