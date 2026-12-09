import concurrent.futures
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
    """Mengekstrak pasangan [[Year, Month, Day, ...], [ClosePrice, ...]] dari JSON Google Finance."""
    if isinstance(node, list):
        if (
            len(node) >= 2
            and isinstance(node[0], list)
            and len(node[0]) >= 3
            and isinstance(node[0][0], int)
            and isinstance(node[0][1], int)
            and isinstance(node[0][2], int)
            and 2018 <= node[0][0] <= 2035
            and 1 <= node[0][1] <= 12
            and 1 <= node[0][2] <= 31
            and isinstance(node[1], list)
            and len(node[1]) >= 1
            and isinstance(node[1][0], (int, float))
            and 0.5 <= float(node[1][0]) <= 1_000_000.0
        ):
            try:
                dt = datetime(node[0][0], node[0][1], node[0][2])
                date_str = dt.strftime("%Y-%m-%d")
                if date_str >= START_DATE:
                    out[date_str] = float(node[1][0])
            except ValueError:
                pass
            return

        for item in node:
            _extract_date_price_points(item, out)
    elif isinstance(node, dict):
        for v in node.values():
            _extract_date_price_points(v, out)


def fetch_gf_daily_rpc(ticker: str) -> dict[str, float]:
    """Menarik riwayat harga penutupan harian (interval 86400 detik) dari RPC Google Finance."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    inner_payload = json.dumps([[[ticker, "IDX"]], f"{START_DATE}T00:00:00Z", now_iso, 86400])
    f_req = json.dumps([[["AiCwsd", inner_payload, None, "generic"]]])
    body = urllib.parse.urlencode({"f.req": f_req}).encode("utf-8")

    url = "https://www.google.com/finance/_/GoogleFinanceUi/data/batchexecute?rpcids=AiCwsd&hl=en"
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            **BROWSER_HEADERS,
            "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
            "Origin": "https://www.google.com",
            "Referer": f"https://www.google.com/finance/quote/{ticker}:IDX",
        },
    )

    points: dict[str, float] = {}
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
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
        print(f"Info RPC Google Finance ({ticker}): {e}")

    return points


def _find_gf_quote_in_node(node, ticker: str) -> dict | None:
    """Mencari tuple quote utama Google Finance: [MID, [TICKER, 'IDX'], Nama, Type, 'IDR', [Close, Change, Pct, ...]]."""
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


def fetch_gf_page_data(ticker: str) -> tuple[dict | None, dict[str, float]]:
    """Menarik quote EOD terbaru & series harian 1Y dari halaman HTML Google Finance."""
    url = f"https://www.google.com/finance/quote/{ticker}:IDX?window=1Y&hl=en"
    req = urllib.request.Request(url, headers=BROWSER_HEADERS)
    with urllib.request.urlopen(req, timeout=15) as resp:
        html = resp.read().decode("utf-8", errors="ignore")

    decoder = json.JSONDecoder()
    quote = None
    series_1y: dict[str, float] = {}

    for m in re.finditer(r"AF_initDataCallback\(\{[^}]*?data:\s*", html):
        try:
            obj, _ = decoder.raw_decode(html, m.end())
            if quote is None:
                quote = _find_gf_quote_in_node(obj, ticker)
            _extract_date_price_points(obj, series_1y)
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

    return quote, series_1y


def load_existing_daily_closes() -> dict[str, dict[str, float]]:
    """Membaca arsip dailyCloses dari data.json sebelumnya (jika ada) agar riwayat tidak pernah hilang."""
    if not os.path.exists("data.json"):
        return {}
    try:
        with open("data.json", "r", encoding="utf-8") as f:
            old = json.load(f)
        result = {}
        for ticker, info in old.get("stocks", {}).items():
            if isinstance(info.get("dailyCloses"), dict):
                result[ticker] = {str(k): float(v) for k, v in info["dailyCloses"].items() if float(v) > 0}
        return result
    except Exception:
        return {}


def get_last_idx_session(now_wib: datetime) -> str:
    """Menentukan tanggal sesi bursa BEI terakhir berdasarkan jam WIB."""
    if now_wib.weekday() == 5:  # Sabtu -> Jumat
        return (now_wib - timedelta(days=1)).strftime("%Y-%m-%d")
    if now_wib.weekday() == 6:  # Minggu -> Jumat
        return (now_wib - timedelta(days=2)).strftime("%Y-%m-%d")
    if now_wib.hour < 16:  # Sebelum jam 16:00 WIB -> sesi hari bursa sebelumnya
        days_back = 3 if now_wib.weekday() == 0 else 1
        return (now_wib - timedelta(days=days_back)).strftime("%Y-%m-%d")
    return now_wib.strftime("%Y-%m-%d")


def fetch_stock_from_google_finance(ticker: str, cached_closes: dict[str, float], last_session_str: str) -> pd.Series:
    merged: dict[str, float] = dict(cached_closes)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_rpc = pool.submit(fetch_gf_daily_rpc, ticker)
        f_page = pool.submit(fetch_gf_page_data, ticker)
        rpc_points = f_rpc.result()
        quote, series_1y = f_page.result()

    # Gabungkan data historis harian dari RPC dan halaman 1Y Google Finance
    merged.update(rpc_points)
    merged.update(series_1y)

    # Sinkronkan harga penutupan terbaru dari quote utama Google Finance
    if quote and quote.get("price"):
        q_price = float(quote["price"])
        q_date = quote.get("date")
        last_known_date = max(merged.keys()) if merged else ""

        if q_date and q_date >= last_known_date:
            merged[q_date] = q_price
        elif last_session_str > last_known_date:
            merged[last_session_str] = q_price
        elif last_known_date:
            merged[last_known_date] = q_price

    if len(merged) < 10:
        raise RuntimeError(f"Data Google Finance tidak mencukupi untuk {ticker}: hanya {len(merged)} hari.")

    s = pd.Series(merged, dtype=float).sort_index()
    s = s[s > 0]
    return s


def build_stock_metrics(meta: dict, close: pd.Series) -> dict:
    ticker = meta["ticker"]
    last_date = str(close.index[-1])
    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else last_close
    daily_change_pct = ((last_close - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

    # Posisi portofolio efektif berdasarkan lot (1 lot = 100 lembar)
    num_lots = int(INITIAL_CAPITAL // (last_close * 100))
    v0 = float(num_lots * last_close * 100)

    returns = close.pct_change().dropna()
    eff_window = min(WINDOW, max(30, len(returns) - 1))
    backtest_series = []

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

    recent_returns = returns.tail(eff_window)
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

    for meta in STOCKS:
        ticker = meta["ticker"]
        print(f"Mengambil data {ticker}:IDX dari Google Finance...")
        close_series = fetch_stock_from_google_finance(ticker, cached_map.get(ticker, {}), last_session_str)
        stock_entry = build_stock_metrics(meta, close_series)
        stocks_data[ticker] = stock_entry
        latest_dates.append(stock_entry["lastDate"])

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
