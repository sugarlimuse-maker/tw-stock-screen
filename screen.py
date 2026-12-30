import json, os, time
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
import yfinance as yf

TZ = timezone(timedelta(hours=8))
OUT = "data/screen.json"

def kd(close, high, low):
    lo, hi = low.rolling(9).min(), high.rolling(9).max()
    rsv = (close - lo) / (hi - lo).replace(0, 1) * 100
    k = rsv.ewm(com=2, adjust=False).mean()
    d = k.ewm(com=2, adjust=False).mean()
    return k, d

def rsi(series, n=6):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss.replace(0, 1e-9)
    return 100 - (100 / (1 + rs))

def evaluate(frame, code, name, market, target_date=None):
    if frame is None or frame.empty:
        return None
    f = frame.dropna(subset=["Close", "High", "Low", "Volume"]).copy()
    if target_date is not None:
        f = f.loc[f.index <= pd.Timestamp(target_date)].copy()
        if f.empty or str(f.index[-1].date()) != str(target_date):
            return None
    if len(f) < 90:
        return None
    c, h, l, v = f["Close"], f["High"], f["Low"], f["Volume"]
    dk, dd = kd(c, h, l)
    rs = rsi(c, 6)
    ma5 = c.rolling(5).mean()
    v5 = v.rolling(5).mean()
    prior20v = v.shift(5).rolling(20).mean()
    avg20v = v.rolling(20).mean()
    prior20low = l.shift(1).rolling(20).min()

    # Weekly KD uses completed weekly OHLC bars only.
    if len(f) < 2:
        return None

    def stage1_at(i):
        if i < 22:
            return 0, [], float("nan")
        hist = f.iloc[:i+1]
        weekly = pd.DataFrame({"Close": hist["Close"], "High": hist["High"], "Low": hist["Low"]}).resample("W-FRI").agg(
            {"Close": "last", "High": "max", "Low": "min"}).dropna()
        # Ignore an unfinished current week; use completed weekly candles only.
        if len(hist) and hist.index[-1].weekday() < 4 and len(weekly):
            weekly = weekly.iloc[:-1]
        if len(weekly) < 10:
            return 0, [], float("nan")
        wk, wd = kd(weekly["Close"], weekly["High"], weekly["Low"])
        weekly_k = float(wk.iloc[-1])
        values = [weekly_k, dk.iloc[i], dk.iloc[i] - dk.iloc[i-1],
                  rs.iloc[i] - rs.iloc[i-1], v5.iloc[i], prior20v.iloc[i],
                  c.iloc[i], avg20v.iloc[i]]
        if any(pd.isna(x) for x in values):
            return 0, [], weekly_k
        checks = [
            weekly_k < 45,
            dk.iloc[i] < 40,
            dk.iloc[i] > dk.iloc[i-1],
            rs.iloc[i] > rs.iloc[i-1],
            v5.iloc[i] < prior20v.iloc[i] * 0.8,
            all(l.iloc[j] >= prior20low.iloc[j] for j in range(max(0, i-2), i+1)),
            c.iloc[i] > 15,
            avg20v.iloc[i] > 1500000
        ]
        return sum(bool(x) for x in checks), checks, weekly_k

    # Current session enters the Stage-1 watchlist for next trading session.
    s1_count, s1_checks, weekly_k = stage1_at(len(f)-1)
    # Previous trading session's Stage-1 result is evaluated against today's Stage-2 conditions.
    prev_s1_count, prev_s1_checks, prev_weekly_k = stage1_at(len(f)-2)
    i = len(f)-1
    day_range = float(h.iloc[i] - l.iloc[i])
    close_position = (float(c.iloc[i] - l.iloc[i]) / day_range) if day_range > 0 else 0
    s2_checks = [
        c.iloc[i] > ma5.iloc[i],
        dk.iloc[i] > dk.iloc[i-1] and dk.iloc[i] > dd.iloc[i],
        v.iloc[i] > v5.iloc[i] * 1.2,
        close_position >= 0.75
    ]
    stage2 = prev_s1_count >= 6 and sum(bool(x) for x in s2_checks) >= 2
    stage1_today = s1_count >= 6
    # Keep every valid stock's metrics in the archive, including non-passers.
    # No score is displayed until a scoring formula is explicitly approved.
    stage1_score = None
    score = None
    close = float(c.iloc[i])
    change = float((c.iloc[i] / c.iloc[i-1] - 1) * 100)
    reasons = []
    names = ["週KD9K<45", "日KD9K<40", "日KD9K上升", "RSI(6)高於前日",
             "近5日均量低於前20日均量80%", "近3日未創20日新低",
             "股價高於15元", "20日均量大於1500張"]
    reasons = [names[n] for n, ok in enumerate(s1_checks) if ok]
    risks = [names[n] for n, ok in enumerate(s1_checks) if not ok]
    s2_names = ["收盤站上MA5", "日KD上升且K>D", "成交量大於5日均量1.2倍", "收盤位於當日振幅上方25%"]
    s2_reasons = [s2_names[n] for n, ok in enumerate(s2_checks) if ok]
    if stage2:
        reasons.extend([f"隔日第二階段通過{sum(bool(x) for x in s2_checks)}/4"] + s2_reasons)
    return {
        "code": code, "name": name, "market": market, "date": str(f.index[i].date()), "close": round(close, 2),
        "change_pct": round(change, 2), "stage1_count": int(s1_count),
        "stage1_checks": s1_checks, "stage1_reasons": reasons[:8],
        "previous_stage1_count": int(prev_s1_count), "previous_stage1_checks": prev_s1_checks,
        "stage2_count": sum(bool(x) for x in s2_checks),
        "stage2_checks": s2_checks, "stage2_reasons": s2_reasons,
        "stage": 2 if stage2 else (1 if stage1_today else 0), "score": score,
        "stage1_score": stage1_score, "stage1_today": bool(stage1_today),
        "stage2_confirmed": bool(stage2),
        "weekly_k": round(float(weekly_k), 2) if pd.notna(weekly_k) else None,
        "previous_weekly_k": round(float(prev_weekly_k), 2) if pd.notna(prev_weekly_k) else None,
        "k": round(float(dk.iloc[i]), 2), "d": round(float(dd.iloc[i]), 2),
        "rsi6": round(float(rs.iloc[i]), 2),
        "volume": int(v.iloc[i]), "volume5": int(v5.iloc[i]),
        "volume5_vs_prev20_pct": round(float(v5.iloc[i] / prior20v.iloc[i] * 100), 2) if pd.notna(prior20v.iloc[i]) and prior20v.iloc[i] else None,
        "avg20_volume": int(avg20v.iloc[i]),
        "close_position_pct": round(close_position * 100, 1),
        "ma5": round(float(ma5.iloc[i]), 2) if pd.notna(ma5.iloc[i]) else None,
        "daily_k_rising": bool(dk.iloc[i] > dk.iloc[i-1]),
        "rsi6_change": round(float(rs.iloc[i] - rs.iloc[i-1]), 2) if pd.notna(rs.iloc[i]) and pd.notna(rs.iloc[i-1]) else None,
        "stage1_date": str(f.index[i-1 if stage2 else i].date()),
        "stage2_date": str(f.index[i].date()) if stage2 else None,
        "risks": risks if not stage2 else []
    }

def get_universe():
    url = "https://api.finmindtrade.com/api/v4/data"
    last_error = None
    payload = None
    for attempt in range(4):
        try:
            response = requests.get(url, params={"dataset": "TaiwanStockInfo"}, timeout=(15, 120))
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") == 200 and payload.get("data"):
                break
            last_error = RuntimeError("FinMind 回傳空資料或狀態異常")
        except Exception as exc:
            last_error = exc
        print("FinMind universe retry", attempt + 1, str(last_error)[:160])
        if attempt < 3:
            time.sleep(10 * (attempt + 1))
    if not payload or payload.get("status") != 200 or not payload.get("data"):
        raise RuntimeError(f"FinMind 台股清單取得失敗：{last_error}")
    if payload.get("status") != 200 or not payload.get("data"):
        raise RuntimeError("FinMind 台股清單取得失敗")
    universe = {}
    for row in payload["data"]:
        code = str(row.get("stock_id", "")).strip()
        market = str(row.get("type", "")).strip().lower()
        if not code.isdigit() or market not in ("twse", "tpex") or code.startswith(("00", "01")):
            continue
        suffix = ".TW" if market == "twse" else ".TWO"
        name = str(row.get("stock_name") or row.get("stock_name_ch") or code)
        universe[code] = {"name": name, "ticker": code + suffix,
                          "market": "上市" if market == "twse" else "上櫃"}
    if len(universe) < 500:
        raise RuntimeError("上市櫃股票清單數量異常，停止更新")
    return universe

def download_batch(tickers):
    for attempt in range(2):
        try:
            data = yf.download(tickers, period="9mo", interval="1d", group_by="ticker",
                               auto_adjust=True, progress=False, threads=True, timeout=25)
            if data is not None and not data.empty:
                return data
        except Exception as exc:
            print("batch failed", attempt + 1, str(exc)[:160])
        time.sleep(4 * (attempt + 1))
    return None

def get_frame(raw, ticker):
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        if ticker not in raw.columns.get_level_values(0):
            return None
        return raw[ticker].dropna(how="all")
    return raw.dropna(how="all")

def main():
    now = datetime.now(TZ)
    universe = get_universe()
    items = list(universe.items())
    frames, failed = [], 0
    for start in range(0, len(items), 60):
        batch = items[start:start+60]
        raw = download_batch([v["ticker"] for _, v in batch])
        for code, meta in batch:
            try:
                frame = get_frame(raw, meta["ticker"])
                if frame is None or frame.empty:
                    failed += 1
                    continue
                clean = frame.dropna(subset=["Close", "High", "Low", "Volume"])
                if len(clean) < 90:
                    failed += 1
                    continue
                frames.append((code, meta, clean))
            except Exception as exc:
                print("download/frame failed", code, str(exc)[:160])
                failed += 1
        print("download progress", min(start+len(batch), len(items)), "/", len(items),
              "valid_frames", len(frames), "failed", failed)
        time.sleep(1.5)

    downloaded = len(frames)
    coverage = round(downloaded / max(len(universe), 1) * 100, 1)
    status = "ok" if coverage >= 95 else ("partial" if coverage >= 50 else "error")
    message = ("行情涵蓋率達95%以上" if status == "ok" else
               "行情涵蓋率未達95%，結果不代表完整市場" if status == "partial" else
               "行情涵蓋率低於50%，本次結果不可用")
    if not frames:
        raise RuntimeError("沒有可用的個股日線資料，停止寫入歷史檔")

    # Backfill the latest 30 trading sessions from downloaded OHLCV history.
    all_dates = sorted({str(day.date()) for _, _, frame in frames for day in frame.index})
    target_dates = all_dates[-30:]
    os.makedirs("data/history", exist_ok=True)
    for data_date in target_dates:
        archive_path = f"data/history/{data_date}.json"
        # Keep existing historical snapshots immutable; only refresh today's archive.
        if os.path.exists(archive_path) and data_date != target_dates[-1]:
            print("history already saved; skip", data_date)
            continue
        records = []
        for code, meta, frame in frames:
            try:
                item = evaluate(frame, code, meta["name"], meta["market"], data_date)
                if item:
                    records.append(item)
            except Exception as exc:
                print("historical calculation failed", data_date, code, str(exc)[:120])
        records.sort(key=lambda x: x["code"])
        # Stage 2 must use the immediately previous market-session archive,
        # not merely the previous available quote for an individual stock.
        date_pos = target_dates.index(data_date)
        previous_counts = {}
        if date_pos > 0:
            previous_path = f"data/history/{target_dates[date_pos-1]}.json"
            if os.path.exists(previous_path):
                with open(previous_path, encoding="utf-8") as pf:
                    previous_records = json.load(pf).get("records", [])
                previous_counts = {x["code"]: x.get("stage1_count", 0) for x in previous_records}
        for record in records:
            prev_count = previous_counts.get(record["code"], 0)
            record["previous_stage1_count"] = int(prev_count)
            record["stage2_confirmed"] = prev_count >= 6 and record["stage2_count"] >= 2
            record["stage"] = 2 if record["stage2_confirmed"] else (1 if record["stage1_today"] else 0)
            record["stage1_date"] = target_dates[date_pos-1] if record["stage2_confirmed"] and date_pos > 0 else data_date
            record["stage2_date"] = data_date if record["stage2_confirmed"] else None
        day_coverage = round(len(records)/max(len(universe),1)*100,1)
        day_status = "ok" if day_coverage >= 95 else ("partial" if day_coverage >= 50 else "error")
        day_message = ("行情涵蓋率達95%以上" if day_status == "ok" else
                       "行情涵蓋率未達95%，結果不代表完整市場" if day_status == "partial" else
                       "行情涵蓋率低於50%，本次結果不可用")
        hist = {
            "data_date": data_date, "updated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
            "status": day_status, "message": day_message,
            "universe_count": len(universe), "stocks_scanned": len(records),
            "failed": max(0, len(universe)-len(records)),
            "coverage_pct": day_coverage,
            "records": records,
            "default_parameters": {
                "weekly_k_max": 45, "daily_k_max": 40, "volume_ratio_max": 0.8,
                "price_min": 15, "avg20_volume_min": 1500,
                "stage1_min_pass": 6, "stage2_volume_multiple": 1.2,
                "stage2_close_position_min": 0.75, "stage2_min_pass": 2
            }
        }
        with open(archive_path, "w", encoding="utf-8") as hf:
            json.dump(hist, hf, ensure_ascii=False, separators=(",", ":"), default=lambda x: x.item() if hasattr(x, "item") else str(x))
        print("archived", data_date, "records", len(records))

    index_path = "data/history/index.json"
    old_dates = []
    if os.path.exists(index_path):
        try:
            with open(index_path, encoding="utf-8") as ix:
                old_dates = json.load(ix).get("dates", [])
        except Exception:
            old_dates = []
    dates = sorted(set(old_dates + target_dates))
    with open(index_path, "w", encoding="utf-8") as ix:
        json.dump({"dates": dates}, ix, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x))

    data_date = target_dates[-1]
    with open(f"data/history/{data_date}.json", encoding="utf-8") as hf:
        latest = json.load(hf)
    latest_records = latest["records"]
    stage1_list = [x for x in latest_records if x["stage1_count"] >= 6]
    stage2_list = [x for x in latest_records if x["stage2_confirmed"]]
    stage1_list.sort(key=lambda x: x["stage1_count"], reverse=True)
    stage2_list.sort(key=lambda x: x["stage2_count"], reverse=True)
    latest_coverage = round(len(latest_records)/max(len(universe),1)*100,1)
    latest_status = "ok" if latest_coverage >= 95 else ("partial" if latest_coverage >= 50 else "error")
    latest_message = ("行情涵蓋率達95%以上" if latest_status == "ok" else
                      "行情涵蓋率未達95%，結果不代表完整市場" if latest_status == "partial" else
                      "行情涵蓋率低於50%，本次結果不可用")
    out = {
        "data_date": data_date, "updated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "status": latest_status, "message": latest_message,
        "universe_count": len(universe), "stocks_scanned": len(latest_records),
        "failed": max(0, len(universe)-len(latest_records)),
        "coverage_pct": latest_coverage,
        "stage1_count": len(stage1_list), "stage2_count": len(stage2_list),
        "stage1_results": stage1_list, "stage2_results": stage2_list,
        "records_count": len(latest_records),
        "notes": "每日保存最近30個交易日的全體有效個股指標，可依自訂門檻回推。第一階段8項至少6項（最多2項不滿足）；第二階段只確認前一交易日第一階段通過者，4項至少2項（最多2項不滿足）。"
    }
    with open(OUT, "w", encoding="utf-8") as outf:
        json.dump(out, outf, ensure_ascii=False, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print("completed", "universe", len(universe), "valid_frames", downloaded,
          "coverage", coverage, "history_days", len(target_dates),
          "latest_records", len(latest_records), "stage1", len(stage1_list), "stage2", len(stage2_list))

if __name__ == "__main__":
    main()
