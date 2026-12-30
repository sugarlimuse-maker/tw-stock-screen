import json, os, re, time
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
import yfinance as yf

TZ = timezone(timedelta(hours=8))
OUT = "data/screen.json"

def rsi(series, n=6):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss.replace(0, 1e-9)
    return 100 - (100 / (1 + rs))

def parabolic_sar(high, low, step=0.02, maximum=0.2):
    h, l = high.to_numpy(), low.to_numpy()
    if len(h) < 3: return pd.Series(index=high.index, dtype=float)
    sar = [float(l[0])]
    bull, af, ep = True, step, float(h[0])
    for i in range(1, len(h)):
        prev = sar[-1]
        cur = prev + af * (ep - prev)
        if bull:
            cur = min(cur, float(l[i-1]), float(l[i-2]) if i > 1 else float(l[i-1]))
            if float(l[i]) < cur:
                bull, cur, af, ep = False, ep, step, float(l[i])
            elif float(h[i]) > ep:
                ep, af = float(h[i]), min(af + step, maximum)
        else:
            cur = max(cur, float(h[i-1]), float(h[i-2]) if i > 1 else float(h[i-1]))
            if float(h[i]) > cur:
                bull, cur, af, ep = True, ep, step, float(h[i])
            elif float(l[i]) < ep:
                ep, af = float(l[i]), min(af + step, maximum)
        sar.append(cur)
    return pd.Series(sar, index=high.index)

def calc(frame, code, name):
    if frame is None or frame.empty:
        return None
    frame = frame.dropna(subset=["Close", "High", "Low", "Volume"]).copy()
    if len(frame) < 65:
        return None
    close_s, high_s, low_s, vol_s = frame["Close"], frame["High"], frame["Low"], frame["Volume"]
    low9, high9 = low_s.rolling(9).min(), high_s.rolling(9).max()
    rsv = (close_s - low9) / (high9 - low9).replace(0, 1) * 100
    k = rsv.ewm(com=2, adjust=False).mean()
    d = k.ewm(com=2, adjust=False).mean()
    ma5, ma10 = close_s.rolling(5).mean(), close_s.rolling(10).mean()
    vol5 = vol_s.rolling(5).mean()
    r = rsi(close_s, 6)
    low60 = low_s.tail(60).min()
    ema12, ema26 = close_s.ewm(span=12, adjust=False).mean(), close_s.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal
    mid20 = close_s.rolling(20).mean()
    std20 = close_s.rolling(20).std()
    bb_lower, bb_upper = mid20 - 2 * std20, mid20 + 2 * std20
    sar = parabolic_sar(high_s, low_s)
    up_move, down_move = high_s.diff(), -low_s.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    tr = pd.concat([high_s-low_s, (high_s-close_s.shift()).abs(),
                    (low_s-close_s.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    plus_di = 100 * plus_dm.rolling(14).sum() / (atr * 14).replace(0, 1e-9)
    minus_di = 100 * minus_dm.rolling(14).sum() / (atr * 14).replace(0, 1e-9)
    values = [close_s.iloc[-1], k.iloc[-1], d.iloc[-1], r.iloc[-1],
              ma5.iloc[-1], ma10.iloc[-1], vol_s.iloc[-1], vol5.iloc[-1], low60,
              macd.iloc[-1], signal.iloc[-1], hist.iloc[-1], hist.iloc[-2],
              bb_lower.iloc[-1], bb_upper.iloc[-1], sar.iloc[-1],
              plus_di.iloc[-1], minus_di.iloc[-1]]
    if any(pd.isna(x) for x in values):
        return None
    close, K, D, RSI, M5, M10, V, V5, L60, MACD, MACD_SIGNAL, HIST, HIST_PREV, BB_LOW, BB_HIGH, SAR, PDI, MDI = map(float, values)
    change = float((close_s.iloc[-1] / close_s.iloc[-2] - 1) * 100)
    volume_ratio = V / V5 if V5 else 0
    low_gap = (close / L60 - 1) * 100 if L60 else 999
    golden = K > D and float(k.iloc[-2]) <= float(d.iloc[-2])
    near_low = low_gap <= 12
    oversold = K <= 40 or RSI <= 42
    stabilizing = close >= float(close_s.iloc[-3:].min()) * 0.995
    stage1 = near_low and oversold and stabilizing
    macd_rising = HIST > HIST_PREV
    sar_bull = close > SAR
    dmi_bull = PDI > MDI
    stage2 = (stage1 and close > M5 and close > M10 and K > D
              and (golden or K >= D + 2) and volume_ratio >= 1.05)
    stage = 2 if stage2 else (1 if stage1 else 0)
    if not stage:
        return None
    score = (25 if near_low else 0) + (20 if K <= 40 else 10 if K <= 50 else 0)
    score += 15 if RSI <= 42 else 8 if RSI <= 50 else 0
    score += 15 if stabilizing else 0
    score += 15 if close > M5 and close > M10 else 0
    score += 10 if volume_ratio >= 1.2 else 5 if volume_ratio >= 1.05 else 0
    score += 5 if macd_rising else 0
    score += 5 if sar_bull else 0
    score += 5 if dmi_bull else 0
    score += 5 if close <= BB_LOW * 1.03 else 0
    reasons = [f"距60日低點 {low_gap:.1f}%"]
    if K <= 40: reasons.append("KD低檔")
    if RSI <= 42: reasons.append("RSI低檔")
    if stabilizing: reasons.append("近3日止跌")
    if stage2: reasons.extend(["站回MA5/MA10", "KD轉強", f"量比 {volume_ratio:.2f}"])
    if macd_rising: reasons.append("MACD柱體回升")
    if sar_bull: reasons.append("SAR翻多")
    if dmi_bull: reasons.append("+DI高於-DI")
    if close <= BB_LOW * 1.03: reasons.append("接近布林下軌")
    risks = []
    if close <= M5: risks.append("尚未站回MA5")
    if close <= M10: risks.append("尚未站回MA10")
    if volume_ratio < 1.2: risks.append("量能未明顯放大")
    if low_gap > 8: risks.append("距60日低點已有反彈")
    if RSI < 25: risks.append("RSI極低，仍有續弱風險")
    if not macd_rising: risks.append("MACD柱體尚未回升")
    if not sar_bull: risks.append("SAR仍偏空")
    if not dmi_bull: risks.append("-DI高於或等於+DI")
    return {"code": code, "name": name, "stage": stage, "close": round(close, 2),
            "change_pct": round(change, 2), "k": round(K, 2), "d": round(D, 2),
            "rsi6": round(RSI, 2), "volume_ratio": round(volume_ratio, 2),
            "low_gap_pct": round(low_gap, 2), "macd": round(MACD, 3),
            "macd_hist": round(HIST, 3), "bb_lower": round(BB_LOW, 2),
            "bb_upper": round(BB_HIGH, 2), "sar": round(SAR, 2),
            "plus_di": round(PDI, 2), "minus_di": round(MDI, 2),
            "score": score, "reasons": reasons, "risks": risks}

def get_universe():
    url = "https://api.finmindtrade.com/api/v4/data"
    response = requests.get(url, params={"dataset": "TaiwanStockInfo"}, timeout=45)
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != 200:
        raise RuntimeError("FinMind 台股清單回傳錯誤：" + str(payload)[:250])
    rows = payload.get("data", [])
    if not rows:
        raise RuntimeError("FinMind 台股清單為空")
    universe = {}
    for row in rows:
        code = str(row.get("stock_id", "")).strip()
        market = str(row.get("type", "")).strip().lower()
        if not code.isdigit() or market not in ("twse", "tpex"):
            continue
        # 排除 ETF、ETN、REIT 等非一般個股（常見 00/01 開頭代碼）。
        if code.startswith(("00", "01")):
            continue
        # One valid market suffix per listed security; never request both .TW and .TWO.
        suffix = ".TW" if market == "twse" else ".TWO"
        name = str(row.get("stock_name") or row.get("stock_name_ch") or code)
        universe[code] = {"name": name, "ticker": code + suffix}
    if len(universe) < 500:
        raise RuntimeError(f"上市櫃股票清單異常：僅取得 {len(universe)} 檔，停止發布")
    return universe

def download_batch(tickers):
    # Keep the run bounded: retry the batch twice, then mark it unavailable.
    # Never fan out into hundreds of individual Yahoo requests after throttling.
    for attempt in range(2):
        try:
            data = yf.download(tickers, period="6mo", interval="1d",
                               group_by="ticker", auto_adjust=True,
                               progress=False, threads=True, timeout=25)
            if data is not None and not data.empty:
                return data
        except Exception as exc:
            print(f"batch attempt {attempt + 1} failed: {exc}")
        time.sleep(4 * (attempt + 1))
    return None

def get_frame(raw, ticker):
    if isinstance(raw, tuple):
        for part in raw:
            frame = get_frame(part, ticker)
            if frame is not None and not frame.empty:
                return frame
        return None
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
    results, downloaded, failed = [], 0, 0
    batch_size = 60
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        tickers = [v["ticker"] for _, v in batch]
        raw = download_batch(tickers)
        for (code, meta) in batch:
            try:
                frame = get_frame(raw, meta["ticker"])
                if frame is None or frame.empty:
                    failed += 1
                    continue
                downloaded += 1
                candidate = calc(frame, code, meta["name"])
                if candidate:
                    results.append(candidate)
            except Exception as exc:
                print(f"{code} calculation failed: {exc}")
                failed += 1
        print(f"progress={min(start + len(batch), len(items))}/{len(items)} downloaded={downloaded} failed={failed}")
        time.sleep(1.5)

    coverage = round(downloaded / max(len(universe), 1) * 100, 1)
    # Never label a partial universe scan as complete or present it as a reliable full-market screen.
    if coverage >= 95:
        status, message = "ok", "上市櫃一般個股行情涵蓋率達 95% 以上"
    elif coverage >= 50:
        status, message = "partial", "行情資料未達 95%；名單為部分市場結果，不可視為完整掃描"
    else:
        status, message = "error", "行情涵蓋率低於 50%；本次結果不可作為選股名單"
        results = []
    results.sort(key=lambda x: (x["stage"], x["score"]), reverse=True)
    out = {
        "data_date": now.strftime("%Y-%m-%d"),
        "updated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "status": status, "message": message,
        "universe_count": len(universe), "stocks_scanned": downloaded,
        "failed": failed, "coverage_pct": coverage,
        "results": results,
        "notes": f"第一階段：低檔與賣壓衰竭；第二階段：站回均線、KD 與量能確認。另列 MACD、布林通道、SAR、DMI 輔助訊號。候選 {len(results)} 檔。排除 ETF/ETN/REIT 常見代碼；行情來源 Yahoo Finance，股票清單 FinMind。"
    }
    os.makedirs("data", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as file:
        json.dump(out, file, ensure_ascii=False, indent=2)
    print(f"universe={len(universe)} downloaded={downloaded} coverage={coverage}% candidates={len(results)} status={status}")

if __name__ == "__main__":
    main()
