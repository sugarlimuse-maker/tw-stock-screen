import json, os
from datetime import datetime, timezone, timedelta
import requests, pandas as pd, yfinance as yf

TZ=timezone(timedelta(hours=8))
def rsi(s,n=6):
 d=s.diff(); up=d.clip(lower=0).rolling(n).mean(); dn=(-d.clip(upper=0)).rolling(n).mean()
 return 100-(100/(1+up/dn.replace(0,1e-9)))
def calc(df,code,name):
 if df is None or len(df)<65:return None
 df=df.dropna(subset=['Close','Volume']).copy()
 c=df['Close']; h=df['High']; l=df['Low']; v=df['Volume']
 lo=l.rolling(9).min(); hi=h.rolling(9).max(); rsv=(c-lo)/(hi-lo).replace(0,1)*100
 k=rsv.ewm(com=2,adjust=False).mean(); d=k.ewm(com=2,adjust=False).mean()
 ma5=c.rolling(5).mean(); ma10=c.rolling(10).mean(); v5=v.rolling(5).mean()
 r=rsi(c,6); low60=l.tail(60).min()
 vals=[c.iloc[-1],k.iloc[-1],d.iloc[-1],r.iloc[-1],ma5.iloc[-1],ma10.iloc[-1],v.iloc[-1],v5.iloc[-1],low60]
 if any(pd.isna(x) for x in vals):return None
 close,K,D,RSI, M5,M10,V,V5,L60=map(float,vals)
 change=float((c.iloc[-1]/c.iloc[-2]-1)*100)
 vr=V/V5 if V5 else 0; gap=(close/L60-1)*100
 golden=K>D and float(k.iloc[-2])<=float(d.iloc[-2])
 near_low=gap<=12
 oversold=K<=40 or RSI<=42
 stabilizing=close>=float(c.iloc[-3:].min())*0.995
 stage1=near_low and oversold and stabilizing
 strong=close>M5 and close>M10 and K>D and (golden or K>=D+2) and vr>=1.05
 stage=2 if stage1 and strong else (1 if stage1 else 0)
 if not stage:return None
 score=0
 score+=25 if near_low else 0; score+=20 if K<=40 else 10 if K<=50 else 0
 score+=15 if RSI<=42 else 8 if RSI<=50 else 0; score+=15 if stabilizing else 0
 score+=15 if close>M5 and close>M10 else 0; score+=10 if vr>=1.2 else 5 if vr>=1.05 else 0
 return dict(code=code,name=name,stage=stage,close=round(close,2),change_pct=round(change,2),k=round(K,2),d=round(D,2),rsi6=round(RSI,2),volume_ratio=round(vr,2),low_gap_pct=round(gap,2),score=score)

def main():
 now=datetime.now(TZ)
 url='https://api.finmindtrade.com/api/v4/data?dataset=TaiwanStockInfo'
 response=requests.get(url,timeout=30); response.raise_for_status()
 payload=response.json()
 if payload.get('status')!=200: raise RuntimeError('無法取得台股代號清單：'+str(payload)[:300])
 info=pd.DataFrame(payload.get('data',[]))
 if info.empty: raise RuntimeError('台股代號清單為空')
 info=info[info['type'].astype(str).str.contains('twse|tpex|上市|上櫃',case=False,regex=True)]
 info=info.drop_duplicates('stock_id')
 stocks={str(x.stock_id):str(getattr(x,'股名',getattr(x,'stock_name',x.stock_id))) for x in info.itertuples(index=False)}
 # FinMind's TaiwanStockInfo schema may expose stock_name or stock_name_ch; retain code as fallback.
 symbols=[s+'.TW' for s in stocks]+[s+'.TWO' for s in stocks]
 # Download in chunks to avoid Yahoo request limits.
 results=[]; scanned=0; failed=0
 for start in range(0,len(symbols),80):
  batch=symbols[start:start+80]
  try:
   raw=yf.download(batch,period='6mo',interval='1d',group_by='ticker',auto_adjust=True,progress=False,threads=True)
   for ticker in batch:
    code=ticker.split('.')[0]
    try:
     frame=raw[ticker] if isinstance(raw.columns,pd.MultiIndex) else raw
     if frame.empty: continue
     scanned+=1
     item=calc(frame,code,stocks.get(code,code))
     if item: results.append(item)
    except Exception: failed+=1
  except Exception: failed+=len(batch)
 results.sort(key=lambda x:(x['stage'],x['score']),reverse=True)
 date=now.strftime('%Y-%m-%d')
 out={'data_date':date,'updated_at':now.strftime('%Y-%m-%d %H:%M:%S'),'status':'ok' if scanned else 'error','message':'每日收盤後自動更新' if scanned else '行情下載失敗','stocks_scanned':scanned,'coverage_pct':round(scanned/max(len(stocks),1)*100,1),'results':results,'notes':f'候選 {len(results)} 檔；下載或計算失敗 {failed} 次。上市/上櫃清單來源 FinMind；日線行情來源 Yahoo Finance。'}
 os.makedirs('data',exist_ok=True)
 with open('data/screen.json','w',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
 print(f"scanned={scanned}, candidates={len(results)}, failed={failed}")
if __name__=='__main__':main()
