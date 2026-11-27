import math
import numpy as np
import pandas as pd


def indicators(d):
    d = d.copy()
    for n in (20, 50, 200):
        d[f"MA{n}"] = d.Close.rolling(n).mean()
    d["幅"] = 4 * d.Close.rolling(20).std(ddof=0) / d.MA20
    spread = (d.High - d.Low).replace(0, np.nan)
    weight = ((2*d.Close - d.Low - d.High) / spread).fillna(0)
    d["CMF"] = (weight*d.Volume).rolling(20).sum() / d.Volume.rolling(20).sum().replace(0,np.nan)
    d["出来高比"] = d.Volume / d.Volume.shift().rolling(20).mean().replace(0,np.nan)
    return d


def trendline(d):
    lows = d.Low.tail(100)
    pivots = [i for i in range(3,len(lows)-3)
              if lows.iloc[i] == lows.iloc[i-3:i+4].min()
              and (lows.iloc[i-3:i+4] == lows.iloc[i]).sum() == 1]
    if len(pivots) < 2:
        return None
    a,b = pivots[-2:]
    slope = (lows.iloc[b]-lows.iloc[a])/(b-a)
    if slope <= 0:
        return None
    line = pd.Series(lows.iloc[a]+slope*np.arange(len(lows)-a), index=lows.index[a:])
    if (d.Close.reindex(line.index).iloc[b-a:-1] < line.iloc[b-a:-1]*0.98).any():
        return None
    return line


def cup(d):
    # Handle spans 5–15 completed sessions. Today's bar never sets its breakout level.
    for n in range(5,16):
        handle = d.iloc[-n-1:-1]
        body = d.iloc[-n-101:-n-1]
        if len(body)<45:
            continue
        bottom = body.Low.to_numpy().argmin()
        if bottom<10 or len(body)-bottom<10:
            continue
        left = body.iloc[:bottom].High.idxmax()
        right = body.iloc[bottom+1:].High.idxmax()
        rim = body.High[left]
        floor = body.Low.iloc[bottom]
        if (body.index.get_loc(left)+8 > bottom or body.index.get_loc(right)<len(body)-6
            or not 0.08 <= 1-floor/rim <= 0.45 or not 0.94 <= body.High[right]/rim <= 1.06):
            continue
        upper, lower = handle.High.max(), handle.Low.min()
        if lower < (rim+floor)/2 or 1-lower/upper > 0.12 or upper > max(rim,body.High[right])*1.02:
            continue
        return dict(left=left,bottom=body.index[bottom],right=right,upper=upper,lower=lower,
                    rim=rim,start=handle.index[0],end=handle.index[-1])
    return None


def evaluate(d, band):
    r = d.iloc[-1]
    ready = len(d)>=220
    stage = ready and r.Close>r.MA200 and r.MA50>r.MA200>d.MA200.iloc[-21]
    line = trendline(d)
    near = lambda price: abs(r.Low/price-1)<=band/100 and r.Close>=price
    ma_hit = r.MA20>d.MA20.iloc[-6] and near(r.MA20)
    line_hit = line is not None and near(line.iloc[-1])
    rebound = r.Close>d.High.iloc[-2]
    p = cup(d)
    compressed = bool(d["幅"].iloc[-2]<=d["幅"].iloc[-122:-2].quantile(.2))
    pull = "反発確認" if (ma_hit or line_hit) and rebound else "接近・反発待ち" if ma_hit or line_hit else "接近待ち"
    handle = "形状待ち"
    if p:
        handle = ("下限割れ" if r.Close<p["lower"] else "上抜け確認" if r.Close>max(p["upper"],p["rim"])
                  else "取っ手上限のみ突破" if r.Close>p["upper"] else "圧縮・監視" if compressed else "取っ手候補")
    return stage,ready,line,ma_hit,line_hit,p,pull,handle,compressed


def size(entry,stop,fx,budget,risk,unit):
    if not 0<stop<entry:
        return 0
    return unit*math.floor(min(budget/(fx*entry), budget*risk/100/(fx*(entry-stop)))/unit)
