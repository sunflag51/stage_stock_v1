from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd
from streamlit.components.v1 import html as embed_html
import streamlit as st
from engine import indicators,evaluate,size

st.set_page_config(page_title="日米株｜第2ステージ研究ノート",layout="wide")
page=st.sidebar.radio("画面を切り替える",["売買計画・保有株管理","米国11セクター比較","第2ステージ限定・5年検証","厳選エントリー・判断ミス検証","上昇確認・押し目待機検証","判断材料の精度検証（第16版）"],key="integrated_page")
if page=="売買計画・保有株管理":
    st.title("第2ステージの売買計画")
    st.caption("統合第16版：抵抗線・業種上昇・押し目待機の精度点検")
market=st.sidebar.radio("市場",["米国株","日本株"]) if page=="売買計画・保有株管理" else "米国株"
us=market=="米国株"
import unicodedata
symbol=st.sidebar.text_input("銘柄", "NVDA" if us else "7203",key=market).strip().upper() if page=="売買計画・保有株管理" else "SPY"
symbol=unicodedata.normalize("NFKC",symbol)
if not symbol: st.stop()
if not us and "." not in symbol: symbol+=".T"
def us_short_session(day):
    # NYSE published 2026–2028 calendar; Thanksgiving Friday rule for other years.
    day=pd.Timestamp(day).date()
    if day.year in (2026,2027,2028):
        return day.isoformat() in {'2026-11-27','2026-12-24','2027-11-26','2028-07-03','2028-11-24'}
    return day.month==11 and day.weekday()==4 and 23<=day.day<=29


def us_volume_notice(day, dates):
    day=pd.Timestamp(day)
    recent=pd.DatetimeIndex(dates).normalize()
    week=recent[(recent>=day-pd.Timedelta(days=day.weekday())) & (recent<=day)]
    last20=recent[recent<=day][-20:]
    short=[str(d.date()) for d in last20 if us_short_session(d)]
    notes=[]
    if us_short_session(day): notes.append('当日は米国13時終了の短縮取引。日出来高倍率を通常日と単純比較しないでください。')
    if day.weekday()==4 and len(week)<5: notes.append(f'当週は取得日足{len(week)}本（休場・欠損の可能性）。週出来高は通常5日週と単純比較しないでください。')
    if short: notes.append('直近20本に短縮取引日 '+ '、'.join(short)+' を含みます。CMFは取引時間補正なし。')
    return ' '.join(notes)


def confirmed_through(now, ticker):
    if ticker.endswith(".T"):
        local = now.tz_convert("Asia/Tokyo")
        close_minutes = 15 * 60 + 30
    else:
        local = now.tz_convert("America/New_York")
        close_minutes = 16 * 60
        if ticker.endswith("=X"):
            # Use prior-day FX bars while the current currency day is in progress.
            return local.date() - timedelta(days=1)
        # The Friday after the fourth Thursday of November is a 13:00 close.
        if us_short_session(local.date()):
            close_minutes = 13 * 60
    return local.date() if local.hour * 60 + local.minute >= close_minutes else local.date() - timedelta(days=1)


now = pd.Timestamp(datetime.now(timezone.utc))
japan_today = now.tz_convert("Asia/Tokyo").date()
anchor = st.sidebar.date_input("開始する分析日", japan_today - timedelta(days=1),
                               max_value=japan_today, help="日本時間の今日まで選べます。株価は取引所の日付で表示します。")

def clean_quotes(frame, ticker):
    prices = ["Open", "High", "Low", "Close"]
    if frame is None or frame.empty:
        raise ValueError("配信元から日足が返りませんでした。")
    if isinstance(frame.columns, pd.MultiIndex):
        for level in range(frame.columns.nlevels):
            if ticker in frame.columns.get_level_values(level):
                frame = frame.xs(ticker, axis=1, level=level)
                break
    if not set(prices).issubset(frame.columns):
        raise ValueError("取得結果に必要な価格列がありません。")
    df = frame.reindex(columns=prices + ["Volume"]).apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df.loc[(df[prices] > 0).all(axis=1)].sort_index()
    if df.empty:
        raise ValueError("有効な始値・高値・安値・終値がありません。")
    return df.loc[~df.index.duplicated(keep="last")]


@st.cache_data(ttl=3600, show_spinner=False)
def load(ticker, anchor, through):
    import yfinance as yf
    dates = dict(start=anchor-timedelta(days=820), end=min(through, anchor+timedelta(days=70))+timedelta(days=1),
                 interval="1d", auto_adjust=True)
    try:
        raw = yf.download(ticker, **dates, progress=False, threads=False, timeout=12)
        return clean_quotes(raw, ticker).loc[:pd.Timestamp(through)]
    except Exception:
        raw = yf.Ticker(ticker).history(**dates, timeout=12, raise_errors=True)
        return clean_quotes(raw, ticker).loc[:pd.Timestamp(through)]


# ---------- 米国11セクター：独立した比較画面 ----------
SECTORS = {
    'XLB':'素材', 'XLC':'通信サービス', 'XLE':'エネルギー', 'XLF':'金融',
    'XLI':'資本財', 'XLK':'情報技術', 'XLP':'生活必需品', 'XLRE':'不動産',
    'XLU':'公益事業', 'XLV':'ヘルスケア', 'XLY':'一般消費財',
}

@st.cache_data(ttl=3600, show_spinner=False)
def sector_download(as_of, history_days=820):
    import yfinance as yf
    tickers = ['SPY', *SECTORS]
    args = dict(start=as_of-timedelta(days=history_days), end=as_of+timedelta(days=1),
                interval='1d', auto_adjust=True, progress=False, timeout=15)
    data, errors = {}, {}
    try:
        batch = yf.download(tickers, **args, threads=True, group_by='ticker')
    except Exception:
        batch = None
    for ticker in tickers:
        try:
            if batch is None or not isinstance(batch.columns, pd.MultiIndex) or not any(ticker in batch.columns.get_level_values(i) for i in range(batch.columns.nlevels)):
                raise ValueError('一括取得に銘柄別列がありません')
            data[ticker] = clean_quotes(batch, ticker).loc[:pd.Timestamp(as_of)]
            if data[ticker].empty: raise ValueError('日足なし')
        except Exception:
            try:
                single = yf.download(ticker, **args, threads=False)
                data[ticker] = clean_quotes(single, ticker).loc[:pd.Timestamp(as_of)]
                if data[ticker].empty: raise ValueError('日足なし')
            except Exception as exc:
                data.pop(ticker, None)
                errors[ticker] = str(exc)
    return data, errors


def sector_cmf(frame):
    vol = frame.Volume.where(frame.Volume > 0)
    span = frame.High - frame.Low
    m = ((2*frame.Close-frame.High-frame.Low)/span.where(span>0)).where(span!=0,0)
    m = m.where(span>=0).clip(-1,1)
    return (m*vol).rolling(20,min_periods=20).sum()/vol.rolling(20,min_periods=20).sum()


def rs_momentum_label(x):
    if not np.isfinite(x): return '不足'
    if x>=3: return '大きく改善'
    if x>=1: return '改善'
    if x<=-3: return '大きく悪化'
    if x<=-1: return '悪化'
    return 'ほぼ横ばい'


def cmf_label(x):
    if not np.isfinite(x): return '不足'
    if x>=.2: return '強い買い圧力'
    if x>.05: return '買い圧力優勢'
    if x<=-.2: return '強い売り圧力'
    if x<-.05: return '売り圧力優勢'
    return '中立'


def weekly_phase_checks(v):
    checks=[('直近4確定週の終値が各週30週線超',v['above4']==1, '成立' if v['above4']==1 else '未成立'),
            ('30週線4週前比 > 0%',v['w4']>0,f'{v["w4"]:+.2f}%'),
            ('30週線前週比 ≥ −0.1%',v['w1']>=-.1,f'{v["w1"]:+.2f}%'),
            ('日足終値 ≥ 50日線',v['close']>=v['ma50'],f'{v["close"]:.2f} / {v["ma50"]:.2f}')]
    return checks


def sector_state(a, r):
    if not np.isfinite(a) or not np.isfinite(r): return '判定保留'
    if r>0: return '株価上昇・市場より強い' if a>0 else '市場より強いが株価は上昇せず'
    if r<0: return '株価上昇・市場より弱い' if a>0 else '株価上昇なし・市場より弱い'
    return '市場並み（相対変化ゼロ）'


def sector_calculate(data, as_of, period):
    """All comparisons use SPY sessions; never forward-fill missing prices."""
    bench = data['SPY'].loc[:pd.Timestamp(as_of)].Close.dropna().sort_index()
    dates = bench.index
    prices = pd.DataFrame({'SPY':bench},index=dates)
    for t in SECTORS:
        if t in data:
            prices[t] = data[t].loc[:pd.Timestamp(as_of)].Close.reindex(dates)
        else: prices[t] = np.nan
    prices = prices.where(prices>0)
    rs = prices.div(prices.SPY,axis=0)
    # Require every session in the return window (not just endpoints).
    def changes(x,n):
        return (x/x.shift(n)-1).mul(100).where(x.rolling(n+1,min_periods=n+1).count()==n+1)
    ret = {n:changes(prices,n) for n in (5,20,60)}
    rel = {n:changes(rs,n) for n in (5,20,60)}
    rel_now = rel[period]
    rsma = rs.rolling(20,min_periods=20).mean()
    gap = (rs/rsma-1)*100
    momentum = (rel_now-rel_now.shift(5)).where(rs.rolling(period+6,min_periods=period+6).count()==period+6)
    rows=[]
    for t, name in SECTORS.items():
        f=data.get(t)
        c=sector_cmf(f.reindex(dates)).iloc[-1] if f is not None and len(dates) else np.nan
        a=ret[period][t].iloc[-1]; r=rel_now[t].iloc[-1]; m=momentum[t].iloc[-1]
        last=f.loc[:pd.Timestamp(as_of)].index.max() if f is not None else pd.NaT
        rows.append({'ETF':t,'業種':name,'株価変化':a,'RS変化':r,'RS勢い変化':m,
                     'RS平均乖離':gap[t].iloc[-1], 'CMF20':c,
                     '5日RS':rel[5][t].iloc[-1], '20日RS':rel[20][t].iloc[-1], '60日RS':rel[60][t].iloc[-1],
                     '状態':sector_state(a,r),'データ最終日':str(last.date()) if pd.notna(last) else 'なし'})
    table=pd.DataFrame(rows).set_index('ETF').sort_values('RS変化',ascending=False,na_position='last')
    # Only full-universe days qualify for official rank; otherwise show provisional ordering.
    vals=rel_now[list(SECTORS)]
    ranks=vals.rank(axis=1,ascending=False,method='min').where(vals.notna().all(axis=1),axis=0)
    return prices,rs,ret,rel,table,ranks


# ---------- セクターの状態診断：表示期間とは独立した固定基準 ----------
SECTOR_PHASES = {
    '上昇加速型': ('#a61b1b', '中長期の上昇に加え、相対的な勢いと買い圧力も強まっています。'),
    '上昇継続型': ('#b45309', '中長期の上昇条件を維持し、株価と相対強度も良好です。'),
    '初期回復型': ('#2563eb', '中長期の上昇条件は未完成ですが、短期の回復に複数の裏付けがあります。'),
    '一時反発型': ('#a16207', '短期反発は見られますが、中期の支持や買い圧力などの裏付けが不足しています。'),
    '上昇鈍化型': ('#7c3aed', '中長期の上昇条件は維持していますが、短期の勢い・支持・売買圧力に弱さがあります。'),
    '長期支持あり・短期急落型': ('#7c2d12', '長期の支持・相対強度は残っていますが、短期株価とRSが弱く、50日線を下回っています。'),
    '下落継続型': ('#166534', '短期株価・相対強度が弱く、長期支持の条件もそろっていません。'),
    '方向確認待ち': ('#475569', '上昇・回復・下落の条件が混在しています。'),
    '判定保留': ('#64748b', '必要なデータが不足しているため状態を決められません。'),
}


def sector_phase_rule(v):
    required=('close','ma20','ma50','ma200','wclose','wma','w1','w4','above4','ret5','ret20','rs20','gap','delta','longrs','cmf','cmf_delta')
    if any(not np.isfinite(v.get(k,np.nan)) for k in required):
        return '判定保留','日足・確定週足・RS・CMFのいずれかが不足。','不足データを再取得し、比較最終日を確認。'
    checks=weekly_phase_checks(v)
    up=all(ok for _,ok,_ in checks)
    weekly_missing='／'.join(f'{name}（{value}）' for name,ok,value in checks if not ok)
    weekly_reason='上昇条件未成立：'+weekly_missing
    short=(v['close']>=v['ma20'] and v['ret20']>0 and v['rs20']>0 and v['gap']>=0)
    weak=[]
    if v['close']<v['ma20']: weak.append('20日線割れ')
    if v['ret20']<=0: weak.append('20日株価が上昇していない')
    if v['rs20']<=0 or v['gap']<0: weak.append('短期RSが弱い')
    if v['delta']<=-1: weak.append('RS勢いが1ポイント以上低下')
    if v['cmf']<-.05: weak.append('売り圧力優勢')
    if v['longrs']<=0: weak.append('長期RSが平均以下')
    if up:
        if weak:
            return '上昇鈍化型','週足の上昇条件は維持／'+'、'.join(weak),'20日線以上、20日株価・RSプラス、RS平均以上、勢い変化−1pt超、長期RSプラス、CMF−0.05以上を確認。'
        if v['delta']>=1 and v['cmf']>.05 and v['cmf_delta']>0 and v['ret5']>0:
            return '上昇加速型','週足上昇・短期上昇・長期RSプラス／RS勢い改善1pt以上・CMF買い優勢かつ改善','上昇条件の維持、押し目・反発・損失計画を別画面で確認。'
        return '上昇継続型','週足上昇・短期上昇・長期RSプラス／重大な短期悪化なし','加速の目安：RS勢い+1pt以上、CMF+0.05超かつ5日前より改善、5日株価プラス。'
    if short:
        missing=[]
        if v['close']<v['ma50']: missing.append('50日線未回復')
        if v['ret5']<=0: missing.append('5日株価が上昇していない')
        if v['cmf']<-.05: missing.append('売り圧力優勢')
        if v['delta']<=-1: missing.append('RS勢いが1pt以上低下')
        if not missing:
            return '初期回復型','短期上昇・RSプラス・50日線以上・売り圧力警戒なし／'+weekly_reason,'直近4確定週が30週線超、30週線4週前比プラス・前週比−0.1%以上、長期RSプラスを確認。'
        return '一時反発型','短期上昇・RSプラス／'+'、'.join(missing)+'／'+weekly_reason,'50日線以上・5日株価プラス・CMF−0.05以上・RS勢い−1pt超を確認。次に未成立の週足条件を確認。'
    if v['close']<v['ma50'] and v['ret20']<0 and v['rs20']<0:
        if v['wclose']>v['wma'] and v['w4']>0 and v['w1']>=-.1 and v['longrs']>0:
            return '長期支持あり・短期急落型','確定週終値が30週線超・30週線4週前比プラス・長期RSプラス／50日線割れ・20日株価とRSがマイナス','まず20日線・50日線の回復、20日株価とRSプラス、CMF−0.05以上を確認。'
        return '下落継続型',weekly_reason+'／50日線割れ・20日株価とRSがマイナス','20日線回復・20日株価とRSプラス・RS平均以上をまず確認。'
    return '方向確認待ち',weekly_reason+'／短期上昇・相対強度・中期支持の条件が混在','20日線以上・20日株価とRSプラス・RS平均以上、続いて50日線回復を確認。'


def sector_phase_metrics(f, prices, rs, ret, rel, t):
    # Align to SPY sessions; missing final or intermediate observations are never filled.
    p=prices[t]; ratio=rs[t]; dates=p.index
    cm=sector_cmf(f.reindex(dates)) if f is not None else pd.Series(np.nan,index=dates)
    # A missing ETF session invalidates its week. Keep the incomplete weekly row as NaN.
    wp=p.resample('W-FRI').last().where(p.resample('W-FRI').count()==p.resample('W-FRI').size())
    wr=ratio.resample('W-FRI').last().where(ratio.resample('W-FRI').count()==ratio.resample('W-FRI').size())
    wp=wp.loc[:dates[-1]]; wr=wr.loc[:dates[-1]]
    if dates[0].weekday()!=0: wp=wp.iloc[1:]; wr=wr.iloc[1:]
    wm=wp.rolling(30,min_periods=30).mean()
    longrs=(wr/wr.rolling(52,min_periods=52).mean()-1)*100
    def last(s,offset=0): return float(s.iloc[-1-offset]) if len(s)>offset else np.nan
    def pct(a,b): return (a/b-1)*100 if np.isfinite(a) and np.isfinite(b) and b>0 else np.nan
    avg=ratio.rolling(20,min_periods=20).mean()
    delta=(rel[20][t]-rel[20][t].shift(5)).where(ratio.rolling(26,min_periods=26).count()==26)
    above4=float((wp.iloc[-4:]>wm.iloc[-4:]).all()) if len(wm)>=4 and wm.iloc[-4:].notna().all() and wp.iloc[-4:].notna().all() else np.nan
    return dict(close=last(p),ma20=last(p.rolling(20).mean()),ma50=last(p.rolling(50).mean()),ma200=last(p.rolling(200).mean()),
                wclose=last(wp),wma=last(wm),w1=pct(last(wm),last(wm,1)),w4=pct(last(wm),last(wm,4)),above4=above4,
                ret5=last(ret[5][t]),ret20=last(ret[20][t]),rs20=last(rel[20][t]),gap=pct(last(ratio),last(avg)),delta=last(delta),
                longrs=last(longrs),longrs_delta4=(last(longrs)-last(longrs,4)) if len(longrs)>=5 and longrs.iloc[-5:].notna().all() else np.nan,longrs_base4=last(longrs,4),longrs_week4=str(longrs.index[-5].date()) if len(longrs)>=5 else "なし",cmf=last(cm),cmf_delta=last(cm)-last(cm,5),week=str(wp.index[-1].date()) if len(wp) else 'なし')


def sector_phase_display(table, metrics):
    from html import escape
    st.subheader('② セクターの現在地｜上昇・回復・悪化')
    st.caption('状態診断は常に5日・20日・確定週足を使います。ランキングの比較期間を変えても状態は変わりません。')
    ordered=[]
    for label,(color,desc) in SECTOR_PHASES.items():
        group=table[table['局面']==label]
        ordered.extend(group.index)
        names='、'.join(f'{t}（{row["業種"]}）' for t,row in group.iterrows()) or '該当なし'
        st.markdown(f'<div style="background:#fff;color:#111;border:1px solid #e5e7eb;border-left:6px solid {color};border-radius:8px;padding:10px;margin:6px 0"><strong style="color:{color}">{escape(label)}｜{len(group)}業種</strong><div style="font-size:14px;margin:4px 0">{escape(names)}</div><div style="font-size:12px;color:#475569">{escape(desc)}</div></div>',unsafe_allow_html=True)
    st.caption('一時反発型は、将来また下落すると断定する意味ではありません。状態は独自の条件分類で、購入推奨・底打ち認定ではありません。')
    st.write('**気になるセクターの理由と次の確認条件**')
    selected=st.selectbox('詳細を確認するセクター',ordered,format_func=lambda t:f'{t}｜{SECTORS[t]}｜{table.loc[t,"局面"]}',key='sector_phase_detail')
    v=metrics[selected]; r=table.loc[selected]
    st.write('**'+r['局面']+'：** '+r['局面理由'])
    st.info('次に確認すること：'+r['次の条件'])
    def fmt(k,style): return format(v[k],style) if np.isfinite(v[k]) else '不足'
    st.caption(f'確定週 {v["week"]} ／ 金曜ラベルが実データ最終日以前の週のみ。金曜休場の場合は保守的に次の取引日以降に反映。')
    for title, pairs in [('株価と支持線（ドル）',[('終値','close','.2f'),('20日線','ma20','.2f'),('50日線','ma50','.2f'),('200日線（参考）','ma200','.2f'),('確定週終値','wclose','.2f'),('30週線','wma','.2f')]),('上昇・相対強度・売買圧力',[('30週線 前週比（%）','w1','+.2f'),('30週線 4週前比（%）','w4','+.2f'),('5日株価（%）','ret5','+.2f'),('20日株価（%）','ret20','+.2f'),('20日RS変化（%）','rs20','+.2f'),('RS20日平均乖離（%）','gap','+.2f'),('RS勢い変化（pt）','delta','+.2f'),('長期RS（52週平均比 %）','longrs','+.2f'),('CMF20','cmf','+.3f'),('CMF 5日前との差','cmf_delta','+.3f')])]:
        st.markdown('**'+title+'**')
        st.dataframe(pd.DataFrame([(label,fmt(k,style)) for label,k,style in pairs],columns=['指標','現在値']),hide_index=True,use_container_width=True)
    st.write('直近4確定週の終値が30週線超：'+('成立' if v['above4']==1 else '未成立' if v['above4']==0 else '不足'))
    if all(np.isfinite(v[k]) for k in ('above4','w4','w1','close','ma50')):
        st.dataframe(pd.DataFrame([(n,val,'成立' if ok else '未成立') for n,ok,val in weekly_phase_checks(v)],columns=['上昇継続の条件','現在値','判定']),hide_index=True,use_container_width=True)
    st.write(f'20日RSの勢い：{rs_momentum_label(v["delta"])} ／ CMF：{cmf_label(v["cmf"])}')
    with st.expander('判定ルール（初心者向け）'):
        st.write('週足上昇：直近4週終値が各週30週線超、30週線4週前比プラス、前週比−0.1%以上、日足終値が50日線以上。短期上昇：終値が20日線以上、20日株価・RSプラス、RSが20日平均以上。')
        st.write('上昇鈍化を先に判定し、悪化がなければ加速または継続。週足上昇未成立でも短期上昇があれば、50日線・5日株価・CMF・RS勢いで初期回復か一時反発に分類します。その他は長期支持あり・短期急落、下落継続、方向確認待ちに区別します。')
        st.write('RS勢いは20日RS変化率の5営業日前との差。±1pt、CMF±0.05、週線−0.1%は独自の参考基準です。200日線は参考表示のみ。')


def sector_svg(fig, height):
    # Responsive, white-background static SVG; no added chart dependencies.
    embed_html('<html><body style="margin:0;background:white;font-family:Arial,sans-serif">'+fig+'</body></html>',height=height,scrolling=False)


def sector_bars(table, market_return, period):
    from html import escape
    ordered=table.index.tolist(); height=65+len(ordered)*38
    valid=table[['株価変化','RS変化']].to_numpy(dtype=float)
    finite=np.abs(valid[np.isfinite(valid)])
    bound=max(1.,float(finite.max()) if finite.size else 1.)
    # labels are in a separate column; bars centred at x=225, +/-100 pixels.
    parts=[f'<svg viewBox="0 0 360 {height}" width="100%" height="{height}" xmlns="http://www.w3.org/2000/svg" style="max-width:650px;display:block;margin:auto;color:#111">',
           '<rect x="5" y="5" width="9" height="9" fill="#64748b"/><text x="18" y="14" font-size="10">株価騰落率</text><rect x="102" y="5" width="9" height="9" fill="#dc2626"/><text x="115" y="14" font-size="10">RSプラス</text><rect x="194" y="5" width="9" height="9" fill="#168568"/><text x="207" y="14" font-size="10">RSマイナス</text>',
           f'<text x="5" y="31" font-size="10">SPY {market_return:+.2f}% ／ {period}営業日</text>' if np.isfinite(market_return) else '<text x="5" y="31" font-size="10">SPY比較データ不足</text>',
           f'<line x1="225" y1="40" x2="225" y2="{height-15}" stroke="#9ca3af" stroke-dasharray="3 3"/>']
    for i,t in enumerate(ordered):
        row=table.loc[t]; y=45+i*38
        parts.append(f'<text x="5" y="{y+10}" font-size="12" font-weight="bold">{t}</text><text x="5" y="{y+23}" font-size="10">{escape(row["業種"])}</text>')
        for j,col in enumerate(('株価変化','RS変化')):
            v=row[col]; yy=y+j*14
            if not np.isfinite(v):
                parts.append(f'<text x="225" y="{yy+10}" font-size="10" fill="#666">不足</text>'); continue
            w=abs(v)/bound*78; x=225 if v>=0 else 225-w
            color='#64748b' if j==0 else '#dc2626' if v>0 else '#168568' if v<0 else '#999'
            parts.append(f'<rect x="{x:.2f}" y="{yy}" width="{max(w,0.5):.2f}" height="10" rx="2" fill="{color}"/><text x="{309 if v>=0 else 141}" y="{yy+9}" font-size="10" text-anchor="{"start" if v>=0 else "end"}" fill="#111">{v:+.2f}%</text>')
    parts.append('</svg>'); sector_svg(''.join(parts),height+4)


def sector_recovery_bars(table):
    from html import escape
    vals=table['RS勢い変化'].dropna().sort_values(ascending=False)
    if vals.empty: return
    bound=max(3.,float(vals.abs().max())); scale=100/bound
    h=36+len(vals)*27
    parts=[f'<svg viewBox="0 0 350 {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg" style="max-width:650px;display:block;margin:auto">',
           f'<rect x="{180-scale:.2f}" y="15" width="{2*scale:.2f}" height="{h-27}" fill="#e5e7eb"/>',
           f'<line x1="180" x2="180" y1="12" y2="{h-12}" stroke="#777" stroke-dasharray="3 3"/>']
    for i,(t,v) in enumerate(vals.items()):
        y=18+i*27; color='#dc2626' if v>=1 else '#168568' if v<=-1 else '#64748b'
        x=180+min(0,v)*scale; w=max(.5,abs(v)*scale)
        parts.append(f'<text x="5" y="{y+12}" font-size="12" fill="#111">{escape(t)}</text><rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="15" rx="2" fill="{color}"/><text x="{290 if v>=0 else 70}" y="{y+12}" text-anchor="{"start" if v>=0 else "end"}" font-size="11" fill="#111">{v:+.2f}pt</text>')
    parts.append('</svg>'); sector_svg(''.join(parts),h+4)


def sector_heatmap(ranks, table):
    from html import escape
    ranks=ranks.tail(30)
    if ranks.empty: return
    palette=['#991b1b','#b91c1c','#dc2626','#ef4444','#fca5a5','#e5e7eb','#a7d8c5','#69b99e','#329b80','#168568','#12634e']
    # horizontal rows, dates run left to right; each tile is a rank, not flow.
    x0=60; w=9; height=30+len(table)*22+25
    parts=[f'<svg viewBox="0 0 340 {height}" width="100%" height="{height}" xmlns="http://www.w3.org/2000/svg" style="display:block;margin:auto;max-width:680px">']
    for i,t in enumerate(table.index):
        y=20+i*22
        parts.append(f'<text x="3" y="{y+13}" font-size="11" fill="#111">{t}</text>')
        for j,(date,v) in enumerate(ranks[t].items()):
            color=palette[int(v)-1] if pd.notna(v) else '#f3f4f6'
            title=f'{date.date()} {t} '+(f'{int(v)}位' if pd.notna(v) else '全11業種の比較不可')
            parts.append(f'<rect x="{x0+j*w}" y="{y}" width="8" height="17" rx="1" fill="{color}"><title>{escape(title)}</title></rect>')
    for j in sorted(set([0,len(ranks)//2,len(ranks)-1])):
        parts.append(f'<text x="{x0+j*w}" y="{height-7}" font-size="9" text-anchor="{"end" if j==len(ranks)-1 else "start"}" fill="#111">{ranks.index[j].strftime("%m/%d")}</text>')
    parts.append('</svg>'); sector_svg(''.join(parts),height+3)


MACRO_ITEMS={
    'QQQ':('NASDAQ100 ETF','etf'), 'DIA':('ダウ30 ETF','etf'), 'IWM':('小型株 ETF','etf'),
    'RSP':('S&P500均等加重 ETF','etf'), '^VIX':('VIX指数','vix'), '^TNX':('米国10年金利','yield'),
    'ES=F':('S&P500先物','future'), 'NQ=F':('NASDAQ100先物','future'),
    'JPY=X':('ドル円','fx'), 'GC=F':('金先物','future'), 'CL=F':('原油先物','future')}


@st.cache_data(ttl=900, show_spinner=False)
def macro_download(day, snapshot_key=None):
    import yfinance as yf
    tickers=list(MACRO_ITEMS)
    args=dict(start=day-timedelta(days=120),end=day+timedelta(days=1),interval='1d',auto_adjust=True,progress=False,timeout=15)
    data={}
    try: batch=yf.download(tickers,**args,threads=True,group_by='ticker')
    except Exception: batch=None
    for t in tickers:
        try:
            if batch is None or not isinstance(batch.columns,pd.MultiIndex) or not any(t in batch.columns.get_level_values(i) for i in range(batch.columns.nlevels)): raise ValueError('missing')
            data[t]=clean_quotes(batch,t)
        except Exception:
            try: data[t]=clean_quotes(yf.download(t,**args,threads=False),t)
            except Exception: pass
    return data, pd.Timestamp(datetime.now(timezone.utc))


def macro_cutoff(day, kind, now, mode):
    """Daily date labels are not timestamps. Do not treat non-stock bars as equity-close quotes."""
    day=pd.Timestamp(day).date()
    local=now.tz_convert('America/New_York')
    today=local.date(); prior=today-timedelta(days=1)
    if kind=='etf': return min(day,confirmed_through(now,'SPY'))
    if mode=='close': return min(day-timedelta(days=1),prior)
    # Allow today's VIX daily bar only well after the regular session; still not a live quote.
    if kind=='vix' and local.hour>=17: return min(day,today)
    # Futures, FX and yields: prior NY calendar day only, due to differing close/label conventions.
    return min(day,prior)


def macro_rows(data, day, prices, now, mode='end'):
    rows=[]; day=pd.Timestamp(day)
    for t,(name,kind) in MACRO_ITEMS.items():
        cutoff=pd.Timestamp(macro_cutoff(day,kind,now,mode))
        f=data.get(t); q=f.Close.loc[:cutoff].dropna() if f is not None else pd.Series(dtype=float)
        if kind=='etf' and prices is not None: q=q.reindex(prices.index[prices.index<=cutoff])
        valid=len(q)>0 and pd.notna(q.iloc[-1])
        last=q.last_valid_index() if len(q) else None
        lag=(cutoff-last).days if last is not None else None
        stale=not valid or lag is None or lag>4 or (kind=='etf' and prices is not None and last!=day)
        value=float(q.iloc[-1]) if valid else np.nan
        def change(n):
            if stale or len(q)<=n or not q.iloc[-n-1:].notna().all(): return np.nan
            old=float(q.iloc[-n-1]); return value-old if kind in ('yield','vix') else (value/old-1)*100 if old>0 else np.nan
        status=('不足・古いデータ' if stale else '同日' if last==day else '前日以前（別日）')
        rows.append(dict(t=t,name=name,kind=kind,value=value,d1=change(1),d5=change(5),d20=change(20),date=str(last.date()) if last is not None else 'なし',stale=stale,status=status,cutoff=str(cutoff.date()),source='Yahoo Finance / yfinance',
                         bases={n:str(q.index[-n-1].date()) if len(q)>n and np.isfinite(change(n)) else '不足' for n in (1,5,20)},
                         price_kind=macro_price_kind(kind)))
    return rows


def macro_price_kind(kind):
    return {'etf':'配当調整済み日足終値','vix':'指数の日足Close','yield':'Yahoo ^TNX 利回り指標（％）','future':'連続先物の日足Close（限月・清算値かは未確認）','fx':'為替の日足Close（確定時刻未確認）'}.get(kind,'日足終値')


def macro_table(rows):
    def fmt(x): return f'{x:+.2f}' if np.isfinite(x) else '不足'
    view=[]; lines=[]
    for r in rows:
        unit='ポイント' if r['kind']=='vix' else '％ポイント' if r['kind']=='yield' else '%'
        val=f'{r["value"]:.2f}'+('%' if r['kind']=='yield' else '') if np.isfinite(r['value']) else '不足'
        view.append([r['name']+' ('+r['t']+')',val,fmt(r['d1']),fmt(r['d5']),fmt(r['d20']),unit,r['date'],r['cutoff'],r['status'],r.get('source','Yahoo Finance / yfinance'),r.get('price_kind',''),*(r.get('bases',{}).get(n,'不足') for n in (1,5,20))])
        lines.append(f'{r["name"]} {r["t"]}：{val}／1・5・20本変化 {fmt(r["d1"])}/{fmt(r["d5"])}/{fmt(r["d20"])} {unit}／データ日 {r["date"]}／上限 {r["cutoff"]}／{r["status"]}／比較元日 1・5・20本 {r.get("bases",{})}／{r.get("source","Yahoo Finance")}／{r.get("price_kind","")}')
    st.dataframe(pd.DataFrame(view,columns=['指標','値','1本変化','5本変化','20本変化','変化単位','データ日','使用上限日','状態','取得元','価格の種類','1本前の日付','5本前の日付','20本前の日付']),hide_index=True,use_container_width=True)
    return lines


def macro_display(day, prices, ret, now):
    st.subheader('市場環境｜日付を分けて確認')
    st.caption('Yahoo Financeの日足。リアルタイムではありません。日末参考値は株式引け後に確定した値を含むため、引け時点の売買検証には使えません。')
    with st.spinner('市場環境データを取得しています…'):
        data,fetched=macro_download(day, tuple(macro_cutoff(day,k,now,'end') for k in ('etf','vix','future')))
    rows=macro_rows(data,day,prices,now,'end')
    strict=macro_rows(data,day,prices,now,'close')
    st.markdown('**A：分析日の日末参考（総合診断に使用）**')
    st.caption(f'分析対象 {day} ／ 取得処理時刻（日本時間）{fetched.tz_convert("Asia/Tokyo"):%Y-%m-%d %H:%M} ／ キャッシュ最大15分。取得処理時刻は相場の配信時刻ではありません。')
    lines=macro_table(rows)
    with st.expander('B：株式引け時点を想定した保守的な参考値'):
        st.caption('株式以外は前日以前のみ。実際の引け時刻のスナップショットではなく、将来情報を避けるための近似です。')
        strict_lines=macro_table(strict)
    with st.expander('C：現在取得できる最新の日足（過去の診断には使用しない）'):
        st.caption('選択した分析日とは独立した参考情報。過去の診断や相談文の判定には反映しません。')
        if st.checkbox('現在の最新日足を表示する',value=False,key='macro_latest'):
            latest_day=now.tz_convert('America/New_York').date()
            with st.spinner('最新の参考日足を取得しています…'):
                latest_data,latest_fetched=macro_download(latest_day, tuple(macro_cutoff(latest_day,k,now,'end') for k in ('etf','vix','future')))
            latest=macro_rows(latest_data,latest_day,None,now,'end')
            st.caption(f'取得処理時刻（日本時間）{latest_fetched.tz_convert("Asia/Tokyo"):%Y-%m-%d %H:%M}。各指標のデータ日を確認してください。')
            macro_table(latest)
    st.caption('A/C：過去の日付は同日の日足を許可。米国当日についてはETFは株式引け後、VIXは17時以降、先物・為替・金利は米国暦の前日まで。B：非株式は分析日の前日以前。日付は確定時刻ではありません。先物の限月・清算値かどうかは取得できず、限月切替の影響あり。欠損・遅延あり。')
    verified,extra=official_macro_display(data,rows,day,prices,now)
    return verified, ['【市場環境A：分析日の日末参考】',*lines,'【市場環境B：株式引け時点を想定した保守的な参考】',*strict_lines,*extra,'日末参考には株式引け後に確定した値を含む場合あり。最新別表示は診断対象外。']


def market_diagnosis(prices, ret, metrics, table, rows):
    """Pure function. Always 5/20 SPY sessions, independent of ranking selector."""
    day=str(prices.index[-1].date()); q=prices.SPY
    a=float(ret[5].SPY.iloc[-1]); b=float(ret[20].SPY.iloc[-1]); close=float(q.iloc[-1]); ma50=float(q.rolling(50).mean().iloc[-1]); ma200=float(q.rolling(200).mean().iloc[-1])
    fmt=lambda x: f'{x:+.2f}%' if np.isfinite(x) else '不足'
    px=lambda x: f'{x:.2f}' if np.isfinite(x) else '不足'
    vals={r['t']:r for r in rows}
    def val(t,k):
        r=vals.get(t,{})
        return r.get(k,np.nan) if not r.get('stale',True) else np.nan
    vix=val('^VIX','value') if vals.get('^VIX',{}).get('date')==day else np.nan
    good=[t for t,v in metrics.items() if table.loc[t,'局面']!='判定保留' and all(np.isfinite(v[k]) for k in ('ret20','rs20','cmf','delta'))]
    up=[t for t in good if metrics[t]['ret20']>0]; strong=[t for t in good if metrics[t]['rs20']>0]; both=[t for t in up if t in strong and metrics[t]['cmf']>.05]
    if not all(np.isfinite(x) for x in (a,b,close,ma50,ma200)):
        state='市場判定保留：SPYの履歴不足'
    elif b<0 and a>0: state='市場下落後の短期反発・回復確認待ち'
    elif b<0: state='市場下落・警戒継続'
    elif a>0 and b>0 and close>=ma50 and close>=ma200: state='市場上昇維持候補'
    else: state='市場の方向確認待ち'
    vol='同日VIX不足・判定保留' if not np.isfinite(vix) else ('強い変動警戒' if vix>=30 else '変動に注意' if vix>=20 else '比較的低い変動予想')+f'（{vix:.2f}）'
    rsp=val('RSP','d20'); gap=((1+rsp/100)/(1+b/100)-1)*100 if np.isfinite(rsp) and np.isfinite(b) and b>-100 and vals.get('RSP',{}).get('date')==day else np.nan
    market=[f'SPY：5日 {fmt(a)}／20日 {fmt(b)}／終値 {px(close)}ドル／50日線 {px(ma50)}・200日線 {px(ma200)}ドル',f'VIX：{vol}（{vals.get("^VIX",{}).get("source","取得なし")}）。変動の予想であり方向の予測ではありません。',f'20日比較：株価上昇 {len(up)}/{len(good)}、市場より強い {len(strong)}/{len(good)}、株価・RS・買い圧力一致 {len(both)}/{len(good)}（全11のうち診断可能 {len(good)}）',f'RSP対SPY 20日RS：{fmt(gap)}。'+('均等加重が相対優位。' if gap>0 else '均等加重の相対優位なし。' if np.isfinite(gap) else '比較保留。')]
    etfs=[t for t in ('QQQ','DIA','IWM','RSP') if vals.get(t,{}).get('date')==day and np.isfinite(val(t,'d5'))]
    if etfs: market.append(f'主要4ETFの5日上昇：{sum(val(t,"d5")>0 for t in etfs)}/{len(etfs)}（比較可能 {len(etfs)}/4）。短期反発の広がりの参考。')
    else: market.append('主要4ETFの5日上昇：判定保留')
    for t,desc in [('QQQ','成長株'),('IWM','小型株'),('DIA','ダウ'),('ES=F','S&P500先物'),('NQ=F','NASDAQ100先物'),('GC=F','金先物'),('CL=F','原油先物'),('JPY=X','ドル円')]:
        r=vals.get(t,{})
        if np.isfinite(val(t,'d20')): market.append(f'{desc}：5本 {fmt(val(t,"d5"))}／20本 {fmt(val(t,"d20"))}／データ日 {r["date"]}（参考）')
    y=val('^TNX','d5')
    if np.isfinite(y):
        yr=vals['^TNX']; one=val('^TNX','d1'); twenty=val('^TNX','d20')
        direction=lambda x: '上昇' if x>0 else '低下' if x<0 else '横ばい' if np.isfinite(x) else '不足'
        fmtpt=lambda x:f'{x:+.2f}' if np.isfinite(x) else '不足'
        market.append(f'10年金利：{yr["value"]:.2f}%（{yr["date"]}・{yr.get("source","Yahoo Finance")}）／1本 {fmtpt(one)}・5本 {fmtpt(y)}・20本 {fmtpt(twenty)}％ポイント。直近は{direction(one)}、5本では{direction(y)}、20本では{direction(twenty)}。金利低下は不動産・公益の支え、上昇は負担となる場合があります。因果は断定できません。')
    else: market.append('10年金利：判定保留')
    market_next=[f'SPY：5日・20日騰落率がともにプラス、50日線 {px(ma50)}・200日線 {px(ma200)}ドル以上を回復・維持するか（線は日々変化）。', 'VIX：同日の値を確認。20未満への低下は変動警戒緩和の参考（底打ちを保証しない）。','市場の広がり：上昇セクター数・RSP対SPY・小型株の改善を継続確認。']
    groups=[('上昇を維持している候補',('上昇加速型','上昇継続型')),('回復を観察する候補',('初期回復型',)),('反発の裏付けを待つ候補',('一時反発型',)),('上昇の鈍化・方向確認',('上昇鈍化型','方向確認待ち')),('下落への警戒',('長期支持あり・短期急落型','下落継続型')),('データ不足',('判定保留',))]
    cards=[]
    for title,phases in groups:
        selected=[t for t in metrics if table.loc[t,'局面'] in phases]
        selected.sort(key=lambda t: metrics[t]['rs20'] if np.isfinite(metrics[t]['rs20']) else -np.inf,reverse=True)
        entries=[]
        for t in selected:
            v=metrics[t]; row=table.loc[t]; phase=row['局面']; missing=[]
            if phase=='判定保留': missing=['データを再取得']
            else:
                for k,n in [('ma20','20日線'),('ma50','50日線')]:
                    if v['close']<v[k]: missing.append(f'{n} {v[k]:.2f}ドル以上（あと{v[k]-v["close"]:.2f}ドル、現在値比{(v[k]/v["close"]-1)*100:.2f}%）')
                if v['ret20']<=0: missing.append(f'20日株価 {fmt(v["ret20"])} → 0%超')
                if v['rs20']<=0: missing.append(f'20日RS {fmt(v["rs20"])} → 0%超')
                if v['gap']<0: missing.append(f'RS平均乖離 {fmt(v["gap"])} → 0%以上')
                if v['ret5']<=0: missing.append(f'5日株価 {fmt(v["ret5"])} → 0%超')
                if v['cmf']<-.05: missing.append(f'CMF {v["cmf"]:+.3f} → −0.05以上')
                if v['delta']<=-1: missing.append(f'RS勢い {v["delta"]:+.2f}pt → −1pt超')
                if v['above4']!=1: missing.append('直近4確定週の各終値が各週30週線を超える')
                if v['w4']<=0: missing.append(f'30週線4週前比 {fmt(v["w4"])} → 0%超')
                if v['w1']<-.1: missing.append(f'30週線前週比 {fmt(v["w1"])} → −0.1%以上')
                if v['longrs']<=0: missing.append(f'長期RS {fmt(v["longrs"])} → 0%超')
                if phase in ('上昇継続型','上昇加速型'):
                    if v['cmf']<=.05: missing.append(f'加速の参考：CMF {v["cmf"]:+.3f} → +0.05超')
                    if v['cmf_delta']<=0: missing.append(f'加速の参考：CMF5日前差 {v["cmf_delta"]:+.3f} → 0超')
                    if v['delta']<1: missing.append(f'加速の参考：RS勢い {v["delta"]:+.2f}pt → +1pt以上')
            entries.append(dict(t=t,name=SECTORS[t],phase=phase,reason=row['局面理由'],next=row['次の条件'],numbers=f'20日株価 {fmt(v["ret20"])}／RS {fmt(v["rs20"])}／CMF {v["cmf"]:+.3f}／RS勢い {v["delta"]:+.2f}pt'.replace('nan','不足'),missing=missing))
        cards.append((title,entries))
    return dict(state=state,vol=vol,market=market,market_next=market_next,cards=cards,count=len(good),day=day)


def integrated_market_display(result):
    st.subheader('⑥ 初心者向け統合診断｜今の状況・理由・次に見る条件')
    st.caption(f'{result["day"]} 時点／固定5日・20日と確定週足の参考診断。ランキングの期間を変えても診断は変わりません。')
    if result['count']<11: st.warning('局面診断が11業種そろっていません。全体の傾向は暫定です。')
    st.markdown('**市場全体：'+result['state']+'**')
    st.write('変動リスク：'+result['vol'])
    for x in result['market']: st.write(x)
    st.markdown('**市場全体で次に確認すること**')
    for x in result['market_next']: st.write('・'+x)
    lines=['【初心者向け統合診断】',result['day'],result['state'],*result['market'],*result['market_next']]
    st.markdown('**セクターごとの観察方針（購入順位ではありません）**')
    for title,entries in result['cards']:
        summary='、'.join(x['t']+' '+x['name'] for x in entries) or '該当なし'
        st.markdown('**'+title+'：** '+summary)
        lines.append(title+'：'+summary)
        for e in entries:
            with st.expander(e['t']+' '+e['name']+'｜'+e['phase'],expanded=title in ('上昇を維持している候補','回復を観察する候補')):
                st.write(e['numbers']); st.write('理由：'+e['reason']); st.write('次に確認：'+e['next'])
                if e['missing']:
                    st.write('現在不足している条件・加速の参考：')
                    for m in e['missing']: st.write('・'+m)
                else: st.write('表示中の条件を維持できるか観察。')
            lines.append(f'{e["t"]} {e["name"]}｜{e["phase"]}｜{e["numbers"]}｜理由 {e["reason"]}｜次 {e["next"]}｜具体条件 '+('／'.join(e['missing']) or '維持を観察'))
    st.info('次の急落・回復観察は参考情報です。底打ち・セリングクライマックスの確定や資金流入額の測定ではありません。購入前には売買計画画面で条件を別途確認してください。')
    return lines+['底打ち確定は行わない。購入・撤退条件には反映しない。']


# ---------- 公式データとの照合（分析日の日末参考のみ） ----------
@st.cache_data(ttl=900, show_spinner=False)
def official_macro_download(day):
    from urllib.request import Request, urlopen
    from io import BytesIO
    def fetch(url):
        with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0','Accept':'text/csv,*/*'}),timeout=7) as response:
            return pd.read_csv(BytesIO(response.read(12_000_000)))
    def series(frame,date_col,value_col):
        q=pd.Series(pd.to_numeric(frame[value_col],errors='coerce').to_numpy(),index=pd.to_datetime(frame[date_col],errors='coerce')).dropna()
        q=q.loc[q.index.notna()].sort_index(); q=q.loc[~q.index.duplicated(keep='last')]
        return q.loc[:pd.Timestamp(day)]
    out={}; errors={}
    try:
        frame=fetch('https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv')
        out['^VIX']=series(frame,'DATE','CLOSE')
    except Exception as e: errors['Cboe VIX']=str(e)
    try:
        frames=[]
        for year in sorted({day.year,(day-timedelta(days=120)).year}):
            url=f'https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{year}/all?_format=csv&type=daily_treasury_yield_curve'
            frames.append(fetch(url))
        frame=pd.concat(frames,ignore_index=True)
        out['^TNX']=series(frame,'Date','10 Yr')
        if '2 Yr' in frame: out['UST2Y']=series(frame,'Date','2 Yr')
    except Exception as e: errors['米国財務省']=str(e)
    return out,errors


def official_row(t,q,day):
    q=q.loc[:pd.Timestamp(day)].dropna().sort_index()
    if q.empty: return None
    last=q.index[-1]; value=float(q.iloc[-1]); stale=last.date()!=day
    kind='vix' if t=='^VIX' else 'yield'
    source='Cboe公式' if kind=='vix' else '米国財務省公式'
    name={'^VIX':'VIX指数','^TNX':'米国10年金利（パー利回り）','UST2Y':'米国2年金利（パー利回り）'}[t]
    changes={n:float(value-q.iloc[-n-1]) if len(q)>n else np.nan for n in (1,5,20)}
    return dict(t=t,name=name,kind=kind,value=value,d1=changes[1],d5=changes[5],d20=changes[20],date=str(last.date()),stale=stale,status='同日' if not stale else '別日・診断対象外',cutoff=str(day),source=source,price_kind='公式日次終値' if kind=='vix' else '公式日次パー利回り（％）',bases={n:str(q.index[-n-1].date()) if len(q)>n else '不足' for n in (1,5,20)})


def vix_session_comparison(q,dates):
    # Exact SPY dates; do not use a holiday observation as the previous equity session.
    dates=pd.DatetimeIndex(dates); q=q.reindex(dates)
    if len(q)<2 or not q.iloc[-2:].notna().all(): return '株式前営業日とのVIX比較：不足（同一日付の値が必要）'
    return f'株式前営業日とのVIX比較：{dates[-2].date()} {q.iloc[-2]:.2f} → {dates[-1].date()} {q.iloc[-1]:.2f}（{q.iloc[-1]-q.iloc[-2]:+.2f}pt）'


def official_macro_display(data,rows,day,prices,now):
    st.markdown('**D：公式データとの照合（分析日の日末）**')
    st.caption('Cboe公式VIX・米国財務省パー利回り。Yahooの^TNXとは測定方法・時刻が異なるため、差は直ちに誤りを意味しません。')
    result=[dict(r) for r in rows]; lines=['【公式データ照合・比較基準】']
    official={}; errors={}
    if st.checkbox('公式データも取得・照合する',value=True,key='macro_official'):
        with st.spinner('公式データを照合しています…'):
            official,errors=official_macro_download(day)
    else: lines.append('公式照合：オフ')
    for t in ('^VIX','^TNX','UST2Y'):
        if t not in official: continue
        kind='vix' if t=='^VIX' else 'yield'
        cap=macro_cutoff(day,kind,now,'end')
        q=official[t].loc[:pd.Timestamp(cap)]
        r=official_row(t,q,day)
        if r is None: continue
        r['cutoff']=str(cap)
        lines.extend(macro_table([r]))
        old=next((x for x in rows if x['t']==t),None)
        if old and old['date']==r['date'] and np.isfinite(old['value']):
            diff=r['value']-old['value']; text=f'{r["name"]}：同日差（公式−Yahoo）{diff:+.2f}pt。'+('差が大きい（0.05pt超）。配信値・時刻を確認。' if abs(diff)>.05 else '差は0.05pt以内。')
            st.write(text); lines.append(text)
        if not r['stale'] and np.isfinite(r['value']):
            # Prefer official same-day data, without splicing different sources for returns.
            result=[x for x in result if x['t']!=t]+[r]
    for label,err in errors.items():
        text=label+'：取得不可。公式照合未完了、Yahoo参考値を使用。'
        st.warning(text); lines.append(text)
    if not official and not errors: st.caption('公式照合は未実施。')
    vix=next((r for r in result if r['t']=='^VIX'),{})
    f=data.get('^VIX'); yahoo=f.Close if f is not None else pd.Series(dtype=float)
    q=official.get('^VIX',pd.Series(dtype=float)) if vix.get('source')=='Cboe公式' else yahoo
    q=q.loc[:pd.Timestamp(macro_cutoff(day,'vix',now,'end'))]
    text=vix_session_comparison(q,prices.index)
    st.write(text); lines.append(text)
    if len(yahoo):
        text='Yahoo参考：'+vix_session_comparison(yahoo.loc[:pd.Timestamp(macro_cutoff(day,'vix',now,'end'))],prices.index)
        st.caption(text); lines.append(text)
    for r in result:
        if r['t'] in ('^VIX','^TNX','UST2Y'):
            text=f'診断採用元 {r["name"]}：{r.get("source","Yahoo Finance")}／{r["date"]}'
            st.caption(text); lines.append(text)
            if r['t'] in ('^VIX','^TNX') and r.get('source','').startswith('Yahoo'):
                text=r['name']+'：同日公式値未採用。Yahoo参考値であり公式照合済みではありません。'
                st.caption(text); lines.append(text)
    if not any(r['t']=='UST2Y' and not r['stale'] for r in result): lines.append('米国2年金利：同日公式値不足・未使用')
    return result,lines


# ---------- 市場急落・回復観察：過去のデータだけで計算する参考ルール ----------
def market_recovery_metrics(frame,prices,ret,macro_rows_):
    idx=prices.index; q=prices.SPY; f=frame.reindex(idx)
    peak=q.rolling(60,min_periods=60).max(); dd=(q/peak-1)*100
    prev=dd.shift(1); crossing=(dd<=-8)&(prev>-8)&prev.notna()
    # Hysteresis: do not restart the observation on repeated -8% crossings.
    # Once started, keep the episode until the rolling drawdown is above -3%.
    start=None; active=False; end=None
    episode=pd.Series(False,index=idx)
    for d,x in dd.items():
        if not np.isfinite(x): continue
        was_active=active
        if active and x>-3: active=False; end=d
        if not active and bool(crossing.loc[d]): start=d; active=True; end=None
        episode.loc[d]=was_active or active
    if start is not None and start<idx[max(0,len(idx)-60)]:
        start=None; active=False; end=None
    normal=pd.Series([not us_short_session(d) for d in idx],index=idx)
    volume=f.Volume.where(f.Volume>0)
    # prior 20 normal-session volumes; no shortened days in denominator or current signal.
    normal_v=volume.loc[normal]; base=normal_v.shift(1).rolling(20,min_periods=20).mean().reindex(idx)
    vr=volume/base
    daily=q.pct_change(fill_method=None)*100
    span=f.High-f.Low; location=(f.Close-f.Low)/span.where(span>0)
    # Daily panic proxy; only test after drawdown already visible that day.
    valid=normal & vr.notna() & daily.notna() & dd.notna() & location.notna()
    shock_valid=normal & vr.notna() & daily.notna() & dd.notna()
    shock=shock_valid & (dd<=-8) & (daily<=-2) & (vr>=1.5)
    # A rebound can itself lift drawdown above -8%; keep eligibility during the episode.
    context=episode | (prev<=-8) | (dd<=-8)
    price_rebound=context & daily.notna() & (daily>=1.5)
    volume_rebound=price_rebound & normal & vr.notna() & (vr>=1.2)
    reversal=volume_rebound & location.notna() & (location>=.7)
    scope=idx[(idx>=start)&(idx<=end if end is not None else True)] if start is not None else idx[-30:]
    sh=shock.loc[scope]; rv=reversal.loc[scope]
    lastshock=sh.index[sh][-1] if sh.any() else None
    lastreversal=rv.index[rv][-1] if rv.any() else None
    rebound_days=price_rebound.loc[scope]; volume_days=volume_rebound.loc[scope]
    # Low is an observed low so far, not a confirmed trough or hindsight signal.
    low=f.Low.loc[scope].dropna(); low_day=low.idxmin() if len(low) else None
    low_value=float(low.loc[low_day]) if low_day is not None else np.nan
    rebound=(q.iloc[-1]/low_value-1)*100 if low_value>0 else np.nan
    a=float(ret[5].SPY.iloc[-1]); b=float(ret[20].SPY.iloc[-1]); close=float(q.iloc[-1]); ma50=float(q.rolling(50).mean().iloc[-1]); ma200=float(q.rolling(200).mean().iloc[-1]);
    vals={r['t']:r for r in macro_rows_}; day=str(idx[-1].date())
    v=vals.get('^VIX',{}); vix=v.get('value',np.nan) if not v.get('stale',True) and v.get('date')==day else np.nan
    vchg=v.get('d5',np.nan) if np.isfinite(vix) else np.nan
    etfs=[vals.get(t,{}) for t in ('QQQ','DIA','IWM','RSP')]; evalid=[r for r in etfs if r.get('date')==day and not r.get('stale',True) and np.isfinite(r.get('d5',np.nan))]; ecount=sum(r['d5']>0 for r in evalid)
    breadth=ret[5][list(SECTORS)].iloc[-1]; count=int(breadth.notna().sum()); ups=int((breadth>0).sum())
    checks=[('SPY 5日騰落率 > 0%',a,0,a>0 if np.isfinite(a) else None,'%'),('SPY 20日騰落率 > 0%',b,0,b>0 if np.isfinite(b) else None,'%'),('SPY 終値 ≥ 50日線',close,ma50,close>=ma50 if np.isfinite(ma50) else None,'ドル'),('SPY 終値 ≥ 200日線',close,ma200,close>=ma200 if np.isfinite(ma200) else None,'ドル'),('VIX 5本変化 < 0',vchg,0,vchg<0 if np.isfinite(vchg) else None,'pt'),('VIX < 20',vix,20,vix<20 if np.isfinite(vix) else None,''),('主要4ETF 5日上昇 ≥ 3',float(ecount),3,ecount>=3 if len(evalid)==4 else None,'/4'),('11セクター 5日上昇 ≥ 8',float(ups),8,ups>=8 if count==11 else None,'/11')]
    if not all(np.isfinite(x) for x in (a,b,ma50,ma200,dd.iloc[-1])): state='市場回復の判定保留'
    elif a>0 and b>0 and close>=ma50 and close>=ma200: state='価格面の回復条件成立（底打ち未確定）'
    elif a>0: state='短期反発・回復条件を観察'
    elif active or b<0: state='下落への警戒継続'
    else: state='方向確認待ち'
    return dict(state=state,dd=dd,start=start,active=active,low_day=low_day,low_value=low_value,rebound=rebound,lastshock=lastshock,lastreversal=lastreversal,shock=shock,reversal=reversal,valid=valid,shock_valid=shock_valid,price_rebound=price_rebound,volume_rebound=volume_rebound,rebound_days=rebound_days.index[rebound_days],volume_days=volume_days.index[volume_days],location=location,scope=scope,checks=checks,vr=vr,ecount=ecount,evalid=len(evalid),ups=ups,count=count)


# ---------- 早期回復の進み具合：既存の4条件と2日連続ルールを共用 ----------
def recovery_condition_series(prices,ret,rel,t):
    p=prices[t]; ma=p.rolling(20,min_periods=20).mean()
    a=ret[5][t]; r5=rel[5][t]; r20=rel[20][t]; delta=r20-r20.shift(5)
    known=p.rolling(26,min_periods=26).count().eq(26)&a.notna()&r5.notna()&delta.notna()&ma.notna()
    known=known & np.isfinite(a) & np.isfinite(r5) & np.isfinite(delta) & np.isfinite(p) & np.isfinite(ma)
    flags=pd.DataFrame({'5日株価':a>0,'5日RS':r5>0,'20日線':p>=ma,'RS勢い':delta>=1},index=p.index)
    count=flags.sum(axis=1).where(known)
    eligible=known & count.eq(4)
    confirmed=eligible & eligible.shift(1,fill_value=False)
    return dict(p=p,ma=ma,a=a,r5=r5,delta=delta,known=known,flags=flags,count=count,eligible=eligible,confirmed=confirmed)


def recovery_watch_metrics(prices,ret,rel):
    records=[]; history=pd.DataFrame(index=prices.index)
    for t in SECTORS:
        v=recovery_condition_series(prices,ret,rel,t)
        count=v['count']; history[t]=count
        last=count.iloc[-1]; previous=count.iloc[-2] if len(count)>1 else np.nan
        known=bool(v['known'].iloc[-1]); confirmed=bool(v['confirmed'].iloc[-1])
        run=0
        for yes in reversed(v['eligible'].tolist()):
            if not yes: break
            run+=1
        missing=[]
        if not known:
            status='判定保留'; missing=['直近26営業日の価格・RS等の欠損を確認']; priority=5
        else:
            a=float(v['a'].iloc[-1]); r=float(v['r5'].iloc[-1]); d=float(v['delta'].iloc[-1]); p=float(v['p'].iloc[-1]); ma=float(v['ma'].iloc[-1]); flags=v['flags'].iloc[-1]
            if not flags['5日株価']: missing.append(f'5日株価 {a:+.2f}% → 0%超')
            if not flags['5日RS']: missing.append(f'5日RS {r:+.2f}% → 0%超')
            if not flags['20日線']: missing.append(f'終値 {p:.2f} → 20日線 {ma:.2f}ドル以上（あと{ma-p:.2f}ドル）')
            if not flags['RS勢い']: missing.append(f'RS勢い {d:+.2f}pt → +1pt以上（あと{1-d:.2f}pt）')
            if confirmed:
                status='連続成立確認済み'; priority=0; missing=['次の営業日も4条件を維持するか確認']
            elif last==4 and pd.notna(previous):
                status='4条件成立・連続確認待ち'; priority=1; missing=['次の営業日も4条件が成立すれば連続確認']
            elif last==4:
                status='4条件成立・前日不明'; priority=2; missing=['前営業日データ不足。連続成立は未確認']
            elif last==3:
                status='あと1条件'; priority=3
            else:
                status='回復条件不足'; priority=4
        change=last-previous if pd.notna(last) and pd.notna(previous) else np.nan
        records.append(dict(ETF=t,業種=SECTORS[t],状態=status,成立数=last,前日成立数=previous,前日差=change,連続日数=run if known else np.nan,次の確認='／'.join(missing),株価5日=v['a'].iloc[-1],RS5日=v['r5'].iloc[-1],RS勢い=v['delta'].iloc[-1],終値=v['p'].iloc[-1],MA20=v['ma'].iloc[-1],_priority=priority))
    table=pd.DataFrame(records).sort_values(['_priority','成立数','ETF'],ascending=[True,False,True],na_position='last').drop(columns='_priority')
    return table,history


def recovery_watch_display(prices,ret,rel,metrics):
    from html import escape
    table,history=recovery_watch_metrics(prices,ret,rel)
    st.markdown('**回復条件がそろう直前のセクター｜毎日確認する候補**')
    st.caption('急落起点が未検出でも確認できます。現在の4条件を同じ基準で比較し、2営業日連続なら確認済み。あと1条件でもその後の上昇を保証するわけではありません。')
    lines=['【回復直前ウォッチ】分析日 '+str(prices.index[-1].date())]
    for status in ('連続成立確認済み','4条件成立・連続確認待ち','4条件成立・前日不明','あと1条件','回復条件不足','判定保留'):
        sub=table[table.状態==status]
        names='、'.join(sub.ETF+' '+sub.業種) or '該当なし'
        text=status+'：'+names
        st.write(text); lines.append(text)
    palette=['#e5e7eb','#cbd5e1','#f9d48b','#f59e0b','#dc2626']
    h=35+len(table)*44
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 {h}" width="100%" height="{h}" style="max-width:650px;display:block;margin:auto">','<text x="5" y="16" font-size="11" fill="#111">現在の成立条件数（左から4項目）</text>']
    for i,(_,r) in enumerate(table.iterrows()):
        y=24+i*44; n=r['成立数']; known=pd.notna(n)
        v=recovery_condition_series(prices,ret,rel,r.ETF)
        parts.append(f'<text x="5" y="{y+12}" font-size="12" font-weight="bold" fill="#111">{r.ETF}</text><text x="5" y="{y+26}" font-size="10" fill="#111">{escape(r.業種)}</text>')
        for j,(label,ok) in enumerate(v['flags'].iloc[-1].items()):
            color=('#dc2626' if ok else '#e5e7eb') if known else '#94a3b8'
            parts.append(f'<rect x="{103+j*38}" y="{y+1}" width="33" height="15" rx="2" fill="{color}"><title>{escape(label)}</title></rect>')
        label=f'{int(n)}/4' if known else '不足'
        parts.append(f'<text x="330" y="{y+13}" text-anchor="end" font-size="12" fill="#111">{label}</text><text x="103" y="{y+29}" font-size="10" fill="#111">{escape(r.状態)}</text>')
    parts.append('</svg>'); sector_svg(''.join(parts),h+4)
    st.caption('左から：5日株価プラス、5日RSプラス、20日線以上、RS勢い+1pt以上。赤＝成立、薄灰＝未成立、濃灰＝不足。')
    for _,r in table.iterrows():
        n=f'{int(r.成立数)}/4' if pd.notna(r.成立数) else '不足'; prev=f'{int(r.前日成立数)}/4' if pd.notna(r.前日成立数) else '不足'
        run=f'{int(r.連続日数)}営業日' if pd.notna(r.連続日数) else '不明'
        text=f'{r.ETF} {r.業種}｜{r.状態}｜現在 {n}／前営業日 {prev}／確認できた4条件連続 {run}｜次：{r.次の確認}'
        lines.append(text)
        if r.状態 in ('4条件成立・連続確認待ち','4条件成立・前日不明','あと1条件'): st.write(text)
    with st.expander('11セクターすべての不足条件・詳細'):
        for _,r in table.iterrows():
            st.write(f'**{r.ETF} {r.業種}｜{r.状態}**')
            st.write(r.次の確認)
    st.markdown('**回復条件の進み具合｜直近20営業日**')
    recent=history.tail(20); h=40+len(table)*22+18; w=13; x0=68
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 {h}" width="100%" height="{h}" style="max-width:680px;display:block;margin:auto">']
    for i,t in enumerate(table.ETF):
        y=18+i*22; parts.append(f'<text x="4" y="{y+13}" font-size="11" fill="#111">{t}</text>')
        for j,(date,n) in enumerate(recent[t].items()):
            label=str(int(n)) if pd.notna(n) else '×'; color=palette[int(n)] if pd.notna(n) else '#94a3b8'; fg='white' if pd.notna(n) and n==4 else '#111'
            x=x0+j*w; title=f'{date.date()} {t} {label}/4' if pd.notna(n) else f'{date.date()} {t} データ不足'
            parts.append(f'<rect x="{x}" y="{y}" width="12" height="17" rx="1" fill="{color}"><title>{escape(title)}</title></rect><text x="{x+6}" y="{y+12}" font-size="9" text-anchor="middle" fill="{fg}">{label}</text>')
    for j in sorted(set([0,len(recent)//2,len(recent)-1])):
        parts.append(f'<text x="{x0+j*w}" y="{h-14}" font-size="9" text-anchor="{"end" if j==len(recent)-1 else "start"}" fill="#111">{recent.index[j].strftime("%m/%d")}</text>')
    parts.append('</svg>'); sector_svg(''.join(parts),h+4)
    st.caption('数字は成立条件数（0〜4）。×は不足。4が2営業日連続で確認済みになります。色・条件数は上昇確率ではありません。')
    lines.extend(recovery_evidence_display(table,metrics))
    lines.extend(recovery_direction_display(table,metrics))
    return lines


# ---------- 回復の裏付け：短期4条件とは独立した参考評価 ----------
def recovery_evidence_metrics(watch, metrics):
    """Keep short-term count, change, weekly relative strength and CMF separate."""
    records=[]
    for _,r in watch.iterrows():
        v=metrics.get(r.ETF,{})
        longrs=v.get('longrs',np.nan); cmf=v.get('cmf',np.nan)
        change=r.前日差; n=r.成立数
        direction=('不明' if not np.isfinite(change) else '改善' if change>0 else '悪化' if change<0 else '条件数横ばい')
        long_ok=np.isfinite(longrs); cmf_ok=np.isfinite(cmf)
        if not (long_ok and cmf_ok):
            support='裏付け判定保留'; support_count=np.nan
        else:
            support_count=int(longrs>0)+int(cmf>.05)
            if longrs>0 and cmf>.05: support='長期RS・買い圧力とも良好'
            elif longrs>0 and cmf<-.05: support='長期RS良好・売り圧力警戒'
            elif longrs>0: support='長期RS良好・CMF中立'
            elif cmf>.05: support='買い圧力良好・長期RS未回復'
            elif cmf<-.05: support='長期RS未回復・売り圧力警戒'
            else: support='長期RS未回復・CMF中立'
        if not np.isfinite(n):
            comment='短期条件のデータ不足。再取得して確認。'
        elif n==4:
            comment=('短期4条件を連続確認。維持を観察。' if r.状態=='連続成立確認済み' else
                     '当日の4条件は成立。前営業日データ不足。' if r.状態=='4条件成立・前日不明' else
                     '当日の4条件は成立。次の営業日も維持するか確認。')
        elif n==3:
            comment='あと1条件。ただし成立数は前営業日より減少。' if direction=='悪化' else 'あと1条件。未成立の項目を確認。'
        else:
            comment='短期条件の裏付けはまだ少ない。'
        if np.isfinite(n):
            if not long_ok or not cmf_ok: comment+=' 長期RS・CMFの不足を確認。'
            else:
                if longrs<=0: comment+=' 長期RSが0%を超えるか確認。'
                if cmf<-.05: comment+=' 売り圧力が残るためCMFが−0.05以上に改善するか確認。'
                elif cmf<=.05: comment+=' CMFが+0.05を超えるか観察。'
                else: comment+=' CMFの買い圧力維持を観察。'
        records.append(dict(ETF=r.ETF,業種=r.業種,短期状態=r.状態,成立数=n,前日成立数=r.前日成立数,前日差=change,改善方向=direction,長期RS=longrs,CMF=cmf,CMF判定=cmf_label(cmf),裏付け数=support_count,裏付け=support,確定週=v.get('week','なし'),RS勢い=r.RS勢い,コメント=comment,次の確認=r.次の確認))
    # Display order only: more short-term conditions, then change in count, then RS momentum.
    # No combined investment score; missing values remain missing.
    return pd.DataFrame(records).sort_values(['成立数','前日差','RS勢い','ETF'],ascending=[False,False,False,True],na_position='last')


def recovery_evidence_matrix(table):
    from html import escape
    h=43+len(table)*42
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 {h}" width="100%" height="{h}" style="max-width:680px;display:block;margin:auto;color:#111">']
    for x,label in [(7,'セクター'),(108,'短期条件'),(180,'前日差'),(251,'長期RS'),(325,'CMF')]:
        parts.append(f'<text x="{x}" y="15" font-size="11" text-anchor="{"start" if x==7 else "middle"}">{label}</text>')
    for i,(_,r) in enumerate(table.iterrows()):
        y=27+i*42
        n,d,l,c=r.成立数,r.前日差,r.長期RS,r.CMF
        parts.append(f'<rect x="2" y="{y-4}" width="356" height="39" rx="3" fill="{"#f8fafc" if i%2==0 else "#fff"}"/><text x="7" y="{y+11}" font-size="12" font-weight="bold">{escape(r.ETF)}</text><text x="7" y="{y+26}" font-size="10">{escape(r.業種)}</text>')
        for j in range(4):
            color='#94a3b8' if not np.isfinite(n) else '#dc2626' if j<n else '#e5e7eb'
            parts.append(f'<rect x="{80+j*14}" y="{y+1}" width="12" height="11" rx="2" fill="{color}"/>')
        label=f'{int(n)}/4' if np.isfinite(n) else '不足'
        parts.append(f'<text x="107" y="{y+26}" text-anchor="middle" font-size="11">{label}</text>')
        vals=[(180,d,f'{d:+.0f}' if np.isfinite(d) else '不足',d>0,d<0), (251,l,f'{l:+.2f}%' if np.isfinite(l) else '不足',l>0,l<0),(325,c,f'{c:+.3f}' if np.isfinite(c) else '不足',c>.05,c<-.05)]
        for x,value,label,pos,neg in vals:
            bg,fg=('#fee2e2','#991b1b') if pos else ('#d1fae5','#166534') if neg else ('#e5e7eb','#475569')
            if not np.isfinite(value): bg,fg='#e5e7eb','#475569'
            parts.append(f'<rect x="{x-32}" y="{y+1}" width="64" height="25" rx="4" fill="{bg}"/><text x="{x}" y="{y+17}" text-anchor="middle" font-size="11" font-weight="bold" fill="{fg}">{label}</text>')
    parts.append('</svg>'); sector_svg(''.join(parts),h+4)


def recovery_evidence_scatter(table):
    from html import escape
    valid=table[table.成立数.notna() & table.長期RS.notna() & np.isfinite(table.長期RS)]
    if valid.empty:
        st.info('短期条件・長期RSを両方比較できるセクターがありません。'); return
    # Five discrete x positions; labels are moved vertically when close, with leader lines.
    top,bottom=26,286
    lo=min(0.,float(valid.長期RS.min())); hi=max(0.,float(valid.長期RS.max()))
    pad=max(1.,(hi-lo)*.13); lo-=pad; hi+=pad
    def py(v): return bottom-(v-lo)/(hi-lo)*(bottom-top)
    def px(n): return 49+69*int(n)
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 335" width="100%" height="335" style="max-width:680px;display:block;margin:auto;color:#111">','<text x="5" y="13" font-size="11">長期RS（%）</text>']
    for n in range(5):
        x=px(n); parts.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{bottom}" stroke="#e2e8f0"/><text x="{x}" y="305" font-size="11" text-anchor="middle">{n}/4</text>')
    ticks=sorted(set([lo+pad,0.,hi-pad]))
    for v in ticks:
        y=py(v); parts.append(f'<line x1="38" y1="{y:.1f}" x2="350" y2="{y:.1f}" stroke="{"#64748b" if v==0 else "#e2e8f0"}" stroke-dasharray="3 3"/><text x="34" y="{y+4:.1f}" font-size="9" text-anchor="end">{v:.1f}</text>')
    for n,g in valid.groupby('成立数'):
        items=sorted([(py(r.長期RS),r) for _,r in g.iterrows()],key=lambda a:a[0]); ys=[]
        for y,r in items: ys.append(max(y-9,top+5,ys[-1]+17 if ys else top+5))
        if ys and ys[-1]>bottom-4:
            ys[-1]=bottom-4
            for j in range(len(ys)-2,-1,-1): ys[j]=min(ys[j],ys[j+1]-17)
        for (y,r),label_y in zip(items,ys):
            x=px(n); c=r.CMF; d=r.前日差
            color='#94a3b8' if not np.isfinite(c) else '#dc2626' if c>.05 else '#168568' if c<-.05 else '#64748b'
            arrow='?' if not np.isfinite(d) else '↑' if d>0 else '↓' if d<0 else '→'
            title=escape(f'{r.ETF} {r.業種}：{int(n)}/4、長期RS {r.長期RS:+.2f}%、CMF {c:+.3f}、前日差 {arrow}')
            parts.append(f'<line x1="{x}" y1="{y:.1f}" x2="{x}" y2="{label_y:.1f}" stroke="#64748b" stroke-width="0.8"/><circle cx="{x}" cy="{y:.1f}" r="4.8" fill="{color}" stroke="#fff"><title>{title}</title></circle><text x="{x}" y="{label_y:.1f}" font-size="10" text-anchor="middle" font-weight="bold" paint-order="stroke" stroke="white" stroke-width="2" fill="#111">{r.ETF}{arrow}</text>')
    parts.append('<text x="190" y="326" font-size="11" text-anchor="middle">短期回復の成立条件数 →</text></svg>'); sector_svg(''.join(parts),339)
    if len(valid)<len(table): st.caption('短期成立数または長期RSが不足したセクターは散布図から除外（一覧では不足と表示）。')


def recovery_evidence_display(watch, metrics):
    table=recovery_evidence_metrics(watch,metrics)
    st.markdown('**回復の裏付け｜短期・改善方向・長期RS・CMFを一画面で比較**')
    st.caption('短期4条件と、長期RS・CMFの裏付け2項目は別々に評価。前日差は成立数の増減であり、株価の騰落ではありません。比較期間の選択に依存しない固定基準です。')
    recovery_evidence_matrix(table)
    st.caption('赤＝良好・改善、緑＝弱さ・悪化、灰＝中立・横ばい・不足（数値または「不足」で区別）。長期RSは確定週足の52週平均に対する相対強度の乖離。CMFは+0.05超が買い圧力、−0.05未満が売り圧力。資金流入額ではありません。')
    st.markdown('**短期回復と長期RSの位置関係**')
    recovery_evidence_scatter(table)
    st.caption('右ほど短期条件が多く、上ほど長期RSが高い。点の赤＝買い圧力、緑＝売り圧力、濃灰＝中立、薄灰＝不足。↑改善・↓悪化・→条件数横ばい・?前日不明。ラベルの位置は読みやすさのため調整し、点が実際の数値を示します。')
    lines=['【回復の裏付け】短期4条件・前営業日差・長期RS・CMF（固定基準。売買条件・上昇確率ではない）']
    def names(mask):
        return '、'.join(table.loc[mask,'ETF']+' '+table.loc[mask,'業種']) or '該当なし'
    for label,mask in [('短期4条件かつ裏付け2項目良好',(table.成立数==4)&(table.裏付け数==2)),('短期4条件・連続確認待ち',table.短期状態=='4条件成立・連続確認待ち'),('成立数が改善',table.前日差>0),('成立数が悪化',table.前日差<0)]:
        text=label+'：'+names(mask); st.write(text); lines.append(text)
    def fmt(x,pattern): return format(x,pattern) if np.isfinite(x) else '不足'
    for _,r in table.iterrows():
        n=fmt(r.成立数,'.0f'); prev=fmt(r.前日成立数,'.0f'); support=fmt(r.裏付け数,'.0f')
        text=f'{r.ETF} {r.業種}｜{r.短期状態}｜短期 {n}/4（前営業日 {prev}/4、{r.改善方向} {fmt(r.前日差,"+.0f")}）｜長期RS {fmt(r.長期RS,"+.2f")}%（確定週 {r.確定週}）／CMF {fmt(r.CMF,"+.3f")}（{r.CMF判定}）｜裏付け {support}/2：{r.裏付け}｜{r.コメント}｜短期の次の確認：{r.次の確認}'
        lines.append(text)
        with st.expander(f'{r.ETF} {r.業種}｜{n}/4・{r.改善方向}｜裏付け {support}/2'):
            st.write(r.短期状態+'／'+r.裏付け)
            st.write(f'前営業日 {prev}/4 → 現在 {n}/4（差 {fmt(r.前日差,"+.0f")}）')
            st.write(f'長期RS {fmt(r.長期RS,"+.2f")}%（確定週 {r.確定週}）／CMF {fmt(r.CMF,"+.3f")}（{r.CMF判定}）')
            st.write(r.コメント); st.write('短期の次の確認：'+r.次の確認)
    st.caption('裏付け数は長期RS>0とCMF>+0.05の成立数。0/2でも両方が悪化とは限りません。いずれか不足なら裏付け数は判定保留。並び順は短期成立数→前日差→20日RS勢い→ETF記号で、購入順位ではありません。')
    return lines


# ---------- 複数指標の同時改善：水準と変化を分けて観察 ----------
DIRECTION_AXES=(('条件数','前日差',1.0),('短期RS','RS勢い',1.0),('長期RS','長期RS4週差',1.0),('CMF','CMF5日差',.02))


def direction_flag(value, threshold):
    if not np.isfinite(value): return '不足'
    if value>=threshold: return '改善'
    if value<=-threshold: return '悪化'
    return '横ばい'


def recovery_direction_metrics(watch, metrics):
    records=[]
    for _,r in watch.iterrows():
        v=metrics.get(r.ETF,{})
        rec=dict(ETF=r.ETF,業種=r.業種,短期状態=r.状態,成立数=r.成立数,前日差=r.前日差,
                 RS勢い=r.RS勢い,長期RS=v.get('longrs',np.nan),長期RS4週差=v.get('longrs_delta4',np.nan),
                 長期RS比較元=v.get('longrs_base4',np.nan),確定週=v.get('week','なし'),比較週=v.get('longrs_week4','なし'),
                 CMF=v.get('cmf',np.nan),CMF5日差=v.get('cmf_delta',np.nan),**{'20日株価':v.get('ret20',np.nan)},
                 次の確認=r.次の確認)
        flags=[direction_flag(rec[key],th) for _,key,th in DIRECTION_AXES]
        for (label,_,_),flag in zip(DIRECTION_AXES,flags): rec[label+'方向']=flag
        good=flags.count('改善'); bad=flags.count('悪化'); known=4-flags.count('不足')
        rec.update(改善数=good,悪化数=bad,比較可能=known)
        levels=[rec['成立数'],rec['20日株価'],rec['長期RS'],rec['CMF']]
        weak=[]
        if np.isfinite(levels[0]) and levels[0]<4: weak.append('短期4条件未完成')
        if np.isfinite(levels[1]) and levels[1]<=0: weak.append('20日株価が非プラス')
        if np.isfinite(levels[2]) and levels[2]<=0: weak.append('長期RSが平均以下')
        if np.isfinite(levels[3]) and levels[3]<-.05: weak.append('売り圧力優勢')
        rec['弱さ']='／'.join(weak) or ('なし' if all(np.isfinite(x) for x in levels) else '不明')
        if known<4 or not all(np.isfinite(x) for x in levels): status='判定保留'
        elif good>=3 and bad==0 and weak: status='弱さ残る・複数改善候補'
        elif good>=3 and bad==0: status='複数改善・水準も良好'
        elif good>=2 and bad>0: status='改善と悪化が混在'
        elif good>=2: status='部分改善'
        elif bad>=2: status='複数悪化・警戒'
        else: status='方向確認待ち'
        rec['診断']=status
        l=rec['長期RS']; ld=rec['長期RS方向']
        rec['長期診断']=('判定保留' if not np.isfinite(l) or ld=='不足' else ('平均超' if l>0 else '平均以下')+'・'+('改善' if ld=='改善' else '鈍化' if ld=='悪化' and l>0 else '悪化' if ld=='悪化' else 'ほぼ横ばい'))
        rec['次の観察']='／'.join([r.次の確認]+(['20日株価をプラスへ'] if '20日株価が非プラス' in weak else [])+(['長期RSを0%超へ'] if '長期RSが平均以下' in weak else [])+(['CMFを−0.05以上へ'] if '売り圧力優勢' in weak else [])+(['CMF +0.05超も確認'] if np.isfinite(rec['CMF']) and rec['CMF']<=.05 else [])+(['悪化項目の改善を確認'] if bad else []))
        records.append(rec)
    return pd.DataFrame(records).sort_values(['比較可能','改善数','悪化数','成立数','RS勢い','ETF'],ascending=[False,False,True,False,False,True],na_position='last')


def recovery_direction_display(watch,metrics):
    from html import escape
    table=recovery_direction_metrics(watch,metrics)
    st.markdown('**複数指標の同時改善ウォッチ｜まだ弱い段階から変化を発見**')
    st.caption('4つの変化：短期成立数の前日差±1、20日RS変化率の5日前差±1pt、長期RSの4確定週前差±1pt、CMFの5日前差±0.02。境界を含みます。各期間は異なり、同じ日に改善が始まったことを意味しません。')
    lines=['【複数指標の同時改善ウォッチ】成立数前日差±1／20日RS勢い±1pt／長期RS4確定週差±1pt／CMF5日差±0.02（独自参考基準）']
    for status in ('弱さ残る・複数改善候補','複数改善・水準も良好','部分改善','改善と悪化が混在','複数悪化・警戒','方向確認待ち','判定保留'):
        names='、'.join(table.loc[table.診断==status,'ETF']+' '+table.loc[table.診断==status,'業種']) or '該当なし'
        text=status+'：'+names; st.write(text); lines.append(text)
    h=44+len(table)*43
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 {h}" width="100%" height="{h}" style="max-width:680px;display:block;margin:auto;color:#111">']
    for x,label in [(4,'ETF'),(100,'条件数'),(162,'短期RS'),(224,'長期RS'),(286,'CMF'),(338,'改善')]:
        parts.append(f'<text x="{x}" y="16" font-size="11" text-anchor="{"start" if x==4 else "middle"}">{label}</text>')
    for i,(_,r) in enumerate(table.iterrows()):
        y=30+i*43
        parts.append(f'<rect x="2" y="{y-5}" width="356" height="40" fill="{"#f8fafc" if i%2==0 else "white"}"/><text x="4" y="{y+10}" font-size="12" font-weight="bold">{escape(r.ETF)}</text><text x="4" y="{y+24}" font-size="9">{escape(r.業種)}</text>')
        for j,(label,key,_) in enumerate(DIRECTION_AXES):
            x=100+j*62; flag=r[label+'方向']; val=r[key]
            bg,fg,arrow={'改善':('#fee2e2','#991b1b','↑'),'悪化':('#d1fae5','#166534','↓'),'横ばい':('#e5e7eb','#475569','→'),'不足':('#e5e7eb','#475569','?')}[flag]
            number=format(val,'+.0f' if j==0 else '+.3f' if j==3 else '+.2f') if np.isfinite(val) else '不足'
            parts.append(f'<rect x="{x-28}" y="{y-2}" width="56" height="29" rx="3" fill="{bg}"/><text x="{x}" y="{y+9}" font-size="10" text-anchor="middle" fill="{fg}">{arrow}</text><text x="{x}" y="{y+22}" font-size="10" text-anchor="middle" fill="{fg}">{number}</text>')
        label=f'{r.改善数}/4' if r.比較可能==4 else f'{r.改善数}/{r.比較可能}*'
        parts.append(f'<text x="338" y="{y+16}" text-anchor="middle" font-size="11" font-weight="bold">{label}</text>')
    parts.append('</svg>'); sector_svg(''.join(parts),h+4)
    st.caption('赤↑＝改善、緑↓＝悪化、灰→＝ほぼ横ばい、?＝不足。*は比較可能項目のみ。長期RS・短期RSは同じSPY基準の関連指標であり、4項目は独立した証拠ではありません。')
    st.caption('弱さ残る候補：4変化のうち3以上改善・悪化なし、かつ短期4条件未完成、20日株価非プラス、長期RS平均以下、CMF売り優勢のいずれか。欠損時は判定保留。上昇確率・購入順位ではありません。')
    def fmt(x,p): return format(x,p) if np.isfinite(x) else '不足'
    for _,r in table.iterrows():
        changes='／'.join(f'{label} {fmt(r[key],"+.0f" if j==0 else "+.3f" if j==3 else "+.2f")}（{r[label+"方向"]}）' for j,(label,key,_) in enumerate(DIRECTION_AXES))
        detail=f'{r.ETF} {r.業種}｜{r.診断}｜改善 {r.改善数}・悪化 {r.悪化数}／比較可能 {r.比較可能}/4｜{changes}｜短期 {fmt(r.成立数,".0f")}/4・20日株価 {fmt(r["20日株価"],"+.2f")}%｜長期RS {fmt(r.長期RS比較元,"+.2f")}%（{r.比較週}）→ {fmt(r.長期RS,"+.2f")}%（{r.確定週}）（{r.長期診断}）｜CMF {fmt(r.CMF-r.CMF5日差,"+.3f")} → {fmt(r.CMF,"+.3f")}｜残る弱さ {r.弱さ}｜次 {r.次の観察}'
        lines.append(detail)
        with st.expander(f'{r.ETF} {r.業種}｜{r.診断}（改善{r.改善数}・悪化{r.悪化数}）'):
            st.write(changes); st.write(f'長期RS：{fmt(r.長期RS比較元,"+.2f")}%（{r.比較週}）→ {fmt(r.長期RS,"+.2f")}%（{r.確定週}）／{r.長期診断}')
            st.write(f'CMF：{fmt(r.CMF-r.CMF5日差,"+.3f")} → {fmt(r.CMF,"+.3f")}（{cmf_label(r.CMF)}）')
            st.write('残る弱さ：'+r.弱さ); st.write('次：'+r.次の観察)
    return lines


def early_sector_signals(prices,ret,rel,start):
    # A new observation is confirmed on the SECOND consecutive eligible day, not backdated.
    if start is None: return pd.DataFrame()
    idx=prices.index; start=pd.Timestamp(start); pos=idx.get_indexer([start])[0]
    if pos<2: return pd.DataFrame()
    rows=[]
    for t in SECTORS:
        v=recovery_condition_series(prices,ret,rel,t)
        p,ma,a,r5,delta,known,eligible,confirm=(v[k] for k in ('p','ma','a','r5','delta','known','eligible','confirmed'))
        # Do not call a continuation of a pre-existing signal a new first signal.
        new=confirm&~confirm.shift(1,fill_value=False)&known.shift(2,fill_value=False)
        history_ok=bool(known.iloc[pos-2:].all()); before=bool(confirm.iloc[pos-1]); hits=new.iloc[pos:]; hits=hits.index[hits]
        first=hits[0] if len(hits) else None
        if not history_ok: status='データ欠損・初回日判定保留'; first=None
        elif before: status='急落前から条件成立（新規とは別）'
        elif first is None: status='新規回復シグナル未成立（当日条件は回復直前ウォッチ参照）'
        elif confirm.iloc[-1]: status='新規シグナル・現在も成立'
        else: status='新規シグナル後に条件失効'
        rows.append(dict(ETF=t,業種=SECTORS[t],初回確認日=str(first.date()) if first is not None else '—',状態=status,現在成立='成立' if confirm.iloc[-1] and history_ok else '未成立' if history_ok else '不足',**{'5日株価':a.iloc[-1],'5日RS':r5.iloc[-1],'20日RS勢い':delta.iloc[-1],'20日線以上':('成立' if p.iloc[-1]>=ma.iloc[-1] else '未成立') if known.iloc[-1] else '不足'},_sort=first if first is not None else pd.NaT))
    return pd.DataFrame(rows).sort_values('_sort',kind='stable',na_position='last').drop(columns='_sort')


def market_recovery_display(data,prices,ret,rel,rows,metrics):
    st.subheader('⑦ 市場の急落・底打ち観察｜早く回復したセクター')
    st.caption('独自の参考ルール。底打ち・セリングクライマックスの確定、将来の上昇確率、売買指示ではありません。SPYとセクターの調整済み日足を使用。')
    m=market_recovery_metrics(data['SPY'],prices,ret,rows); lines=['【市場急落・回復観察】',m['state']]
    st.markdown('**'+m['state']+'**')
    def date(x): return str(x.date()) if x is not None else '未検出'
    def fmt(x): return f'{x:+.2f}' if np.isfinite(x) else '不足'
    text=f'60営業日最高終値からの下落率 {fmt(m["dd"].iloc[-1])}%／直近60本内の急落観察開始日（−8%以下） {date(m["start"])}。'+('観察区間継続中。' if m['active'] else '直近60本内の開始区間は未検出、または60日高値比−3%超で終了済み。')
    st.write(text); lines.append(text)
    text=f'観察区間の最安値 {date(m["low_day"])} {m["low_value"]:.2f}ドル／そこから現在まで {fmt(m["rebound"])}%。安値は現時点での記録であり底打ち確定ではない。'
    st.write(text); lines.append(text)
    if m['start'] is None: st.caption('急落開始日を検出できない場合、急落・反発日は直近30本のみの参考。')
    def dates_text(values): return '、'.join(date(x) for x in values) or '未検出'
    text=f'売り集中候補日：{date(m["lastshock"])}／大幅反発（価格）候補日：{dates_text(m["rebound_days"])}／出来高を伴う反発：{dates_text(m["volume_days"])}／強い反発確認：{date(m["lastreversal"])}'
    st.write(text); lines.append(text)
    text=f'売り集中の判定可能 {int(m["shock_valid"].loc[m["scope"]].sum())}/{len(m["scope"])}本。強い反発の全指標がそろう日 {int(m["valid"].loc[m["scope"]].sum())}/{len(m["scope"])}本。'
    st.caption(text); lines.append(text)
    events=sorted(set(m['rebound_days'])|({m['lastshock']} if m['lastshock'] is not None else set()))
    for event in events:
        change=prices.SPY.pct_change(fill_method=None).loc[event]*100
        label='売り集中' if m['shock'].loc[event] else '強い反発確認' if m['reversal'].loc[event] else '出来高を伴う反発' if m['volume_rebound'].loc[event] else '大幅反発（価格のみ）'
        vol=m['vr'].loc[event]; loc=m['location'].loc[event]
        detail=f'{label}候補 {date(event)}：SPY日次 {change:+.2f}%／通常日出来高比 {fmt(vol)}倍／終値位置 {fmt(loc*100)}%（安値0・高値100）／60日高値比 {m["dd"].loc[event]:+.2f}%'
        if us_short_session(event): detail+='／短縮取引：出来高判定対象外'
        elif not np.isfinite(vol): detail+='／出来高不足'
        elif not np.isfinite(loc): detail+='／終値位置不足'
        st.write(detail); lines.append(detail)
    text='売り集中：60日高値比−8%以下・日次−2%以下・通常日出来高1.5倍以上。反発：急落観察中（終了日を含む）または前日/当日が−8%以下で日次+1.5%以上。出来高1.2倍以上なら出来高を伴う反発、終値が日中値幅の上30%以内なら強い反発確認。短縮取引日は価格反発のみ判定。出来高比較は過去20通常取引日。独自基準であり、底打ちを保証しません。'
    st.caption(text); lines.append(text)
    st.caption('60日高値は毎日更新されます。未検出は「起きなかった」の証明ではありません。')
    with st.expander('市場の下落率グラフ',expanded=True):
        chart=pd.DataFrame({'60日高値比（%）':m['dd'].tail(90),'急落参考線':-8.,'回復参考線':-3.})
        st.line_chart(chart)
    st.markdown('**回復の確認条件｜成立・未成立・不足**')
    for label,current,target,ok,unit in m['checks']:
        status='不足' if ok is None else '成立' if ok else '未成立'
        if ok is None and unit.startswith('/'): current=np.nan
        text=f'{label}：{status}｜現在 {fmt(current)}{unit}／基準 {target:.2f}{unit}'
        st.write(('⚪ ' if ok is None else '✅ ' if ok else '🟠 ')+text); lines.append(text)
    st.caption(f'主要ETF比較可能 {m["evalid"]}/4、セクター比較可能 {m["count"]}/11。項目数は市場回復の確率ではありません。ETFの広がりであり個別構成銘柄の騰落数ではありません。')
    lines.extend(recovery_watch_display(prices,ret,rel,metrics))
    st.markdown('**急落後に早く強くなったセクター｜初回確認日順**')
    st.caption('固定条件：5日株価>0、5日RS>0、終値≥20日線、20日RS変化率の5日前差≥+1pt が2営業日連続。2日目に確認し、後から初日へさかのぼりません。現在の強さ・CMF・週足判定は別途確認。')
    start=m['start']; manual=st.checkbox('観察開始日を自分で指定する（急落未検出時にも使用可能）',value=False,key='early_manual')
    if manual:
        available=prices.index[-60:]
        default=start if start is not None else available[0]
        start=st.selectbox('観察開始日（取得済み営業日）',list(available),index=list(available).index(default) if default in available else 0,format_func=lambda x:str(x.date()),key='early_manual_date')
        st.caption('手動指定は市場の急落成立を意味しません。指定日以前の条件も使って新規成立か区別します。')
    early=early_sector_signals(prices,ret,rel,start)
    if early.empty:
        st.info('初回順は判定保留。直近60本に急落開始日がない場合は観察開始日を指定できます。'); lines.append('早期回復順位：判定保留')
    else:
        if not manual and not m['active']: st.caption('終了済みの急落を起点として、現在までの回復条件を観察しています。')
        missing=early.状態.str.contains('欠損').any()
        if missing: st.warning('欠損があるため、全11セクターの初回順は確定できません。')
        view=early.copy()
        for c in ('5日株価','5日RS','20日RS勢い'): view[c]=view[c].map(lambda x:fmt(x))
        st.dataframe(view,hide_index=True,use_container_width=True)
        observed=early[early['初回確認日']!='—']
        if not observed.empty:
            earliest=observed['初回確認日'].min(); leading=observed[observed['初回確認日']==earliest]
            text=('比較可能な範囲の最初' if missing else '最初の確認日')+' '+earliest+'：'+'、'.join(leading.ETF+' '+leading.業種)
            st.write(text); lines.append(text)
        else: st.caption('観察開始以降、新規成立日は確認できません。')
        st.caption('同日に成立したセクターに優劣は付けません。急落前から成立していたもの・途中で失効したものを区別します。')
        lines.append('【早期回復シグナル】起点 '+date(start)+('（手動指定）' if manual else '（急落観察開始日）')+('／全体順は暫定' if missing else ''))
        for _,r in early.iterrows(): lines.append(f'{r.ETF} {r.業種}｜初回 {r.初回確認日}｜{r.状態}｜現在 {r.現在成立}｜5日株価 {fmt(r["5日株価"])}%／5日RS {fmt(r["5日RS"])}%／20日RS勢い {fmt(r["20日RS勢い"])}pt／20日線 {r["20日線以上"]}')
    st.info('急落・回復観察は購入や撤退の自動条件に組み込みません。52週安値更新数・騰落銘柄数・個別銘柄の50日線超の割合は未取得。')
    return lines+['市場の底打ち確定は行わない。売買条件には反映しない。']


# ---------- 統合第9版：改善シグナルの継続性・過去成績の事後検証 ----------
# 検出時点の条件は第8版と同一。将来足は成績の測定だけに使用。
def validation_history(data, prices, rs, ret, rel):
    idx=prices.index; result={}
    for t in SECTORS:
        v=recovery_condition_series(prices,ret,rel,t)
        count=v['count']; ratio=rs[t]
        f=data.get(t)
        cm=sector_cmf(f.reindex(idx)) if f is not None else pd.Series(np.nan,index=idx)
        # 金曜ラベルが到来するまでは当週の値を利用しない（既存の確定週規則）。
        wr=ratio.resample('W-FRI').last().where(ratio.resample('W-FRI').count()==ratio.resample('W-FRI').size())
        if idx[0].weekday()!=0: wr=wr.iloc[1:]
        long=(wr/wr.rolling(52,min_periods=52).mean()-1)*100
        ld=(long-long.shift(4)).where(long.rolling(5,min_periods=5).count()==5)
        # method=ffill は日付ラベルだけを対応付ける。欠損した週の値は補完しない。
        long=long.reindex(idx,method='ffill'); ld=ld.reindex(idx,method='ffill')
        changes=pd.DataFrame({'count':count.diff(),'rs':v['delta'],'long':ld,'cmf':cm.diff(5)},index=idx)
        levels=pd.DataFrame({'count':count,'ret20':ret[20][t],'long':long,'cmf':cm},index=idx)
        known=np.isfinite(changes).all(axis=1)&np.isfinite(levels).all(axis=1)
        thresholds=pd.Series({'count':1.,'rs':1.,'long':1.,'cmf':.02})
        good=changes.ge(thresholds).sum(axis=1).where(known)
        bad=changes.le(-thresholds).sum(axis=1).where(known)
        weak=((count<4)|(ret[20][t]<=0)|(long<=0)|(cm<-.05)).where(known)
        candidate=(good.ge(3)&bad.eq(0)&weak.eq(True)).where(known)
        # 強さを維持している別グループも比較用に保持する。
        strong=(good.ge(3)&bad.eq(0)&weak.eq(False)).where(known)
        result[t]=pd.DataFrame({'known':known,'weak':weak,'candidate':candidate,'strong':strong,'good':good,'bad':bad,'count':count},index=idx)
    return result


def validation_episodes(history,start):
    records=[]
    for t,h in history.items():
        a=h.candidate; idx=a.index
        # 新規発生＝前日が明示的に非候補、当日候補。欠損直後の候補は新規とはしない。
        begins=a.eq(True)&a.shift(1).eq(False)
        for i in np.flatnonzero(begins.to_numpy()):
            if idx[i]<start: continue
            j=i+1
            while j<len(a) and pd.notna(a.iloc[j]) and bool(a.iloc[j]): j+=1
            end_kind='期間末・継続観察中' if j==len(a) else 'データ不足・継続不明' if pd.isna(a.iloc[j]) else '弱さの条件解消' if h.weak.iloc[j]==False else '候補条件終了'
            records.append({'ETF':t,'発生日':idx[i],'位置':int(i),'継続日数':j-i,'終了区分':end_kind})
    return pd.DataFrame(records,columns=['ETF','発生日','位置','継続日数','終了区分']).sort_values(['発生日','ETF']).reset_index(drop=True)


def validation_persistence(episodes):
    out=[]
    for n in (2,5,10):
        success=int((episodes.継続日数>=n).sum())
        failed=int(((episodes.継続日数<n)&episodes.終了区分.isin(['候補条件終了','弱さの条件解消'])).sum())
        out.append({'確認日数':n,'継続確認':success,'途中終了':failed,'未確定・欠損':len(episodes)-success-failed,'判定可能':success+failed,'継続割合':100*success/(success+failed) if success+failed else np.nan})
    return pd.DataFrame(out)


def validation_outcome(frame,idx,i,h,cost):
    # signal close i -> next observed session open i+1 -> close i+h.
    if frame is None or i+h>=len(idx): return None
    q=frame.reindex(idx[i+1:i+h+1])
    if not {'Open','High','Low','Close'}.issubset(q.columns): return None
    vals=q[['Open','High','Low','Close']].to_numpy(float)
    if not np.isfinite(vals).all() or (vals<=0).any(): return None
    if (q.High<q[['Open','Close','Low']].max(axis=1)).any() or (q.Low>q[['Open','Close','High']].min(axis=1)).any(): return None
    entry=float(q.Open.iloc[0]); end=float(q.Close.iloc[-1]); factor=(1-cost)/(1+cost)
    gross=end/entry
    net=gross*factor
    # 日中安値による買値からの最大逆行（0以下）。ピークからの最大DDではない。
    mae=min(0.,(float(q.Low.min())/entry-1)*100)
    return (100*(net-1),mae)


def validation_evaluate(data,idx,history,episodes,h,cost_bps):
    records=[]; skipped={'評価期間不足':0,'保有期間重複':0,'価格欠損':0}; last_exit={}; cost=cost_bps/10000
    # 同一ETFの保有期間が重なる新規イベントは除外。シグナルの出現順に処理。
    for row in episodes.itertuples(index=False,name=None):
        t,day,i,run,endkind=row
        if i+h>=len(idx): skipped['評価期間不足']+=1; continue
        if i<last_exit.get(t,-1): skipped['保有期間重複']+=1; continue
        stock=validation_outcome(data.get(t),idx,i,h,cost)
        spy=validation_outcome(data.get('SPY'),idx,i,h,cost)
        if stock is None or spy is None: skipped['価格欠損']+=1; continue
        last_exit[t]=i+h
        # 同日の弱い・非候補ETFを全て対照候補とする。同一の入口・出口・コスト。
        # 価格欠損の対照を都合よく除かない：該当対照が欠損なら対照比較を保留。
        controls=[k for k,v in history.items() if k!=t and bool(v.known.iloc[i]) and v.weak.iloc[i]==True and v.candidate.iloc[i]==False]
        ctrl=[validation_outcome(data.get(k),idx,i,h,cost) for k in controls]
        baseline=float(np.mean([x[0] for x in ctrl])) if ctrl and all(x is not None for x in ctrl) else np.nan
        records.append({'ETF':t,'検出日':day,'買付日':idx[i+1],'評価日':idx[i+h],'継続日数':run,'継続状態':endkind,'損益率':stock[0],'SPY損益率':spy[0],'対SPY差':stock[0]-spy[0],'対照損益率':baseline,'対照差':stock[0]-baseline,'対照数':len(controls),'最大逆行率':stock[1]})
    columns=['ETF','検出日','買付日','評価日','継続日数','継続状態','損益率','SPY損益率','対SPY差','対照損益率','対照差','対照数','最大逆行率']
    return pd.DataFrame(records,columns=columns),skipped


def validation_summary(events):
    if events.empty:
        return dict(n=0,dates=0,matched=0,avg=np.nan,median=np.nan,win=np.nan,spy=np.nan,beat=np.nan,ctrl=np.nan,matched_avg=np.nan,edge=np.nan,mae=np.nan,worst=np.nan)
    # 1日に多数のETFが出た日を過大評価しない。主要平均は検出日ごとに均等化。
    daily=events.groupby('検出日')[['損益率','SPY損益率']].mean()
    matched=events.dropna(subset=['対照損益率']); md=matched.groupby('検出日')[['損益率','対照損益率']].mean()
    return dict(n=len(events),dates=len(daily),matched=len(matched),avg=daily.損益率.mean(),median=events.損益率.median(),win=100*(events.損益率>0).mean(),spy=daily.SPY損益率.mean(),beat=100*(events.対SPY差>0).mean(),ctrl=md.対照損益率.mean(),matched_avg=md.損益率.mean(),edge=(md.損益率-md.対照損益率).mean(),mae=events.最大逆行率.mean(),worst=events.最大逆行率.min())


def recovery_validation_display(data,prices,rs,ret,rel,day):
    st.subheader('⑧ 改善シグナルの継続性・投資成績の検証（事後確認）')
    st.caption('第8版の「弱さ残る・複数改善候補」を過去の各日に再現。検出後の成績を検証します。購入条件・現在の判定には反映しません。')
    if not st.checkbox('過去の改善シグナルを検証する',value=True,key='validation_enabled'):
        return ['【改善シグナル事後検証】表示オフ']
    years=st.selectbox('検証期間（選択した分析日まで）',[1,3,5],index=0,format_func=lambda x:f'過去{x}年',key='validation_years')
    fee=st.number_input('片道の想定取引コスト（bp：10bp＝0.10%）',min_value=0.0,max_value=100.0,value=10.0,step=5.0,key='validation_fee')
    end=pd.Timestamp(day); start=end-pd.DateOffset(years=int(years))
    if years>1:
        with st.spinner('検証用の長期日足を取得しています…'):
            vd,errors=sector_download(day,int(years)*366+430)
        if 'SPY' not in vd or vd['SPY'].empty:
            st.warning('検証用長期データの取得失敗。通常の市場診断はそのまま利用できます。'); return ['【改善シグナル事後検証】長期データ取得失敗']
        if errors: st.warning('長期取得で不足：'+', '.join(errors))
        data=vd; prices,rs,ret,rel,*_=sector_calculate(data,day,20)
    if prices.index[-1]!=end:
        st.warning('検証用SPY最終日が分析日と一致しないため検証を保留します。'); return ['【改善シグナル事後検証】最終日不一致']
    idx=prices.index
    if idx[0]>start-pd.Timedelta(days=400): st.warning('長期RSに必要な準備期間が十分でない可能性があります。判定可能日を確認してください。')
    history=validation_history(data,prices,rs,ret,rel)
    episodes=validation_episodes(history,start)
    scope=idx[idx>=start]; total=len(scope)*len(SECTORS)
    known=sum(int(h.loc[scope,'known'].sum()) for h in history.values())
    full=sum(bool(all(h.loc[d,'known'] for h in history.values())) for d in scope)
    st.caption(f'検証対象 {start.date()}〜{end.date()}｜取得 {idx[0].date()}〜{idx[-1].date()}｜全11業種判定可能日 {full}/{len(scope)}｜判定可能セクター日 {known}/{total}')
    st.caption('取得したSPYの日足を営業日の基準とします。SPY自体の配信欠損は完全には検出できません。配当調整済みOHLCによる米ドル建て参考成績です。')
    st.markdown('**① 改善シグナルは何日続いたか**')
    st.metric('新規改善候補の発生件数',len(episodes))
    st.caption('前日が判定可能かつ候補外、当日が候補に変化した日だけを新規発生とします。期間開始前からの継続や欠損直後は新規発生に含めません。')
    pers=validation_persistence(episodes)
    st.dataframe(pers,hide_index=True,use_container_width=True)
    st.caption('継続日数は「弱さ残る・複数改善候補」の条件が連続で成立した日数です。強くなって弱さが解消した場合も候補終了となり、株価の悪化を意味しません。未確定・欠損は継続割合の分母から除外。')
    current=[]
    for t,v in history.items():
        run=0
        for x in reversed(v.candidate.tolist()):
            if pd.isna(x) or not x: break
            run+=1
        current.append({'ETF':t,'業種':SECTORS[t],'現在の候補継続日数':run if bool(v.known.iloc[-1]) else np.nan,'現在': '候補継続中' if run else '候補外' if bool(v.known.iloc[-1]) else '不足'})
    st.dataframe(pd.DataFrame(current).sort_values('現在の候補継続日数',ascending=False),hide_index=True,use_container_width=True)
    lines=[f'【改善シグナル事後検証】{start.date()}〜{end.date()}／全11判定可能日 {full}/{len(scope)}／セクター日 {known}/{total}／新規発生 {len(episodes)}件／片道コスト {fee:.1f}bp', '対象：弱さ残る・複数改善候補への新規移行。翌日始値→検出から5・10・20日後の終値。候補終了≠下落。']
    for _,r in pers.iterrows():
        lines.append(f'{int(r.確認日数)}日継続：確認{int(r.継続確認)}／途中終了{int(r.途中終了)}／未確定・欠損{int(r["未確定・欠損"])}／判定可能{int(r.判定可能)}／割合 {r.継続割合:.1f}%'.replace('nan','不足'))
    lines.append('現在の候補連続日数：'+'、'.join(f'{r["ETF"]} {r["現在の候補継続日数"]:.0f}日' for r in current if r['現在']=='候補継続中') if any(r['現在']=='候補継続中' for r in current) else '現在の候補連続日数：該当なし')
    st.markdown('**② 検出後の成績｜SPY・同日の非候補セクターと比較**')
    st.caption('検出当日の終値では買えたと仮定せず、翌営業日の始値で買付、検出から5・10・20営業日後の終値で評価。片道コストを売買両方に適用。期間末の未確定成績は集計しません。')
    summaries=[]; datasets={}; details={}
    for n in (5,10,20):
        ev,sk=validation_evaluate(data,idx,history,episodes,n,float(fee)); datasets[n]=ev; details[n]=sk
        sm=validation_summary(ev); summaries.append(dict(日数=n,**sm))
    table=pd.DataFrame(summaries)
    def fmt(x): return f'{x:+.2f}%' if np.isfinite(x) else '不足'
    view=table.rename(columns={'日数':'検出後営業日','n':'評価件数','dates':'検出日数','matched':'対照比較件数','avg':'候補平均','median':'候補中央値（件）','win':'上昇割合（件）','spy':'SPY平均','beat':'SPY超過割合（件）','ctrl':'非候補平均（対応あり）','matched_avg':'候補平均（対応あり）','edge':'非候補との差（pt）','mae':'平均最大逆行（件）','worst':'最悪逆行（件）'})
    st.dataframe(view.round(2),hide_index=True,use_container_width=True)
    st.caption('平均損益は検出日内で均等平均した後、各検出日を均等に平均。上昇割合・中央値・逆行は各件。対照との差は同じ対照比較可能イベント・日付だけで比較したポイント差。')
    st.caption('対照＝同日の判定可能な「弱さあり・複数改善候補外」の他セクターの均等平均。対照の価格が欠ける場合は対照比較を保留。同一ETFの保有期間が重複する新規イベントは期間別に除外。別ETF・別検出日には相関や重複が残ります。')
    chart=table.set_index('日数')[['matched_avg','ctrl']].rename(columns={'matched_avg':'候補（対照あり）','ctrl':'同日非候補'})
    if chart.notna().any().any(): st.bar_chart(chart)
    for r in summaries:
        n=r['日数']; sk=details[n]
        text=f'{n}日後｜評価 {r["n"]}件／{r["dates"]}検出日／対照比較 {r["matched"]}件｜平均 {fmt(r["avg"])}／SPY {fmt(r["spy"])}／上昇割合 {fmt(r["win"])}／SPY超過割合 {fmt(r["beat"])}｜対照あり候補 {fmt(r["matched_avg"])}／非候補 {fmt(r["ctrl"])}／差 {r["edge"]:+.2f}pt｜平均逆行 {fmt(r["mae"])}／最悪逆行 {fmt(r["worst"])}｜除外 {sk}'.replace('nan','不足')
        lines.append(text)
    st.markdown('**③ 初日検出と2日連続確認後の比較**')
    st.caption('2日連続の候補確認は2日目の引けで初めて成立し、その翌営業日始値で買付。初日までさかのぼりません。比較するイベント日・件数が異なるため、優劣を断定できません。')
    confirmed=episodes.loc[episodes.継続日数>=2].copy()
    if not confirmed.empty:
        confirmed['位置']=confirmed['位置']+1
        confirmed['発生日']=[idx[i] for i in confirmed['位置']]
    variants=[]
    for n in (5,10,20):
        ce,cs=validation_evaluate(data,idx,history,confirmed,n,float(fee))
        a=validation_summary(datasets[n]); b=validation_summary(ce)
        variants.append({'日数':n,'初日件数':a['n'],'初日平均%':a['avg'],'初日SPY超過pt':a['avg']-a['spy'],'初日対照差pt':a['edge'],'2日確認件数':b['n'],'2日確認平均%':b['avg'],'2日確認SPY超過pt':b['avg']-b['spy'],'2日確認対照差pt':b['edge'],'2日確認対照件数':b['matched']})
        lines.append(f'{n}日後 2日連続確認後の買付：{b["n"]}件／{b["dates"]}検出日／平均 {fmt(b["avg"])}／SPY {fmt(b["spy"])}／対照比較 {b["matched"]}件／対照差 {b["edge"]:+.2f}pt／除外 {cs}'.replace('nan','不足'))
    st.dataframe(pd.DataFrame(variants).round(2),hide_index=True,use_container_width=True)
    st.caption('2日確認とは弱さ残る候補が連続することで、従来の短期4条件連続成立とは別です。各期間の成績は検出・確認日から数えます。')
    chosen=st.selectbox('詳しく見る評価期間（営業日）',[5,10,20],index=1,key='validation_detail')
    ev=datasets[chosen]; sk=details[chosen]; sm=validation_summary(ev)
    st.write('評価できなかった件数：'+'／'.join(f'{k} {v}' for k,v in sk.items()))
    if sm['dates']<30 or sm['matched']<30:
        verdict='判定保留：検出日または対照比較件数が少ない（参考基準30以上）。'
    elif not np.isfinite(sm['edge']): verdict='判定保留：対照比較が不足。'
    elif sm['edge']>0 and sm['avg']>sm['spy'] and sm['avg']>0: verdict='過去の対象期間では、候補の平均がSPY・同日非候補を上回り、プラスでした。'
    else: verdict='過去の対象期間では、プラス成績とSPY・同日非候補への優位性がすべてそろってはいません。'
    st.write('**初心者向け検証コメント：** '+verdict)
    lines.append(f'{chosen}日後の参考評価：{verdict}')
    st.caption('30件・30日は独自の最低参考件数であり統計的有意性の保証ではありません。過去データに合わせた条件のため、将来の有効性は別期間で検証が必要です。')
    if not ev.empty:
        st.markdown('**④ セクター別の事後成績**')
        by=ev.groupby('ETF').agg(評価件数=('損益率','size'),平均損益=('損益率','mean'),上昇割合=('損益率',lambda x:100*(x>0).mean()),平均SPY差=('対SPY差','mean'),平均最大逆行=('最大逆行率','mean'))
        st.dataframe(by.round(2),use_container_width=True)
        annual=[]
        for year,sub in ev.groupby(ev['検出日'].dt.year):
            a=validation_summary(sub)
            annual.append({'検出年':year,'評価件数':a['n'],'検出日数':a['dates'],'候補平均%':a['avg'],'SPY平均%':a['spy'],'対照比較件数':a['matched'],'対照差pt':a['edge']})
        st.markdown('**⑤ 年ごとの成績のばらつき**')
        st.dataframe(pd.DataFrame(annual).round(2),hide_index=True,use_container_width=True)
        st.caption('年別は検出年による集計。年末をまたぐ取引を含む場合があります。独立した未使用データによる検証ではありません。')
        for a in annual: lines.append(f'{chosen}日後 {a["検出年"]}年：{a["評価件数"]}件／候補平均 {fmt(a["候補平均%"])}／SPY {fmt(a["SPY平均%"])}／対照比較 {a["対照比較件数"]}件／対照差 {a["対照差pt"]:+.2f}pt'.replace('nan','不足'))
        with st.expander('検出日ごとの成績明細（未来の結果を含む事後確認専用）'):
            st.dataframe(ev.sort_values(['検出日','ETF'],ascending=[False,True]).round(3),hide_index=True,use_container_width=True)
            st.download_button('検証明細CSVを保存',ev.to_csv(index=False).encode('utf-8-sig'),file_name=f'recovery_validation_{chosen}d_{end.date()}.csv',mime='text/csv',key='validation_csv')
        for t,r in by.iterrows(): lines.append(f'{chosen}日後 {t}｜{int(r.評価件数)}件／平均 {fmt(r.平均損益)}／上昇割合 {fmt(r.上昇割合)}／SPY差 {r.平均SPY差:+.2f}pt')
    else: st.info('この期間は評価可能なイベントがありません。期間を延ばすか、取得状況を確認してください。')
    with st.expander('改善シグナルの継続履歴'):
        st.dataframe(episodes.drop(columns='位置').sort_values(['発生日','ETF'],ascending=[False,True]),hide_index=True,use_container_width=True)
    st.warning('これは単発イベントの事後研究であり、資金配分を含むポートフォリオのバックテストではありません。税・為替・実際の約定・スリッページは未反映（想定コストのみ）。条件を後から選んだことによる偏り、同時発生・時系列相関があり、将来の成績を保証しません。')
    return lines+['事後研究専用。資金配分なし・米ドル建て・税/為替/実約定未反映。データ欠損・相関・条件選定の偏りに注意。']+combined_validation_display(data,prices,rs,ret,rel,episodes,start,fee)


# ---------- 統合第10版：市場・ステージ・RS・CMF・損失管理の比較研究 ----------
def combined_features(data, prices, rs, ret, rel):
    """Signal-day features only. Completed Friday labels follow the existing conservative rule."""
    idx=prices.index; p=prices.SPY
    m50=p.rolling(50).mean(); m200=p.rolling(200).mean()
    dd=(p/p.rolling(60).max()-1)*100
    recent=dd.rolling(20,min_periods=20).min()
    a=ret[5].SPY; b=ret[20].SPY
    known=pd.concat([p,m50,m200,dd,recent,a,b],axis=1).apply(np.isfinite).all(axis=1)
    market=pd.Series(np.select([(recent<=-8)&(dd<=-3)&(a>0),(p>=m50)&(p>=m200)&(b>0),(p<m50)&(b<0)],['急落後の反発','上昇環境','下落環境'],default='方向混在'),index=idx).where(known,'不足')
    result={}
    for t in SECTORS:
        q=prices[t]; ratio=rs[t]
        wp=q.resample('W-FRI').last().where(q.resample('W-FRI').count()==q.resample('W-FRI').size())
        wr=ratio.resample('W-FRI').last().where(ratio.resample('W-FRI').count()==ratio.resample('W-FRI').size())
        if idx[0].weekday()!=0: wp=wp.iloc[1:]; wr=wr.iloc[1:]
        wm=wp.rolling(30).mean(); w1=(wm/wm.shift(1)-1)*100; w4=(wm/wm.shift(4)-1)*100
        above=(wp>wm).astype(float).where(wp.notna()&wm.notna()).rolling(4).sum()
        def daily(x): return x.reindex(idx,method='ffill')
        stage_known=daily(above).notna()&daily(w1).notna()&daily(w4).notna()&q.rolling(50).mean().notna()&q.notna()
        stage=(daily(above).eq(4)&daily(w4).gt(0)&daily(w1).ge(-.1)&q.ge(q.rolling(50).mean())).where(stage_known)
        long=daily((wr/wr.rolling(52).mean()-1)*100)
        r20=rel[20][t]; rs_ok=(long.gt(0)&r20.gt(0)).where(long.notna()&r20.notna())
        f=data.get(t); cm=sector_cmf(f.reindex(idx)) if f is not None else pd.Series(np.nan,index=idx)
        cm_ok=cm.ge(-.05).where(cm.notna())
        result[t]=pd.DataFrame({'市場環境':market,'市場':market.isin(['急落後の反発','上昇環境']).where(known),'週足':stage,'RS':rs_ok,'CMF':cm_ok,'長期RS':long,'20日RS':r20,'CMF値':cm},index=idx)
    return result

COMBINED_RULES={'改善のみ':(), '市場のみ追加':('市場',), '週足のみ追加':('週足',), 'RSのみ追加':('RS',), 'CMFのみ追加':('CMF',), '市場＋週足＋RS＋CMF':('市場','週足','RS','CMF'), '全条件＋Stop':('市場','週足','RS','CMF')}
COMBINED_AXES=['市場','週足','RS','CMF']

def combined_stop_path(q, stop_pct, cost):
    """Validated adjusted OHLC. Entry at first open, fixed stop; gap fills at open."""
    entry=float(q.Open.iloc[0]); stop=entry*(1-stop_pct/100); low=entry; exit_price=float(q.Close.iloc[-1]); exit_i=len(q)-1; reason='期間満了'
    for j,r in enumerate(q.itertuples()):
        if j>0 and r.Open<=stop:
            exit_price=float(r.Open); exit_i=j; low=min(low,exit_price); reason='窓開けStop'; break
        if r.Low<=stop:
            exit_price=stop; exit_i=j; low=min(low,stop); reason='日中Stop'; break
        low=min(low,float(r.Low))
    return (100*(exit_price/entry*(1-cost)/(1+cost)-1), min(0.,100*(low/entry-1)), q.index[exit_i],reason)


def combined_event_study(data,idx,features,episodes,h,fee,stop):
    # Fixed baseline selection, shared by every filter. No earlier reuse after a Stop.
    records=[]; last={}; excluded={'条件データ不足':0,'評価期間不足':0,'保有期間重複':0,'価格欠損':0}; cost=fee/10000
    for t,day,i,run,endkind in episodes.itertuples(index=False,name=None):
        v=features[t].iloc[i]
        if v[COMBINED_AXES].isna().any(): excluded['条件データ不足']+=1; continue
        if i+h>=len(idx): excluded['評価期間不足']+=1; continue
        if i<last.get(t,-1): excluded['保有期間重複']+=1; continue
        # reserve baseline window before looking at outcomes
        last[t]=i+h
        base=validation_outcome(data.get(t),idx,i,h,cost); spy=validation_outcome(data.get('SPY'),idx,i,h,cost)
        if base is None or spy is None: excluded['価格欠損']+=1; continue
        path=data[t].reindex(idx[i+1:i+h+1]); so=combined_stop_path(path,stop,cost)
        records.append(dict(ETF=t,検出日=day,買付日=idx[i+1],評価日=idx[i+h],市場環境=v['市場環境'],市場=bool(v['市場']),週足=bool(v['週足']),RS=bool(v['RS']),CMF=bool(v['CMF']),損益率=base[0],最大逆行=base[1],SPY損益=spy[0],Stop損益=so[0],Stop逆行=so[1],Stop決済日=so[2],Stop理由=so[3]))
    cols=['ETF','検出日','買付日','評価日','市場環境',*COMBINED_AXES,'損益率','最大逆行','SPY損益','Stop損益','Stop逆行','Stop決済日','Stop理由']
    return pd.DataFrame(records,columns=cols),excluded


def combined_filter(df, axes):
    return df.loc[df[list(axes)].all(axis=1)] if axes else df


def combined_stats(df, stopped=False):
    k='Stop損益' if stopped else '損益率'; a='Stop逆行' if stopped else '最大逆行'
    if df.empty: return dict(件数=0,検出日数=0,平均損益=np.nan,SPY差=np.nan,中央値=np.nan,利益割合=np.nan,平均逆行=np.nan,最悪逆行=np.nan,同一件Stop差=np.nan)
    daily=df.groupby('検出日')[[k,'SPY損益']].mean()
    paired=(df.Stop損益-df.損益率).groupby(df.検出日).mean().mean()
    return dict(件数=len(df),検出日数=len(daily),平均損益=daily[k].mean(),SPY差=(daily[k]-daily.SPY損益).mean(),中央値=df[k].median(),利益割合=100*(df[k]>0).mean(),平均逆行=df[a].mean(),最悪逆行=df[a].min(),同一件Stop差=paired if stopped else np.nan)


def combined_portfolio(data,idx,features,episodes,start,h,fee,stop_pct,slots,axes,stopped):
    """Cash-constrained simulation, no future-conditioned trades. End-of-study liquidation."""
    cost=fee/10000; cash=10000.; held={}; trades=[]; equity=[]; rejected=0; missing=0; unknown=0
    start_i=int(idx.searchsorted(start)); by={}
    for t,day,i,run,endkind in episodes.itertuples(index=False,name=None):
        v=features[t].iloc[i]
        if v[COMBINED_AXES].isna().any(): unknown+=1; continue
        if all(bool(v[k]) for k in axes): by.setdefault(i+1,[]).append(t)
    frames={t:data[t].reindex(idx) for t in SECTORS if t in data}
    def close_trade(t,price,i,why):
        nonlocal cash
        z=held.pop(t); amount=z['qty']*price*(1-cost); cash+=amount
        trades.append({'ETF':t,'買付日':idx[z['i']],'決済日':idx[i],'損益率':100*(amount/z['paid']-1),'理由':why})
    def valid(x): return np.isfinite(x) and x>0
    for i in range(start_i,len(idx)):
        # Existing positions: overnight gap exits known at the open.
        for t in list(held):
            r=frames[t].iloc[i]; z=held[t]
            if not valid(r.Open): return None,trades,dict(理由=f'{idx[i].date()} {t} 保有中の始値欠損',枠不足等=rejected,買付不能=missing,条件不明=unknown)
            if stopped and r.Open<=z['stop']: close_trade(t,float(r.Open),i,'窓開けStop')
        # Opening equity: proceeds from intraday exits are NOT available at this open.
        opening=cash+sum(z['qty']*float(frames[t].Open.iloc[i]) for t,z in held.items())
        for t in sorted(by.get(i,[])):
            if t in held or len(held)>=slots or cash<=1e-8: rejected+=1; continue
            r=frames[t].iloc[i] if t in frames else None
            if r is None or not valid(r.Open): missing+=1; continue
            paid=min(cash,opening/slots); entry=float(r.Open); qty=paid/(entry*(1+cost)); cash-=paid
            held[t]=dict(qty=qty,paid=paid,i=i,stop=entry*(1-stop_pct/100),end=i+h-1)
        for t in list(held):
            r=frames[t].iloc[i]; z=held[t]
            if not all(valid(r[k]) for k in ['Open','High','Low','Close']) or r.High<max(r.Open,r.Low,r.Close) or r.Low>min(r.Open,r.High,r.Close):
                return None,trades,dict(理由=f'{idx[i].date()} {t} 保有中のOHLC欠損・異常',枠不足等=rejected,買付不能=missing,条件不明=unknown)
            if stopped and r.Low<=z['stop']: close_trade(t,z['stop'],i,'日中Stop')
            elif i>=z['end'] or i==len(idx)-1: close_trade(t,float(r.Close),i,'期間満了' if i>=z['end'] else '検証末強制決済')
        equity.append((idx[i],cash+sum(z['qty']*float(frames[t].Close.iloc[i]) for t,z in held.items())))
    return pd.Series(dict(equity),name='資産'),trades,dict(理由='完了',枠不足等=rejected,買付不能=missing,条件不明=unknown)


def combined_portfolio_stats(eq,trades):
    if eq is None or eq.empty: return dict(資産損益=np.nan,最大DD=np.nan,取引数=len(trades),利益割合=np.nan)
    peak=eq.cummax().clip(lower=10000.)
    return dict(資産損益=100*(eq.iloc[-1]/10000-1),最大DD=100*(eq/peak-1).min(),取引数=len(trades),利益割合=100*np.mean([r['損益率']>0 for r in trades]) if trades else np.nan)


def combined_validation_display(data,prices,rs,ret,rel,episodes,start,fee):
    st.subheader('⑨ 市場・週足ステージ・RS・CMF・損失管理の統合検証（第10版）')
    if not st.checkbox('統合比較を実行する',value=True,key='combined_enable'): return ['【統合検証】表示オフ']
    st.caption('⑧と同じ期間・片道コスト。既存の改善候補を入口として、条件を加える効果を調べる研究専用機能です。')
    h=st.selectbox('保有期間（買付日を1日目）',[5,10,20],index=2,key='combined_h')
    stop=st.number_input('固定Stop幅（買値からの下落％）',min_value=1.,max_value=20.,value=5.,step=1.,key='combined_stop')
    slots=st.selectbox('同時保有の上限（均等枠）',[1,3,5,11],index=2,key='combined_slots')
    st.caption('市場：急落後の反発＝直近20本に60日高値比−8%以下、現在−3%以下かつ5日上昇。上昇＝50/200日線以上・20日上昇。下落＝50日線未満・20日下落。その他は方向混在。反発→上昇→下落の順で分類。市場フィルターは反発・上昇を許可。')
    st.caption('週足ステージ判定（既存の上昇条件の代理）：直近4確定週が各30週線超・30週線4週前比プラス・前週比−0.1%以上・日足50日線以上。正式な第2ステージのブレイクアウト判定とは異なります。RS＝20日RSと長期RSがともにプラス。CMF＝−0.05以上（中立を含む）。')
    st.caption('Stopは固定幅。翌日始値がStop以下ならその始値、日中安値がStop以下ならStop価格で約定と仮定。買付当日も判定。ギャップで設定幅を超える損失があります。')
    idx=prices.index; features=combined_features(data,prices,rs,ret,rel)
    ev,exc=combined_event_study(data,idx,features,episodes,h,float(fee),float(stop))
    rows=[]
    for name,axes in COMBINED_RULES.items():
        sub=combined_filter(ev,axes); rows.append(dict(方式=name,**combined_stats(sub,name=='全条件＋Stop')))
    tbl=pd.DataFrame(rows); st.markdown('**① 条件別の取引成績（同じ基礎イベント集合）**'); st.dataframe(tbl.round(3),hide_index=True,use_container_width=True)
    st.caption(f'基礎イベント {len(ev)}件／除外 {exc}。平均とSPY差は検出日均等、中央値・利益割合・逆行は取引単位。Stopの効果は同じ全条件通過イベントの損益差。Stop後の現金は評価期限まで利息ゼロ、SPYは期限まで保有。フィルターの平均は異なる部分集合であり因果を示しません。')
    if tbl.平均損益.notna().any(): st.bar_chart(tbl.set_index('方式')[['平均損益','SPY差']])
    st.markdown('**② 市場環境ごとの成績（改善のみ／全条件＋Stop）**')
    regime=[]
    for m in ['上昇環境','下落環境','急落後の反発','方向混在']:
        sub=ev[ev.市場環境==m]
        for label,axes,stopped in [('改善のみ',(),False),('全条件＋Stop',COMBINED_AXES,True)]: regime.append(dict(市場環境=m,方式=label,**combined_stats(combined_filter(sub,axes),stopped)))
    rg=pd.DataFrame(regime); st.dataframe(rg.round(3),hide_index=True,use_container_width=True)
    st.markdown('**③ 前半・後半で再現性を確認**')
    cut=pd.Timestamp(start)+(idx[-1]-pd.Timestamp(start))/2; cut=cut.normalize(); periods=[]
    for label,sub in [('前半',ev[ev.評価日<cut]),('後半',ev[ev.検出日>=cut])]:
        for name in ['改善のみ','市場＋週足＋RS＋CMF','全条件＋Stop']:
            periods.append(dict(期間=label,方式=name,**combined_stats(combined_filter(sub,COMBINED_RULES[name]),name=='全条件＋Stop')))
    pt=pd.DataFrame(periods); st.dataframe(pt.round(3),hide_index=True,use_container_width=True)
    st.caption(f'分割日 {cut.date()}。境界をまたぐ評価を除外。条件を固定した期間別の参考比較で、真の未使用期間・統計的有意性の検証ではありません。')
    st.markdown('**④ 資金配分とStopを含む資産推移**')
    st.caption('初期資金10,000米ドル、信用なし、端株可、最大保有枠で始値時点の資産を均等割り。現金不足なら縮小、同時候補はETFコード順（優劣の順位ではない）。保有中の同銘柄は見送り。終値で時価評価し、最終日は強制決済。')
    portfolio=[]; curves={}; alltrades=[]
    for name in ['改善のみ','市場＋週足＋RS＋CMF','全条件＋Stop']:
        eq,tr,info=combined_portfolio(data,idx,features,episodes,start,h,float(fee),float(stop),slots,COMBINED_RULES[name],name=='全条件＋Stop')
        portfolio.append(dict(方式=name,**combined_portfolio_stats(eq,tr),**info))
        if eq is not None and not eq.empty: curves[name]=eq
        for r in tr: alltrades.append(dict(方式=name,**r))
    # Buy-and-hold benchmark, same date range, fees at entry and exit.
    q=data['SPY'].reindex(idx[idx>=start]); cost=float(fee)/10000
    if len(q) and np.isfinite(q[['Open','Close']]).all().all() and (q[['Open','Close']]>0).all().all():
        spy=10000*q.Close/(q.Open.iloc[0]*(1+cost)); spy.iloc[-1]*=1-cost; curves['SPY保有']=spy
        ps=combined_portfolio_stats(spy,[{'損益率':100*(spy.iloc[-1]/10000-1)}]); portfolio.append(dict(方式='SPY保有',**ps,理由='完了'))
    pf=pd.DataFrame(portfolio); st.dataframe(pf.round(3),hide_index=True,use_container_width=True)
    if curves: st.line_chart(pd.DataFrame(curves))
    st.caption('最大DD＝資産の過去最高値からの最大下落率（終値ベース、日中DDではない）。保有中に価格欠損・異常がある方式は資産成績を保留し、都合の良い補完をしません。未約定や税、為替、追加スリッページ、現金金利は未反映。')
    st.markdown('**⑤ 現在の市場と各セクターの追加条件**')
    cur=[]
    for t,f in features.items():
        v=f.iloc[-1]; row={'ETF':t,'業種':SECTORS[t],'市場環境':v['市場環境']}
        for k in COMBINED_AXES: row[k]='不足' if pd.isna(v[k]) else '成立' if v[k] else '未成立'
        row['追加条件成立数']=int(sum(bool(v[k]) for k in COMBINED_AXES)) if v[COMBINED_AXES].notna().all() else np.nan
        cur.append(row)
    ct=pd.DataFrame(cur); st.dataframe(ct,hide_index=True,use_container_width=True)
    st.caption('追加条件のみの現在値。改善候補の新規発生や購入条件の成立を意味しません。')
    def fmt(x): return f'{x:+.3f}' if pd.notna(x) else '不足'
    base=tbl.iloc[0]; comb=tbl.iloc[-2]; stopped=tbl.iloc[-1]
    if comb.件数<30 or comb.検出日数<30: msg='全条件の比較件数・日数が少なく、優劣の判断は保留。'
    elif comb.SPY差<=0 or stopped.SPY差<=0: msg='全条件またはStop付きでSPY超過が確認できず、優位性は未確認。'
    else: msg='全条件・Stop付きの平均SPY差はプラス。ただし別期間での確認が必要。'
    st.write('**初心者向けコメント：** '+msg)
    st.caption('30件・30日は参考の最低件数であり有意性の保証ではありません。条件を変えて良い結果だけを選ばないでください。')
    with st.expander('統合検証の取引明細・CSV'):
        st.dataframe(ev.round(3),hide_index=True,use_container_width=True)
        st.download_button('統合イベント明細CSV',ev.to_csv(index=False).encode('utf-8-sig'),file_name='combined_events.csv',mime='text/csv',key='combined_event_csv')
        tr=pd.DataFrame(alltrades); st.download_button('資産検証取引明細CSV',tr.to_csv(index=False).encode('utf-8-sig'),file_name='combined_portfolio.csv',mime='text/csv',key='combined_port_csv')
    lines=[f'【統合検証・第10版】{pd.Timestamp(start).date()}〜{idx[-1].date()}／{h}営業日保有／Stop {stop:.1f}%／片道 {fee:.1f}bp／最大{slots}枠／基礎{len(ev)}件／除外{exc}', '平均・SPY差は検出日均等。週足は既存の上昇条件代理。市場はSPYのみ。']
    for r in rows: lines.append(f'{r["方式"]}：{r["件数"]}件/{r["検出日数"]}日／平均 {fmt(r["平均損益"])}%／SPY差 {fmt(r["SPY差"])}pt／中央値 {fmt(r["中央値"])}%／利益割合 {fmt(r["利益割合"])}%／平均逆行 {fmt(r["平均逆行"])}%／最悪逆行 {fmt(r["最悪逆行"])}%／同一件Stop差 {fmt(r["同一件Stop差"])}pt')
    for r in regime: lines.append(f'市場別 {r["市場環境"]}・{r["方式"]}：{r["件数"]}件/{r["検出日数"]}日／平均 {fmt(r["平均損益"])}%／SPY差 {fmt(r["SPY差"])}pt')
    for r in periods: lines.append(f'期間別 {r["期間"]}・{r["方式"]}：{r["件数"]}件/{r["検出日数"]}日／平均 {fmt(r["平均損益"])}%／SPY差 {fmt(r["SPY差"])}pt')
    for r in portfolio: lines.append(f'資産 {r["方式"]}：損益 {fmt(r["資産損益"])}%／最大DD {fmt(r["最大DD"])}%／{r["取引数"]}件／{r["理由"]}／枠不足等 {r.get("枠不足等","—")}／買付不能 {r.get("買付不能","—")}／条件不明 {r.get("条件不明","—")}')
    for r in cur: lines.append(f'現在 {r["ETF"]}：'+ '／'.join(f'{k} {r[k]}' for k in ['市場環境',*COMBINED_AXES]))
    return lines+[f'分割日 {cut.date()}。'+msg,'研究専用。将来の優位性・売買条件ではない。資産検証は終値DD、税・為替・実約定未反映。']


def sector_dashboard(anchor, now):
    st.title('米国11セクター｜強弱・資金の動き')
    st.caption('統合第16版｜上昇確認を最優先。従来の市場比較・研究は保持')
    st.caption('SPYを米国大型株市場の基準として、配当調整済み日足を比較します。実際のETF資金流入額ではありません。')
    through=min(anchor,confirmed_through(now,'SPY'))
    period=st.radio('比較期間（営業日）',[5,20,60],index=1,horizontal=True,key='sector_period')
    if st.button('11セクターのデータを再取得',key='sector_refresh'):
        sector_download.clear(); macro_download.clear(); official_macro_download.clear(); st.rerun()
    with st.spinner('SPYと11セクターを取得しています…'):
        data,errors=sector_download(through)
    if 'SPY' not in data or data['SPY'].empty:
        st.error('SPYが取得できないため比較を中止します。再取得してください。'); return
    prices,rs,ret,rel,table,ranks=sector_calculate(data,through,period)
    metrics={t:sector_phase_metrics(data.get(t),prices,rs,ret,rel,t) for t in SECTORS}
    for t,v in metrics.items():
        phase,reason,next_step=sector_phase_rule(v)
        table.loc[t,['局面','局面理由','次の条件']]=[phase,reason,next_step]
    day=prices.index[-1].date(); market_return=ret[period].SPY.iloc[-1]
    st.caption(f'選択日 {anchor} ／ 米国日足の取得上限 {through} ／ SPY比較最終日 {day}（キャッシュ最大1時間）')
    if day!=anchor: st.info('選択日とSPY最終日が異なります。休場・取引中・配信遅延の可能性があります。最新の市場状態とは限りません。')
    if any(not f.empty and f.index[-1]>prices.index[-1] for t,f in data.items() if t!='SPY'):
        st.warning('一部ETFにSPYより新しい足があります。SPYの最終日までに限定して比較しています。')
    notice=us_volume_notice(day,prices.index)
    if notice: st.warning(notice)
    ok=table['RS変化'].notna(); count=int(ok.sum())
    table['RS勢い判定']=table['RS勢い変化'].map(rs_momentum_label)
    table['CMF判定']=table.CMF20.map(cmf_label)
    if count<11: st.warning(f'比較可能 {count}/11業種。欠損があるため全11業種の順位は確定しません。以下は比較可能銘柄のみの暫定順です。')
    if errors:
        with st.expander('取得できなかった銘柄'): st.write(errors)
    confirmation_lines=confirmation_sector_display(data,prices)
    st.subheader('参考：市場全体と強い・弱いセクター')
    st.metric(f'SPYの{period}営業日騰落率',f'{market_return:+.2f}%' if np.isfinite(market_return) else '不足')
    pos=table[ok & (table['株価変化']>0) & (table['RS変化']>0)]
    defensive=table[ok & (table['株価変化']<=0) & (table['RS変化']>0)]
    weak=table[ok & (table['RS変化']<0)]
    st.write(f'比較可能 {count}/11 ／ 株価上昇かつ市場より強い {len(pos)} ／ 市場より強いが株価上昇なし {len(defensive)} ／ 市場より弱い {len(weak)}')
    def names(f): return '、'.join(f'{t}（{r["業種"]}）' for t,r in f.iterrows()) or '該当なし'
    st.success('株価も上昇し、市場より強い：'+names(pos))
    st.info('市場より強いが株価は上昇していない：'+names(defensive))
    st.warning('市場より弱い：'+names(weak))
    pressure=pos[pos.CMF20>.05]; neutral=pos[pos.CMF20.isna() | (pos.CMF20<=.05)]
    st.write('**上昇・相対強度・買い圧力が一致：** '+names(pressure))
    if len(neutral): st.caption('強さはあるがCMFの買い圧力優勢は未確認：'+names(neutral))
    st.caption('CMF20が+0.05超は買い圧力、−0.05未満は売り圧力、間は中立。独自の参考基準で、資金流入額や購入条件ではありません。')
    st.caption('買い・売り圧力は±0.05を境に、±0.20以上の絶対値は強い圧力と分類します。')
    sector_phase_display(table,metrics)
    st.subheader('③ 強さのランキング｜棒グラフ')
    sector_bars(table,market_return,period)
    st.caption('灰色＝株価自体の騰落率、赤＝市場より強い、緑＝市場より弱い。RS変化率の大きい順。')
    view=table.copy(); view.insert(0,'順位',ranks.iloc[-1].reindex(view.index).astype('Int64'))
    for c in ['株価変化','RS変化','RS勢い変化','RS平均乖離','5日RS','20日RS','60日RS']:
        view[c]=view[c].map(lambda x:f'{x:+.2f}%' if pd.notna(x) else '不足')
    view['RS勢い変化']=table['RS勢い変化'].map(lambda x:f'{x:+.2f}pt' if pd.notna(x) else '不足')
    view['CMF20']=view.CMF20.map(lambda x:f'{x:+.3f}' if pd.notna(x) else '不足')
    st.dataframe(view[['順位','業種','局面','状態','株価変化','RS変化','RS勢い変化','RS勢い判定','RS平均乖離','CMF20','CMF判定','5日RS','20日RS','60日RS','データ最終日']],use_container_width=True)
    st.caption('RS勢い変化＝選択期間のRS変化率と5営業日前の同じRS変化率との差（ポイント）。±1pt未満は横ばい、±1pt以上は変化、±3pt以上は大きな変化。')
    st.subheader('④ セクターの順位の移り変わり｜色帯')
    sector_heatmap(ranks,table)
    st.markdown('🔴 上位に近い　／　灰色＝中位（6位）　／　🟢 下位に近い')
    st.caption('左が過去、右が直近。直近30営業日について、選択期間のRS変化率を毎日順位付け。薄い空白色は全11業種の比較ができない日です。赤は資金流入そのものではありません。')
    improving=table[ok & (table['RS勢い変化']>=1)].sort_values('RS勢い変化',ascending=False)
    worsening=table[ok & (table['RS勢い変化']<=-1)].sort_values('RS勢い変化')
    st.write('**相対的な勢いが改善：** '+names(improving))
    st.write('**相対的な勢いが悪化：** '+names(worsening))
    flat=table[ok & (table['RS勢い変化'].abs()<1)]
    st.write('**相対的な勢いがほぼ横ばい：** '+names(flat))
    st.markdown('**回復・改善のランキング（現在の強さとは別）**')
    recovery=table.loc[ok & table['RS勢い変化'].notna(),['業種','RS勢い変化','RS勢い判定','RS変化','株価変化','局面']].sort_values('RS勢い変化',ascending=False)
    sector_recovery_bars(recovery)
    st.caption('赤＝改善、緑＝悪化、灰色＝ほぼ横ばい。中央の灰色帯は−1pt超〜+1pt未満。')
    recovery_view=recovery.copy()
    for col,unit in [('RS勢い変化','pt'),('RS変化','%'),('株価変化','%')]:
        recovery_view[col]=recovery_view[col].map(lambda v:f'{v:+.2f}{unit}')
    st.dataframe(recovery_view,use_container_width=True)
    st.caption('選択期間のRS騰落率の5日前との差で並べています。上昇率や将来の上昇確率の順位ではありません。')
    st.subheader('⑤ 市場とセクターの値動きを比較')
    defaults=list(table[ok].head(3).index)
    selected=st.multiselect('表示するセクター',list(SECTORS),default=defaults,key='sector_graph_symbols')
    window=st.slider('グラフの表示本数（営業日）',20,120,60,step=10,key='sector_graph_window')
    plot=prices[['SPY',*selected]].tail(window)
    good=[c for c in plot if plot[c].notna().all()]
    omitted=[c for c in plot if c not in good]
    if omitted: st.warning('表示期間中に欠損があるためグラフから除外：'+', '.join(omitted))
    if good and len(plot)>1:
        norm=plot[good].div(plot[good].iloc[0]).mul(100)
        st.caption(f'{plot.index[0].date()}＝100。全線が同じ日から開始。')
        st.line_chart(norm)
        chosen=[c for c in good if c!='SPY']
        if chosen:
            ratios=rs[chosen]; base=ratios.loc[plot.index[0]]
            scaled=ratios.div(base).mul(100)
            ma=scaled.rolling(20,min_periods=20).mean()
            focus=st.selectbox('RSラインと20日移動平均線を見るセクター',chosen,key='sector_focus')
            st.line_chart(pd.DataFrame({'RS（対SPY）':scaled[focus],'RS20日平均':ma[focus],'基準100':100.0}).loc[plot.index])
            st.caption('RSが上向き＝SPYより強くなる方向。100は表示開始時の相対強度であり、移動平均との比較は過去20営業日を使用。')
    if st.checkbox('市場環境も取得・表示する',value=True,key='sector_macro'):
        macro_data,macro_lines=macro_display(day,prices,ret,now)
    else:
        macro_data,macro_lines=[],['市場環境：表示オフ']
    summary_lines=integrated_market_display(market_diagnosis(prices,ret,metrics,table,macro_data))
    recovery_lines=market_recovery_display(data,prices,ret,rel,macro_data,metrics)
    validation_lines=recovery_validation_display(data,prices,rs,ret,rel,day)
    st.markdown('**ChatGPTへの相談文（コピー）**')
    lines=[f'【米国11セクター比較・相談】 選択日 {anchor}／SPY最終日 {day}／{period}営業日／比較可能 {count}/11',f'SPY {market_return:+.2f}%' if np.isfinite(market_return) else 'SPY不足','株価上昇かつ市場より強い：'+names(pos),'市場より強いが株価上昇なし：'+names(defensive),'市場より弱い：'+names(weak),'買い圧力も一致：'+names(pressure), 'RS勢い改善：'+names(improving),'RS勢い悪化：'+names(worsening),'RS勢いほぼ横ばい：'+names(flat),notice,*macro_lines]
    for t,row in table.iterrows():
        lines.append(f'{t} {row["業種"]}｜株価 {row["株価変化"]:+.2f}%｜RS {row["RS変化"]:+.2f}%｜5日前比 {row["RS勢い変化"]:+.2f}pt（{row["RS勢い判定"]}）｜CMF {row.CMF20:+.3f}（{row["CMF判定"]}）｜{row["状態"]}｜データ日 {row["データ最終日"]}'.replace('nan','不足'))
        v=metrics[t]
        lines.append(f'  局面：{row["局面"]}｜理由：{row["局面理由"]}｜次：{row["次の条件"]}｜確定週 {v["week"]}｜終値 {v["close"]:.2f}｜20/50/200日線 {v["ma20"]:.2f}/{v["ma50"]:.2f}/{v["ma200"]:.2f}｜30週線 {v["wma"]:.2f}｜直近4確定週が30週線超 {"成立" if v["above4"]==1 else "未成立" if v["above4"]==0 else "不足"}｜前週比 {v["w1"]:+.2f}%｜4週前比 {v["w4"]:+.2f}%｜5日株価 {v["ret5"]:+.2f}%｜20日株価 {v["ret20"]:+.2f}%｜20日RS {v["rs20"]:+.2f}%｜RS平均乖離 {v["gap"]:+.2f}%｜RS勢い {v["delta"]:+.2f}pt｜長期RS {v["longrs"]:+.2f}%｜CMF5日前差 {v["cmf_delta"]:+.3f}'.replace('nan','不足'))
    st.code('\n'.join(confirmation_lines+lines+summary_lines+recovery_lines+validation_lines+['相談：市場の強弱とセクターの変化、改善シグナルと統合検証の成績を解説してください。']),language=None)


# ---------- 第11版：第2ステージ限定（独立した資産検証） ----------
STAGE2_RULES={
    '第2ステージのみ': ((),False),
    '第2ステージ＋市場': (('市場',),False),
    '第2ステージ＋RS': (('RS',),False),
    '第2ステージ＋CMF': (('CMF',),False),
    '第2ステージ＋全追加条件': (('市場','RS','CMF'),False),
    '第2ステージ＋Stop': ((),True),
    '第2ステージ＋全追加条件＋Stop': (('市場','RS','CMF'),True),
}

def stage2_series(close):
    """Strict mechanical weekly proxy; no unfinished week or future prices."""
    idx=close.index
    g=close.resample('W-FRI')
    w=g.last().where(g.count()==g.size())
    if len(idx) and idx[0].weekday()!=0: w=w.iloc[1:]
    ma=w.rolling(30,min_periods=30).mean()
    w1=(ma/ma.shift(1)-1)*100; w4=(ma/ma.shift(4)-1)*100
    above=(w>ma).astype(float).where(w.notna()&ma.notna()).rolling(4,min_periods=4).sum()
    known=w.notna()&ma.notna()&w1.notna()&w4.notna()&above.notna()
    state=(above.eq(4)&w1.gt(0)&w4.gt(0)).where(known)
    # Friday-labelled close is only available on/after Friday. Holiday Friday is conservative.
    week=pd.DataFrame({'stage':state,'ma':ma,'w1':w1,'w4':w4,'above':above,'weekclose':w,'week':w.index},index=w.index)
    return week.reindex(idx,method='ffill')


def stage2_label(v):
    return '判定保留' if pd.isna(v) else '第2ステージ条件成立' if bool(v) else '第2ステージ条件外'


def stage2_price_valid(f):
    a=f[['Open','High','Low','Close']]
    return np.isfinite(a).all(axis=1)&a.gt(0).all(axis=1)&f.High.ge(a[['Open','Low','Close']].max(axis=1))&f.Low.le(a[['Open','High','Close']].min(axis=1))


def stage2_portfolio(data,idx,stages,features,start,fee,slots,axes=(),stop_pct=None,initial=10000.):
    """Weekly state from prior close only. One entry per confirmed stage episode.
    Optional filters are entry-only. No future price validity used to select trades.
    All prices are prechecked by caller; individual held bars checked defensively.
    """
    cost=fee/10000.; cash=float(initial); held={}; used=set(); trades=[]; equity=[]; exposure=[]; skipped=0; unknown=0; gaps=0
    frames={t:data[t].reindex(idx) for t in stages}
    first=int(idx.searchsorted(start))
    valid={t:stage2_price_valid(q).to_numpy() for t,q in frames.items()}
    oo={t:q.Open.to_numpy() for t,q in frames.items()}; cc={t:q.Close.to_numpy() for t,q in frames.items()}; ll={t:q.Low.to_numpy() for t,q in frames.items()}
    flags={t:z.stage.to_numpy() for t,z in stages.items()}; ma={t:z.ma.to_numpy() for t,z in stages.items()}
    filt={t:features[t][list(axes)].to_numpy() for t in stages}
    def sell(t,i,p,why):
        nonlocal cash
        z=held.pop(t); proceeds=z['qty']*p*(1-cost); cash+=proceeds
        trades.append({'ETF':t,'判定日':idx[z['i']-1],'買付日':idx[z['i']], '決済日':idx[i], '買付価格':z['entry'],'決済価格':p,'投資額':z['paid'],'損益額':proceeds-z['paid'],'損益率':100*(proceeds/z['paid']-1),'保有営業日':i-z['i']+1,'理由':why})
    def good(v): return pd.notna(v) and bool(v)
    for i in range(first,len(idx)):
        if i==0: raise ValueError('検証開始前の判定日が不足')
        j=i-1
        # Prior session has confirmed stage exit; immediate liquidation at next open.
        for t in stages:
            v=flags[t][j]
            if not good(v): used.discard(t)
            if t in held:
                p=float(oo[t][i]); z=held[t]
                if not np.isfinite(p) or p<=0: raise ValueError(f'{idx[i].date()} {t} 始値不足')
                if stop_pct is not None and p<=z['stop']: sell(t,i,p,'窓開けStop')
                elif not good(v): sell(t,i,p,'第2ステージ終了' if pd.notna(v) else '週足判定不明・撤退')
        opening=cash+sum(z['qty']*float(oo[t][i]) for t,z in held.items())
        # One entry per episode; if filters/slots unavailable, retry while still in Stage 2.
        if i<len(idx)-1:
            for t in sorted(stages):
                if t in used or t in held: continue
                if not good(flags[t][j]): continue
                f=filt[t][j]
                if any(pd.isna(v) for v in f): unknown+=1; continue
                if not all(bool(v) for v in f): continue
                p=float(oo[t][i]); prior=float(cc[t][j])
                if not (np.isfinite(p) and p>0 and prior>ma[t][j] and p>ma[t][j]): gaps+=1; continue
                if len(held)>=slots or cash<=1e-8: skipped+=1; continue
                paid=min(cash,opening/slots); qty=paid/(p*(1+cost)); cash-=paid
                held[t]={'i':i,'entry':p,'qty':qty,'paid':paid,'stop':p*(1-(stop_pct or 0)/100)}; used.add(t)
        for t in list(held):
            z=held[t]
            if not valid[t][i]: raise ValueError(f'{idx[i].date()} {t} 保有中のOHLC異常')
            if stop_pct is not None and ll[t][i]<=z['stop']: sell(t,i,z['stop'],'日中Stop')
        invested=sum(z['qty']*float(cc[t][i]) for t,z in held.items())
        exposure.append((idx[i],100*invested/(cash+invested)))
        if i==len(idx)-1:
            for t in list(held): sell(t,i,float(cc[t][i]),'検証末評価用決済')
        equity.append((idx[i],cash+sum(z['qty']*float(cc[t][i]) for t,z in held.items())))
    return pd.Series(dict(equity),dtype=float),pd.DataFrame(trades),pd.Series(dict(exposure),dtype=float),{'枠待ち日銘柄':skipped,'追加条件不明日銘柄':unknown,'30週線下買付見送り日銘柄':gaps}


def stage2_stats(eq,tr,exposure,initial=10000.):
    days=max(1,(eq.index[-1]-eq.index[0]).days+1); total=eq.iloc[-1]/initial
    returns=eq.pct_change(); returns.iloc[0]=eq.iloc[0]/initial-1
    sd=returns.std(); pnl=tr['損益額'] if not tr.empty else pd.Series(dtype=float)
    loss=-pnl[pnl<0].sum(); gain=pnl[pnl>0].sum()
    return {'資産損益%':100*(total-1),'年率%':100*(total**(365.25/days)-1),'最大DD%':100*(eq/eq.cummax().clip(lower=initial)-1).min(),'平均稼働率%':exposure.mean(),'取引数':len(tr),'利益割合%':100*(pnl>0).mean() if len(pnl) else np.nan,'平均保有日数':tr['保有営業日'].mean() if len(tr) and '保有営業日' in tr else np.nan,'PF':gain/loss if loss>0 else np.nan,'Sharpe(無リスク0)':returns.mean()/sd*np.sqrt(252) if pd.notna(sd) and sd>0 else np.nan}


def stage2_dashboard(anchor,now):
    st.title('第2ステージ限定｜5年間の売買検証')
    st.caption('統合第11版・改善シグナルは入口にしません。米国11セクターETFの研究専用。個別株・旧押し目手法の成績ではありません。')
    st.markdown('**売買の基本ルール**')
    st.write('直近4確定週の終値が各30週線より上、30週線の前週比と4週前比がともにプラスなら、第2ステージ条件成立。正式なワインスタイン法の機械的近似で、もみ合い突破・出来高は必須にしません。第1・3・4の個別分類は行いません。')
    st.write('新規買付は第2ステージ中のみ。前営業日終値と買付日の始値が直近確定30週線を超えることも必要。週足条件終了・不明を認識したら翌営業日始値で全決済。保護Stopは例外としていつでも優先し、同じステージ中は買い直しません。検証開始時に成立中なら買付可。')
    st.caption('週足は金曜ラベルが到来してから利用（休場金曜は次の営業日以降に判定反映）。週の途中で下落しても次の確定週までは週足判定が残ります。未来のステージ終了は予測できず、売却約定が第2ステージ外になることがあります。')
    if st.button('長期データのキャッシュを消去',key='stage2_refresh'):
        sector_download.clear(); st.session_state.pop('stage2_run',None)
    with st.form('stage2_settings'):
        years=st.selectbox('検証期間',[1,3,5],index=2,format_func=lambda v:f'過去{v}年')
        slots=st.selectbox('同時保有上限',[1,3,5,11],index=2)
        stop=st.number_input('固定Stop（購入価格からの下落％）',1.,20.,5.,step=1.)
        fee=st.number_input('片道コスト（bp）',0.,100.,10.,step=5.)
        initial=st.number_input('初期資金（米ドル）',100.,10000000.,10000.,step=100.)
        run=st.form_submit_button('第2ステージ限定の検証を実行')
    if run: st.session_state['stage2_run']=(anchor,years,slots,stop,fee,initial)
    saved=st.session_state.get('stage2_run')
    if not saved or saved[0]!=anchor:
        st.info('設定を確認して実行してください。5年を初期選択しています。'); return
    _,years,slots,stop,fee,initial=saved
    through=min(anchor,confirmed_through(now,'SPY'))
    with st.spinner('SPYと11セクターの長期データ取得・検証中'):
        data,errors=sector_download(through,int(years)*366+460)
    if any(t not in data or data[t].empty for t in ['SPY',*SECTORS]):
        st.error('全12銘柄の取得が必要です。欠損銘柄：'+', '.join(t for t in ['SPY',*SECTORS] if t not in data or data[t].empty)); return
    prices,rs,ret,rel,*_=sector_calculate(data,through,20); idx=prices.index
    end=idx[-1]; start=end-pd.DateOffset(years=int(years)); ix=idx[idx>=start]
    if len(ix)<2 or idx[0]>start-pd.Timedelta(days=400): st.error('検証期間または準備期間の不足。成績は表示しません。'); return
    # Reject incomplete OHLC across universe during research interval; no cherry-picked omission.
    missing={t:int((~stage2_price_valid(data[t].reindex(ix))).sum()) for t in ['SPY',*SECTORS]}
    if any(missing.values()): st.error('検証期間のOHLC欠損・異常のため保留：'+str({t:n for t,n in missing.items() if n})); return
    stages={t:stage2_series(prices[t]) for t in SECTORS}; features=combined_features(data,prices,rs,ret,rel)
    st.caption(f'検証期間 {start.date()}〜{end.date()}／最初の取引日 {ix[0].date()}／{len(ix)}営業日／データ上限 {through}／準備開始 {idx[0].date()}。SPY取得日を営業日基準とし、取引所カレンダーとの独立照合は未実施。')
    if end.date()!=anchor: st.warning('選択日とSPY最終日が異なります。実際の検証終了日は上記です。')
    st.caption('市場・RS・CMFは買付時のみ追加確認（既存第10版と同じ基準）。RS：20日RSと長期RSともに正。CMF：−0.05以上（中立含む）。市場：SPYの上昇または急落後反発。保有中の追加条件悪化は単独では撤退にしません。')
    st.caption('信用なし、端株可、始値時点資産を最大枠で均等配分。枠不足はコード順、空き次第再確認。期末は全方式を終値で評価用決済。固定Stopは窓開け時は始値、日中はStop価格と仮定。現金金利・税・為替・追加スリッページなし。')
    rows=[]; curves={}; exps={}; trades=[]; annual=[]; infos={}
    with st.spinner('7つの第2ステージ限定方式を同じ条件で比較中'):
        for name,(axes,stopped) in STAGE2_RULES.items():
            eq,tr,exp,info=stage2_portfolio(data,idx,stages,features,start,float(fee),int(slots),axes,float(stop) if stopped else None,float(initial))
            curves[name]=eq; exps[name]=exp; infos[name]=info
            rows.append({'方式':name,**stage2_stats(eq,tr,exp,float(initial))})
            if not tr.empty: trades.append(tr.assign(方式=name))
    cost=float(fee)/10000; q=data['SPY'].reindex(ix); spy=float(initial)*q.Close/(q.Open.iloc[0]*(1+cost)); spy.iloc[-1]*=1-cost
    tr=pd.DataFrame([{'損益額':spy.iloc[-1]-initial,'保有営業日':len(ix)}]); curves['SPY継続保有']=spy; exps['SPY継続保有']=pd.Series(100.,index=ix)
    rows.append({'方式':'SPY継続保有',**stage2_stats(spy,tr,exps['SPY継続保有'],float(initial))})
    table=pd.DataFrame(rows); st.subheader('① 資産全体の成績'); st.dataframe(table.round(3),hide_index=True,use_container_width=True)
    st.line_chart(pd.DataFrame(curves)); st.caption('最大DDは終値資産の最高値からの下落。平均稼働率は日々の終値時点（期末評価決済前）の投資額割合。PFは利益総額÷損失総額、損失ゼロは不足表示。Sharpeは日次変化率・無リスク金利0の参考値。')
    st.subheader('② 年別の資産成績（途中年を含む）')
    for name,eq in curves.items():
        prior=float(initial)
        for year,group in eq.groupby(eq.index.year):
            annual.append({'方式':name,'年':year,'損益%':100*(group.iloc[-1]/prior-1)}); prior=group.iloc[-1]
    at=pd.DataFrame(annual); st.dataframe(at.pivot(index='方式',columns='年',values='損益%').round(2),use_container_width=True)
    st.subheader('③ 現在の第2ステージ判定')
    cur=[]
    for t,s in stages.items():
        v=s.iloc[-1]; f=features[t].iloc[-1]
        cur.append({'ETF':t,'業種':SECTORS[t],'判定':stage2_label(v.stage),'確定週':str(pd.Timestamp(v.week).date()) if pd.notna(v.week) else '不足','週終値':v.weekclose,'30週線':v.ma,'前週比%':v.w1,'4週前比%':v.w4,'30週線上の週数/4':v.above,'日足終値':prices[t].iloc[-1],'市場':f['市場'],'RS':f['RS'],'CMF':f['CMF']})
    ct=pd.DataFrame(cur); st.dataframe(ct.round(3),hide_index=True,use_container_width=True)
    focus=st.selectbox('第2ステージ期間を視覚確認するETF',list(SECTORS),index=6,key='stage2_focus')
    z=stages[focus].loc[ix]; p=prices[focus].loc[ix]; st.line_chart(pd.DataFrame({'終値':p,'30週線（確定値）':z.ma,'第2ステージ部分':p.where(z.stage.eq(True))}))
    st.caption('第2ステージの部分だけ別線で表示。週足の判定であり、当日の新規買付確定ではありません。')
    trall=pd.concat(trades,ignore_index=True) if trades else pd.DataFrame()
    with st.expander('④ 取引明細・データ確認'):
        st.dataframe(trall.round(3),hide_index=True,use_container_width=True)
        st.dataframe(pd.DataFrame(infos).T,use_container_width=True)
        coverage=pd.DataFrame({t:{'判定可能日':int(s.loc[ix].stage.notna().sum()),'第2ステージ日':int(s.loc[ix].stage.eq(True).sum()),'OHLC異常日':missing[t]} for t,s in stages.items()}).T
        st.dataframe(coverage,use_container_width=True)
        st.download_button('取引明細CSV',trall.to_csv(index=False).encode('utf-8-sig'),'stage2_trades.csv','text/csv')
        st.download_button('日次資産・稼働率CSV',pd.concat({'資産':pd.DataFrame(curves),'稼働率':pd.DataFrame(exps)},axis=1).to_csv().encode('utf-8-sig'),'stage2_equity.csv','text/csv')
    st.subheader('⑤ ChatGPTへの相談文（コピー）')
    lines=[f'【第2ステージ限定検証・第11版】{start.date()}〜{end.date()}／{len(ix)}営業日／資金{initial:.0f}ドル／最大{slots}枠／Stop{stop:.1f}%／片道{fee:.1f}bp','第2ステージ代理：直近4確定週が各30週線超・30週線前週比と4週前比が正。翌日始値買付・週足条件終了後翌始値決済。追加条件は入口だけ。同一ステージ1回。期末評価用決済。']
    for r in rows: lines.append('／'.join(f'{k} {v:.3f}' if isinstance(v,(float,np.floating)) and np.isfinite(v) else f'{k} {v}' for k,v in r.items()).replace('nan','不足'))
    lines+=['年別 '+str(r) for r in annual]+['現在 '+str(r) for r in cur]+['判定可能日 '+str({t:int(s.loc[ix].stage.notna().sum()) for t,s in stages.items()}),'OHLC異常日 '+str(missing),'研究用。税・為替・実約定未反映。条件の最適化・未知期間での検証は未実施。','相談：第2ステージ限定の投資成績、条件追加・Stopの効果、資金稼働率を確認してください。']
    st.code('\n'.join(lines),language=None)


# ---------- 第12版：上昇確認・日週足の矛盾・決算前の手仕舞い ----------
def confirmation_cloud(q):
    # 26 bars forward on the chart = past values shifted into the current row.
    def mid(n): return (q.High.rolling(n,min_periods=n).max()+q.Low.rolling(n,min_periods=n).min())/2
    a=((mid(9)+mid(26))/2).shift(26); b=mid(52).shift(26)
    return pd.DataFrame({'終値':q.Close,'雲上限':pd.concat([a,b],axis=1).max(axis=1,skipna=False),'雲下限':pd.concat([a,b],axis=1).min(axis=1,skipna=False)},index=q.index)


def confirmation_week(q):
    g=q.resample('W-FRI'); w=g.agg({'High':'max','Low':'min','Close':'last'})
    good=q[['High','Low','Close']].notna().all(axis=1).resample('W-FRI').sum().eq(g.size())&g.size().gt(0)
    w=w.where(good,axis=0).loc[:q.index[-1]]
    if q.index[0].weekday()!=0: w=w.iloc[1:]
    return w


def confirmation_trend(q, bench=None):
    # None=unknown, False=failed. Preserve gaps on the reference trading calendar.
    if q is None or q.empty: return None
    q=q.copy(); valid=stage2_price_valid(q); q=q.where(valid,axis=0)
    p=q.Close; w=confirmation_week(q); dc=confirmation_cloud(q); wc=confirmation_cloud(w)
    stage=stage2_series(p).iloc[-1]; close=p.iloc[-1]; ma50=p.rolling(50).mean(); m=ma50.iloc[-1]; prev=ma50.shift(5).iloc[-1]; ret=(p/p.shift(20)-1).iloc[-1]*100
    def flag(vals, test): return bool(test) if all(np.isfinite(v) for v in vals) else None
    def cloud_check(frame, value):
        top=frame['雲上限'].iloc[-1] if len(frame) else np.nan; low=frame['雲下限'].iloc[-1] if len(frame) else np.nan
        return flag([value,top,low],value>top),top,low
    dw,dt,dl=cloud_check(dc,close); ww,wt,wl=cloud_check(wc,w.Close.iloc[-1] if len(w) else np.nan)
    # Also compare current daily close against the last confirmed weekly cloud, to detect deterioration within the week.
    curw=flag([close,wt],close>wt)
    checks={'第2ステージ（確定週）':None if pd.isna(stage.stage) else bool(stage.stage),'週足終値が雲の上':ww,'現在値が確定週の雲の上':curw,'日足終値が雲の上':dw,'50日線より上・50日線上向き':flag([close,m,prev],close>m and m>prev),'20日株価プラス':flag([ret],ret>0)}
    cm=sector_cmf(q).iloc[-1]; checks['CMF売り圧力警戒なし']=flag([cm],cm>=-.05)
    rr=np.nan
    if bench is not None:
        b=bench.reindex(p.index); ratio=p/b.where(b>0); rr=(ratio/ratio.shift(20)-1).where(ratio.rolling(21).count().eq(21)).iloc[-1]*100
        checks['20日RSプラス']=flag([rr],rr>0)
    dc['50日線']=ma50; wc['30週線']=w.Close.rolling(30).mean()
    return dict(checks=checks,close=close,stage=stage,dc=dc,wc=wc,dt=dt,dl=dl,wt=wt,wl=wl,week=str(w.index[-1].date()) if len(w) else '不足',ret=ret,rs=rr,cmf=cm,ma50=m,day=str(q.index[-1].date()))


def confirmation_status(checks):
    if any(v is None for v in checks.values()): return '判定保留'
    return '上昇確認済み' if all(checks.values()) else '上昇確認待ち'


def confirmation_text(x):
    return '未確認' if x is None else '成立' if x else '未成立'


def confirmation_position(c,top,bottom):
    if not all(np.isfinite(v) for v in (c,top,bottom)): return 'データ不足'
    return '雲の上' if c>top else '雲の下（頭上に雲）' if c<bottom else '雲の中・境界'


def confirmation_graph(frame, ma, n=60):
    # White chart, continuous cloud fill only for adjacent valid observations.
    z=frame.tail(n); vals=z.to_numpy(dtype=float); good=vals[np.isfinite(vals)]
    if len(z)<2 or not len(good): return
    lo=float(good.min()); hi=float(good.max()); span=max(hi-lo,abs(hi)*.01,.001)
    def x(i): return 12+288*i/(len(z)-1)
    def y(v): return 190-170*(v-lo)/span
    parts=['<svg viewBox="0 0 360 225" style="width:100%;max-width:750px" xmlns="http://www.w3.org/2000/svg">','<rect width="360" height="225" fill="white"/>']
    for a in (0,.25,.5,.75,1):
        v=lo+span*a; yy=y(v); parts.append(f'<path d="M12 {yy:.2f} H300" stroke="#e5e7eb"/><text x="305" y="{yy+4:.2f}" font-size="9" fill="#222">{v:.1f}</text>')
    top=z['雲上限'].to_numpy(); low=z['雲下限'].to_numpy()
    for i in range(1,len(z)):
        if np.isfinite([top[i-1],top[i],low[i-1],low[i]]).all():
            pts=' '.join(f'{xx:.2f},{yy:.2f}' for xx,yy in [(x(i-1),y(top[i-1])),(x(i),y(top[i])),(x(i),y(low[i])),(x(i-1),y(low[i-1]))]); parts.append(f'<polygon points="{pts}" fill="#c4b5fd" opacity=".62"/>')
    for col,color in [('雲上限','#8b5cf6'),('雲下限','#8b5cf6'),(ma,'#2563eb'),('終値','#111827')]:
        v=z[col].to_numpy()
        for i in range(1,len(z)):
            if np.isfinite([v[i-1],v[i]]).all(): parts.append(f'<path d="M{x(i-1):.2f} {y(v[i-1]):.2f} L{x(i):.2f} {y(v[i]):.2f}" stroke="{color}" stroke-width="{2 if col=="終値" else 1}" fill="none"/>')
    parts.append(f'<text x="12" y="209" font-size="10" fill="#222">{z.index[0].date()}</text><text x="300" y="209" text-anchor="end" font-size="10" fill="#222">{z.index[-1].date()}</text></svg>')
    embed_html('<body style="margin:0;background:white">'+''.join(parts),height=240,scrolling=False)


def confirmation_sector_rows(data,prices):
    out={}
    for t in SECTORS:
        f=data.get(t)
        out[t]=confirmation_trend(f.reindex(prices.index),prices.SPY) if f is not None else None
    return out


def confirmation_sector_display(data,prices):
    st.subheader('① 新・上昇確認セクター（購入先の絞り込み）')
    st.caption('絶対上昇（第2・30週線・日週雲・上向き50日線・20日株価）とRS・CMFを分離。厳格方式はRSプラスも必須、RS参考方式は絶対上昇とCMF−0.05以上を必須としRSは参考。')
    results=confirmation_sector_rows(data,prices); rows=[]; lines=['【第16版・セクター上昇確認】']
    for t,a in results.items():
        checks=a['checks'] if a else {'データ取得':None}; status=confirmation_status(checks)
        absolute={n:v for n,v in checks.items() if n not in ('20日RSプラス','CMF売り圧力警戒なし')}
        if a is not None:
            abv=None if not np.isfinite([a['close'],a['stage'].ma]).all() else bool(a['close']>a['stage'].ma)
            absolute['現在値が30週線の上']=abv; checks=dict(checks,**{'現在値が30週線の上':abv}); status=confirmation_status(checks)
        ref={n:v for n,v in checks.items() if n!='20日RSプラス'}
        if checks.get('20日RSプラス') is None: ref['RSデータ確認']=None
        failed='、'.join(k+'：'+confirmation_text(v) for k,v in checks.items() if v is not True) or 'なし'
        rows.append({'ETF':t,'業種':SECTORS[t],'上昇確認':status,'絶対上昇':confirmation_status(absolute),'RS参考方式':confirmation_status(ref),'CMF':confirmation_text(checks.get('CMF売り圧力警戒なし')),'第2ステージ':confirmation_text(checks.get('第2ステージ（確定週）')),'週足の雲':confirmation_text(checks.get('週足終値が雲の上')),'日足の雲':confirmation_text(checks.get('日足終値が雲の上')),'20日RS%':a['rs'] if a else np.nan,'未成立・未確認':failed})
        lines.append(f'{t} {SECTORS[t]}｜厳格 {status}／絶対上昇 {confirmation_status(absolute)}／RS参考 {confirmation_status(ref)}｜{failed}'+(f'｜確定週 {a["week"]}／週雲上限 {a["wt"]:.2f}／日雲上限 {a["dt"]:.2f}／終値 {a["close"]:.2f}' if a else ''))
    table=pd.DataFrame(rows); good=table.loc[table['上昇確認']=='上昇確認済み','ETF'].tolist()
    st.write('**上昇確認済み：** '+('、'.join(good) if good else 'なし（無理に選ばない）'))
    st.dataframe(table,hide_index=True,use_container_width=True)
    focus=st.selectbox('雲と株価を確認するセクター',list(SECTORS),key='v12_sector_cloud')
    a=results[focus]
    if a:
        st.write('週足（確定週）'); confirmation_graph(a['wc'],'30週線',52)
        st.write('日足'); confirmation_graph(a['dc'],'50日線',80)
        st.caption('黒＝終値、紫＝雲、青＝移動平均線。雲は先行スパンを26本先にずらした現在位置。週足は金曜ラベル確定分のみ。')
    return lines


def confirmation_deadline(day, earnings, before, minimum):
    if earnings is None: return None,None,None
    deadline=earnings-timedelta(days=before)
    while deadline.weekday()>=5: deadline-=timedelta(days=1)
    remaining=(deadline-day).days
    return deadline,remaining,remaining>=minimum


def confirmation_personal(d,day,us,symbol,now):
    st.subheader('第16版｜購入前の確認（騙し・決算リスクを減らす）')
    st.caption('上昇が明確になるまで待つ方針。追加条件は独自の保守的な初期設定で、検証済みの優位性ではありません。')
    k='v12_'+symbol+'_'+str(day)+'_'; sector=None; bench=None; sec=None; market_ok=None
    try:
        b=load('SPY' if us else '1306.T',day,day).loc[:pd.Timestamp(day)]
        if b.index[-1].date()==day:
            bench=b.Close; m50=bench.rolling(50).mean().iloc[-1]; m200=bench.rolling(200).mean().iloc[-1]; r20=(bench/bench.shift(20)-1).iloc[-1]*100
            if np.isfinite([m50,m200,r20]).all(): market_ok=bool(bench.iloc[-1]>m50 and bench.iloc[-1]>m200 and r20>0)
    except Exception: pass
    if us:
        selected=st.selectbox('所属セクター（企業情報で確認して選択）',['未確認',*SECTORS],format_func=lambda t:t+' '+SECTORS[t] if t in SECTORS else t,key=k+'sector')
        if selected in SECTORS and st.checkbox('この銘柄の所属セクターを分析日時点の情報で確認済み',key=k+'sector_verified'):
            sector=selected
            try:
                if bench is not None: sec=confirmation_trend(load(sector,day,day).reindex(bench.index),bench)
            except Exception: pass
    else: st.info('日本株の所属業種ETFの対応表は未実装です。この版ではセクター確認を保留し、新規購入条件成立にしません。')
    q=d.reindex(bench.index[bench.index>=d.index[0]]) if bench is not None else d
    a=confirmation_trend(q)
    checks=dict(a['checks']) if a else {'個別株データ':None}
    if bench is None: checks['市場データ同日確認']=None
    rs_required=st.checkbox('所属セクターのRSプラスも必須（初期値：従来の厳格方式）',value=True,key=k+'rs_required')
    if sec is not None:
        sc=dict(sec['checks']); sc['現在値が30週線の上']=None if not np.isfinite([sec['close'],sec['stage'].ma]).all() else bool(sec['close']>sec['stage'].ma)
        sec['checks']=sc
        absolute={n:v for n,v in sc.items() if n not in ('20日RSプラス','CMF売り圧力警戒なし')}
        st.write('業種の絶対上昇：'+confirmation_status(absolute)+'／RS：'+confirmation_text(sc.get('20日RSプラス'))+'／CMF：'+confirmation_text(sc.get('CMF売り圧力警戒なし')))
        sec['entry_checks']={n:v for n,v in sc.items() if rs_required or n!='20日RSプラス'}
        if sc.get('20日RSプラス') is None: sec['entry_checks']['RSデータ確認']=None
        sc=sec['entry_checks']; checks['所属セクターの上昇確認']=None if any(v is None for v in sc.values()) else all(sc.values())
    else: checks['所属セクターの上昇確認']=None
    st.caption('RS参考方式でも業種の絶対上昇・CMFは必須。RSが未確認なら保留。方式の有効性は研究段階。')
    # Market context is a configurable separate gate, default ON for conservative entry.
    require_market=st.checkbox('市場全体も上昇確認（50・200日線超、20日株価プラス）を必須にする',value=True,key=k+'market')
    if require_market: checks['市場全体の上昇確認']=market_ok
    st.write('**決算前の手仕舞い予定**')
    confirmed=st.checkbox('企業IR等で次回決算日を確認済み（過去日分析では当時公表済みの日付のみ）',key=k+'earn_known')
    earnings=None
    if confirmed:
        entered=st.text_input('確認した決算発表日（YYYY-MM-DD・取引所の日付）',value='',key=k+'earn')
        try: earnings=datetime.strptime(entered.strip(),'%Y-%m-%d').date()
        except ValueError: st.warning('決算発表日をYYYY-MM-DDで入力してください。')
    before=st.number_input('決算の何暦日前までに手仕舞うか',min_value=1,max_value=30,value=3,key=k+'before')
    minimum=st.number_input('購入に必要な手仕舞い期限までの最低残り暦日',min_value=1,max_value=60,value=7,key=k+'minimum')
    deadline,remaining,earn_ok=confirmation_deadline(day,earnings,int(before),int(minimum)); checks['決算前に取引できる日数']=earn_ok
    if deadline is not None: st.write(f'決算 {earnings}／手仕舞い期限 {deadline}／あと {remaining} 暦日。休場ならそれより前の取引日までに手仕舞う。決算日変更は再確認。')
    else: st.warning('決算日未確認：購入判定保留。企業IRで確認してください。')
    st.caption('初期設定は決算3暦日前までに手仕舞い、期限まで7暦日以上ある場合のみ新規購入。曜日のみ補正、取引所の祝日・発表時刻は自動確認しません。最高値の予測ではありません。翌営業日に買う場合は、実際の始値・残り日数・条件を再確認してください。')
    st.write('市場全体：'+confirmation_text(market_ok)+'／所属セクター：'+(sector or '未確認'))
    if a:
        st.write(f'**週足（{a["week"]}）**：{confirmation_position(float(a["wc"]["終値"].iloc[-1]) if len(a["wc"]) else np.nan,a["wt"],a["wl"])}／雲上限 {a["wt"]:.2f}／現在値 {a["close"]:.2f}')
        confirmation_graph(a['wc'],'30週線',52)
        st.write(f'**日足（{a["day"]}）**：{confirmation_position(a["close"],a["dt"],a["dl"])}／雲上限 {a["dt"]:.2f}')
        confirmation_graph(a['dc'],'50日線',80)
        st.caption('黒＝終値、紫＝雲、青＝移動平均線。週足の雲は最後の確定週の位置を使用。日足・週足の矛盾を確認します。')
        if a['checks'].get('日足終値が雲の上') is True and a['checks'].get('週足終値が雲の上') is False: st.error('日足は良好でも週足の雲が抵抗になる可能性：新規購入を見送る条件です。')
    if a and sec and bench is not None:
        long_checks=[a['checks'].get('第2ステージ（確定週）'),a['checks'].get('週足終値が雲の上'),a['checks'].get('現在値が確定週の雲の上'),sec['checks'].get('第2ステージ（確定週）'),sec['checks'].get('週足終値が雲の上'),sec['checks'].get('現在値が確定週の雲の上'),sec['checks'].get('現在値が30週線の上')]
        if np.isfinite([a['close'],a['stage'].ma,bench.iloc[-1],bench.rolling(200).mean().iloc[-1]]).all():
            long_checks.extend([bool(a['close']>a['stage'].ma),bool(bench.iloc[-1]>bench.rolling(200).mean().iloc[-1])])
        else: long_checks.append(None)
        st.info('長期構造の監視参考：'+('維持・短期条件回復を待つ（購入許可ではない）' if all(v is True for v in long_checks) else '判定保留' if any(v is None for v in long_checks) else '構造条件外・監視再確認'))
    if sec:
        with st.expander('所属セクターの判断理由'):
            st.write(f'{sector}：{confirmation_status(sec["checks"])}／20日株価 {sec["ret"]:+.2f}%／RS {sec["rs"]:+.2f}%')
            for n,v in sec['checks'].items(): st.write(n+'：'+confirmation_text(v))
    for n,v in checks.items(): st.write(('✅ ' if v is True else '⏸️ ' if v is None else '⚠️ ')+n+'：'+confirmation_text(v))
    lines=['【第16版・上昇確認と決算前手仕舞い】',f'所属セクター {sector or "未確認"}／RS必須 {rs_required}／市場必須 {require_market}／市場 {confirmation_text(market_ok)}',f'決算 {earnings or "未確認"}／手仕舞い期限 {deadline or "未確認"}／残り暦日 {remaining}／設定 {before}日前・最低{minimum}日',*(n+'：'+confirmation_text(v) for n,v in checks.items())]
    if a: lines.append(f'個別株 日雲上限 {a["dt"]:.2f}／週雲上限 {a["wt"]:.2f}／確定週 {a["week"]}／現在値 {a["close"]:.2f}')
    if sec: lines+=['所属セクター '+n+'：'+confirmation_text(v) for n,v in sec['checks'].items()]
    return checks,lines,deadline,remaining,a,sec


def entry13_setups(d, us=False, research=False, diagnostics=False):
    """Strict price setups using only rows available at the signal close."""
    names=('押し目','好条件の上抜け')
    def empty(reason, status='判定保留'):
        return dict(status=status, reason=reason, level=None, floor=None, cap=None, stop=None, resistance=None, detail='')
    out={n:empty('有効な日足125本が必要です。') for n in names}
    raw={n:None for n in names}
    details={n:[] for n in names}
    def finish(): return (raw,out,details) if diagnostics else (raw,out) if research else out
    if len(d)<125: return finish()
    q=d.tail(125).copy()
    if not stage2_price_valid(q).all():
        out={n:empty('直近125本のOHLCに欠損・異常があります。') for n in names}; return finish()
    c=q.Close; high=q.High; low=q.Low; o=q.Open; last=float(c.iloc[-1]); prev=float(high.iloc[-2]);
    ma20=c.rolling(20).mean(); ma50=c.rolling(50).mean()
    tr=pd.concat([high-low,(high-c.shift()).abs(),(low-c.shift()).abs()],axis=1).max(axis=1)
    atr=float(tr.iloc[-15:-1].mean())
    bullish=bool(last>o.iloc[-1] and last>prev and high.iloc[-1]>low.iloc[-1] and (last-low.iloc[-1])/(high.iloc[-1]-low.iloc[-1])>=.6)
    def result(level, floor, cap, stop, resistance, detail, signal, why, limits):
        if resistance is not None:
            # Require 1.5R of room to the known prior high; cap adjusted accordingly.
            limits["上値余地1.5R"]=(resistance+1.5*stop)/2.5
            cap=min(cap,limits["上値余地1.5R"])
        limits["損失幅5%"] = stop/.95
        cap=min(cap,stop/.95)  # maximum initial loss width 5%, before gaps/costs
        status='購入候補' if signal and floor<=last<=cap and stop<floor else '監視'
        if signal and (last>cap or cap<floor or stop>=floor):
            status='見送り'; why+='／高値追い・損失幅・上値余地のいずれかが上限外。'
        elif signal and last<floor: why+='／反発水準未回復。'
        return dict(status=status,reason=why,level=float(level),floor=float(floor),cap=float(cap),stop=float(stop),resistance=resistance,detail=detail,raw_signal=bool(signal and last>=floor),limits=limits)
    # Pullback: touch within 1% of an upward MA, close above it, then rebound within 3 bars.
    options=[]
    for label,m in [('20日線',ma20),('50日線',ma50)]:
        level=float(m.iloc[-1]);
        if not level>m.iloc[-6]: continue
        for j in range(len(q)-3,len(q)):
            base=float(m.iloc[j]);
            if not base>m.iloc[j-5] or not .99*base<=low.iloc[j]<=1.01*base or not (c.iloc[j:]>=m.iloc[j:]).all(): continue
            stop=float(low.iloc[j:].min())*.998
            resistance=float(high.iloc[j-20:j].max())
            floor=max(level,prev); cap=min(level*1.02,prev*1.01,level+atr)
            options.append(result(level,floor,cap,stop,resistance,f'{label}・接近日 {q.index[j].date()}／直近20本の接近前高値 {resistance:.2f}',bullish,'支持線接近後、陽線・前日高値超・日中上側40%で引ける確認。' if bullish else '支持線に接近済み。陽線・前日高値超・日中上側40%の反発待ち。',{'支持線2%':level*1.02,'前日高値1%':prev*1.01,'1ATR':level+atr}))
    details[names[0]]=options
    if options:
        candidates=[x for x in options if x['raw_signal']]
        if candidates: raw[names[0]]=min(candidates,key=lambda x:abs(last-x['level']))
        rank={'購入候補':0,'監視':1,'見送り':2}; out[names[0]]=min(options,key=lambda x:(rank[x['status']],abs(last-x['level'])))
    else:
        levels=[f'{n} {m.iloc[-1]:.2f}' for n,m in [('20日線',ma20),('50日線',ma50)] if m.iloc[-1]>m.iloc[-6]]
        out[names[0]]=empty('上向き支持線への接近待ち。'+('／'.join(levels) or '上向き支持線なし')+'（安値±1%以内）','待ち')
    # Breakout: tight 10-day base, prior 20-day high; normal-session volume required on breakout.
    # Retest at most five sessions later: no intervening close below pivot.
    breaks=[]; missing_volume=False
    for j in range(len(q)-6,len(q)):
        pivot=float(high.iloc[j-20:j].max()); base_low=float(low.iloc[j-10:j].min()); width=float(high.iloc[j-10:j].max()/base_low-1)
        if width>.08 or c.iloc[j]<=pivot or c.iloc[j]<=o.iloc[j] or high.iloc[j]<=low.iloc[j] or (c.iloc[j]-low.iloc[j])/(high.iloc[j]-low.iloc[j])<.7: continue
        if us and us_short_session(q.index[j]): continue
        hist=q.iloc[:j]; hist=hist.loc[[not us_short_session(x) for x in hist.index]] if us else hist
        vv=hist.Volume.tail(20); vol=q.Volume.iloc[j]
        if len(vv)!=20 or not np.isfinite(vv).all() or not (vv>0).all() or not np.isfinite(vol) or vol<=0:
            missing_volume=True; continue
        vr=float(vol/vv.mean())
        if vr<1.5: continue
        if not (c.iloc[j:]>=pivot).all(): continue
        retest=j<len(q)-1 and .99*pivot<=low.iloc[-1]<=1.01*pivot
        signal=(j==len(q)-1) or (retest and bullish)
        # A close above pivot is not a permission to chase: require within 1% and <=1 ATR.
        stop=(float(min(low.iloc[-1],pivot)) if retest else float(min(low.iloc[j],pivot)))*.998
        floor=max(pivot,prev) if retest else pivot
        cap=min(pivot*1.01,pivot+atr)
        older=high.iloc[:j-20]; higher=older[older>max(pivot,last)]
        resistance=float(higher.min()) if len(higher) else None
        detail=f'上抜け日 {q.index[j].date()}／上抜け水準 {pivot:.2f}／10日値幅 {width*100:.2f}%／出来高 {vr:.2f}倍／'+('上抜け後の再接近' if retest else '上抜け当日' if j==len(q)-1 else '再接近待ち')
        breaks.append(result(pivot,floor,cap,stop,resistance,detail,signal,'狭いもみ合い・20日高値突破・出来高確認。'+('上抜け当日または再接近から反発。' if signal else '上抜け水準への再接近・反発を待つ。'),{'上抜け1%':pivot*1.01,'1ATR':pivot+atr}))
    details[names[1]]=breaks
    if breaks:
        candidates=[x for x in breaks if x['raw_signal']]
        if candidates: raw[names[1]]=min(candidates,key=lambda x:abs(last-x['level']))
        rank={'購入候補':0,'監視':1,'見送り':2}; out[names[1]]=min(breaks,key=lambda x:(rank[x['status']],abs(last-x['level'])))
    else: out[names[1]]=empty('狭いもみ合い（10日幅8%以内）・直前20日高値超・陽線・出来高1.5倍を待つ。短縮取引日は新規上抜け判定外。','判定保留' if missing_volume else '待ち')
    return finish()


def entry13_assess(setup, entry, stop, cap, qty, unit, fx, trend_floor):
    if setup['status']!='購入候補': return setup['status'],setup['reason']
    if trend_floor is None: return '判定保留','週足・日足の必要価格が不足。'
    floor=max(setup['floor'],trend_floor)
    limit=min(setup['cap'],cap,stop/.95)
    if setup['resistance'] is not None: limit=min(limit,(setup['resistance']+1.5*stop)/2.5)
    if not (entry>trend_floor and floor<=entry<=limit and stop<=setup['stop']+1e-9 and stop<entry):
        return '見送り',f'想定買値は {floor:.4f}〜{limit:.4f} の範囲・雲等より上、撤退価格は {setup["stop"]:.4f} 以下が必要。高値追い・狭すぎるStop・損失幅超過を禁止。'
    if fx is None or not np.isfinite(fx) or fx<=0: return '判定保留','為替不足。'
    if qty<unit: return '見送り','許容損失・資金に対して最低売買単位に届きません。'
    return '購入条件成立',setup['reason']+f'／想定買値 {entry:.4f} は自動上限 {limit:.4f} 以内。翌営業日の始値と条件を再確認。'



# ---------- 第14版：厳選エントリー・判断ミス削減の検証 ----------
AUDIT14_RULES = {
    'A 日足だけ（比較専用）': (),
    'B 第2ステージ': ('stage',),
    'C 市場・業種・上昇確認': ('stage','context'),
    'D 日足・週足の雲追加': ('stage','context','cloud'),
    'E 高値追い防止追加': ('stage','context','cloud','guard'),
    'F E＋構造的Stop': ('stage','context','cloud','guard'),
    'G F＋決算前手仕舞い': ('stage','context','cloud','guard','earn'),
}

@st.cache_data(ttl=3600, show_spinner=False)
def audit14_download(ticker, day, years):
    import yfinance as yf
    args=dict(start=day-timedelta(days=years*366+820),end=day+timedelta(days=1),interval='1d',auto_adjust=True,timeout=20)
    try:
        return clean_quotes(yf.download(ticker,**args,progress=False,threads=False),ticker)
    except Exception:
        return clean_quotes(yf.Ticker(ticker).history(**args,raise_errors=True),ticker)


def audit14_features(q, bench=None):
    # All series are aligned to the SPY session index. Friday labels only after Friday.
    q=q.where(stage2_price_valid(q),axis=0); p=q.Close; idx=p.index
    stage=stage2_series(p); ma=p.rolling(50).mean(); ret=p/p.shift(20)-1; cm=sector_cmf(q)
    dc=confirmation_cloud(q); w=confirmation_week(q); wc=confirmation_cloud(w).reindex(idx,method='ffill')
    def flag(test,*vals):
        return test.astype(float).where(pd.concat(vals,axis=1).apply(np.isfinite).all(axis=1))
    z=pd.DataFrame(index=idx)
    z['stage']=flag(stage.stage.eq(True)&p.gt(stage.ma),stage.stage.astype(float),p,stage.ma)
    z['trend']=flag(p.gt(ma)&ma.gt(ma.shift(5))&ret.gt(0)&cm.ge(-.05),p,ma,ma.shift(5),ret,cm)
    z['daycloud']=flag(p.gt(dc['雲上限']),p,dc['雲上限'],dc['雲下限'])
    z['weekcloud']=flag(wc['終値'].gt(wc['雲上限'])&p.gt(wc['雲上限']),p,wc['終値'],wc['雲上限'],wc['雲下限'])
    z['ma30']=stage.ma; z['floor']=pd.concat([stage.ma,ma,dc['雲上限'],wc['雲上限']],axis=1).max(axis=1,skipna=False)
    if bench is not None:
        ratio=p/bench.where(bench>0); rs=(ratio/ratio.shift(20)-1).where(ratio.rolling(21).count().eq(21))
        z['rs']=flag(rs.gt(0),rs)
    return z


def audit14_and(*values):
    # Unknown is distinct from known rejection, even when another condition fails.
    return np.nan if any(pd.isna(x) for x in values) else bool(all(values))


def audit14_calendar(frame):
    if not {'known_date','earnings_date'}.issubset(frame.columns):
        raise ValueError('CSVには known_date,earnings_date が必要です。')
    x=frame[['known_date','earnings_date']].copy()
    for c in x:
        if not x[c].astype(str).str.fullmatch(r'\d{4}-\d{2}-\d{2}').all(): raise ValueError('日付はYYYY-MM-DD形式です。')
        x[c]=pd.to_datetime(x[c],format='%Y-%m-%d',errors='raise')
    if x.empty or x.known_date.duplicated().any() or (x.earnings_date<x.known_date).any():
        raise ValueError('空欄・公表日重複・公表日より前の決算日は使用できません。')
    return x.sort_values('known_date').set_index('known_date').earnings_date


def audit14_deadlines(idx, calendar, before=3):
    if calendar is None: return pd.Series(pd.NaT,index=idx,dtype='datetime64[ns]')
    e=calendar.reindex(idx,method='ffill'); e=e.where(e>=pd.Series(idx,index=idx))
    # Same rule as live: calendar days, weekend adjusted. Actual holidays handled by exit session.
    return e.map(lambda v: pd.Timestamp(confirmation_deadline(v.date(),v.date(),before,1)[0]) if pd.notna(v) else pd.NaT)


def audit14_events(q,b,sec,start,fee,calendar=None,before=3,minimum=7):
    idx=q.index; f=audit14_features(q); sf=audit14_features(sec,b.Close)
    m=b.Close; m50=m.rolling(50).mean(); m200=m.rolling(200).mean(); mr=m/m.shift(20)-1
    market=(m.gt(m50)&m.gt(m200)&mr.gt(0)).where(pd.concat([m,m50,m200,mr],axis=1).notna().all(axis=1))
    deadlines=audit14_deadlines(idx,calendar,before); c=fee/10000.; rows=[]
    for i in range(max(124,int(idx.searchsorted(start))),len(idx)-1):
        # Next open is used only to model execution, never to construct the signal.
        raw,guarded=entry13_setups(q.iloc[i-124:i+1],True,research=True)
        a=f.iloc[i]; s=sf.iloc[i]; day=idx[i]; op=float(q.Open.iloc[i+1]); close=float(q.Close.iloc[i]); deadline=deadlines.iloc[i]
        stage=audit14_and(a.stage,op>a.ma30 if np.isfinite(a.ma30) else np.nan)
        context=audit14_and(market.iloc[i],a.trend,s.stage,s.trend,s.rs,s.daycloud,s.weekcloud)
        cloud=audit14_and(a.daycloud,a.weekcloud)
        earn=np.nan if pd.isna(deadline) else bool((deadline-day).days>=minimum and (deadline-idx[i+1]).days>=minimum)
        for method,r in raw.items():
            if r is None: continue
            z=guarded[method]; floor=a.floor
            guard=np.nan if not np.isfinite(floor) else bool(z['status']=='購入候補' and z['floor']<=op<=z['cap'] and op>floor and z['stop']<op)
            # Context-independent chase check for diagnosis (not an entry rule).
            chase=bool(close>r['cap'] or op>r['cap'])
            record={'判定日':day,'買付日':idx[i+1],'位置':i,'手法':method,'買付価格':op,'stage':stage,'context':context,'cloud':cloud,'guard':guard,'earn':earn,'日足雲':a.daycloud,'週足雲':a.weekcloud,'市場':market.iloc[i],'業種':audit14_and(s.stage,s.trend,s.rs,s.daycloud,s.weekcloud),'個別株上昇':a.trend,'上限超過':chase,'買値上限':z['cap'],'Stop':z['stop'],'期限':deadline,'終値':close}
            for h in (5,10,20):
                if i+h>=len(idx):
                    record.update({f'{h}日損益':np.nan,f'{h}日逆行':np.nan,f'{h}日SPY':np.nan}); continue
                path=q.iloc[i+1:i+h+1]; bp=b.iloc[i+1:i+h+1]
                record.update({f'{h}日損益':100*(path.Close.iloc[-1]/op*(1-c)/(1+c)-1),f'{h}日逆行':100*min(0.,path.Low.min()/op-1),f'{h}日SPY':100*(bp.Close.iloc[-1]/bp.Open.iloc[0]*(1-c)/(1+c)-1)})
            rows.append(record)
    columns=['判定日','買付日','位置','手法','買付価格','stage','context','cloud','guard','earn','日足雲','週足雲','市場','業種','個別株上昇','上限超過','買値上限','Stop','期限','終値']+[f'{h}日{k}' for h in (5,10,20) for k in ('損益','逆行','SPY')]
    return pd.DataFrame(rows,columns=columns),f,deadlines


def audit14_mask(events,axes):
    return events[list(axes)].eq(True).all(axis=1) if axes else pd.Series(True,index=events.index)


def audit14_summary(events,h,threshold):
    # Same observation dates and raw patterns at every successive filter; unknown separate.
    eligible=events.dropna(subset=[f'{h}日損益',f'{h}日逆行','5日逆行']); out=[]
    for name,axes in list(AUDIT14_RULES.items())[:5]+([('G 決算入口（出口は別表）',AUDIT14_RULES[list(AUDIT14_RULES)[-1]])] if eligible.earn.notna().any() else []):
        # For incremental effect compare each filter with its parent, not unrelated market dates.
        prev=axes[:-1]; parent=eligible.loc[audit14_mask(eligible,prev)] if axes else eligible
        accepted=parent.loc[audit14_mask(parent,axes)]
        rejected=parent.loc[parent[axes[-1]].eq(False)] if axes else parent.iloc[:0]
        unknown=int(parent[axes[-1]].isna().sum()) if axes else 0
        for label,x in [('通過',accepted),('見送り',rejected)]:
            if not axes and label=='見送り': continue
            r=x[f'{h}日損益']; mae=x[f'{h}日逆行']; fail=x['5日逆行'].le(-threshold)
            out.append({'方式':name,'区分':label,'件数':len(x),'日数':x['判定日'].nunique(),'今回の条件不明':unknown if label=='通過' else 0,'平均損益%':r.mean(),'利益割合%':100*r.gt(0).mean(),'5日内逆行率%':100*fail.mean(),'平均最大逆行%':mae.mean(),'最悪逆行%':mae.min(),'SPY差pt':(r-x[f'{h}日SPY']).mean(),'損失だった件数':int(r.lt(0).sum()),'利益だった件数':int(r.gt(0).sum()),'損益0件数':int(r.eq(0).sum())})
    return pd.DataFrame(out)


def audit14_portfolio(q,events,features,deadlines,start,h,fee,initial,name,minimum=7):
    # One selected stock, one position, fractional shares, no leverage, no forced allocation.
    idx=q.index; cost=fee/10000.; cash=float(initial); held=None; trades=[]; eq=[]; exp=[]; skips=0
    axes=AUDIT14_RULES[name]; stop_enabled=name.startswith(('F ','G ')); earn_enabled=name.startswith('G ')
    selected=events.loc[audit14_mask(events,axes)]
    by={int(i):g.iloc[0] for i,g in selected.groupby('位置',sort=False)} # pullback first; one trade/day
    first=int(idx.searchsorted(start))
    def sell(i,p,why):
        nonlocal held,cash
        z=held; cash=z['qty']*p*(1-cost); trades.append({'手法':z['method'],'買付日':idx[z['i']],'決済日':idx[i],'買付価格':z['entry'],'決済価格':p,'損益額':cash-z['paid'],'損益率':100*(cash/z['paid']-1),'保有営業日':i-z['i']+1,'理由':why,'保有中最大逆行%':100*min(0,z['min']/z['entry']-1),'予定期限':z['deadline']}); held=None
    for i in range(first,len(idx)):
        j=i-1; op=float(q.Open.iloc[i]); lo=float(q.Low.iloc[i]); cl=float(q.Close.iloc[i]); dd=deadlines.iloc[j]
        # A known deadline must not be crossed; use the last observed trading session at/before it.
        # Only the session calendar is consulted, not future prices. Unknown schedule while holding => exit.
        due=earn_enabled and (pd.isna(dd) or idx[i]>=dd or (i+1<len(idx) and idx[i+1]>dd))
        if held:
            if earn_enabled: held['deadline']=dd if pd.notna(dd) else held['deadline']
            if stop_enabled and op<=held['stop']:
                held['min']=min(held['min'],op); sell(i,op,'窓開けStop')
            elif due:
                held['min']=min(held['min'],op); sell(i,op,'決算予定不明・撤退' if pd.isna(dd) else '決算期限超過・撤退' if idx[i]>dd else '決算前手仕舞い')
            elif 'stage' in axes and not features.stage.iloc[j]==1:
                held['min']=min(held['min'],op); sell(i,op,'第2条件終了・翌始値')
        if j in by:
            if held is not None or due or i==len(idx)-1: skips+=1
            else:
                z=by[j]; stop=float(z.Stop) if stop_enabled else np.nan
                if stop_enabled and not (np.isfinite(stop) and 0<stop<op): skips+=1
                else:
                    held={'i':i,'qty':cash/(op*(1+cost)),'paid':cash,'entry':op,'min':op,'stop':stop,'method':z.手法,'deadline':dd if earn_enabled else pd.NaT}; cash=0.
        if held:
            if stop_enabled and lo<=held['stop']:
                held['min']=min(held['min'],held['stop']); sell(i,held['stop'],'日中Stop')
            else:
                held['min']=min(held['min'],lo)
                if i-held['i']+1>=h or i==len(idx)-1: sell(i,cl,'保有期限' if i-held['i']+1>=h else '期末評価')
        value=cash+(held['qty']*cl if held else 0.); eq.append((idx[i],value)); exp.append((idx[i],100. if held else 0.))
    equity=pd.Series(dict(eq)); tr=pd.DataFrame(trades); exposure=pd.Series(dict(exp)); stats=stage2_stats(equity,tr,exposure,initial)
    stats.update({'方式':name,'Stop回数':int(tr.理由.str.contains('Stop').sum()) if len(tr) else 0,'決算前決済':int(tr.理由.eq('決算前手仕舞い').sum()) if len(tr) else 0,'期限超過撤退':int(tr.理由.eq('決算期限超過・撤退').sum()) if len(tr) else 0,'平均逆行%':tr['保有中最大逆行%'].mean() if len(tr) else np.nan,'保有等見送り':skips})
    return stats,equity,tr


# ---------- 第15版：上昇確認後の待機・見送り要因の研究 ----------
def audit15_limits(z, close, op, trend_floor):
    limits=z['limits']; lower=max(z['floor'],trend_floor) if np.isfinite(trend_floor) else np.nan
    cap=z['cap']; known=np.isfinite(lower)
    reasons=[]
    for name,value in limits.items():
        if close>value: reasons.append('終値：'+name)
        if np.isfinite(op) and op>value: reasons.append('翌始値：'+name)
    if known and (lower>cap or trend_floor>=cap): reasons.append('許容範囲なし')
    if known and np.isfinite(op) and (op<lower or op<=trend_floor): reasons.append('翌始値：下限未満・雲等以下')
    if z['stop']>=z['floor']: reasons.append('構造Stopが下限以上')
    if close<z['floor']: reasons.append('反発水準未回復')
    if not known: reasons.append('雲等の下限不明')
    if not np.isfinite(op): reasons.append('翌始値未確定')
    ok=bool(known and np.isfinite(op) and z['status']=='購入候補' and lower<=op<=cap and op>trend_floor and z['stop']<op)
    return ok,reasons,lower


def audit15_scan(q,b,sec,start,events,features):
    idx=q.index; sf=audit14_features(sec,b.Close); m=b.Close; m50=m.rolling(50).mean(); m200=m.rolling(200).mean(); mr=m/m.shift(20)-1
    market=(m.gt(m50)&m.gt(m200)&mr.gt(0)).where(pd.concat([m,m50,m200,mr],axis=1).notna().all(axis=1))
    lookup={(int(r['位置']),r['手法']):r for r in events.to_dict('records')}; selected=[]; details=[]; daily=[]
    for i in range(max(124,int(idx.searchsorted(start))),len(idx)):
        a=features.iloc[i]; s=sf.iloc[i]; close=float(q.Close.iloc[i]); op=float(q.Open.iloc[i+1]) if i+1<len(idx) else np.nan
        checks={'第2ステージ':a.stage,'市場':market.iloc[i],'業種':audit14_and(s.stage,s.trend,s.rs,s.daycloud,s.weekcloud),'個別株上昇':a.trend,'日足雲':a.daycloud,'週足雲':a.weekcloud}
        context=audit14_and(*checks.values()); raw,guarded,all_setups=entry13_setups(q.iloc[i-124:i+1],True,diagnostics=True)
        row={'判定日':idx[i],'位置':i,'終値':close,'上昇確認':context,**checks,'20日線':q.Close.iloc[i-19:i+1].mean(),'50日線':q.Close.iloc[i-49:i+1].mean(),'30週線':a.ma30,'雲等下限':a.floor}
        for method,options in all_setups.items():
            opts=[z for z in options if z['raw_signal']]; valid=[]; examined=[]
            for z in opts:
                ok,reasons,lower=audit15_limits(z,close,op,a.floor)
                if ok: valid.append(z)
                examined.append((z,ok,reasons,lower))
            # One candidate per method/day; search all already-known setups, next open only for execution.
            best=min(valid,key=lambda z:abs(close-z['level'])) if valid else (raw[method] if raw[method] is not None else None)
            row[method+'候補']=bool(opts); row[method+'翌始値可']=bool(valid) if np.isfinite(op) and np.isfinite(a.floor) else np.nan
            row[method+'状態']='判定保留' if pd.isna(context) else '上昇確認待ち' if not context else '翌始値範囲内' if valid else '翌始値未確定' if opts and not np.isfinite(op) else '価格等見送り' if opts else guarded[method]['status']+'：'+guarded[method]['reason']
            for z,ok,reasons,lower in examined:
                rec={'判定日':idx[i],'位置':i,'手法':method,'上昇確認':context,'採用候補':z is best,'翌始値可':ok if np.isfinite(op) and np.isfinite(a.floor) else np.nan,'終値':close,'翌始値':op,'支持水準':z['level'],'買値下限':lower,'買値上限':z['cap'],'Stop':z['stop'],'上値抵抗':z['resistance'],'上限決定要因':'／'.join(n for n,v in z['limits'].items() if np.isclose(v,z['cap'],rtol=1e-9,atol=1e-9)),'理由':'／'.join(reasons) if reasons else 'なし','詳細':z['detail']}
                for name,value in z['limits'].items(): rec['上限_'+name]=value
                old=lookup.get((i,method),{}); rec.update({k:old.get(k,np.nan) for k in ('5日逆行','5日損益','10日損益','20日損益')}); details.append(rec)
            if best is not None and (i,method) in lookup:
                rec=dict(lookup[(i,method)]); rec['guard']=bool(valid) if np.isfinite(a.floor) else np.nan; rec['Stop']=best['stop']; rec['買値上限']=best['cap']; selected.append(rec)
        daily.append(row)
    return pd.DataFrame(daily),pd.DataFrame(details),pd.DataFrame(selected,columns=events.columns)


def audit15_wait(daily,q,days):
    # A fresh rejection opens one observation per method. Never backdate an entry.
    # A later fill is counted only if all context conditions remain true and a NEW signal passes.
    out=[]; pending={}; methods=('押し目','好条件の上抜け')
    def end(method,r,status,success=False):
        z=pending.pop(method); i=int(r['位置']); j=z['開始位置']; p0=z['当初翌始値']; p1=float(q.Open.iloc[i+1]) if success else np.nan
        out.append({**z,'終了判定日':r['判定日'],'経過営業日':i-j,'結果':status,'再候補翌始値':p1,'買値変化%':100*(p1/p0-1) if success else np.nan})
    for r in daily.to_dict('records'):
        i=int(r['位置']); context=r['上昇確認']
        for method in methods:
            if method in pending:
                age=i-pending[method]['開始位置']
                if pd.isna(context): end(method,r,'上昇条件不明'); continue
                if not context: end(method,r,'上昇条件終了'); continue
                if age<=days and r[method+'翌始値可']==True and r[method+'候補']:
                    end(method,r,'再反発・買値範囲成立',True); continue
                if age>=days: end(method,r,'追跡期限終了'); continue
            if method not in pending and context==True and r[method+'候補'] and r[method+'翌始値可']==False and i+1<len(q):
                pending[method]={'手法':method,'開始判定日':r['判定日'],'開始位置':i,'当初翌始値':float(q.Open.iloc[i+1])}
    if len(daily):
        r=daily.iloc[-1].to_dict()
        for method in list(pending): end(method,r,'期末・未確定')
    return pd.DataFrame(out,columns=['手法','開始判定日','開始位置','当初翌始値','終了判定日','経過営業日','結果','再候補翌始値','買値変化%'])


def audit15_research(q,b,sec,start,fee,initial,h,threshold,cal,before,minimum,wait_days,events,features,deadlines):
    daily,detail,selected=audit15_scan(q,b,sec,start,events,features); wait=audit15_wait(daily,q,wait_days)
    # One observation per method/day for reasons; overlapping reasons are intentionally retained.
    reasons=[]
    if len(detail):
        x=detail.loc[detail['採用候補'] & detail['上昇確認'].eq(True) & detail['翌始値可'].eq(False)]
        for reason in sorted(set(k for s in x['理由'] for k in s.split('／') if k!='なし')):
            r=x[x['理由'].map(lambda s:reason in s.split('／'))]; pnl=r[f'{h}日損益'].dropna(); five=r['5日逆行'].dropna()
            reasons.append({'見送り理由（重複あり）':reason,'候補数':len(r),'評価可能':len(pnl),'損失件数':int(pnl.lt(0).sum()),'利益件数':int(pnl.gt(0).sum()),'平均損益%':pnl.mean(),'5日逆行判定数':len(five),'5日逆行率%':100*five.le(-threshold).mean()})
    reasons=pd.DataFrame(reasons,columns=['見送り理由（重複あり）','候補数','評価可能','損失件数','利益件数','平均損益%','5日逆行判定数','5日逆行率%'])
    phases=[]
    for name in ('第2ステージ','市場','業種','個別株上昇','日足雲','週足雲','上昇確認'):
        x=daily[name]; phases.append({'条件':name,'成立日':int(x.eq(True).sum()),'未成立日':int(x.eq(False).sum()),'不明日':int(x.isna().sum())})
    stages=pd.DataFrame(phases); method_rows=[]; stats=[]; curves={}; tr=[]
    for method in ('両手法','押し目','好条件の上抜け'):
        e=selected if method=='両手法' else selected.loc[selected['手法'].eq(method)]
        for label,axes in [('日足候補',()),('上昇確認',('stage','context','cloud')),('価格確認後',('stage','context','cloud','guard'))]:
            x=e.loc[audit14_mask(e,axes)]; p=x[f'{h}日損益'].dropna(); five=x['5日逆行'].dropna()
            method_rows.append({'手法':method,'段階':label,'候補数':len(x),'評価可能':len(p),'平均損益%':p.mean(),'利益割合%':100*p.gt(0).mean(),'5日逆行判定数':len(five),'5日逆行率%':100*five.le(-threshold).mean()})
        names=['E 高値追い防止追加','F E＋構造的Stop']+(['G F＋決算前手仕舞い'] if cal is not None else [])
        for name in names:
            a,v,t=audit14_portfolio(q,e,features,deadlines,start,h,fee,initial,name,minimum); label=method+'／'+name; a['方式']=label; stats.append(a); curves[label]=v
            if len(t): tr.append(t.assign(方式=label))
    for name,frame in [('対象株保有（参考）',q),('SPY保有（参考）',b)]:
        x=frame.loc[start:]; cost=fee/10000.; eq=initial*x.Close/x.Open.iloc[0]/(1+cost); eq=eq.copy(); eq.iloc[-1]*=(1-cost); curves[name]=eq
        t=pd.DataFrame({'損益額':[eq.iloc[-1]-initial],'保有営業日':[len(x)]}); a=stage2_stats(eq,t,pd.Series(100.,index=x.index),initial); a['方式']=name; stats.append(a)
    return dict(daily=daily,detail=detail,selected=selected,wait=wait,wait_days=wait_days,reasons=reasons,stages=stages,methods=pd.DataFrame(method_rows),stats=pd.DataFrame(stats),curves=pd.DataFrame(curves),trades=pd.concat(tr,ignore_index=True) if tr else pd.DataFrame(),coverage=int(deadlines.loc[start:].notna().sum()),has_cal=cal is not None,before=before,minimum=minimum)


def audit15_display(x,ticker,sector,start,end,h,threshold,fee,initial):
    d=x['daily']; w=x['wait']; r=x['reasons']; details=x['detail']; n=len(d); last=d.iloc[-1]
    st.subheader('第15版 ① 上昇確認後、毎日押し目を待つ')
    st.caption('第2ステージ・市場・業種・個別株上昇・日足週足雲は変更しません。決算を除く上昇確認です。購入を増やすための条件緩和ではありません。旧版も毎日候補を検出していました。今回は待機状況と全支持候補の内訳を明示します。')
    st.write(f'上昇確認済み {int(d["上昇確認"].eq(True).sum())}/{n}営業日。現在：'+('上昇確認済み・タイミングを監視' if last['上昇確認']==True else '上昇確認不足・待機' if last['上昇確認']==False else '判定保留'))
    st.dataframe(x['stages'],hide_index=True,use_container_width=True)
    st.write('現在の押し目・上抜け：'+str(last['押し目状態'])+'／'+str(last['好条件の上抜け状態']))
    st.line_chart(d.set_index('判定日')[['終値','20日線','50日線','30週線','雲等下限']].tail(120))
    st.caption('雲等下限は日足・週足雲上限・50日線・30週線の最大値。週足支持線への接近だけでは購入しません。')
    st.subheader('② 見送り理由を分離（上昇確認後）')
    st.caption('支持線距離、前日高値距離、ATR、上抜け距離、損失幅、上値余地、許容範囲なし、翌始値下限等を分離。同じ候補が複数の理由に数えられます。条件を外した因果効果ではありません。複数の支持候補がある日は既知の全候補を調べ、翌始値で成立するものを優先、同率は支持水準に近い順。翌始値は約定判定専用。')
    st.dataframe(r.round(3),hide_index=True,use_container_width=True)
    caps=pd.DataFrame(columns=['上限決定要因','件数'])
    if len(details):
        z=details[details['採用候補'] & details['上昇確認'].eq(True)]
        caps=z['上限決定要因'].value_counts().rename_axis('上限決定要因').reset_index(name='件数')
        st.write('最も厳しい上限の内訳（候補単位）'); st.dataframe(caps,hide_index=True,use_container_width=True)
    else: st.info('価格候補なし。')
    st.subheader('③ 見送り後の再接近・再反発')
    st.caption(f'最初の価格見送りから{ x["wait_days"] }営業日以内に、同じ手法で新しい反発が成立するかを追跡。途中で上昇条件が失われれば終了。再候補翌始値と当初の翌始値を比較（価格が戻っただけではなく、新しい確定足の反発判定が必要）。これは観察であり、資金配分を含む取引数ではありません。期末未確定は失敗と数えません。')
    wc=w.groupby(['手法','結果'],dropna=False).size().reset_index(name='件数')
    st.dataframe(wc,hide_index=True,use_container_width=True)
    wins=w[w['結果'].eq('再反発・買値範囲成立')]; st.write(f'再成立 {len(wins)}件／うち当初より安い {int(wins["買値変化%"].lt(0).sum())}件。平均買値変化 {wins["買値変化%"].mean():+.3f}%（不足はNaN）。')
    st.subheader('④ 押し目・上抜け別の事後成績と資産比較')
    st.dataframe(x['methods'].round(3),hide_index=True,use_container_width=True)
    st.dataframe(x['stats'].round(3),hide_index=True,use_container_width=True)
    st.line_chart(x['curves']/initial*100)
    st.caption('新規候補は全条件を確認。EはStopなしの研究比較、Fは構造的Stop、Gは決算履歴がある場合のみ。1銘柄1ポジション・全現金投入・最大保有日数共通。対象株保有とSPY保有は比較専用。配当調整価格、税・為替・現金金利・実約定なし。')
    st.subheader('⑤ 明細と第15版相談レポート')
    for label,key in [('日別監視','daily'),('全候補・買値上限内訳','detail'),('再接近追跡','wait'),('新方式取引','trades'),('資産推移','curves')]:
        st.download_button(label+' CSV',x[key].to_csv(index=key=='curves').encode('utf-8-sig'),'audit15_'+key+'.csv','text/csv',key='audit15_'+key)
    with st.expander('見送り理由・個別候補の明細'): st.dataframe(details,hide_index=True,use_container_width=True)
    with st.expander('見送り後の追跡明細'): st.dataframe(w,hide_index=True,use_container_width=True)
    report=[f'【第15版・上昇確認・押し目待機検証】{ticker}／{sector}／{start.date()}〜{end.date()}／{n}日／最大{h}日保有／{initial:g}USD／片道{fee:g}bp／5日内−{threshold:g}%逆行／追跡{x["wait_days"]}日',f'決算予定履歴 {"あり・完全性未確認" if x["has_cal"] else "なし・未検証"}／確認{x["coverage"]}/{n}日／期限{x["before"]}暦日前・最低{x["minimum"]}日','【日別条件】',x['stages'].to_string(index=False),'【見送り理由（重複あり）】',r.round(3).to_string(index=False),'【上限決定要因】',caps.to_string(index=False),'【待機後の結果】',wc.to_string(index=False),f'再成立{len(wins)}件／当初より安い{int(wins["買値変化%"].lt(0).sum())}件／平均価格変化{wins["買値変化%"].mean():+.3f}%','【手法別】',x['methods'].round(3).to_string(index=False),'【資産】',x['stats'].round(3).to_string(index=False),'研究用。全条件は緩和せず、全候補を比較。追跡は取引ではない。決算予定履歴・実約定未確認、税・為替なし。','相談：見送り理由、再接近、手法別の騙し回避、待機資金と決算前手仕舞いの効果を確認してください。']
    st.code('\n'.join(report),language=None)


# ---------- 第16版：抵抗水準・業種判断・待機条件の精度点検 ----------
def accuracy16_resistance(q):
    """Known swing highs only. A pivot needs two later *completed* bars.
    No current/future high is used to confirm an unfinished pivot.
    """
    z=q.tail(400); day=z.index[-1] if len(z) else None
    if len(z)<120 or not stage2_price_valid(z).all():
        return dict(known=False,price=None,source='データ不足',date='',cleared=0,overhead=0,detail='抵抗確認用の日足またはOHLC不足')
    w=confirmation_week(z)
    if len(w)<52 or not np.isfinite(w.tail(52)[['High','Low','Close']]).all().all():
        return dict(known=False,price=None,source='データ不足',date='',cleared=0,overhead=0,detail='抵抗確認用の確定週足52本不足')
    close=float(z.Close.iloc[-1]); found=[]
    for label,frame,n in [('日足',z,120),('週足',w,52)]:
        frame=frame.tail(n); v=frame.High.to_numpy(dtype=float)
        for j in range(2,len(v)-2):
            if v[j]>=max(v[j-2:j]) and v[j]>max(v[j+1:j+3]):
                found.append((float(v[j]),label,str(frame.index[j].date()),str(frame.index[j+2].date())))
    overhead=[x for x in found if x[0]>=close]; cleared=[x for x in found if x[0]<close]
    # A prior pivot below current close is not treated as an overhead ceiling.
    # If price subsequently falls below it, it can again be overhead on a new signal.
    best=min(overhead,key=lambda x:(x[0],x[1]!='週足',x[2])) if overhead else None
    return dict(known=True,price=best[0] if best else None,source=best[1] if best else '確認範囲に頭上の確定高値なし',date=best[2] if best else '',confirmed=best[3] if best else '',cleared=len(cleared),overhead=len(overhead),detail='日足120本・確定週足52本／左右2本の高値（同値は右側を採用）')


def accuracy16_options(options,res,close):
    out=[]
    for old in options:
        z=dict(old); z['limits']=dict(old['limits']); z['旧抵抗']=old['resistance']; z['旧上限']=old['cap']; z['抵抗情報']=res
        if not res['known']:
            z.update(status='判定保留',reason='確定抵抗線のデータ不足。',cap=None,resistance=None); out.append(z); continue
        z['limits'].pop('上値余地1.5R',None); r=res['price']; z['resistance']=r
        if r is not None: z['limits']['上値余地1.5R']=(r+1.5*z['stop'])/2.5
        z['cap']=min(z['limits'].values()); valid=z['floor']<=close<=z['cap'] and z['stop']<z['floor']
        z['status']='購入候補' if z['raw_signal'] and valid else '見送り' if z['raw_signal'] else '監視'
        z['reason']=('反発確認済み。' if z['raw_signal'] else '反発確認待ち。')+('価格条件成立。' if valid else '価格・撤退・上値余地の条件未成立。')
        z['detail']+=f'／旧抵抗 {old["resistance"]} → 新抵抗 {r}（{res["source"]} {res["date"]}）'
        out.append(z)
    return out


def accuracy16_pick(options,close,floor):
    # Choose the candidate from information known at the signal close, NOT tomorrow's open.
    raw=[x for x in options if x['raw_signal']]
    def eligible(x):
        return bool(x['status']=='購入候補' and np.isfinite(floor) and x['cap'] is not None and max(x['floor'],floor)<=close<=x['cap'] and close>floor and x['stop']<close)
    if not raw: return None
    return min(raw,key=lambda x:(not eligible(x),abs(close-x['level']),x['detail']))


def accuracy16_execution(z,close,op,floor):
    if z is None or z['cap'] is None or not np.isfinite([op,floor,close]).all(): return np.nan,['価格・抵抗・翌始値の確認不足']
    ok,reasons,_=audit15_limits(z,close,op,floor)
    if close<=floor: reasons.append('終値：雲等の下限以下'); ok=False
    return ok,reasons


def accuracy16_live_setups(d,us,floor):
    raw,legacy,opts=entry13_setups(d,us,diagnostics=True); res=accuracy16_resistance(d); close=float(d.Close.iloc[-1]); result={}
    for method,options in opts.items():
        new=accuracy16_options(options,res,close); z=accuracy16_pick(new,close,floor)
        if z is None:
            z=min(new,key=lambda x:abs(close-x['level'])) if new else legacy[method]
        if z.get('cap') is None and z.get('level') is not None:
            z=dict(z,level=None,stop=None,floor=None,limits={})
        result[method]=z
    return result,res


def accuracy16_flags(q,b,sec):
    f=audit14_features(q); sf=audit14_features(sec,b.Close)
    def flag(test,*vals): return test.astype(float).where(pd.concat(vals,axis=1).apply(np.isfinite).all(axis=1))
    def conjunction(*s):
        x=pd.concat(s,axis=1); return x.eq(1).all(axis=1).astype(float).where(x.notna().all(axis=1))
    p=b.Close; m50=p.rolling(50).mean(); m200=p.rolling(200).mean(); mr=p/p.shift(20)-1
    market=flag(p.gt(m50)&p.gt(m200)&mr.gt(0),p,m50,m200,mr); market_core=flag(p.gt(m200),p,m200)
    s=sec.Close; sm=s.rolling(50).mean(); sr=s/s.shift(20)-1; cm=sector_cmf(sec)
    s50=flag(s.gt(sm)&sm.gt(sm.shift(5)),s,sm,sm.shift(5)); s20=flag(sr.gt(0),sr); scm=flag(cm.ge(-.05),cm)
    absolute=conjunction(sf.stage,s50,s20,sf.daycloud,sf.weekcloud)
    strict=conjunction(absolute,scm,sf.rs); ref=conjunction(absolute,scm)
    # RS reference still needs known relative data; a negative RS is not a rejection.
    ref=ref.where(sf.rs.notna())
    base=conjunction(f.stage,market,f.trend,f.daycloud,f.weekcloud)
    strict_all=conjunction(base,strict); ref_all=conjunction(base,ref)
    # Watch only: maintain long-term structure while short-term conditions may temporarily fail.
    core=conjunction(f.stage,f.weekcloud,sf.stage,sf.weekcloud,market_core)
    z=pd.DataFrame({'第2ステージ':f.stage,'市場':market,'業種第2':sf.stage,'業種50日線':s50,'業種20日株価':s20,'業種日足雲':sf.daycloud,'業種週足雲':sf.weekcloud,'業種RS':sf.rs,'業種CMF':scm,'業種絶対上昇':absolute,'業種厳格':strict,'業種RS参考':ref,'個別株上昇':f.trend,'日足雲':f.daycloud,'週足雲':f.weekcloud,'全上昇厳格':strict_all,'全上昇RS参考':ref_all,'監視構造':core})
    return f,z


def accuracy16_wait(daily,q,days,soft=False):
    # Same corrected strict entry for both tests; only continuation differs.
    out=[]; pending={}; methods=('押し目','好条件の上抜け')
    def end(method,r,status,success=False):
        z=pending.pop(method); i=int(r['位置']); p1=float(q.Open.iloc[i+1]) if success else np.nan
        out.append({**z,'終了判定日':r['判定日'],'経過営業日':i-z['開始位置'],'結果':status,'再候補翌始値':p1,'買値変化%':100*(p1/z['当初翌始値']-1) if success else np.nan})
    for r in daily.to_dict('records'):
        i=int(r['位置']); full=r['全上昇厳格']; core=r['監視構造'] if soft else full
        for m in methods:
            if m in pending:
                age=i-pending[m]['開始位置']
                if pd.isna(core): end(m,r,'監視条件不明'); continue
                if core==0: end(m,r,'監視条件終了'); continue
                if age<=days and full==1 and r[m+'新価格可']==True:
                    end(m,r,'全購入条件再成立（決算除く）',True); continue
                if age>=days: end(m,r,'追跡期限終了'); continue
            if m not in pending and full==1 and core==1 and r[m+'候補'] and r[m+'新価格可']==False and i+1<len(q):
                pending[m]={'手法':m,'開始判定日':r['判定日'],'開始位置':i,'当初翌始値':float(q.Open.iloc[i+1])}
    if len(daily):
        for m in list(pending): end(m,daily.iloc[-1].to_dict(),'期末未確定')
    return pd.DataFrame(out,columns=['手法','開始判定日','開始位置','当初翌始値','終了判定日','経過営業日','結果','再候補翌始値','買値変化%'])


def accuracy16_research(q,b,sec,start,fee,initial,h,threshold,cal,before,minimum,days,events,deadlines):
    f,flags=accuracy16_flags(q,b,sec); idx=q.index; lookup={(int(r['位置']),r['手法']):r for r in events.to_dict('records')}
    rows=[]; detail=[]; choices={k:[] for k in ('旧抵抗・RS必須','新抵抗・RS必須','旧抵抗・RS参考','新抵抗・RS参考')}
    for i in range(max(124,int(idx.searchsorted(start))),len(idx)):
        a=f.iloc[i]; c=float(q.Close.iloc[i]); op=float(q.Open.iloc[i+1]) if i+1<len(idx) else np.nan
        raw,_,opts=entry13_setups(q.iloc[i-124:i+1],True,diagnostics=True); row={'判定日':idx[i],'位置':i,**flags.iloc[i].to_dict()}
        res=accuracy16_resistance(q.iloc[max(0,i-399):i+1]) if any(v is not None for v in raw.values()) else None
        for m,options in opts.items():
            row[m+'候補']=raw[m] is not None; row[m+'新価格可']=np.nan
            if raw[m] is None: continue
            old=accuracy16_pick(options,c,a.floor); new=accuracy16_pick(accuracy16_options(options,res,c),c,a.floor)
            old_ok,orr=accuracy16_execution(old,c,op,a.floor); new_ok,nrr=accuracy16_execution(new,c,op,a.floor); row[m+'新価格可']=new_ok
            base=lookup.get((i,m)); rec={'判定日':idx[i],'手法':m,'終値':c,'翌始値':op,'厳格上昇':row['全上昇厳格'],'RS参考上昇':row['全上昇RS参考'],'旧抵抗':old['resistance'],'新抵抗':res['price'],'抵抗由来':res['source'],'抵抗高値日':res['date'],'抵抗確定日':res.get('confirmed',''),'下方確定高値数':res['cleared'],'頭上確定高値数':res['overhead'],'旧上限':old['cap'],'新上限':new['cap'],'新下限':max(new['floor'],a.floor),'新Stop':new['stop'],'旧価格可':old_ok,'新価格可':new_ok,'旧理由':'／'.join(orr),'新理由':'／'.join(nrr)}
            if base is not None:
                rec.update({k:base[k] for k in ('5日逆行','5日損益','10日損益','20日損益')})
                for name in choices:
                    use_new=name.startswith('新'); z=new if use_new else old; x=dict(base)
                    x['context']=row['全上昇RS参考'] if name.endswith('参考') else row['全上昇厳格']; x['guard']=new_ok if use_new else old_ok; x['Stop']=z['stop']; x['買値上限']=z['cap']; choices[name].append(x)
            detail.append(rec)
        rows.append(row)
    daily=pd.DataFrame(rows); details=pd.DataFrame(detail); stage_rows=[]
    for col in flags:
        s=daily[col]; stage_rows.append({'条件':col,'成立日':int(s.eq(1).sum()),'未成立日':int(s.eq(0).sum()),'不明日':int(s.isna().sum())})
    stats=[]; curves={}; trades=[]; comparison=[]; reasons=[]
    for name,recs in choices.items():
        e=pd.DataFrame(recs,columns=events.columns); context=audit14_mask(e,('stage','context','cloud')); accepted=context&e.guard.eq(True)
        for label,mask in [('通過',accepted),('価格見送り',context&e.guard.eq(False)),('価格不明',context&e.guard.isna())]:
            x=e.loc[mask]; p=x[f'{h}日損益'].dropna(); five=x['5日逆行'].dropna(); comparison.append({'方式':name,'区分':label,'候補数':len(x),'評価可能':len(p),'平均損益%':p.mean(),'利益件数':int(p.gt(0).sum()),'損失件数':int(p.lt(0).sum()),'5日判定数':len(five),'5日逆行率%':100*five.le(-threshold).mean(),'平均最大逆行%':x[f'{h}日逆行'].mean(),'最悪逆行%':x[f'{h}日逆行'].min()})
        for rule in ['E 高値追い防止追加','F E＋構造的Stop']+(['G F＋決算前手仕舞い'] if cal is not None else []):
            a,v,t=audit14_portfolio(q,e,f,deadlines,start,h,fee,initial,rule,minimum); label=name+'／'+rule.split(' ')[0]; a['方式']=label; stats.append(a); curves[label]=v
            if len(t): trades.append(t.assign(方式=label))
    if len(details):
        for mode,col in [('旧','旧価格可'),('新','新価格可')]:
            z=details.loc[details['厳格上昇'].eq(1)&details[col].eq(False)]
            for reason in sorted(set(k for s in z[mode+'理由'] for k in s.split('／') if k)):
                rr=z[z[mode+'理由'].map(lambda s:reason in s.split('／'))]; reasons.append({'方式':mode,'理由':reason,'件数':len(rr)})
    paired=[]
    if len(details):
        for comparison_name,parent,a_col,b_col in [('抵抗修正（RS必須）',details['厳格上昇'].eq(1),'旧価格可','新価格可'),('RS参考化（新抵抗）',details['新価格可'].eq(True),'厳格上昇','RS参考上昇')]:
            for method in ('両手法','押し目','好条件の上抜け'):
                sample=details.loc[parent & (details['手法'].eq(method) if method!='両手法' else True)]
                a0=sample[a_col]; a1=sample[b_col]
                for label,mask in [('両方通過',a0.eq(1)&a1.eq(1)),('新方式のみ通過',a0.eq(0)&a1.eq(1)),('旧方式のみ通過',a0.eq(1)&a1.eq(0)),('両方見送り',a0.eq(0)&a1.eq(0)),('条件不明',a0.isna()|a1.isna())]:
                    r=sample.loc[mask]; p=r.get(f'{h}日損益',pd.Series(dtype=float)).dropna(); five=r.get('5日逆行',pd.Series(dtype=float)).dropna()
                    paired.append({'比較':comparison_name,'手法':method,'変化':label,'候補数':len(r),'評価可能':len(p),'利益件数':int(p.gt(0).sum()),'損失件数':int(p.lt(0).sum()),'平均損益%':p.mean(),'5日逆行判定数':len(five),'5日逆行率%':100*five.le(-threshold).mean()})
    for name,frame in [('対象株保有（参考）',q),('SPY保有（参考）',b)]:
        x=frame.loc[start:]; cost=fee/10000.; eq=(initial*x.Close/x.Open.iloc[0]/(1+cost)).copy(); eq.iloc[-1]*=(1-cost); curves[name]=eq
        a=stage2_stats(eq,pd.DataFrame({'損益額':[eq.iloc[-1]-initial],'保有営業日':[len(x)]}),pd.Series(100.,index=x.index),initial); a['方式']=name; stats.append(a)
    w=pd.concat([accuracy16_wait(daily,q,days,soft).assign(監視方式='長期構造維持' if soft else '全条件連続') for soft in (False,True)],ignore_index=True)
    return dict(daily=daily,details=details,stages=pd.DataFrame(stage_rows),comparison=pd.DataFrame(comparison),paired=pd.DataFrame(paired,columns=['比較','手法','変化','候補数','評価可能','利益件数','損失件数','平均損益%','5日逆行判定数','5日逆行率%']),reasons=pd.DataFrame(reasons,columns=['方式','理由','件数']),wait=w,stats=pd.DataFrame(stats),curves=pd.DataFrame(curves),trades=pd.concat(trades,ignore_index=True) if trades else pd.DataFrame(),coverage=int(deadlines.loc[start:].notna().sum()),has_cal=cal is not None,days=days,before=before,minimum=minimum)


def accuracy16_display(x,ticker,sector,start,end,h,threshold,fee,initial):
    st.subheader('第16版｜判断材料の精度点検')
    st.caption('旧抵抗と新抵抗を同じ候補・同じ数値基準で比較。候補選択は当日終値まで、翌始値は約定判定だけに使用。旧15版とは候補の選び方も異なるため、旧方式の数値が一致しない場合があります。')
    st.write('① 業種の絶対上昇・RS・CMFを分離'); st.dataframe(x['stages'],hide_index=True,use_container_width=True)
    st.write('② 抵抗線・RS必須と参考の4方式比較'); st.dataframe(x['comparison'].round(3),hide_index=True,use_container_width=True)
    st.caption('新抵抗＝日足120本・確定週足52本の左右2本で確認した高値のうち終値以上で最も近いもの。終値より下は抵抗に使わない。確認範囲に頭上の高値がない場合のみ1.5R制限を適用しない（上昇保証なし）。RS参考でも絶対上昇・CMF・その他すべての条件は必要。')
    st.write('同じ候補の変化：旧方式・新方式のどちらだけが通過したか'); st.dataframe(x['paired'].round(3),hide_index=True,use_container_width=True)
    st.caption('条件変更で新たに通過・見送りとなった候補の事後成績。5日逆行判定と最大保有日数の損益は評価可能件数が異なることがあります。')
    st.write('③ 見送り理由（重複あり・RS必須）'); st.dataframe(x['reasons'],hide_index=True,use_container_width=True)
    st.write('④ 待機方式の比較（新抵抗・RS必須）')
    w=x['wait']; wc=w.groupby(['監視方式','手法','結果']).size().reset_index(name='件数'); st.dataframe(wc,hide_index=True,use_container_width=True)
    wins=w[w['結果'].eq('全購入条件再成立（決算除く）')]; ws=wins.groupby('監視方式')['買値変化%'].agg(['count','mean']).reset_index(); st.dataframe(ws.round(3),hide_index=True,use_container_width=True)
    st.caption(f'追跡{x["days"]}営業日。長期構造方式は個別株と業種の第2条件・週雲・SPY200日線上を維持する限り、短期悪化でも観察だけ継続。購入時には全条件が再成立する必要。追跡は取引ではなく、購入条件の緩和ではありません。')
    st.write('⑤ 資産・損失管理比較'); st.dataframe(x['stats'].round(3),hide_index=True,use_container_width=True); st.line_chart(x['curves']/initial*100)
    st.caption('E=Stopなし、F=構造Stop、G=決算予定履歴を使う方式。Gがない場合は決算未検証。単一銘柄・同時1枠・全現金投入の比較研究。税・為替・実約定なし。候補重複、未知期間検証なし。')
    with st.expander('抵抗線の個別明細'): st.dataframe(x['details'],hide_index=True,use_container_width=True)
    for k in ('daily','details','paired','wait','trades','curves'):
        st.download_button(k+' CSV',x[k].to_csv(index=k=='curves').encode('utf-8-sig'),'audit16_'+k+'.csv','text/csv',key='audit16_'+k)
    lines=[f'【第16版・判断材料の精度検証】{ticker}／{sector}／{start.date()}〜{end.date()}／{len(x["daily"])}日／最大{h}日／{initial:g}USD／片道{fee:g}bp／5日内−{threshold:g}%逆行／追跡{x["days"]}日',f'決算履歴 {"あり・完全性未確認" if x["has_cal"] else "なし・未検証"}／確認{x["coverage"]}日／期限{x["before"]}日前・最低{x["minimum"]}日','【日別条件】',x['stages'].to_string(index=False),'【同一候補比較】',x['comparison'].round(3).to_string(index=False),'【条件変更による通過の変化】',x['paired'].loc[x['paired']['手法'].eq('両手法')].round(3).to_string(index=False),'【見送り理由】',x['reasons'].to_string(index=False),'【待機比較】',wc.to_string(index=False),ws.round(3).to_string(index=False),'【資産】',x['stats'].round(3).to_string(index=False),'研究用。旧方式も終値で候補選択。決算未確認なら技術条件のみ。税・為替・実約定なし。','相談：抵抗線、業種RS、待機方式の精度と判断ミス回避を確認してください。']
    st.code('\n'.join(lines),language=None)


def audit14_dashboard(anchor,now,extended=False):
    st.title("第16版｜判断材料の精度検証" if extended==16 else "第15版｜上昇確認・押し目待機・購入見送り理由の徹底検証" if extended else "第14版｜厳選エントリー・判断ミス削減の5年検証")
    st.caption('利益最大化ではなく、日足だけの判断・高値追い・早すぎる購入を減らす研究。実際の購入許可とは別画面です。')
    st.write('同じ日足の反発・上抜け候補を基準に、条件を順に追加した場合の通過・見送りの事後成績を比較します。Aは意図的に第2ステージ外を含む比較専用であり、推奨売買ではありません。')
    result_key='audit16_result' if extended==16 else 'audit15_result' if extended else 'audit14_result'
    with st.form('audit16_settings' if extended==16 else 'audit15_settings' if extended else 'audit14_settings'):
        ticker=st.text_input('検証する米国個別株（1銘柄）','WMT' if extended else 'NVDA').strip().upper()
        sector=st.selectbox('所属セクターETF',['未確認',*SECTORS],format_func=lambda t:t+' '+SECTORS[t] if t in SECTORS else t)
        verified=st.checkbox('検証期間中の所属セクターを確認済み（変更があれば期間を分ける）')
        years=st.selectbox('検証年数',[1,3,5],index=2)
        h=st.selectbox('評価・最大保有営業日',[5,10,20],index=2)
        threshold=st.number_input('騙しの参考：購入から5営業日以内の逆行幅（%）',1.,10.,3.,step=.5)
        fee=st.number_input('片道コスト（bp）',0.,100.,10.,step=5.)
        initial=st.number_input('初期資金（米ドル）',100.,10000000.,10000.,step=100.)
        before=st.number_input('決算何暦日前までに手仕舞うか',1,30,3)
        minimum=st.number_input('手仕舞い期限までの最低残り暦日',1,60,7)
        st.caption('決算CSVは任意。公表済みの予定日の履歴だけを使用します。発表実績日を過去の予定日として入力しないでください。')
        uploaded=st.file_uploader('決算予定の履歴CSV（known_date,earnings_date）',type=['csv'])
        verified_earn=st.checkbox('CSVは当時公表された予定日と全変更履歴であり、この銘柄の資料で確認した')
        wait_days=st.selectbox('見送り後の追跡営業日数',[5,10,20,40],index=2) if extended else 20
        run=st.form_submit_button('第16版の検証を実行' if extended==16 else '第15版の検証を実行' if extended else '新しい5年間検証を実行')
    st.download_button('決算予定CSVの空テンプレート',b'known_date,earnings_date\n','earnings_schedule_template.csv','text/csv')
    if run:
        st.session_state.pop(result_key,None)
        if extended==16: st.session_state.pop('audit16_extra',None)
        elif extended: st.session_state.pop('audit15_extra',None)
        if not ticker or ticker.endswith('.T') or ticker in SECTORS or ticker=='SPY' or sector not in SECTORS or not verified:
            st.error('米国個別株のコードと、確認済み所属セクターを指定してください。'); return
        if uploaded is not None and not verified_earn:
            st.error('決算CSVの出典確認が必要です。決算を除く検証ならCSVを外してください。'); return
        try: cal=audit14_calendar(pd.read_csv(uploaded,dtype=str)) if uploaded is not None else None
        except Exception as exc: st.error('決算CSVの形式エラー：'+str(exc)); return
        through=min(anchor,confirmed_through(now,ticker))
        try:
            with st.spinner('過去データ取得・第14版の条件を毎日再現しています'):
                b=audit14_download('SPY',through,years); raw=audit14_download(ticker,through,years); sec0=audit14_download(sector,through,years)
                idx=b.index; q=raw.reindex(idx); sec=sec0.reindex(idx); end=idx[-1]; start=end-pd.DateOffset(years=years); ix=idx[idx>=start]
                if len(ix)<21 or idx[0]>start-pd.Timedelta(days=600): raise ValueError('5年等の検証期間・週足雲の準備期間が不足しています。')
                if any(not stage2_price_valid(x).all() for x in (b,q,sec)): raise ValueError('準備期間を含むOHLC欠損・異常があります。欠損を埋めず、検証を保留します。')
                events,features,deadlines=audit14_events(q,b,sec,start,fee,cal,before,minimum)
                summary=audit14_summary(events,h,threshold); stats=[]; curves={}; trades=[]
                for name in AUDIT14_RULES:
                    if name.startswith('G ') and cal is None: continue
                    a,e,t=audit14_portfolio(q,events,features,deadlines,start,h,fee,initial,name,minimum); stats.append(a); curves[name]=e
                    if len(t): trades.append(t.assign(方式=name))
                spy=b.loc[ix]; curves['SPY保有（参考）']=initial*spy.Close/spy.Open.iloc[0]/(1+fee/10000.)
                curves['SPY保有（参考）'].iloc[-1]*=(1-fee/10000.)
                if extended==16:
                    st.session_state['audit16_extra']=accuracy16_research(q,b,sec,start,fee,initial,h,threshold,cal,before,minimum,wait_days,events,deadlines)
                elif extended:
                    st.session_state['audit15_extra']=audit15_research(q,b,sec,start,fee,initial,h,threshold,cal,before,minimum,wait_days,events,features,deadlines)
                st.session_state[result_key]=(anchor,ticker,sector,years,h,threshold,fee,initial,before,minimum,start,end,len(ix),events,summary,pd.DataFrame(stats),pd.DataFrame(curves),pd.concat(trades,ignore_index=True) if trades else pd.DataFrame(),cal is not None,int(deadlines.loc[ix].notna().sum()))
        except Exception as exc: st.error('検証保留：'+str(exc)); return
    saved=st.session_state.get(result_key)
    if not saved or saved[0]!=anchor: st.info('設定を確認し、検証実行を押してください。'); return
    _,ticker,sector,years,h,threshold,fee,initial,before,minimum,start,end,n,events,summary,stats,curves,trades,has_cal,coverage=saved
    st.write(f'**実行済み設定：{ticker}／{sector}／{start.date()}〜{end.date()}／{n}営業日／{h}日保有／片道{fee:g}bp**')
    st.caption('価格は配当調整済み。SPY取得日を営業日基準とし、祝日・全営業日を独立照合していません。表示する結果は保存済み設定です。変更後は再実行。')
    if not has_cal: st.warning('決算前売却の過去検証は未実施（予定日履歴なし）。A〜Fは決算を含まない技術条件のみの研究です。')
    else: st.warning(f'決算予定を確認できる日 {coverage}/{n}。Gは不明時に購入せず、保有中に不明なら撤退。実際の発表日との照合・変更の完全性は未確認。')
    if extended==16:
        accuracy16_display(st.session_state['audit16_extra'],ticker,sector,start,end,h,threshold,fee,initial)
        return
    if extended:
        audit15_display(st.session_state['audit15_extra'],ticker,sector,start,end,h,threshold,fee,initial)
        st.subheader('参考：従来の第14版検証（同一設定）')
    st.subheader('① 判断ミスを減らせたか：同じ日足候補の比較')
    st.caption(f'騙しの参考＝翌始値から5営業日以内に{threshold:g}%以上逆行。正式な騙しの定義ではありません。各候補の仮想買付から固定{h}日後までをStopなしで測定。5日未満のデータは除外。候補重複があるため独立試行ではありません。条件不明は見送り成績に混ぜません。')
    st.dataframe(summary.round(3),hide_index=True,use_container_width=True)
    with st.expander('5・10・20営業日後の成績を比較'):
        all_h=pd.concat([audit14_summary(events,k,threshold).assign(評価営業日=k) for k in (5,10,20)],ignore_index=True)
        st.dataframe(all_h.round(3),hide_index=True,use_container_width=True)
        st.caption('期間ごとに評価可能な候補数が異なります。5日内逆行率の判定期間は全表で5日です。')
    st.write('「見送り」の損失件数は回避できた可能性のある損失、「利益件数」は見送った利益機会です。各段階は直前段階の通過候補のみを比較。利益割合の改善だけで有効性を断定しません。')
    st.caption('Cは市場・個別株50日線/20日株価/CMF・所属セクターの第2/日週雲/50日線/20日株価/RS/CMFを確認。Dは個別株の日週雲を追加。Eは第13版の候補・翌始値の買値範囲と雲等の下限を確認。旧週足監視の個別設定、手入力注文価格・株数・円換算は再現せず、統一条件で比較します。')
    st.subheader('② 日足と週足の矛盾・高値追いの観察')
    contradiction=events['日足雲'].eq(True)&events['週足雲'].eq(False); chase=events['上限超過'].eq(True)
    st.write(f'日足候補 {len(events)}件（{events["判定日"].nunique()}日）／日足雲上・週足雲未成立 {int(contradiction.sum())}件／自動上限超過 {int(chase.sum())}件')
    detail=[]
    for label,mask in [('日足雲上・週足雲条件未成立',contradiction),('自動上限超過',chase)]:
        r=events.loc[mask,f'{h}日損益'].dropna(); detail.append({'理由':label,'評価件数':len(r),'平均損益%':r.mean(),'損失件数':int(r.lt(0).sum()),'利益件数':int(r.gt(0).sum())})
    st.dataframe(pd.DataFrame(detail).round(3),hide_index=True,use_container_width=True)
    st.subheader('③ 資産推移・待機資金・損失管理')
    st.caption('1銘柄・同時1ポジション・全現金投入・端株可。実際の資金リスク設定とは異なる統一比較。Aは日足だけ、B以降は第2条件終了で翌始値撤退。EとFで構造的Stopを比較。最大保有日数は全方式同じ。期末評価用決済。現金金利、税、為替、実約定・追加スリッページなし。稼働率は終値時点。')
    st.dataframe(stats.round(3),hide_index=True,use_container_width=True)
    st.line_chart(curves/initial*100)
    st.caption('初期資金=100。SPY保有は参考線（第2限定ではない）。Stopは窓開け時に始値、日中に到達した場合はStop価格と仮定。実際はさらに不利になる場合があります。')
    st.caption('翌始値が許容範囲内であればその価格で約定できる仮定です。実際の注文の約定保証はありません。第2条件終了は日足終値の30週線割れも含みます。Gは予定日不明・変更で手仕舞う場合があり、Fとの成績差は決算売却単独の因果効果ではありません。')
    st.subheader('④ 取引明細・相談用レポート')
    st.download_button('全日足候補と判定CSV',events.to_csv(index=False).encode('utf-8-sig'),'audit14_events.csv','text/csv')
    st.download_button('全取引明細CSV',trades.to_csv(index=False).encode('utf-8-sig'),'audit14_trades.csv','text/csv')
    st.download_button('日別資産推移CSV',curves.to_csv().encode('utf-8-sig'),'audit14_equity.csv','text/csv')
    with st.expander('取引明細'): st.dataframe(trades,hide_index=True,use_container_width=True)
    lines=[f'【第14版・判断ミス削減検証】{ticker}／{sector}／{start.date()}〜{end.date()}／{n}営業日／最大{h}日保有／初期{initial:g}USD／片道{fee:g}bp／騙し参考5日内−{threshold:g}%逆行',f'決算履歴 {"入力あり・完全性未確認" if has_cal else "なし・未検証"}／予定日確認{coverage}/{n}日／期限{before}暦日前・最低{minimum}日',f'日足候補 {len(events)}件／日足週足矛盾 {int(contradiction.sum())}件／上限超過 {int(chase.sum())}件','【同じ候補の段階別比較】',summary.round(3).to_string(index=False),'【資産比較】',stats.round(3).to_string(index=False),f'SPY参考資産損益 {100*(curves.iloc[-1]["SPY保有（参考）"]/initial-1):+.3f}%','研究用。単一銘柄・所属業種固定・条件選定の偏り・候補重複あり。決算予定の完全性と実約定未確認。旧第11版と別の検証。','相談：騙し回避・週足確認・高値追い防止・待機資金・決算前手仕舞いの効果を確認してください。']
    st.code('\n'.join(lines),language=None)


if page=="判断材料の精度検証（第16版）":
    audit14_dashboard(anchor,now,extended=16)
    st.stop()

if page=="上昇確認・押し目待機検証":
    audit14_dashboard(anchor,now,extended=True)
    st.stop()

if page=="厳選エントリー・判断ミス検証":
    audit14_dashboard(anchor,now)
    st.stop()

if page=="第2ステージ限定・5年検証":
    st.warning("第11版の旧ルール検証です。第12・13版の条件は別画面「厳選エントリー・判断ミス検証」で研究できます（決算履歴は任意・不足時は未検証）。")
    stage2_dashboard(anchor,now)
    st.stop()

if page=="米国11セクター比較":
    sector_dashboard(anchor,now)
    st.stop()

cutoff = confirmed_through(now, symbol)

def retry_price():
    if st.button("株価を再取得", key="quotes_retry"):
        load.clear(symbol, anchor, cutoff)
        st.rerun()


try:
    with st.spinner(f"{symbol} の日足を読み込んでいます…"):
        full = load(symbol, anchor, cutoff)
        if full.empty:
            raise ValueError("選択範囲で確定済みの日足を取得できませんでした。")
except Exception as exc:
    st.error(f"{symbol} の株価を取得できませんでした。市場と銘柄コードを確認して、再取得してください。")
    retry_price()
    with st.expander("取得エラーの詳細"):
        st.text(str(exc))
    st.stop()

initial = full.index.searchsorted(pd.Timestamp(anchor), side="right") - 1
if initial < 0:
    st.warning(f"{symbol} は {anchor} 以前の足が0本です。取得できた最初の日は {full.index[0].date()} です。左の「開始する分析日」をこの日以降に変更してください。")
    retry_price()
    st.stop()
key=(symbol,anchor)
if st.session_state.get("active")!=key:
    st.session_state.active=key
    st.session_state.pos=initial
pos=max(initial, min(st.session_state.pos,len(full)-1))
if st.button("次の1営業日を表示",disabled=pos>=len(full)-1):
    pos+=1
    st.session_state.pos=pos
d=indicators(full.iloc[:pos+1])
r=d.iloc[-1]
day=d.index[-1].date()
st.subheader(f"{symbol}　{day} まで")
st.caption(f"選択した開始日 {anchor}（取引所の日付） ／ 判定に使用した日足 {day}")
if day < anchor:
    st.info("選択日の日足がまだ使えないため、それ以前に取得できた最新の日足を表示しています。取引中・休場・配信待ちの場合があります。")
    if len(d) >= 50:
        retry_price()
with st.sidebar.expander("判定・資金設定",expanded=True):
    band=st.number_input("線への接近幅（％）",0.1,10.,2.)
    budget=st.number_input("使える現金（円）",1,value=1000000)
    risk=st.number_input("1取引の許容損失（％）",0.01,100.,0.5)
    unit=st.number_input("売買単位（株）",1,value=1 if us else 100,key="unit"+market)
    mult=st.number_input("利益目標（損失幅の倍数）",0.1,20.,3.)
with st.sidebar.expander("ステージ判定（週足の監視条件）"):
    base_weeks = st.number_input("もみ合いを測る週数", 6, 26, 12)
    max_width = st.number_input("もみ合いの最大値幅（％）", 1.0, 60.0, 20.0)
    min_volume = st.number_input("上抜け週の最低出来高倍率", 1.0, 5.0, 1.5, step=0.1)

WEEK_SLOPE_TOL = 0.001  # +/-0.1%, independent research setting

def completed_weeks(daily, as_of):
    """Conservative boundary: only Friday-labelled weeks ending by last observed day."""
    daily = daily.loc[:pd.Timestamp(as_of)]
    if daily.empty:
        return daily.resample("W-FRI").last()
    boundary = min(pd.Timestamp(as_of), daily.index[-1])
    grouped = daily.resample("W-FRI")
    weeks = grouped.agg({"High":"max", "Low":"min", "Close":"last"})
    vol = daily.Volume.where(daily.Volume > 0).resample("W-FRI")
    weeks["Volume"] = vol.sum(min_count=1).where(vol.count() == grouped.size())
    weeks = weeks.loc[:boundary].copy()
    if daily.index[0].weekday() != 0:
        weeks = weeks.iloc[1:]
    return weeks

def weekly_ma(daily, day):
    return completed_weeks(daily, day).Close.rolling(30, min_periods=30).mean()

def weekly_watch(daily, as_of, base_weeks, max_width, min_volume, currency):
    """Replay completed weeks so a qualified breakout survives later normal-volume weeks."""
    weeks = completed_weeks(daily, as_of)
    weeks["ma"] = weeks.Close.rolling(30).mean()
    weeks["prev_ma"] = weeks.ma.shift()
    weeks["ma4"] = weeks.ma.shift(4)
    weeks["above4"] = (weeks.Close > weeks.ma).rolling(4).sum() == 4
    weeks["upper"] = weeks.High.shift().rolling(base_weeks).max()
    weeks["lower"] = weeks.Low.shift().rolling(base_weeks).min()
    recent = base_weeks - base_weeks // 2
    first = weeks.shift(recent + 1)
    second = weeks.shift(1)
    span = weeks.upper - weeks.lower
    weeks["sideways"] = (
        (span > 0)
        & (first.High.rolling(base_weeks - recent).max() >= weeks.upper - span / 4)
        & (second.High.rolling(recent).max() >= weeks.upper - span / 4)
        & (first.Low.rolling(base_weeks - recent).min() <= weeks.lower + span / 4)
        & (second.Low.rolling(recent).min() <= weeks.lower + span / 4)
    )
    weeks["avg_volume"] = weeks.Volume.shift().rolling(10).mean()
    active = None
    state, reason = "判定保留", "30週線の向きの比較には、連続した確定週足が31本必要です。"
    details = []
    for w in weeks.itertuples():
        if any(pd.isna(v) for v in (w.Close, w.ma, w.prev_ma, w.upper, w.lower)):
            active = None
            state, reason = "判定保留", "30週線の向きと、もみ合い範囲を計算できる確定週足が不足しています。"
            details = []
            continue
        details = [f"週終値 {w.Close:,.2f}{currency} ／ 30週線 {w.ma:,.2f}{currency}（前週 {w.prev_ma:,.2f}）"]
        if active and (w.Close <= w.ma or w.Close < active["upper"] or w.ma < w.prev_ma * (1-WEEK_SLOPE_TOL)):
            active = None
        if active is None:
            width = 100 * (w.upper / w.lower - 1)
            ratio = w.Volume / w.avg_volume if w.avg_volume > 0 else np.nan
            vol_text = f"{ratio:.2f}倍" if pd.notna(ratio) else "不足"
            details += [f"直前{base_weeks}週の範囲 {w.lower:,.2f}〜{w.upper:,.2f}{currency}（幅 {width:.1f}％／設定 {max_width:g}％以内）",
                        f"週出来高は直前10週平均比 {vol_text}（設定 {min_volume:g}倍以上）"]
            missing = []
            if width > max_width and not np.isclose(width, max_width, rtol=1e-12):
                missing.append("もみ合いの値幅が設定を超過")
            if not w.sideways:
                missing.append("期間の前半・後半で上限付近と下限付近を往復する形が未成立")
            if w.Close <= w.upper:
                missing.append(f"週終値で上限 {w.upper:,.2f}{currency} を超えるのを待つ")
            if w.Close <= w.ma:
                missing.append("週終値が30週線以下")
            if w.ma < w.prev_ma * (1-WEEK_SLOPE_TOL):
                missing.append("30週線が前週比−0.1％未満")
            if pd.isna(ratio):
                missing.append("週出来高の比較データ不足")
            elif ratio < min_volume:
                missing.append(f"週出来高 {ratio:.2f}倍が設定 {min_volume:g}倍未満")
            details.append("突入条件：" + ("／".join(missing) if missing else "すべて成立"))
            continuation = (pd.notna(w.ma4) and w.above4 and w.ma > w.ma4
                            and w.ma >= w.prev_ma*(1-WEEK_SLOPE_TOL))
            details.append(f"継続条件：直近4確定週の終値が30週線より上 {'成立' if w.above4 else '未成立'}／30週線4週前比 {((w.ma/w.ma4-1)*100):+.2f}％（必要：0％超）／前週比 {((w.ma/w.prev_ma-1)*100):+.2f}％（必要：−0.1％以上）")
            if missing:
                if continuation:
                    state, reason = "監視対象", "上昇継続候補（突入の確認とは別）。直近4確定週が30週線より上、30週線が4週前より上で前週比−0.1％以上。突入未成立項目：" + "／".join(missing)
                else:
                    state = "判定保留" if pd.isna(ratio) or pd.isna(w.ma4) else "監視対象外"
                    reason = "突入・継続条件がそろいません。" + "／".join(missing)
            else:
                active = dict(date=w.Index.date(), upper=w.upper, ratio=ratio)
        if active:
            state = "監視対象"
            reason = (f"{active['date']} 終了週に上限 {active['upper']:,.2f}{currency}を突破"
                      f"（週出来高 {active['ratio']:.2f}倍）。突入確認済み・上昇維持。週終値は旧上限以上・30週線より上、30週線は前週比−0.1％以上です。")
    week_label = str(weeks.index[-1].date()) if len(weeks) else "なし"
    return state, reason, week_label, details


def find_price_boxes(data, window=15, max_width=0.08):
    """Fix the range at confirmation and extend it until a close outside it."""
    highs, lows, closes = (data[col].to_numpy() for col in ("High", "Low", "Close"))
    boxes = []
    end = window - 1
    while end < len(data):
        start = end - window + 1
        high_window, low_window = highs[start:end+1], lows[start:end+1]
        upper, lower = float(high_window.max()), float(low_window.min())
        width = upper - lower
        mid = window // 2
        if 0 < width <= lower * max_width:
            # Require visits to both outer quarters in both halves of the window.
            near_top = high_window >= upper - width / 4
            near_bottom = low_window <= lower + width / 4
            if all(part.any() for part in (near_top[:mid], near_top[mid:],
                                            near_bottom[:mid], near_bottom[mid:])):
                outside = end + 1
                while outside < len(data) and lower <= closes[outside] <= upper:
                    outside += 1
                boxes.append(dict(start=start, confirmed=end, end=outside-1, upper=upper,
                                  lower=lower, exit=outside if outside < len(data) else None))
                # A new box can begin forming on the first close outside this range.
                end = outside + window - 1
                continue
        end += 1
    return boxes


def price_gap(amount, close, unit):
    def number(value):
        return "0.01未満" if 0 < value < 0.01 else f"{value:,.2f}"

    return f"{number(amount)}{unit}（終値比 {number(amount / close * 100)}％）"


def pullback_zones(data, line, band, unit, ma_hit, line_hit):
    bar = data.iloc[-1]
    candidates = []
    if bar.MA20 > data.MA20.iloc[-6]:
        candidates.append(("20日線", float(bar.MA20), ma_hit))
    if line is not None:
        candidates.append(("谷の線", float(line.iloc[-1]), line_hit))
    zones = []
    for name, level, hit in candidates:
        lower, upper = level * (1 - band/100), level * (1 + band/100)
        distance = max(bar.Close - upper, lower - bar.Close, 0)
        if bar.Close > upper:
            position = f"上端まであと{price_gap(distance, bar.Close, unit)}の下落"
        elif bar.Close < lower:
            position = f"下端まであと{price_gap(distance, bar.Close, unit)}の上昇"
        else:
            position = "終値はすでに帯の中（距離 0）"
        if hit:
            status = "当日の安値が帯に入り、終値も線以上で接近成立"
        else:
            if bar.Low > upper:
                low_status = f"安値は上端に{bar.Low-upper:,.2f}{unit}届かず"
            elif bar.Low < lower:
                low_status = f"安値は下端を{lower-bar.Low:,.2f}{unit}下回った"
            elif abs(bar.Low/level-1) > band/100:
                low_status = "安値は丸め前の判定で接近幅の外"
            else:
                low_status = "安値は帯の中"
            close_status = ("終値は線以上" if bar.Close >= level else
                            f"終値が線を下回り、線まであと{price_gap(level-bar.Close, bar.Close, unit)}の上昇")
            status = f"{low_status}、{close_status}"
        zones.append(dict(name=name, level=level, lower=lower, upper=upper,
                          distance=float(distance), hit=bool(hit), position=position, status=status))
    return sorted(zones, key=lambda z: (not z["hit"], z["distance"]))


def show_price_chart(data, support, cup, us, zones=()):
    bars = data.tail(252).copy()
    bars["date"] = bars.index.strftime("%Y-%m-%d")
    bars["trend"] = support.reindex(bars.index) if support is not None else np.nan
    bars["cupPoint"] = np.nan
    for field in ("upper", "lower"):
        bars[field] = np.nan
    if cup:
        for field in ("upper", "lower"):
            bars.loc[cup["start"]:, field] = cup[field]
        for point, field in (("left", "High"), ("bottom", "Low"), ("right", "High")):
            when = cup[point]
            if when in bars.index:
                bars.loc[when, "cupPoint"] = bars.loc[when, field]
    columns = ["date","Open","High","Low","Close","Volume","MA20","MA50","MA200",
               "trend","cupPoint","upper","lower"]
    payload = bars[columns].to_json(orient="records")
    boxes = find_price_boxes(data)
    offset = len(data) - len(bars)
    markup = CHART_HTML.replace("__BARS__", payload).replace("__BOXES__", json.dumps(boxes))
    markup = markup.replace("__ZONES__", json.dumps(zones, ensure_ascii=False))
    embed_html(markup.replace("__OFFSET__", str(offset)).replace("__UNIT__", "ドル" if us else "円"),
               height=720, scrolling=True)


CHART_HTML = """
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;background:white;color:#16191f;font:14px -apple-system,BlinkMacSystemFont,sans-serif}
main{border:1px solid #dce1e8;border-radius:10px;padding:9px;max-width:100%}
nav,.legend{display:flex;flex-wrap:wrap;gap:4px;margin:6px 0}
button{font:inherit;background:white;color:#18202c;border:1px solid #cdd4de;border-radius:5px;min-height:34px;padding:4px 8px}
nav button[aria-pressed=true]{background:#22334e;color:white}
.legend button[aria-pressed=false]{opacity:.5;text-decoration:line-through}
canvas{display:block;width:100%;height:320px;touch-action:pan-y}
#ohlc,#values{line-height:1.6;font-variant-numeric:tabular-nums}small{color:#495568}
</style>
<main><b>日足（__UNIT__）</b><nav aria-label="表示する営業日数"></nav>
<div id="ohlc" aria-live="polite"></div><canvas tabindex="0" aria-label="日足と出来高。タップまたは左右キーで日付を選択"></canvas>
<div id="zoneKey"></div><div class="legend"></div><div id="boxInfo" aria-live="polite"></div><div id="values"></div>
<details><summary>水色のボックスの見方</summary>
直近15営業日の最高値と最安値の差が最安値の8％以内で、前半7日と後半8日の両方で高値が値幅の上側4分の1、安値が下側4分の1に届いたときに確定します。
確定後は上下限を固定します。水色の枠は形成開始日から描き、終値で枠を抜けた日は上向き・下向きの三角で示します。</details>
<small>陽線は赤、陰線は緑。足をタップして数値を確認。線の名前で表示を切り替えます。</small></main>
<script>
const bars=__BARS__;
const zones=__ZONES__;
const boxes=__BOXES__, offset=__OFFSET__;
const series=[
 ['MA20','20日線','#145ca7'],['MA50','50日線','#b2560e'],['MA200','200日線','#75429e'],
 ['trend','谷の線','#007872'],['upper','取っ手上限','#75522a'],['lower','取っ手下限','#90616e']
].filter(([key])=>bars.some(b=>b[key]!==null));
const visible=new Set(series.map(s=>s[0]));
const canvas=document.querySelector('canvas'), ctx=canvas.getContext('2d');
let count=60, picked=bars.length-1;
const fmt=v=>v.toLocaleString('ja-JP',{minimumFractionDigits:2,maximumFractionDigits:2});
function button(parent,label,action){
 const el=document.createElement('button');el.textContent=label;el.onclick=action;parent.append(el);return el;
}
const ranges=new Map();
for(const n of [20,60,120,252]){
 ranges.set(n,button(document.querySelector('nav'),n+'日',()=>{count=n;picked=bars.length-1;draw()}));
}
const lines=new Map();
let showBoxes=true;
const boxButton=button(document.querySelector('.legend'),'ボックス（水色）',()=>{
 showBoxes=!showBoxes;draw();
});
boxButton.style.borderBottom='3px solid #287897';
for(const [key,label,color] of series){
 const el=button(document.querySelector('.legend'),label,()=>{
  if(visible.has(key))visible.delete(key);else visible.add(key);draw();
 });
 el.style.borderBottom='3px solid '+color;lines.set(key,el);
}
function draw(){
 const width=canvas.clientWidth,height=320,scale=window.devicePixelRatio||1;
 if(width<80)return;
 canvas.width=Math.round(width*scale);canvas.height=Math.round(height*scale);ctx.scale(scale,scale);
 const start=Math.max(0,bars.length-count), rows=bars.slice(start);
 const first=offset+start, last=first+rows.length-1;
 const inView=showBoxes?boxes.filter(b=>b.start<=last&&(b.exit??b.end)>=first):[];
 const samples=rows.flatMap(b=>[b.Low,b.High,...Array.from(visible,k=>b[k])]).filter(Number.isFinite);
 for(const zone of zones)samples.push(zone.lower,zone.upper);
 for(const box of inView)samples.push(box.upper,box.lower);
 const low=Math.min(...samples),high=Math.max(...samples),pad=Math.max((high-low)*.07,Math.abs(high)*.0002,.00001);
 const max=high+pad,min=low-pad;
 ctx.font='11px sans-serif';
 const axis=width-Math.max(54,ctx.measureText(fmt(max)).width+8);
 const edge=axis-zones.length*22;
 const step=(edge-4)/rows.length;
 const x=i=>4+(i+.5)*step, y=v=>8+211*(max-v)/(max-min);
 function stroke(x1,y1,x2,y2,color){
  ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();
 }
 ctx.fillStyle='#fff';ctx.fillRect(0,0,width,height);
 for(let i=0;i<=4;i++){
  const val=min+(max-min)*i/4;stroke(2,y(val),axis,y(val),'#e1e5eb');
  ctx.fillStyle='#242d38';ctx.fillText(fmt(val),axis+3,y(val)+4);
 }
 const latest=bars[bars.length-1];
 zones.forEach((z,i)=>{
  const zx=edge+3+i*22;
  ctx.fillStyle='#ffe0a0';ctx.fillRect(zx,y(z.upper),16,Math.max(1,y(z.lower)-y(z.upper)));
  stroke(zx,y(z.level),zx+16,y(z.level),'#986200');
  stroke(zx,y(latest.Close),zx+16,y(latest.Close),'#171717');
  ctx.fillStyle='#4b3920';ctx.fillText(z.name==='20日線'?'20':'谷',zx,234);
 });
 document.querySelector('#zoneKey').textContent=zones.length?
  latest.date+' の押し目目安（右端）　金色の帯＝安値の接近範囲 ／ 茶線＝支持線 ／ 黒線＝分析日の終値':'';
 const vol=Math.max(1,...rows.map(b=>b.Volume));
 for(const box of inView){
  if(box.end<first)continue;
  const bx=leftEdge(Math.max(0,box.start-first)), by=y(box.upper);
  const bw=leftEdge(Math.min(rows.length,box.end-first+1))-bx, bh=y(box.lower)-by;
  ctx.fillStyle='rgba(76,176,213,.19)';ctx.fillRect(bx,by,bw,bh);
  ctx.strokeStyle='#287897';ctx.strokeRect(bx,by,bw,bh);
 }
 function leftEdge(i){return 4+i*step}
 rows.forEach((b,i)=>{
  const color=b.Close>=b.Open?'#c62e37':'#087e55';
  stroke(x(i),y(b.High),x(i),y(b.Low),color);
  const w=Math.max(1,step*.67);ctx.fillStyle=color;
  ctx.fillRect(x(i)-w/2,Math.min(y(b.Open),y(b.Close)),w,Math.max(1,Math.abs(y(b.Open)-y(b.Close))));
  ctx.globalAlpha=.58;const h=43*b.Volume/vol;ctx.fillRect(x(i)-w/2,290-h,w,h);ctx.globalAlpha=1;
  if(b.cupPoint!==null){ctx.beginPath();ctx.arc(x(i),y(b.cupPoint),3.4,0,Math.PI*2);ctx.fillStyle='#452761';ctx.fill();}
 });
 for(const [key,,color] of series){
  if(!visible.has(key))continue;
  ctx.lineWidth=1.8;ctx.setLineDash(key==='trend'||key==='upper'||key==='lower'?[5,3]:[]);
  for(let i=1;i<rows.length;i++)if(rows[i-1][key]!==null&&rows[i][key]!==null)
   stroke(x(i-1),y(rows[i-1][key]),x(i),y(rows[i][key]),color);
 }
 ctx.setLineDash([]);ctx.lineWidth=1;ctx.fillStyle='#374151';ctx.fillText('出来高',4,240);
 for(const box of inView){
  if(box.exit===null||box.exit<first||box.exit>last)continue;
  const i=box.exit-first, up=rows[i].Close>box.upper;
  const cx=x(i), cy=y(rows[i].Close), sign=up?1:-1;
  ctx.fillStyle='#165e7c';ctx.beginPath();ctx.moveTo(cx,cy-sign*5);
  ctx.lineTo(cx-4,cy+sign*3);ctx.lineTo(cx+4,cy+sign*3);ctx.closePath();ctx.fill();
 }
 for(const i of [0,Math.floor(rows.length/2),rows.length-1]){
  const label=rows[i].date.slice(5);ctx.fillText(label,Math.min(edge-31,Math.max(2,x(i)-15)),308);
 }
 const b=bars[picked],pos=x(picked-start);
 ctx.setLineDash([3,3]);stroke(pos,5,pos,292,'#505866');stroke(2,y(b.Close),edge,y(b.Close),'#68717d');ctx.setLineDash([]);
 document.querySelector('#ohlc').textContent=b.date+'　終値 '+fmt(b.Close)+' __UNIT__';
 const dayIndex=picked+offset;
 const box=inView.find(box=>box.start<=dayIndex&&dayIndex<=(box.exit??box.end));
 const info=document.querySelector('#boxInfo');
 info.hidden=!showBoxes;
 if(!box)info.textContent='この日に確定済みのボックスはありません。';
 else if(dayIndex<box.confirmed)info.textContent='ボックス形成期間（この日時点では未確定）';
 else{
  const status=dayIndex===box.exit?(b.Close>box.upper?'▲ 終値で上抜け':'▼ 終値で下抜け'):
   (dayIndex===box.confirmed?'ボックス確定':'ボックス内');
  info.textContent=status+'　上限 '+fmt(box.upper)+' __UNIT__ ／ 下限 '+fmt(box.lower)+' __UNIT__';
 }
 boxButton.setAttribute('aria-pressed',showBoxes);
 document.querySelector('#values').textContent='始 '+fmt(b.Open)+'　高 '+fmt(b.High)+'　安 '+fmt(b.Low)+'　出来高 '+(b.Volume===null?'未取得':b.Volume.toLocaleString('ja-JP')+'株');
 for(const [n,el] of ranges)el.setAttribute('aria-pressed',n===count);
 for(const [key,el] of lines)el.setAttribute('aria-pressed',visible.has(key));
 function selectBar(e){const i=Math.floor((e.clientX-canvas.getBoundingClientRect().left-4)/step);
  const next=start+Math.max(0,Math.min(rows.length-1,i));if(next!==picked){picked=next;draw()}}
 canvas.onclick=selectBar;
 canvas.onpointermove=e=>{if(e.pointerType==='mouse')selectBar(e)};
 canvas.onkeydown=e=>{if(!['ArrowLeft','ArrowRight'].includes(e.key))return;e.preventDefault();
  picked=Math.max(start,Math.min(bars.length-1,picked+(e.key==='ArrowLeft'?-1:1)));draw();};
}
new ResizeObserver(draw).observe(canvas);draw();
</script>
"""
currency = "ドル" if us else "円"
watch, weekly_reason, week_end, weekly_details = weekly_watch(
    d, day, base_weeks, max_width, min_volume, currency
)
# 第11版の厳格な週足ゲートを既存の個別株売買にも追加する。
strict_stage = stage2_series(d.Close).iloc[-1]
strict_stage_ok = pd.notna(strict_stage.stage) and bool(strict_stage.stage)
if not strict_stage_ok:
    watch = '判定保留' if pd.isna(strict_stage.stage) else '監視対象外'
    weekly_reason = '第11版・第2ステージ限定条件：'+stage2_label(strict_stage.stage)+'。直近4確定週の各終値が30週線超、前週比・4週前比ともに正が必要。旧判定：'+weekly_reason
elif pd.isna(strict_stage.ma) or r.Close<=strict_stage.ma:
    watch = '監視対象外'
    weekly_reason = '第2ステージ週足条件は成立。ただし日足終値が確定30週線以下のため新規購入見送り。'+weekly_reason
st.info('第11版・第2ステージ限定：'+stage2_label(strict_stage.stage)+'。週足条件外では新規買付を行いません。既存の日足・資金・監視条件も必要。')
overview = st.container()
with overview.expander("週足（しゅうあし）と日足（ひあし）の読み方"):
    st.write("ローソク足1本が表す期間は、週足なら1週間、日足なら1営業日です。押し目とは、上昇の途中で株価が一時的に下がる場面です。")
    st.write("たとえば、金曜の終値が3週続けて100円 → 104円 → 108円なら、週ごとの終値は上昇しています。その最後の週に、日ごとの終値が110円 → 106円 → 108円と動けば、日足では途中の下げと戻りが見えます。")
    st.caption("週足の押し目は、週ごとの値動きで見える一時的な下げのことです。このアプリでは、週足で上昇期の条件を確認し、押し目の価格と反発は日足で調べます。")
if len(d) < 50:
    overview.warning(f"購入判定　判定保留｜ステージ判定（週足）：{weekly_reason}")
    st.info(f"{symbol} の {day} までの日足は {len(d)} 本です。取得できた日足を下に表示します。日足の押し目・カップの分析は50本から利用できます。")
    show_price_chart(d, None, None, us)
    retry_price()
    st.stop()
_,_,line,mhit,lhit,p,pull,handle,squeeze=evaluate(d,band)
zones = pullback_zones(d, line, band, currency, mhit, lhit)
no_zone = "20日線が5営業日前より高くなるか、上向きの谷の線が成立すると、押し目の目安価格を表示します。"
zone_lines = [
    f"{z['name']} {z['level']:,.2f}{currency}｜接近帯 {z['lower']:,.2f}〜{z['upper']:,.2f}{currency}。"
    f"{z['position']}。{z['status']}。" for z in zones
]
stage_text = f"週足：{watch}"
if day.weekday() != 4:
    st.caption(f"週足は {week_end} 終了週まで。分析日 {day} の未確定週は除外します。金曜休場週は翌取引日以降に反映する保守的な方式です。")
st.caption(f"20日線接近：{'あり' if mhit else 'なし'}　／　谷の線：{'未成立' if line is None else '接近' if lhit else '成立・距離あり'}　／　前日のバンド幅：{'収縮' if squeeze else '収縮判定外'}")
st.write(f"**日足の押し目までの距離**　{day} の終値 {r.Close:,.2f}{currency} ／ 安値 {r.Low:,.2f}{currency}")
for detail in zone_lines or [no_zone]:
    st.write(detail)
if zones:
    st.caption(f"距離は当日の終値から接近帯の最も近い端まで。接近の判定には、当日の安値が支持線の±{band:g}％以内で、終値が支持線以上という2条件を使います。")
show_price_chart(d,line,p,us,zones)
def compare_prices(stock, market_close, sessions, previous_us_close=False):
    stock = stock.dropna().sort_index().rename("stock")
    market_close = market_close.dropna().sort_index().rename("market")
    if previous_us_close:
        # The US session with the same calendar date ends after Tokyo's close.
        quotes = market_close.to_frame()
        quotes["market_day"] = quotes.index
        paired = pd.merge_asof(stock.to_frame(), quotes, left_index=True, right_index=True,
                               allow_exact_matches=False, tolerance=pd.Timedelta(days=5))
    else:
        paired = pd.concat([stock, market_close], axis=1, join="inner")
        paired["market_day"] = paired.index
    history = paired.dropna().loc[lambda x: (x.stock > 0) & (x.market > 0)]
    pairs = history.tail(sessions).copy()
    if len(pairs) < 2:
        return pairs
    for col in ("stock", "market"):
        pairs[col+"_index"] = 100 * pairs[col] / pairs[col].iloc[0]
    ratio = history["stock"] / history["market"]
    rs = ratio / ratio.loc[pairs.index[0]] * 100
    # Include earlier sessions so the first visible date can have a full average.
    pairs["rs"] = rs.reindex(pairs.index)
    pairs["rs_ma20"] = rs.rolling(20, min_periods=20).mean().reindex(pairs.index)
    pairs["rs_change20"] = (rs / rs.shift(20) - 1).mul(100).reindex(pairs.index)
    pairs["stock_change20"] = (history.stock / history.stock.shift(20) - 1).mul(100).reindex(pairs.index)
    pairs["market_change20"] = (history.market / history.market.shift(20) - 1).mul(100).reindex(pairs.index)
    return pairs


def cmf20(daily):
    # CMF is based on the position of the close within the daily range, weighted by volume.
    volume = daily.Volume.where(daily.Volume > 0)
    span = daily.High - daily.Low
    multiplier = ((2 * daily.Close - daily.High - daily.Low) / span.where(span > 0)).where(span != 0, 0)
    multiplier = multiplier.where(span >= 0).clip(-1, 1)
    cmf = (multiplier * volume).rolling(20, min_periods=20).sum() / volume.rolling(20, min_periods=20).sum()
    return cmf


def relative_context(daily, market_close, as_of, previous_us_close=False):
    # Use identical date alignment to the daily RS chart, and only completed weeks.
    daily = daily.loc[:pd.Timestamp(as_of)]
    market_close = market_close.loc[:pd.Timestamp(as_of)]
    paired = compare_prices(daily.Close, market_close, len(daily), previous_us_close)
    if len(paired) < 2:
        return pd.Series(dtype=float), cmf20(daily), []
    ratio = paired.stock / paired.market
    weekly = ratio.resample("W-FRI").last().loc[:min(pd.Timestamp(as_of), paired.index[-1])]
    if len(weekly) and paired.index[0].weekday() != 0:
        weekly = weekly.iloc[1:]
    mansfield = (weekly / weekly.rolling(52, min_periods=52).mean() - 1) * 100
    cmf = cmf20(daily)
    r = paired.iloc[-1]
    lines = []
    if paired.index[-1] != daily.index[-1]:
        lines.append(f"市場比較の最終日は {paired.index[-1].date()} です。分析日と異なるため、最新の総合評価は保留します。")
    if pd.notna(r.rs_change20):
        a, b, rel = r.stock_change20, r.market_change20, r.rs_change20
        lines.append(f"直近20営業日（比較可能日）：銘柄 {a:+.2f}％、市場 {b:+.2f}％、RS変化 {rel:+.2f}％。")
        if rel > 0 and a > 0:
            lines.append("株価が上昇し、市場よりも強い動きです。")
        elif rel > 0 and a <= 0:
            lines.append("市場より強いものの、株価自体は上昇していません。下落への抵抗力と、資金流入は別です。")
        elif rel < 0:
            lines.append("直近20営業日では市場より弱い動きです。")
        else:
            lines.append("直近20営業日の相対強度は横ばいです。")
    else:
        lines.append("20営業日前との比較に必要なデータが不足しています。")
    if pd.notna(r.rs_ma20):
        gap = (r.rs / r.rs_ma20 - 1) * 100
        lines.append(f"短期RS：20日平均との乖離 {gap:+.2f}％（{'平均より上' if gap > 0 else '平均より下' if gap < 0 else '平均と同じ'}）。")
    m = mansfield.iloc[-1] if len(mansfield) else np.nan
    if pd.notna(m):
        lines.append(f"長期RS（{mansfield.index[-1].date()}終了週）：{m:+.2f}％。過去52週の相対強度平均より{'上' if m > 0 else '下' if m < 0 else '同じ水準'}です。")
    else:
        lines.append("長期RS：連続52週の比較データが不足しています。")
    c = cmf.iloc[-1] if len(cmf) else np.nan
    if pd.notna(c):
        pressure = '買い圧力優勢' if c > .05 else '売り圧力優勢' if c < -.05 else '中立圏'
        lines.append(f"CMF20：{c:+.3f}（{pressure}）。実際の資金流入額ではありません。")
    else:
        lines.append("CMF20：出来高データ不足のため判定保留。")
    if paired.index[-1] == daily.index[-1] and all(pd.notna(v) for v in (r.rs_change20, r.stock_change20, r.rs_ma20, m, c)):
        if r.rs_change20 > 0 and r.stock_change20 > 0 and r.rs > r.rs_ma20 and m > 0 and c > .05:
            lines.append("総合：株価上昇・短期と長期の相対強度・買い圧力がそろっています。資金流入を示唆する状態ですが、購入確定ではありません。")
        elif r.rs_change20 < 0 and r.rs < r.rs_ma20 and m < 0 and c < -.05:
            lines.append("総合：相対的な弱さと売り圧力が重なっています。")
        else:
            lines.append("総合：指標の方向がそろっていません。強さと出来高を分けて確認してください。")
    else:
        lines.append("総合：必要なデータがそろうまで判定保留です。")
    return mansfield, cmf, lines


def render_comparison(pairs, symbol, benchmark, us):
    from html import escape
    rows = pairs.assign(date=pairs.index.strftime("%Y-%m-%d"),
                        market_day=pairs.market_day.dt.strftime("%Y-%m-%d"))
    markup = """
<style>
*{box-sizing:border-box}body{margin:0;background:white;color:#17212c;font:14px -apple-system,sans-serif}
section{border:1px solid #dce1e8;border-radius:9px;padding:8px}p{margin:4px 0;line-height:1.55}
svg{display:block;width:100%;height:300px;touch-action:pan-y}svg text{font:11px sans-serif;fill:#434d59}
.blue{color:#155ba1}.orange{color:#a4450b}.violet{color:#704095}
#read{font-variant-numeric:tabular-nums;min-height:65px}
</style><section><p><b class="blue">__STOCK__（青）</b> ／ <b class="orange">__MARKET__（橙・破線）</b></p>
<svg role="img" tabindex="0" aria-label="上段は初日100の価格推移、下段はRSとその20日移動平均。タップまたは左右キーで日付を選択"></svg>
<div id="read" aria-live="polite"><b id="day"></b><p id="perf"></p><p id="close"></p></div></section>
<script>
const rows=__ROWS__, svg=document.querySelector('svg'), ns='http://www.w3.org/2000/svg';
const stock=document.querySelector('.blue').textContent.split('（')[0],market=document.querySelector('.orange').textContent.split('（')[0];
let selected=rows.length-1;
function add(tag,attrs,text){
 const node=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
 if(text!==undefined)node.textContent=text;svg.append(node);
}
function draw(){
 const width=svg.clientWidth;if(width<100)return;
 const right=width-54, left=4, x=i=>left+(right-left)*i/(rows.length-1);
 svg.replaceChildren();svg.setAttribute('viewBox','0 0 '+width+' 300');
 function panel(keys,colors,top,bottom){
  const vals=rows.flatMap(row=>keys.map(k=>row[k])).filter(Number.isFinite);
  const lo=Math.min(100,...vals), hi=Math.max(100,...vals), pad=Math.max(.25,(hi-lo)*.12);
  const y=v=>bottom-(v-lo+pad)*(bottom-top)/(hi-lo+2*pad);
  for(const tick of [hi+pad,100,lo-pad]){
   add('line',{x1:left,x2:right,y1:y(tick),y2:y(tick),stroke:tick===100?'#75818c':'#dfe5ea','stroke-dasharray':tick===100?'3 3':''});
   add('text',{x:right+4,y:y(tick)+4},tick.toFixed(1));
  }
  keys.forEach((key,i)=>{
   const points=rows.flatMap((r,j)=>Number.isFinite(r[key])?[x(j)+','+y(r[key])]:[]);
   if(points.length===1){
    const [cx,cy]=points[0].split(',');
    add('circle',{cx,cy,r:3,fill:colors[i]});
   }else if(points.length>1){
    add('polyline',{points:points.join(' '),fill:'none',stroke:colors[i],'stroke-width':2,'stroke-dasharray':i?'5 3':''});
   }
   if(Number.isFinite(rows[selected][key]))
    add('circle',{cx:x(selected),cy:y(rows[selected][key]),r:3,fill:colors[i]});
  });
 }
 add('text',{x:4,y:13},'終値の推移（初日＝100）');
 panel(['stock_index','market_index'],['#155ba1','#a4450b'],26,143);
 add('text',{x:4,y:169},'RS（紫・実線） ／ RSの20日平均（緑・破線）');
 panel(['rs','rs_ma20'],['#704095','#007565'],184,264);
 add('line',{x1:x(selected),x2:x(selected),y1:22,y2:267,stroke:'#68717d','stroke-dasharray':'2 4'});
 add('text',{x:left,y:287},rows[0].date);add('text',{x:right,y:287,'text-anchor':'end'},rows.at(-1).date);
 const r=rows[selected], pct=v=>(v>=100?'+':'')+(v-100).toFixed(2)+'%';
 let average='20日平均：比較データが20日分そろうと表示';
 if(Number.isFinite(r.rs_ma20)){
  const gap=100*(r.rs/r.rs_ma20-1);
  const distance=Math.abs(gap)<0.01?'0.01%未満':Math.abs(gap).toFixed(2)+'%';
  const position=Math.abs(gap)<1e-9?'平均と同じ':('平均より '+distance+' '+(gap>0?'上':'下'));
  average='20日平均 '+r.rs_ma20.toFixed(2)+'（'+position+'）';
 }
 document.querySelector('#day').textContent=r.date+'　RS '+r.rs.toFixed(2)+'　'+average;
 document.querySelector('#perf').textContent='初日から　'+stock+' '+pct(r.stock_index)+' ／ '+market+' '+pct(r.market_index);
 document.querySelector('#close').textContent='調整後終値　'+stock+' '+r.stock.toFixed(2)+'__SU__ ／ '+market+' '+r.market.toFixed(2)+'__MU__'+(r.date!==r.market_day?'（'+r.market_day+'）':'');
 function selectDate(e){
  const i=Math.round((e.clientX-svg.getBoundingClientRect().left-left)/(right-left)*(rows.length-1));
  const next=Math.max(0,Math.min(rows.length-1,i));
  if(selected!==next){selected=next;draw()}
 }
 svg.onclick=selectDate;
 svg.onpointermove=e=>{if(e.pointerType==='mouse')selectDate(e)};
}
svg.onkeydown=e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();selected=Math.max(0,Math.min(rows.length-1,selected+(e.key==='ArrowRight'?1:-1)));draw()}};
new ResizeObserver(draw).observe(svg);draw();
</script>
"""
    embed_html(markup.replace("__ROWS__",rows.to_json(orient="records"))
               .replace("__SU__","ドル" if us else "円").replace("__MU__","ドル" if benchmark=="SPY" else "円")
               .replace("__MARKET__",escape(benchmark)).replace("__STOCK__",escape(symbol)),height=470,scrolling=True)


st.subheader("市場と比べた値動き")
benchmark = "SPY" if us else st.selectbox("比較する市場ETF", ["1306.T","SPY"])
sessions = st.radio("比較期間（営業日）", [20,60,120,252],index=1,horizontal=True,key="rs_sessions")
prior_us = not us and benchmark=="SPY"
if prior_us:
    st.caption("日本株は円、SPYはドルでの値動きを比較します。東京の終値に、その時点で確定済みの米国終値を合わせます。")
rs_summary = ""
relative_lines = []
try:
    bench_close = load(benchmark, anchor, confirmed_through(now, benchmark)).Close.loc[:d.index[-1]]
    pairs = compare_prices(d.Close,bench_close,sessions,prior_us)
except Exception as exc:
    pairs = pd.DataFrame()
    st.caption(f"{benchmark} の比較データを取得できませんでした。{exc}")
if len(pairs)>=2:
    render_comparison(pairs,symbol,benchmark,us)
    rs_summary = f"{benchmark}比RS {pairs.rs.iloc[-1]:.2f}（{pairs.index[0].date()}＝100、比較最終日 {pairs.index[-1].date()}、{len(pairs)}本）"
    st.caption(f"{rs_summary}。RSが100より上なら、表示初日からの騰落率が市場を上回っています。紫の実線が緑の破線より上なら、その日のRSは直近20営業日の平均を上回っています。グラフにカーソルを合わせるかタップすると、その日の平均との差を確認できます。")
else:
    st.caption("比較できる終値が2日分そろうと、価格比較とRSを表示します。")
if len(pairs) >= 2:
    mansfield, cmf, relative_lines = relative_context(d, bench_close, day, prior_us)
    st.markdown("**市場との比較・出来高から見た現在の状態**")
    for sentence in relative_lines:
        st.write(sentence)
    st.caption("CMFの±0.05は独自設定です。第12版では−0.05以上を新規購入前の確認に使用し、保有中は警戒材料にします。")
    st.markdown("**長期の相対強度：マンスフィールドRS（週足）**")
    if mansfield.notna().any():
        graph = mansfield.tail(52).to_frame("マンスフィールドRS（％）")
        graph["基準 0％"] = 0.0
        st.line_chart(graph)
        st.caption("0より上は過去52週のRS平均より強い状態、0より下は弱い状態です。表示期間の初日を100にするRSとは別の基準です。")
    else:
        st.info("52週分の確定週足が必要です。")
    st.markdown("**買い・売り圧力：CMF20（日足）**")
    if cmf.notna().any():
        graph = cmf.tail(sessions).to_frame("CMF20")
        graph["基準 0"] = 0.0
        st.line_chart(graph)
        st.caption("プラスは買い圧力、マイナスは売り圧力の目安です。窓開けなどで株価と逆方向に動く場合もあります。")
    else:
        st.info("有効な出来高を含む20日分の日足が必要です。")
volume_ratio = f"{r['出来高比']:.2f}倍" if pd.notna(r['出来高比']) else "未取得"
cmf_daily = cmf20(d)
cmf_current = float(cmf_daily.iloc[-1]) if len(cmf_daily) and pd.notna(cmf_daily.iloc[-1]) else np.nan
cmf_text = f"{cmf_current:+.2f}" if pd.notna(cmf_current) else "未取得"
st.write(f"出来高：過去20日平均比 {volume_ratio}　｜　CMF20：{cmf_text}")
volume_notice=us_volume_notice(day,d.index) if us else ""
if volume_notice: st.warning(volume_notice)
fx=1.
if us:
    manual=st.sidebar.number_input("ドル円手入力（0＝自動取得）",0.,10000.,0.)
    try: fx=manual or float(load("JPY=X", anchor, confirmed_through(now, "JPY=X")).loc[:d.index[-1],"Close"].iloc[-1])
    except Exception: fx=None
    if fx: st.caption(f"換算 1ドル＝{fx:.2f}円")
    else: st.warning("ドル円を取得できません。株数を計算するには手入力してください。")
confirmation_checks,confirmation_report,earn_deadline,earn_remaining,personal_trend,selected_sector_trend=confirmation_personal(d,day,us,symbol,now)

st.subheader("第16版｜上昇確認・確定抵抗線・買値上限の内訳")
st.caption("押し目は支持線へ引きつける。上抜けは十分な出来高と狭い値幅を確認し、上抜け水準から1%以内。両方とも確定足で判定し、上限を超えれば見送り。数値は独自の保守的な研究設定です。")
methods = ("押し目", "好条件の上抜け")
trend_floor=None
if personal_trend:
    vals=[personal_trend['dt'],personal_trend['wt'],personal_trend['ma50'],personal_trend['stage'].ma]
    if np.isfinite(vals).all(): trend_floor=float(max(vals))
entry_data=d.reindex(personal_trend['dc'].index) if personal_trend else d
setups,resistance16=accuracy16_live_setups(entry_data,us,trend_floor if trend_floor is not None else np.nan)
st.write(f'抵抗線：{resistance16["source"]}／水準 {resistance16["price"]}／高値日 {resistance16["date"]}／確認範囲の頭上高値 {resistance16["overhead"]}・下方高値 {resistance16["cleared"]}')
st.caption('日足120本・確定週足52本の左右2本で確認した高値を利用。直近の未確定高値や調査範囲外の抵抗は未評価。頭上の確定高値がなければ1.5Rは適用しないが、他の買値上限・損失幅は維持。高値更新を保証しない。')
st.caption('上昇確認と購入タイミングは別。条件を維持する間は次の確定足で再確認。価格が戻っただけでは購入しません。')
if personal_trend:
    wma=personal_trend['stage'].ma
    supports=[('20日線',d.Close.rolling(20).mean().iloc[-1]),('50日線',personal_trend['ma50']),('30週線（確定週）',wma),('日足雲上限',personal_trend['dt']),('週足雲上限（確定週）',personal_trend['wt'])]
    st.dataframe(pd.DataFrame([{'支持・抵抗の参考':n,'水準':v,'終値からの距離%':100*(r.Close/v-1) if np.isfinite(v) and v>0 else np.nan} for n,v in supports]).round(3),hide_index=True,use_container_width=True)
plans={}
entry_report=['【第16版・エントリー確認】',str(resistance16)]
for name,setup in setups.items():
    st.write(f"**{name}：{setup['status']}**　{setup['reason']}")
    if setup['level'] is not None:
        floor=max(setup['floor'],trend_floor) if trend_floor is not None else setup['floor']
        st.write(f"支持・突破水準 {setup['level']:.2f}{currency}／買値下限 {floor:.2f}／自動上限 {setup['cap']:.2f}／構造的Stop上限 {setup['stop']:.2f}")
        if floor>setup['cap']: st.warning('買値の許容範囲なし。無理に購入しない。')
        elif r.Close>setup['cap']: st.info(f"終値が上限を超過。少なくとも {r.Close-setup['cap']:.2f}{currency} 下がる必要があります。下がっただけでは買わず、反発を再確認。")
        if setup.get('limits'):
            st.dataframe(pd.DataFrame([{'制限要因':n,'上限':v,'終値超過':bool(r.Close>v),'最も厳しい':bool(np.isclose(v,setup['cap']))} for n,v in setup['limits'].items()]).round(4),hide_index=True,use_container_width=True)
            entry_report.append('買値上限内訳：'+ '／'.join(f'{n} {v:.4f}' for n,v in setup['limits'].items()))
        st.caption(setup['detail']+'／上値抵抗参考 '+(f"{setup['resistance']:.2f}" if setup['resistance'] is not None else '対象期間に確認できる上値抵抗なし（上昇保証なし）'))
    entry_report.append(f"{name}：{setup['status']}／{setup['reason']}／支持・突破 {setup['level']}／下限 {setup['floor']}／自動上限 {setup['cap']}／Stop上限 {setup['stop']}／上値抵抗 {setup['resistance']}／{setup['detail']}")
with st.expander("取引計画の設定（必要な場合だけ変更）"):
    st.caption("想定買値の初期値は終値。上限は自動計算され、手入力では引き下げのみ可能。Stopを構造上限より高くして購入可能にすることはできません。損失幅5%以内・既知の上値抵抗まで1.5R以上を確認します。")
    tabs=st.tabs(methods)
    for method,tab in zip(methods,tabs):
        with tab:
            setup=setups[method]; prefix=str((key,str(day),method,'v13'))
            entry=st.number_input("想定買値（"+currency+"）",min_value=.0001,value=float(r.Close),format="%.4f",key=prefix+"e")
            default_stop=setup['stop'] if setup['stop'] is not None else float(d.Low.tail(10).min())*.998
            stop=st.number_input("撤退候補（"+currency+"）",min_value=.0001,value=max(.0001,float(default_stop)),format="%.4f",key=prefix+"s")
            auto_cap=setup['cap'] if setup['cap'] is not None else 0.
            manual_cap=st.number_input("追加の買値上限（0＝自動上限のみ）",min_value=0.,value=0.,format="%.4f",key=prefix+"c")
            cap=min(auto_cap,manual_cap) if manual_cap>0 else auto_cap
            if setup['cap'] is not None:
                cap=min(cap,stop/.95)
                if setup['resistance'] is not None: cap=min(cap,(setup['resistance']+1.5*stop)/2.5)
            if setup['cap'] is not None: st.write(f'実効買値上限：{cap:.4f}{currency}（手入力Stop・上値抵抗・追加上限も反映）')
            qty=size(entry,stop,fx,budget,risk,unit) if fx and np.isfinite(fx) and fx>0 and entry>stop else 0
            choice,reason=entry13_assess(setup,entry,stop,cap,qty,unit,fx,trend_floor)
            plans[method]=(choice,reason,entry,stop,cap,qty)
            entry_report.append(f"{method}：{choice}／想定 {entry:.4f}／実効入力上限 {cap:.4f}／撤退 {stop:.4f}／{reason}")
confirmation_report.extend(entry_report)

# If the two methods tie, use the pullback plan first, matching their display order.
priority = ["購入条件成立", "監視", "判定保留", "見送り", "待ち"]
method = min(methods, key=lambda name: priority.index(plans[name][0]))
choice, reason, entry, stop, cap, qty = plans[method]
daily_reason = reason
if watch != "監視対象":
    choice = "判定保留" if watch == "判定保留" else "見送り"
    reason = weekly_reason
# Final entry gate applies to both methods and all saved/copyable results.
if any(v is False for v in confirmation_checks.values()) or any(v is None for v in confirmation_checks.values()):
    blocked='、'.join(n+'：'+confirmation_text(v) for n,v in confirmation_checks.items() if v is not True)
    choice='見送り' if any(v is False for v in confirmation_checks.values()) or watch=='監視対象外' else '判定保留'
    reason='第16版・購入前確認：'+blocked+'。日足・資金の参考：'+daily_reason

with overview:
    st.subheader(f"本日の総合判定　{choice}")
    st.write(f"**① 週足のステージ判定｜上昇期として見守る銘柄か　{watch}**")
    if watch == "監視対象":
        st.write("週単位の上昇条件を満たしています。次は②で、日々の値動きを見ます。")
    elif watch == "監視対象外":
        st.write("週単位の上昇条件がそろうのを待ちます。日足で反発しても、この段階では購入候補に入りません。")
    else:
        st.write("週単位の上昇条件を確認するためのデータが足りません。")
    with st.expander(f"週足の判定理由と数値（{week_end} 終了週）"):
        st.write(weekly_reason)
        for detail in weekly_details:
            st.caption(detail)
    st.write(f"**② 第16版の購入タイミング｜{day}**")
    for n, setup in setups.items(): st.write(f"{n}：{setup['status']}／{setup['reason']}")
    st.caption("以下は従来の日足形状の参考表示。購入判定には新条件を使います。")
    if pull == "接近待ち":
        st.write("押し目の条件を待っています。")
        st.write(zone_lines[0] if zone_lines else no_zone)
    elif pull == "接近・反発待ち":
        st.write("押し目の価格帯には届きました。次に見るのは反発です。")
        st.write(plans["押し目"][1])
    elif pull == "反発確認":
        st.write(f"押し目の価格帯に届き、終値 {r.Close:,.2f}{currency} が前日の高値 {d.High.iloc[-2]:,.2f}{currency} を超えました。")
    else:
        st.write(pull)
    st.caption(f"従来のカップ形状は「{handle}」（参考のみ）。新しい上抜け判定：{setups['好条件の上抜け']['status']}。")
    st.write(f"**③ 購入条件　{'成立' if choice == '購入条件成立' else '保留' if choice == '判定保留' else '未成立'}**")
    if watch == "監視対象":
        st.write(f"**{method}**　{reason}")
    else:
        st.write("週足の監視条件が確定すると購入候補になります。日足の状態は参考表示です。")
    with st.expander("日足の手法別判定と資金条件"):
        for name, (label, detail, *_) in plans.items():
            local_label = "日足・資金条件クリア" if label == "購入条件成立" else label
            st.write(f"**{name}：{local_label}**　{detail}")
        st.caption("両方の新手法が成立した場合、押し目を優先します。旧押し目・カップ形状は参考表示です。")
    st.caption("分析日の終値までのデータと設定した資金条件による判定です。第12版の雲・セクター・決算条件と第16版の買値上限を総合判定に反映します。")

st.subheader(f"取引計画の参考試算（{method}）")
if choice!="購入条件成立": st.warning("購入条件は成立していません。下の株数・価格は参考試算であり、購入指示ではありません。")
target=entry+mult*(entry-stop) if entry>stop else None
loss=qty*(entry-stop) if entry>stop else None
if target and fx:
    st.write(f"想定買値 {entry:,.2f}{currency}　｜　撤退候補 {stop:,.2f}{currency}　｜　想定 {qty:,}株　｜　予定損失 {loss:,.2f}{currency}（{loss*fx:,.0f}円）　｜　目標 {target:,.2f}{currency}")
st.caption("基準日の引け後の仮計画。翌営業日には実際の始値・価格範囲・上昇条件・決算までの日数を再確認し、上限超過・下限割れなら見送り。指値を置くだけでは反発を確認できません。実際の約定価格・手数料・為替で損益は変わります。目標は設定倍率からの参考試算で、決算前の手仕舞い期限・Stopを優先します。")
note = st.text_input("メモ（任意）", key=str((key, str(day), "note")))
db=Path(__file__).with_name("plans.sqlite3")
with sqlite3.connect(db) as conn:
    conn.execute("CREATE TABLE IF NOT EXISTS plans(id INTEGER PRIMARY KEY, data TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS observations(symbol TEXT, day TEXT, demo INTEGER, method TEXT, result TEXT, PRIMARY KEY(symbol,day,demo,method,result))")
    for observed_method,observed_signal in [("第16版・"+n,v["status"]) for n,v in setups.items()]:
        status=stage_text+"／"+observed_signal
        conn.execute("INSERT OR IGNORE INTO observations VALUES (?,?,?,?,?)",(symbol,str(day),0,observed_method,status))
    history=pd.read_sql_query("SELECT day AS 日付, method AS 手法, result AS 判定 FROM observations WHERE symbol=? AND demo=? AND day<=? ORDER BY day DESC",conn,params=(symbol,0,str(day)))
    if st.button("この日の計画を追記保存"):
        record=dict(基準日=str(day),銘柄=symbol,市場=market,架空データ=False,手法=method,判断=choice,判断元="第16版・週足＋日足＋雲＋セクター＋決算＋確定抵抗線",追加確認=confirmation_report,週足終了日=week_end,週足根拠=weekly_reason,週足設定=f"{base_weeks}週・幅{max_width:g}％・出来高{min_volume:g}倍",理由=reason,メモ=note,段階=stage_text,押し目=pull,カップ=handle,買値=entry,上限=cap,撤退=stop,目標=target,株数=qty,資金=budget,許容損失率=risk,換算=fx,接近幅=band)
        conn.execute("INSERT INTO plans(data) VALUES (?)",(json.dumps(record,ensure_ascii=False),))
        st.success("計画を追記しました。")
    records=[json.loads(x[0]) for x in conn.execute("SELECT data FROM plans ORDER BY id DESC")]
st.subheader("この画面について相談")
st.caption("コメントを書いてコピーし、ChatGPTの入力欄に貼り付けてください。")

def display_number(value):
    return "未取得" if pd.isna(value) else f"{value:,.2f}"

report_lines = [
    "【第2ステージ売買計画・相談】",
    f"{symbol}（{market}）｜{day} まで｜取得した市場データ",
    f"{stage_text}（{week_end} 終了週）｜{weekly_reason}",
    *weekly_details,
    f"日足｜押し目：{pull}｜カップ：{handle}",
    f"20日線接近：{'あり' if mhit else 'なし'}｜谷の線：{'未成立' if line is None else '接近' if lhit else '成立・距離あり'}｜接近幅：{band:g}％",
    f"終値：{r.Close:.2f}{currency}｜安値：{r.Low:.2f}｜前日高値：{d.High.iloc[-2]:.2f}",
    f"20日線：{display_number(r.MA20)}｜50日線：{display_number(r.MA50)}｜200日線：{display_number(r.MA200)}",
    f"前日のバンド幅：{'収縮' if squeeze else '収縮判定外'}｜出来高比：{display_number(r['出来高比'])}倍｜CMF20：{display_number(cmf_current)}",
    f"自動判定：{choice}｜手法：{method}｜理由：{reason}",
    f"想定買値：{entry:g}｜撤退候補：{stop:g}｜目標：{display_number(target)}（{currency}）",
    f"メモ：{note or '未記入'}",
]
report_lines.extend(confirmation_report)
if volume_notice: report_lines.append(volume_notice)
if rs_summary:
    report_lines.append(rs_summary)
    report_lines.extend(relative_lines)
report_lines.extend(zone_lines or [no_zone])
if line is not None:
    report_lines.append(f"谷を結んだ線の現在値：{line.iloc[-1]:.2f}")
if p:
    report_lines.append(f"取っ手：{p['lower']:.2f}〜{p['upper']:.2f}｜以前の高値：{p['rim']:.2f}")
if cap:
    report_lines.append(f"買値上限：{cap:g}{currency}")
if st.checkbox("相談文に株数・予定損失も含める", key=prefix+"share"):
    report_lines.append(f"株数：{qty}｜予定損失：{display_number(loss*fx if loss is not None and fx else None)}円")
# Use text nodes and an escaped attribute so notes remain plain text.
from html import escape

report = escape("\n".join(report_lines), quote=True)
embed_html('''
<style>
*{box-sizing:border-box} body{margin:0;font:16px system-ui;color:#17212b}
textarea{width:100%;font:inherit;padding:8px;border:1px solid #999;border-radius:6px}
button{margin:7px 0;padding:10px 16px;background:#185b99;color:white;border:0;border-radius:6px;font:inherit}
p{margin:3px 0;font-size:14px}
</style>
<label for="comment">相談コメント（任意）</label>
<textarea id="comment" rows="2" placeholder="例：谷の線に接近しています。次にどこを見ますか？"></textarea>
<button id="copy" type="button">相談内容をコピー</button>
<p id="status" role="status"></p>
<textarea id="manual" readonly hidden aria-label="相談文全文"></textarea>
<script>
const report = document.currentScript.getAttribute("data-report");
</script>
'''.replace('<script>', '<script data-report="'+report+'">', 1) + '''
<script>
const manual = document.getElementById("manual");
const statusBox = document.getElementById("status");
function legacyCopy(text) {
    manual.hidden = false;
    manual.value = text;
    manual.focus();
    manual.select();
    manual.setSelectionRange(0, text.length);
    try { return document.execCommand("copy"); } catch { return false; }
}
document.getElementById("copy").onclick = async () => {
    const comment = document.getElementById("comment").value.trim();
    const text = report + "\\n相談コメント：" + (comment || "画面の判定について教えてください。");
    let copied = false;
    try { await navigator.clipboard.writeText(text); copied = true; } catch {
        copied = legacyCopy(text);
    }
    manual.hidden = copied;
    statusBox.textContent = copied ? "コピーしました。チャットに貼り付けてください。" :
        "下の全文を長押しし、すべてを選択してコピーしてください。";
};
</script>
''', height=250, scrolling=True)

with st.expander("閲覧した日の手法別シグナル（値動きの記録）"):
    st.dataframe(history,hide_index=True)
if records:
    log=pd.DataFrame([{"判断元": "手動", **record} for record in records])
    log=log[(log["基準日"]<=str(day)) & (~log["架空データ"].astype(bool))]
    st.write("保存した計画（新しい順）")
    st.dataframe(log,hide_index=True)
    st.download_button("計画表をCSV保存",log.to_csv(index=False).encode("utf-8-sig"),"plans.csv")
with st.expander("判定ルールと過去日の見方"):
    st.write("""週足監視はワインスタインの考え方を数値化したアプリ独自の判定です。分析日時点で金曜日を迎えた週までを使います。金曜休場週は次の取引日以降に反映する保守的な方式です。取得開始週が月曜始まりでない場合は集計対象外です。
直前の指定週数の高安の幅（最安値比）が設定以内で、前半と後半のそれぞれに高値が上側4分の1、安値が下側4分の1に届いたとき、もみ合い候補とします。週終値がその上限と30週線を上回り、30週線が前週比−0.1％以上、週出来高が直前10週平均の設定倍率以上なら監視開始です。週終値が旧上限を割る、30週線以下になる、または30週線が前週比−0.1％未満になると突入監視を解除します。別途、直近4確定週の終値が30週線より上で、30週線が4週前より上、前週比−0.1％以上なら上昇継続候補として監視します。いずれも日足と資金条件が必要です。
購入条件成立には、週足・雲・所属セクター・決算日・資金条件と第16版のエントリー条件が必須です。以下の旧押し目・カップ形状は参考表示のみです。
押し目は安値が上向き20日線または上昇トレンドラインの設定幅以内に入り、その線以上で引けた日。さらに前日の高値を終値で超えると反発確認。谷は左右3本で確認した直近2点を使います。
カップ候補は過去の高値から8〜45％下げ、右側高値が左側の±6％に戻り、上半分に5〜15日の取っ手がある形状の近似です。圧縮は前日のボリンジャーバンド幅がその前の最大120日で下位20％。上抜けは取っ手上限と左側高値を終値で超える判定です。
RSは市場ETFとの価格比、CMF20は終値位置と出来高の補助指標。大口の身元は分かりません。
過去を振り返るには分析日を選び、必要に応じて自動判定と理由を保存してから翌日を表示します。判定には表示日までの足を使用。日付や銘柄を変えると選んだ分析日に戻ります。記録はアプリと同じフォルダに保存します。""")

# Beginner-facing summary: reuse the actual decision and its inputs, without
# changing the trading rules or making a second, competing recommendation.
def beginner_summary():
    st.divider()
    st.header('初心者向け総合診断')
    st.caption(f'{symbol} ｜ {day} の確定日足までの分析（取得データに基づく内部確認）')
    if day < anchor:
        st.warning(f'選択日 {anchor} の株価は未取得です。以下は {day} 時点の結果です。')
    message = f'総合判定：{choice} ／ 手法：{method}'
    if choice == '購入条件成立':
        st.success(message)
    elif choice in ('監視', '待ち', '判定保留'):
        st.warning(message)
    else:
        st.info(message)
    st.write(reason)
    st.subheader('① ステージ判定：上昇期の条件を満たしているか')
    st.write({'監視対象':'第2ステージの監視条件を満たしています。', '監視対象外':'第2ステージの監視条件がそろっていません。', '判定保留':'必要な週足データを確認できません。'}.get(watch, watch))
    st.write(weekly_reason)
    st.caption(f'使用した確定週：{week_end}')
    for item in weekly_details:
        st.caption(item)
    st.subheader('② 市場より強いか・買い圧力はあるか')
    if len(pairs) >= 2:
        last = pairs.iloc[-1]
        if pairs.index[-1] != d.index[-1]:
            st.warning('市場比較の日付が分析日と一致しません。最新の比較は保留です。')
        st.caption(f'比較対象：{benchmark} ｜ 比較最終日：{pairs.index[-1].date()}')
        if pd.notna(last.stock_change20) and pd.notna(last.market_change20):
            returns = pd.DataFrame({'20営業日騰落率（％）':[last.stock_change20,last.market_change20]},index=[symbol,benchmark])
            st.bar_chart(returns)
            st.write(f'銘柄 {last.stock_change20:+.2f}％ ／ 市場 {last.market_change20:+.2f}％ ／ RS変化 {last.rs_change20:+.2f}％')
            check = (1+last.stock_change20/100)/(1+last.market_change20/100)*100-100 if last.market_change20 > -100 else np.nan
            if np.isfinite(check):
                st.caption('RS変化率の計算照合：'+('一致' if np.isclose(check,last.rs_change20) else '不一致・要確認'))
        for sentence in relative_lines:
            st.write(sentence)
    else:
        st.info('市場との比較データが不足しています。')
    v = r['出来高比']
    if pd.notna(v):
        st.write(f'当日の出来高：{v:.2f}倍（'+('平均より少ない' if v<1 else '平均より多い' if v>1 else '平均と同じ')+'）')
        if v<1:
            st.caption('過去の買い圧力が強くても、当日に大きな資金が流入したとは断定できません。')
    else:
        st.caption('当日の出来高倍率は未取得です。')
    st.subheader('③ 従来の押し目参考と第16版の判定')
    for n,setup in setups.items(): st.write(f"{n}：{setup['status']}／{setup['reason']}")
    st.write(f'終値：{r.Close:,.2f}{currency} ／ 安値：{r.Low:,.2f}{currency}')
    for z in zones:
        st.markdown(f"**{z['name']}：{z['level']:,.2f}{currency}**")
        st.write(f"接近帯：{z['lower']:,.2f}〜{z['upper']:,.2f}{currency} ／ {z['position']}")
        st.caption(z['status'])
    if not zones:
        st.info(no_zone)
    prev = float(d.High.iloc[-2])
    if pull == '接近・反発待ち':
        st.warning(f'価格帯には接近済み。次は反発待ちです。分析日の基準は終値で {prev:,.2f}{currency} を超えること。基準まであと {price_gap(max(0,prev-r.Close),r.Close,currency)}。')
    elif pull == '接近待ち':
        st.info('接近条件がまだ成立していません。価格帯と安値・終値の条件を確認します。')
    elif pull == '反発確認':
        st.info('従来の日足反発の参考条件は成立。新しいエントリー条件・週足・雲・セクター・決算・資金条件は別に確認します。')
    else:
        st.write(pull)
    # Price ladder uses a separate horizontal range for the nearest support.
    if zones:
        z=zones[0]
        lo=min(z['lower'],r.Close,prev); hi=max(z['upper'],r.Close,prev)
        span=max(hi-lo,abs(r.Close)*.005, .0001)
        def x(price): return 18+284*(price-lo)/span
        from html import escape
        svg=f'''<svg viewBox="0 0 320 150" style="width:100%;max-width:640px" role="img" aria-label="押し目価格帯と終値の位置">
        <rect x="{x(z['lower']):.2f}" y="43" width="{max(1,x(z['upper'])-x(z['lower'])):.2f}" height="30" fill="#fde68a" stroke="#ca8a04"/>
        <line x1="{x(z['level']):.2f}" x2="{x(z['level']):.2f}" y1="43" y2="73" stroke="#a16207" stroke-width="2"/>
        <line x1="{x(r.Close):.2f}" x2="{x(r.Close):.2f}" y1="20" y2="86" stroke="#111827" stroke-width="2"/>
        <circle cx="{x(r.Close):.2f}" cy="58" r="4" fill="#111827"/>
        <line x1="{x(prev):.2f}" x2="{x(prev):.2f}" y1="43" y2="98" stroke="#dc2626" stroke-width="2" stroke-dasharray="4 3"/>
        <text x="12" y="14" font-size="11" fill="#111827">黒：終値 {r.Close:,.2f}</text>
        <text x="12" y="111" font-size="11" fill="#a16207">黄色：{escape(z['name'])}の接近帯 {z['lower']:,.2f}〜{z['upper']:,.2f}</text>
        <text x="12" y="130" font-size="11" fill="#dc2626">赤破線：前日高値 {prev:,.2f}（反発基準）</text>
        </svg>'''
        embed_html('<body style="margin:0;background:white;font-family:system-ui">'+svg+'</body>',height=155)
    st.caption('前日高値と接近帯は翌営業日に更新されます。上の価格は固定の買い注文価格ではありません。')
    st.write(f'新手法（好条件の上抜け）：{plans["好条件の上抜け"][1]}')
    st.subheader('④ 資金計画：実際に何株買える設定か')
    st.write(f'想定買値 {entry:,.2f}{currency} ／ 撤退候補 {stop:,.2f}{currency}')
    st.write(f'設定現金 {budget:,.0f}円 ／ 許容損失 {budget*risk/100:,.0f}円（{risk:g}％） ／ 売買単位 {unit}株')
    if entry>stop:
        per=entry-stop
        st.write(f'1株の想定損失：{per:,.2f}{currency}（{per/entry*100:.2f}％）')
        st.write(f'利益目標：{target:,.2f}{currency}（{(target/entry-1)*100:.2f}％） ／ 利益と損失の比率 {mult:g}：1')
        if fx and np.isfinite(fx) and fx>0:
            min_cash=entry*unit*fx; min_risk=per*unit*fx
            st.write(f'最低{unit}株に必要な購入資金：{min_cash:,.0f}円 ／ 許容損失：{min_risk:,.0f}円')
            st.write(f'購入可能株数（設定上）：{qty:,}株 ／ 予定損失：{qty*per*fx:,.0f}円')
            if qty<unit:
                reasons=[]
                if budget<min_cash: reasons.append('購入資金が不足')
                if budget*risk/100<min_risk: reasons.append('許容損失の上限を超過')
                st.warning('最低売買単位に届きません。'+('・'.join(reasons) if reasons else '株数計算の設定を確認してください。')+'。0株の予定損失0円は、安全という意味ではありません。')
        else:
            st.warning('為替未取得のため円換算・株数の確認は保留です。')
    else:
        st.warning('想定買値が撤退価格以下です。損失幅を計算できません。')
    if cap and entry>cap:
        st.warning('想定買値が設定した買値上限を超えています。')
    st.caption('手数料・税金・実際の約定価格・窓開けによる損失は含まれていません。')
    st.subheader('⑤ 結局、次に何を確認すればよいか')
    if watch!='監視対象':
        st.write('まず週足のステージ判定を確認します。'+weekly_reason)
    else:
        st.write(f'{method}：{reason}')
        if qty<unit:
            st.write('さらに、最低売買単位を確保できる資金設定か確認してください。')
    st.caption('この診断は既存のルールと取得済みデータを整理したものです。外部サイトとの独立照合、将来の株価予測、実際の資金流入額の確認は行っていません。購入条件成立は利益を保証しません。')

beginner_summary()

# Holding management is independent of new-entry signals.
@st.cache_data(ttl=3600, show_spinner=False)
def holding_quotes(ticker, start, end):
    import yfinance as yf
    kwargs = dict(start=start, end=end+timedelta(days=1), interval='1d', auto_adjust=False)
    try:
        raw = yf.download(ticker, **kwargs, progress=False, threads=False, timeout=12)
        return clean_quotes(raw, ticker).loc[:pd.Timestamp(end)]
    except Exception:
        raw = yf.Ticker(ticker).history(**kwargs, timeout=12, raise_errors=True)
        return clean_quotes(raw, ticker).loc[:pd.Timestamp(end)]


def holding_rules(history, cost, original_stop, activation, trail, effective_date=None):
    closes = history.Close.astype(float)
    peak = closes.cummax()
    activated = peak >= cost * (1 + activation/100)
    trailing = (peak*(1-trail/100)).where(activated).fillna(0).cummax()
    manual = pd.Series(float(original_stop), index=closes.index)
    if effective_date is not None:
        manual.loc[manual.index < pd.Timestamp(effective_date)] = 0.0
    effective = pd.concat([trailing, manual], axis=1).max(axis=1).cummax()
    breached = (effective > 0) & (closes <= effective)
    return peak, activated, effective, breached


def holding_trend(raw, day, rs_weak, cmf_value):
    raw = raw.loc[:pd.Timestamp(day)]
    close = float(raw.Close.iloc[-1])
    m20 = raw.Close.rolling(20).mean()
    m50 = raw.Close.rolling(50).mean()
    m30 = weekly_ma(raw, day)
    if len(m20)<25 or len(m50)<55 or len(m30)<31 or not all(np.isfinite(x) for x in [m20.iloc[-1],m20.iloc[-6],m50.iloc[-1],m50.iloc[-6],m30.iloc[-1],m30.iloc[-2]]):
        return '判定保留（移動平均データ不足）', '必要な日足・確定週足が不足しています。'
    short, medium, long = m20.iloc[-1], m50.iloc[-1], m30.iloc[-1]
    weak_medium = close < medium and m50.iloc[-1] < m50.iloc[-6]
    weak_long = close < long and m30.iloc[-1] < m30.iloc[-2]*(1-WEEK_SLOPE_TOL)
    if weak_long or (weak_medium and close < long):
        return '上昇トレンド崩れの警戒', '中長期の支持と移動平均の方向が悪化しています。反発だけで上昇回復とは判断しません。'
    if rs_weak is None or not np.isfinite(cmf_value):
        return '判定保留（市場・出来高データ不足）', 'RSまたはCMFが不足しています。'
    flags = [close < medium, close < long, m30.iloc[-1] < m30.iloc[-2]*(1-WEEK_SLOPE_TOL), rs_weak is True, cmf_value < -.05]
    count = sum(flags)
    if count >= 2:
        return '複数の悪化による警戒', f'中長期支持・長期線の方向・RS・CMFの警戒条件が{count}項目成立。'
    if count == 1:
        return '軽度の警戒', '警戒条件が1項目成立。単独ではトレンド崩壊と判断しません。'
    if m20.iloc[-1] > m20.iloc[-6] and m30.iloc[-1] >= m30.iloc[-2]*(1-WEEK_SLOPE_TOL) and close >= medium and close >= long:
        if close <= short*1.02:
            return '通常の押し目候補', '20日線付近または下側ですが、50日線・30週線を維持し、短期線と長期線の方向は良好です。押し目の成功は未確定です。'
        return '上昇トレンド維持候補', '20日線より2％超上にあり、中長期の支持も維持しています。'
    return '方向確認待ち', '上昇維持と押し目の条件がそろっていません。'


def holding_checklist(raw, day, rs_now, rs_avg, cmf_value, level, currency, actual_close=None):
    """Same thresholds as holding_trend and holding_section; no future bars."""
    raw = raw.loc[:pd.Timestamp(day)]
    close = float(raw.Close.iloc[-1])
    m20 = raw.Close.rolling(20).mean()
    m50 = raw.Close.rolling(50).mean()
    m30 = weekly_ma(raw, day)
    rows = []
    def add(name, value, threshold, ok, recovery, warning):
        rows.append({'項目':name,'現在':value,'基準':threshold,'判定':'データ不足' if ok is None else '良好' if ok else '警戒', '改善・維持条件':recovery,'悪化条件':warning})
    def at(series, offset=1):
        return float(series.iloc[-offset]) if len(series)>=offset else np.nan
    def price_line(name, value):
        valid = np.isfinite(value) and value>0
        add(name, f'終値 {close:,.2f}{currency}', f'{value:,.2f}{currency}' if valid else '不明', close>=value if valid else None,
            f'終値が {value:,.2f}{currency} 以上（現在の線を固定した参考値）' if valid else 'データ取得後に判定',
            f'終値が {value:,.2f}{currency} 未満' if valid else '不明')
    def slope(name, value, previous, strict=False):
        valid = np.isfinite(value) and np.isfinite(previous) and previous>0
        ok = (value>previous if strict else value>=previous) if valid else None
        add(name, f'{value:,.2f}{currency}（{(value/previous-1)*100:+.2f}％）' if valid else '不明', f'比較値 {previous:,.2f}{currency}' if valid else '不明',ok,
            f'移動平均が比較値 {previous:,.2f}{currency}'+(' 超' if strict else ' 以上') if valid else 'データ取得後に判定',
            '移動平均が比較値以下' if strict else '移動平均が比較値未満')
    price_line('20日線（短期）',at(m20)); price_line('50日線（中期）',at(m50)); price_line('30週線（長期）',at(m30))
    slope('20日線の向き（5営業日前比）',at(m20),at(m20,6),True)
    slope('50日線の向き（5営業日前比・参考）',at(m50),at(m50,6))
    v, prev = at(m30), at(m30,2)
    valid = np.isfinite(v) and np.isfinite(prev) and prev>0
    change = (v/prev-1)*100 if valid else np.nan
    threshold = prev*(1-WEEK_SLOPE_TOL) if valid else np.nan
    add('30週線の向き（前週比）', f'{v:,.2f}{currency}（{change:+.2f}％）' if valid else '不明', f'前週 {prev:,.2f}{currency}／下限 {threshold:,.4f}{currency}' if valid else '不明', v>=threshold if valid else None, f'前週比−0.1％以上（参考 {threshold:,.4f}{currency}以上）' if valid else 'データ取得後に判定', '前週比−0.1％未満')
    if valid and v>=threshold:
        rows[-1]['判定']='横ばい（良好）' if v<=prev*(1+WEEK_SLOPE_TOL) else '上向き（良好）'

    valid=np.isfinite(rs_now) and np.isfinite(rs_avg) and rs_avg>0
    add('RS（市場との相対強度）',f'{rs_now:.2f}（平均比 {(rs_now/rs_avg-1)*100:+.2f}％）' if valid else '不明',f'20日平均 {rs_avg:.2f}' if valid else '不明',rs_now>=rs_avg if valid else None,'RSが20日平均以上','RSが20日平均未満')
    add('CMF20（売買圧力）',f'{cmf_value:+.3f}' if np.isfinite(cmf_value) else '不明','−0.05',cmf_value>=-.05 if np.isfinite(cmf_value) else None,'−0.05以上で売り圧力警戒を解除（+0.05超は買い圧力優勢）','−0.05未満')
    close = close if actual_close is None else actual_close
    if level>0:
        add('設定した撤退ライン',f'{close:,.2f}{currency}',f'{level:,.2f}{currency}',close>level,f'終値が {level:,.2f}{currency} 超',f'終値が {level:,.2f}{currency} 以下で撤退条件成立')
    else:
        add('設定した撤退ライン',f'{close:,.2f}{currency}','未設定',None,'撤退価格または許容損失を設定','判定不能')
    return rows


def holding_section():
    st.divider()
    st.header('保有株の管理｜利益を守る・撤退を判断する')
    st.caption('第11版：第2ステージ週足条件が終了した場合は撤退を検討する必須ルール。損失管理は常に優先します。実際の注文は行いません。')
    k = 'holding_' + symbol + '_'
    if not st.checkbox('この銘柄をすでに保有している', key=k+'enabled'):
        st.info('保有している場合は上のチェックを入れてください。')
        return
    bought = st.date_input('購入日（取引所の日付）', value=day, max_value=day, key=k+'date')
    cost = st.number_input('実際の平均購入価格（'+currency+'）', min_value=0.0, value=0.0, format='%.4f', key=k+'cost')
    shares = st.number_input('現在の保有株数', min_value=0, value=0, step=1, key=k+'shares')
    original_stop = st.number_input('自分で決めた最低撤退価格（'+currency+'）', min_value=0.0, value=0.0, format='%.4f', key=k+'stop', help='0は未設定。新規購入用の撤退候補を自動で流用しません。')
    stop_date = st.date_input('最低撤退価格を設定・変更した日（この日から適用）', value=day, min_value=bought if bought<=day else day, max_value=day, key=k+'stop_date')
    max_loss = st.number_input('保有株全体の許容損失（'+currency+'、0は未設定）', min_value=0.0, value=0.0, key=k+'loss')
    with st.expander('利益を守る設定（変更できます）', expanded=True):
        activation = st.number_input('購入価格から何％上昇したら利益保護を始めるか', min_value=1.0, max_value=1000.0, value=10.0, step=1.0, key=k+'activate')
        trail = st.number_input('最高終値から何％下落したら撤退条件とするか', min_value=0.5, max_value=50.0, value=8.0, step=0.5, key=k+'trail')
        partial_gain = st.number_input('一部利益確定を検討する利益率（％、0は無効）', min_value=0.0, max_value=1000.0, value=0.0, step=1.0, key=k+'partial')
        st.caption('初期値は検証用の独自設定です。利益保護ラインは最高終値に合わせて上がり、下げません。判定は終値のみです。')
    if cost <= 0 or shares <= 0:
        st.info('購入価格と保有株数を入力すると診断します。')
        return
    if bought > day:
        st.warning('購入日が分析日より後です。購入日を変更してください。')
        return
    try:
        raw = holding_quotes(symbol, bought-timedelta(days=420), day)
        if raw.index[-1].date() != day or pd.Timestamp(bought) not in raw.index:
            raise ValueError('購入日または分析日の取引日データがありません。購入日を確認してください。')
        held = raw.loc[pd.Timestamp(bought):pd.Timestamp(day)]
    except Exception as exc:
        st.warning('保有株用の価格データを確認できません。'+str(exc))
        return
    st.caption('保有株の損益は配当調整をしない終値を使用します。株式分割・併合があった場合、購入価格と株数を現在の株式単位に合わせて入力してください。複数回購入の場合は一括購入としての近似です。')
    close = float(held.Close.iloc[-1]); pnl=(close-cost)*shares
    peak, active, effective, breached = holding_rules(held, cost, original_stop, activation, trail, stop_date)
    level = float(effective.iloc[-1]); peak_now=float(peak.iloc[-1])
    risk_floor = max(0., cost-max_loss/shares) if max_loss>0 else 0.
    level = max(level, risk_floor)
    rs_weak = None
    if len(pairs) and pairs.index[-1]==d.index[-1] and pd.notna(pairs.iloc[-1].rs_ma20):
        rs_weak = bool(pairs.iloc[-1].rs < pairs.iloc[-1].rs_ma20)
    cmf_value = cmf_current
    trend, trend_reason = holding_trend(d, day, rs_weak, cmf_value)
    trend_close=float(d.Close.iloc[-1])
    ma20=d.Close.rolling(20).mean().iloc[-1]; ma50=d.Close.rolling(50).mean().iloc[-1]
    weekly = weekly_ma(d, day)
    ma30=weekly.iloc[-1] if len(weekly) else np.nan
    st.caption(f'トレンド分析：新規購入と同じ調整済み株価（終値 {trend_close:.2f}{currency}）、確定週 {week_end}。損益・撤退は実際の終値を使用。')
    notes=[]
    if pd.notna(ma20) and trend_close < ma20: notes.append('終値が20日線を下回っています（短期警戒）')
    if pd.notna(ma50) and trend_close < ma50: notes.append('終値が50日線を下回っています（中期警戒）')
    if pd.notna(ma30) and trend_close < ma30: notes.append('終値が30週線を下回っています（長期警戒）')
    if len(pairs) and pairs.index[-1]==d.index[-1]:
        rel=pairs.iloc[-1]
        if pd.notna(rel.rs_ma20) and rel.rs<rel.rs_ma20: notes.append('RSが20日平均を下回っています（市場に対する弱さ）')
    if np.isfinite(cmf_value) and cmf_value < -.05: notes.append('CMF20が売り圧力優勢です')
    if max_loss>0 and -pnl>=max_loss: notes.append('現在の含み損が設定した許容損失に達しています')
    if level>0 and close<=level:
        status='撤退条件成立（終値基準）'; st.error(status)
    elif max_loss>0 and -pnl>=max_loss:
        status='許容損失に到達・撤退を再確認'; st.error(status)
    elif breached.any():
        status='過去に撤退条件成立・保有計画を再確認'; st.warning(status)
    elif level<=0:
        status='撤退価格未設定・保有判断保留'; st.warning(status)
    elif '判定保留' in trend or rs_weak is None or not np.isfinite(cmf_value):
        status='保有判断保留・指標データ不足'; st.warning(status)
    elif '崩れ' in trend:
        status='上昇トレンド崩れの警戒・撤退計画を確認'; st.warning(status)
    elif '警戒' in trend:
        status=trend+'・利益保護を再確認'; st.warning(status)
    elif notes and trend!='通常の押し目候補':
        status='短期の警戒・利益保護を再確認'; st.warning(status)
    elif trend=='方向確認待ち':
        status='保有中の方向確認待ち'; st.warning(status)
    else:
        status='保有継続候補（設定した撤退条件は未成立）'; st.info(status)
    rs_now = rs_avg = np.nan
    if len(pairs) and pairs.index[-1]==d.index[-1]:
        rs_now=float(pairs.iloc[-1].rs); rs_avg=float(pairs.iloc[-1].rs_ma20)
    checks=holding_checklist(d,day,rs_now,rs_avg,cmf_value,level,currency,actual_close=close)
    if not strict_stage_ok:
        st.error('第2ステージ限定ルール：'+stage2_label(strict_stage.stage)+'。'+('新規購入・追加購入禁止、翌営業日始値での撤退が研究上のルールです。' if pd.notna(strict_stage.stage) else '買い増し禁止。データ確認と保有リスクの確認が必要です。'))
        if not ((level>0 and close<=level) or (max_loss>0 and -pnl>=max_loss) or breached.any()):
            status='第2ステージ終了・撤退条件' if pd.notna(strict_stage.stage) else '第2ステージ判定保留・保有リスク確認'
    # Earnings deadline and confirmed cloud deterioration are separate exit/warning rules.
    if earn_deadline is None:
        st.warning('決算日未確認：手仕舞い日を企業IRで確認してください。')
        if status.startswith('保有継続候補'): status='決算日未確認・保有判断保留'
    elif earn_remaining<=0:
        st.error('決算前の手仕舞い期限に到達・超過：保有を続けず、実際の注文・取引可能日を確認。')
        if not ((level>0 and close<=level) or breached.any() or not strict_stage_ok): status='決算前手仕舞い期限到達・超過'
    elif earn_remaining<=2:
        st.warning(f'決算前手仕舞い期限まであと {earn_remaining} 暦日。取引可能な日を確認してください。')
    else: st.info(f'決算前手仕舞い期限：{earn_deadline}（あと {earn_remaining} 暦日）')
    if personal_trend and any(personal_trend['checks'].get(n) is False for n in ('週足終値が雲の上','現在値が確定週の雲の上','日足終値が雲の上')):
        st.warning('日足または週足の雲を下回る・雲の中に入る：上昇の裏付けが崩れた可能性。利益保護・早期手仕舞いを再確認。')
        if status.startswith('保有継続候補'): status='雲の上昇条件悪化・早期手仕舞いを確認'
    if personal_trend and any(personal_trend['checks'].get(n) is None for n in ('週足終値が雲の上','現在値が確定週の雲の上','日足終値が雲の上')) and status.startswith('保有継続候補'): status='雲の位置未確認・保有判断保留'
    if selected_sector_trend and confirmation_status(selected_sector_trend.get('entry_checks',selected_sector_trend['checks']))!='上昇確認済み':
        st.warning('所属セクターの上昇条件がそろわなくなっています。保有リスクを再確認。')
        if status.startswith('保有継続候補'): status='所属セクターの上昇条件悪化・保有リスク確認'
    elif selected_sector_trend is None and status.startswith('保有継続候補'): status='所属セクター未確認・保有判断保留'
    st.write('**保有の最終確認：'+status+'**')
    # Separate actual status triggers from supplementary trend observations.
    triggers = {'50日線（中期）','30週線（長期）','30週線の向き（前週比）','RS（市場との相対強度）','CMF20（売買圧力）'}
    warnings_now=[x for x in checks if x['項目'] in triggers and x['判定']=='警戒']
    st.subheader('なぜ警戒？ 何が改善すればよい？')
    if warnings_now:
        st.write(f'警戒項目：{len(warnings_now)}件（項目数は確率ではありません）')
        for x in warnings_now:
            st.warning(f"{x['項目']}：{x['現在']} ／ 基準 {x['基準']}")
            st.write('改善条件：'+x['改善・維持条件'])
    else:
        st.write('取得済みの警戒条件には該当していません。')
    for x in checks:
        if x['判定']=='データ不足': st.caption(x['項目']+'：未確認（良好とは判断しません）')
    if breached.any(): st.warning('過去の撤退条件成立履歴は指標が改善しても消えません。保有計画の再確認が必要です。')
    if level<=0: st.warning('撤退価格が未設定のため保有継続判定は保留です。')
    st.write('保有継続候補の条件：設定した撤退ラインより終値が上にあり、過去の撤退条件成立履歴がなく、上記の警戒条件に該当せず、必要な指標が取得でき、20日線が上向きであること。')
    st.write('日足の悪化は警戒材料。第11版では第2ステージ週足条件終了を独立した撤退条件とし、Stopは常に優先します。自動注文はしません。')
    if level>0:
        st.write(f'実際の撤退条件：終値が {level:,.4f}{currency} 以下。現在との差 {close-level:+,.4f}{currency}（終値比 {(close-level)/close*100:+.2f}％）。')
    else: st.write('実際の撤退条件：未設定。')
    st.caption('各移動平均・RS平均は次の取引日以降に変化します。表示した基準は分析日時点の値で、翌日の確定価格ではありません。50日線の向きは単独では警戒条件ではなく、株価が中長期線を割る場合の参考です。20日線の向きは押し目・上昇維持の分類に使用します。')
    for x in checks:
        with st.expander(f"{x['項目']}｜{x['判定']}"):
            st.write(f"現在：{x['現在']} ／ 基準：{x['基準']}")
            st.write('改善・維持：'+x['改善・維持条件'])
            st.write('悪化：'+x['悪化条件'])
    if '崩れ' in trend:
        st.warning('崩れの警戒：終値が30週線を下回り、30週線が前週比−0.1％未満、または終値が50日線・30週線を下回り50日線が下向きです。')
    check_report=[f"{x['項目']}：{x['判定']}｜現在 {x['現在']}｜基準 {x['基準']}｜改善・維持 {x['改善・維持条件']}｜悪化 {x['悪化条件']}" for x in checks]
    st.subheader('初心者向け・保有株の総合診断')
    st.markdown(f'**株価の状態：{trend}**')
    st.write(trend_reason)
    if rs_weak is None or not np.isfinite(cmf_value): st.caption('RSまたはCMFが不足しています。株価による診断は参考です。')
    st.caption('独自の目安：20日線から上方2％以内、50日線・30週線以上、20日線の5営業日前比が上昇、30週線が前週比−0.1％以上なら押し目候補。中長期線割れ・RS弱化・CMF売り圧力は警戒。撤退価格は株価状態より優先します。')
    if level>0 and close<=level:
        st.error('次に確認すること：設定した撤退条件に到達。注文や実際の保有状況を確認してください。')
    elif breached.any():
        st.warning('次に確認すること：適用期間内に撤退条件に達した履歴があります。保有を続けた理由と現在のルールを確認してください。')
    elif not strict_stage_ok:
        st.warning('次に確認すること：第2ステージ条件外または不明。新規・追加購入は行わず、撤退計画・データを確認してください。')
    elif earn_deadline is not None and earn_remaining<=0:
        st.error('次に確認すること：決算前手仕舞い期限に到達・超過。実際の売却状況を確認。')
    elif earn_deadline is None:
        st.warning('次に確認すること：企業IRで決算日と手仕舞い期限を確認。')
    elif level<=0:
        st.warning('次に確認すること：損失を制限する撤退価格または許容損失を設定してください。')
    else:
        st.info(f'次に確認すること：終値が {level:,.2f}{currency} 以下になるか、上昇トレンドの警戒が強まるかを確認。')
    st.write(f'分析日：{day} ／ 新規購入判定：{choice}（保有判定とは別）')
    c1,c2=st.columns(2)
    c1.metric('保有株の終値',f'{close:,.2f}{currency}')
    c2.metric('含み損益',f'{pnl:+,.2f}{currency}',f'{(close/cost-1)*100:+.2f}％')
    if us and fx and np.isfinite(fx): st.caption(f'含み損益の参考円換算：{pnl*fx:+,.0f}円（購入時の為替差は含まない）')
    st.write(f'購入後の最高終値：{peak_now:,.2f}{currency} ／ 最高終値からの下落率：{(close/peak_now-1)*100:.2f}％')
    recent_high=float(raw.High.tail(20).max())
    st.write(f'直近20営業日の高値（参考）：{recent_high:,.2f}{currency} ／ 現在終値は高値比 {(close/recent_high-1)*100:+.2f}％')
    st.caption('最高値の予測ではありません。含み利益がある場合も決算前の期限を優先し、雲・トレンドの悪化やStopを確認します。')
    if cost>0 and peak_now>cost:
        st.write(f'最高終値時の含み利益に対する現在の利益残存率：{100*(close-cost)/(peak_now-cost):.1f}%（実際の終値ベース）')
    st.caption('第16版の確定抵抗線は調整済み価格による技術参考であり、実際の決済価格とは区別します。')
    st.write(f'利益保護開始の目安：{cost*(1+activation/100):,.2f}{currency} ／ '+('利益保護が作動済み' if active.iloc[-1] else '利益保護開始前'))
    if level>0:
        st.write(f'現在の撤退判定ライン：{level:,.2f}{currency}')
        if close>level: st.write(f'ラインまであと {close-level:,.2f}{currency}（{(close-level)/close*100:.2f}％）の下落')
        else: st.write('終値が撤退判定ライン以下です。')
        st.write(f'ラインで売却できた場合の購入価格からの損益：{(level-cost)*shares:+,.2f}{currency} ／ 現在の評価額との差：{(level-close)*shares:+,.2f}{currency}')
        if level<=cost: st.caption('このラインでは購入価格以上の利益は確保できません。')
        if max_loss>0 and (cost-level)*shares>max_loss: st.warning('撤退ラインでの想定損失が許容損失を超えます。設定を再確認してください。')
    st.subheader('どれだけ利益を守れるか')
    if level>0:
        saved=(level-cost)*shares
        st.metric('撤退価格で約定した場合の損益',f'{saved:+,.2f}{currency}')
        if pnl>0 and level<close:
            st.metric('現在の含み利益のうち残る割合（参考）',f'{max(0,saved)/pnl*100:.2f}％')
        elif pnl<=0: st.caption('現在は含み利益がないため、利益維持率は計算しません。')
        else: st.caption('撤退条件に到達済みのため、利益維持率は表示しません。')
        if risk_floor>0: st.caption(f'許容損失から計算した最低水準：{risk_floor:,.2f}{currency}（分析日時点）')
    sim = st.number_input('比較したい撤退価格（試算のみ・実際の判定は変えません）', min_value=0.0, value=float(level if level>0 else close), format='%.4f', key=k+'sim')
    if sim>0:
        simulated=(sim-cost)*shares
        st.write(f'試算損益：{simulated:+,.2f}{currency} ／ 現在値との差：{(sim-close)*shares:+,.2f}{currency}')
        if pnl>0 and sim<close: st.write(f'現在の利益を残せる割合：{max(0,simulated)/pnl*100:.2f}％')
        if sim>=close: st.warning('試算価格は現在値以上です。指定価格で売却できる保証はありません。')
    if partial_gain>0:
        partial_price=cost+cost*partial_gain/100
        if close>=partial_price:
            st.info(f'一部利益確定の検討水準 {partial_price:,.2f}{currency} に到達しています。売却株数は別途判断してください。撤退条件が成立している場合はそちらを優先して確認します。')
        else:
            st.caption(f'一部利益確定の検討水準：{partial_price:,.2f}{currency}（あと {partial_price-close:,.2f}{currency}）')
    if breached.any(): st.warning(f'現行の利益保護設定を購入日から試算し、最低撤退価格を指定日から適用した場合、最初の終値ベースの撤退条件成立日は {breached[breached].index[0].date()} です。実際の売却履歴ではありません。')
    if not original_stop: st.caption('最低撤退価格は未設定です。利益保護が始まる前の損失を制限する価格はありません。')
    graph=pd.DataFrame({'終値':held.Close,'購入価格':cost,'撤退判定ライン':effective.where(effective>0)},index=held.index)
    if risk_floor>0: graph.loc[graph.index[-1],'撤退判定ライン']=level
    st.line_chart(graph)
    st.subheader('今後確認する価格と理由')
    for label,value in [('20日線（短期）',ma20),('50日線（中期）',ma50),('30週線（長期）',ma30)]:
        if pd.notna(value): st.write(f'{label}：{value:,.2f}{currency} ／ 終値は線の'+('上' if trend_close>value else '下' if trend_close<value else '同値')+f'（{(trend_close/value-1)*100:+.2f}％）')
        else: st.caption(label+'：データ不足')
    for note in notes: st.warning(note)
    if not notes: st.caption('取得できた警戒指標には該当なし。データ不足の指標は判定できません。')
    st.caption('終値判定は日中の逆指値注文ではありません。急落・窓開けで損失が拡大することがあります。手数料、税金、配当は含めません。過去の最高終値は取得した購入日以降のみを使用します。設定はこのセッション内で保持します。最低撤退価格は指定日から適用しますが、以前の設定履歴は保存しません。利益保護率を変更した場合は購入日からの再試算です。')
    summary='\n'.join(['【保有株の管理・相談】',f'{symbol}｜{day}｜購入日 {bought}',f'保有判定：{status}／新規購入判定：{choice}',f'株価状態：{trend}｜{trend_reason}',f'トレンド分析：調整済み終値 {trend_close:.2f}{currency}／確定週 {week_end}（損益・撤退は実際の終値）',f'最低撤退価格の適用開始日：{stop_date}',f'撤退ラインでの想定損益：{(level-cost)*shares:+.2f}{currency}' if level>0 else '撤退ライン未設定',f'平均購入価格 {cost:.2f}{currency}／保有 {shares}株／終値 {close:.2f}{currency}',f'含み損益 {pnl:+.2f}{currency}／最高終値 {peak_now:.2f}{currency}',f'最低撤退価格 {original_stop:.2f}（0は未設定）／利益保護開始 +{activation:g}％／最高終値から -{trail:g}％',f'現在の撤退判定ライン {level:.2f}{currency}（0は未設定）／許容損失 {max_loss:.2f}{currency}（0は未設定）',f'一部利益確定の検討利益率 {partial_gain:g}％（0は無効）',*notes,'【警戒の根拠・改善条件・撤退条件】',*check_report,'相談：保有継続・利益保護・撤退条件について教えてください。'])
    st.write('保有株の相談文（右上のコピー操作でChatGPTへ）')
    st.code(summary+'\n'+'\n'.join(confirmation_report),language=None)

holding_section()
