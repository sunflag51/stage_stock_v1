from datetime import date,timedelta
from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd
from streamlit.components.v1 import html as embed_html
import streamlit as st
from engine import indicators,evaluate,size

st.set_page_config(page_title="日米株｜第2ステージ研究ノート",layout="wide")
st.title("第2ステージの売買計画")
demo=st.sidebar.toggle("練習用サンプル（通信不要）",value=True)
market=st.sidebar.radio("市場",["米国株","日本株"])
us=market=="米国株"
symbol=st.sidebar.text_input("銘柄", "NVDA" if us else "7203",key=market).strip().upper()
if not symbol: st.stop()
if not us and "." not in symbol: symbol+=".T"
anchor=st.sidebar.date_input("開始する分析日",date.today()-timedelta(days=1),max_value=date.today()-timedelta(days=1))
if demo: st.info("架空の日足による操作練習です。銘柄名・日付に対応する実際の価格や営業日とは異なります。")
@st.cache_data(ttl=3600)
def load(ticker,synthetic,anchor):
    if synthetic:
        idx=pd.bdate_range(end=anchor+timedelta(days=70),periods=590)
        rng=np.random.default_rng(sum(map(ord,ticker)))
        c=100*np.exp(np.cumsum(rng.normal(.001,.012,len(idx))))
        o=c*(1+rng.uniform(-.008,.008,len(c)))
        return pd.DataFrame(dict(Open=o,High=np.maximum(c,o)*1.008,Low=np.minimum(c,o)*.992,Close=c,Volume=rng.integers(100000,500000,len(c))),index=idx)
    import yfinance as yf
    df=yf.download(ticker,start=anchor-timedelta(days=820),end=min(date.today(),anchor+timedelta(days=71)),auto_adjust=True,progress=False,threads=False)
    if isinstance(df.columns,pd.MultiIndex): df=df.xs(ticker,axis=1,level="Ticker")
    df=df[["Open","High","Low","Close","Volume"]].dropna().sort_index()
    df.index=pd.to_datetime(df.index).tz_localize(None)
    return df.loc[(df[["Open","High","Low","Close"]]>0).all(axis=1)]

try: full=load(symbol,demo,anchor)
except Exception as e:
    st.error(f"価格取得に失敗しました。銘柄と通信を確認してください。 {e}"); st.stop()
initial=full.index.searchsorted(pd.Timestamp(anchor),side="right")-1
if initial<49: st.warning("基準日以前の日足が50本必要です。"); st.stop()
key=(symbol,demo,anchor)
if st.session_state.get("active")!=key:
    st.session_state.active=key
    st.session_state.pos=initial
pos=min(st.session_state.pos,len(full)-1)
if st.button("次の1営業日を表示",disabled=pos>=len(full)-1):
    pos+=1
    st.session_state.pos=pos
d=indicators(full.iloc[:pos+1])
r=d.iloc[-1]
day=d.index[-1].date()
st.subheader(f"{symbol}　{day} まで")
with st.sidebar.expander("判定・資金設定",expanded=True):
    band=st.number_input("線への接近幅（％）",0.1,10.,2.)
    budget=st.number_input("使える現金（円）",1,value=1000000)
    risk=st.number_input("1取引の許容損失（％）",0.01,100.,0.5)
    unit=st.number_input("売買単位（株）",1,value=1 if us else 100,key="unit"+market)
    mult=st.number_input("利益目標（損失幅の倍数）",0.1,20.,3.)
stage,ready,line,mhit,lhit,p,pull,handle,squeeze=evaluate(d,band)
stage_text="第2ステージ候補" if stage else "日足不足" if not ready else "第2ステージ条件外"
st.write(f"**{stage_text}**　｜　押し目：{pull}　｜　カップ：{handle}")
st.caption(f"20日線接近：{'あり' if mhit else 'なし'}　／　谷の線：{'未成立' if line is None else '接近' if lhit else '成立・距離あり'}　／　前日のバンド幅：{'収縮' if squeeze else '収縮判定外'}")
def show_price_chart(data, support, cup, us):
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
    embed_html(CHART_HTML.replace("__BARS__", payload).replace("__UNIT__", "ドル" if us else "円"),
               height=650, scrolling=True)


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
<div class="legend"></div><div id="values"></div>
<small>陽線は赤、陰線は緑。足をタップして数値を確認。線の名前で表示を切り替えます。</small></main>
<script>
const bars=__BARS__;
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
 const samples=rows.flatMap(b=>[b.Low,b.High,...Array.from(visible,k=>b[k])]).filter(Number.isFinite);
 const low=Math.min(...samples),high=Math.max(...samples),pad=Math.max((high-low)*.07,Math.abs(high)*.0002,.00001);
 const max=high+pad,min=low-pad;
 ctx.font='11px sans-serif';
 const edge=width-Math.max(54,ctx.measureText(fmt(max)).width+8);
 const step=(edge-4)/rows.length;
 const x=i=>4+(i+.5)*step, y=v=>8+211*(max-v)/(max-min);
 function stroke(x1,y1,x2,y2,color){
  ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();
 }
 ctx.fillStyle='#fff';ctx.fillRect(0,0,width,height);
 for(let i=0;i<=4;i++){
  const val=min+(max-min)*i/4;stroke(2,y(val),edge,y(val),'#e1e5eb');
  ctx.fillStyle='#242d38';ctx.fillText(fmt(val),edge+3,y(val)+4);
 }
 const vol=Math.max(1,...rows.map(b=>b.Volume));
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
 for(const i of [0,Math.floor(rows.length/2),rows.length-1]){
  const label=rows[i].date.slice(5);ctx.fillText(label,Math.min(edge-31,Math.max(2,x(i)-15)),308);
 }
 const b=bars[picked],pos=x(picked-start);
 ctx.setLineDash([3,3]);stroke(pos,5,pos,292,'#505866');stroke(2,y(b.Close),edge,y(b.Close),'#68717d');ctx.setLineDash([]);
 document.querySelector('#ohlc').textContent=b.date+'　終値 '+fmt(b.Close)+' __UNIT__';
 document.querySelector('#values').textContent='始 '+fmt(b.Open)+'　高 '+fmt(b.High)+'　安 '+fmt(b.Low)+'　出来高 '+b.Volume.toLocaleString('ja-JP')+'株';
 for(const [n,el] of ranges)el.setAttribute('aria-pressed',n===count);
 for(const [key,el] of lines)el.setAttribute('aria-pressed',visible.has(key));
 canvas.onclick=e=>{const i=Math.floor((e.clientX-canvas.getBoundingClientRect().left-4)/step);
  picked=start+Math.max(0,Math.min(rows.length-1,i));draw();};
 canvas.onkeydown=e=>{if(!['ArrowLeft','ArrowRight'].includes(e.key))return;e.preventDefault();
  picked=Math.max(start,Math.min(bars.length-1,picked+(e.key==='ArrowLeft'?-1:1)));draw();};
}
new ResizeObserver(draw).observe(canvas);draw();
</script>
"""
show_price_chart(d,line,p,us)
benchmark="SPY" if us else "1306.T"
try:
    b=load(benchmark,demo,anchor).Close.reindex(d.index)
    rs=(d.Close/b).dropna().tail(60)
    if rs.empty or rs.index[-1]!=d.index[-1]: raise ValueError()
    st.write(f"市場との強さ（RS）｜{benchmark} 比、表示初日＝100")
    st.line_chart(100*rs/rs.iloc[0])
except Exception: st.caption("比較対象の同日データ不足のためRSを表示できません。")
st.write(f"出来高：過去20日平均の {r['出来高比']:.2f} 倍　｜　CMF20：{r.CMF:+.2f}")
fx=1.
if us:
    manual=st.sidebar.number_input("ドル円手入力（0＝自動、練習時150円）",0.,10000.,0.)
    try: fx=manual or (150. if demo else float(load("JPY=X",False,anchor).loc[:d.index[-1],"Close"].iloc[-1]))
    except Exception: fx=None
    if fx: st.caption(f"換算 1ドル＝{fx:.2f}円")
    else: st.warning("ドル円を取得できません。株数を計算するには手入力してください。")
st.subheader("取引計画と見送り理由")
method=st.radio("手法",["押し目","カップ上抜け"],horizontal=True)
currency="ドル" if us else "円"
prefix=str((key,str(day),method))
entry=st.number_input("想定買値（"+currency+"）",min_value=.0001,value=float(r.Close),format="%.4f",key=prefix+"e")
stop=st.number_input("撤退候補（"+currency+"・編集可）",min_value=.0001,value=float(p["lower"] if p and method!="押し目" else d.Low.tail(10).min()),format="%.4f",key=prefix+"s")
cap=st.number_input("追いかけない買値上限（0＝未設定）",0.,value=0.,key=prefix+"c")
qty=size(entry,stop,fx,budget,risk,unit) if fx else 0
signal=pull if method=="押し目" else handle
reason=(stage_text if not stage else "撤退価格を確認" if entry<=stop else "買値上限超過" if cap and entry>cap else
        signal if signal not in ("反発確認","上抜け確認") else "換算待ち" if not fx else "資金・損失枠不足" if qty==0 else "買い検討条件達成")
target=entry+mult*(entry-stop) if entry>stop else None
loss=qty*(entry-stop) if entry>stop else None
st.write(f"**判定：{reason}**")
if target and fx:
    st.write(f"想定 {qty:,}株　｜　予定損失 {loss:,.2f}{currency}（{loss*fx:,.0f}円）　｜　目標 {target:,.2f}{currency}")
st.caption("基準日の引け後の仮計画。実際の約定価格・手数料・為替で損益は変わります。目標は設定倍率からの試算です。")
choice=st.radio("自分の判断",["監視","買い候補","見送り"],horizontal=True,key=prefix+"j")
note=st.text_input("次に確認する条件・見送り理由",key=prefix+"n")
db=Path(__file__).with_name("plans.sqlite3")
with sqlite3.connect(db) as conn:
    conn.execute("CREATE TABLE IF NOT EXISTS plans(id INTEGER PRIMARY KEY, data TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS observations(symbol TEXT, day TEXT, demo INTEGER, method TEXT, result TEXT, PRIMARY KEY(symbol,day,demo,method,result))")
    for observed_method,observed_signal in [("押し目",pull),("カップ上抜け",handle)]:
        status=stage_text+"／"+observed_signal
        conn.execute("INSERT OR IGNORE INTO observations VALUES (?,?,?,?,?)",(symbol,str(day),int(demo),observed_method,status))
    history=pd.read_sql_query("SELECT day AS 日付, method AS 手法, result AS 判定 FROM observations WHERE symbol=? AND demo=? AND day<=? ORDER BY day DESC",conn,params=(symbol,int(demo),str(day)))
    if st.button("この日の計画を追記保存"):
        record=dict(基準日=str(day),銘柄=symbol,市場=market,架空データ=demo,手法=method,判断=choice,理由=reason,メモ=note,段階=stage_text,押し目=pull,カップ=handle,買値=entry,上限=cap,撤退=stop,目標=target,株数=qty,資金=budget,許容損失率=risk,換算=fx,接近幅=band)
        conn.execute("INSERT INTO plans(data) VALUES (?)",(json.dumps(record,ensure_ascii=False),))
        st.success("計画を追記しました。")
    records=[json.loads(x[0]) for x in conn.execute("SELECT data FROM plans ORDER BY id DESC")]
st.subheader("この画面について相談")
st.caption("コメントを書いてコピーし、ChatGPTの入力欄に貼り付けてください。")

def display_number(value):
    return "未取得" if pd.isna(value) else f"{value:,.2f}"

report_lines = [
    "【第2ステージ売買計画・相談】",
    f"{symbol}（{market}）｜{day} まで｜{'架空の練習データ' if demo else '取得した市場データ'}",
    f"{stage_text}｜押し目：{pull}｜カップ：{handle}",
    f"20日線接近：{'あり' if mhit else 'なし'}｜谷の線：{'未成立' if line is None else '接近' if lhit else '成立・距離あり'}｜接近幅：{band:g}％",
    f"終値：{r.Close:.2f}{currency}｜安値：{r.Low:.2f}｜前日高値：{d.High.iloc[-2]:.2f}",
    f"20日線：{display_number(r.MA20)}｜50日線：{display_number(r.MA50)}｜200日線：{display_number(r.MA200)}",
    f"前日のバンド幅：{'収縮' if squeeze else '収縮判定外'}｜出来高比：{display_number(r['出来高比'])}倍｜CMF20：{display_number(r.CMF)}",
    f"手法：{method}｜判定：{reason}｜自分の判断：{choice}",
    f"想定買値：{entry:g}｜撤退候補：{stop:g}｜目標：{display_number(target)}（{currency}）",
    f"見送り理由・メモ：{note or '未記入'}",
]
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

with st.expander("閲覧した日の自動記録（監視・条件外を含む）"):
    st.dataframe(history,hide_index=True)
if records:
    log=pd.DataFrame(records)
    log=log[(log["基準日"]<=str(day)) & (log["架空データ"]==demo)]
    st.write("保存した計画（新しい順）")
    st.dataframe(log,hide_index=True)
    st.download_button("計画表をCSV保存",log.to_csv(index=False).encode("utf-8-sig"),"plans.csv")
with st.expander("判定ルールと練習の手順"):
    st.write("""第2ステージの近似条件は終値と50日線が200日線より上、かつ200日線が20営業日前より上。原典の30週線判定とは異なります。
押し目は安値が上向き20日線または上昇トレンドラインの設定幅以内に入り、その線以上で引けた日。さらに前日の高値を終値で超えると反発確認。谷は左右3本で確認した直近2点を使います。
カップ候補は過去の高値から8〜45％下げ、右側高値が左側の±6％に戻り、上半分に5〜15日の取っ手がある形状の近似です。圧縮は前日のボリンジャーバンド幅がその前の最大120日で下位20％。上抜けは取っ手上限と左側高値を終値で超える判定です。
RSは市場ETFとの価格比、CMF20は終値位置と出来高の補助指標。大口の身元は分かりません。
練習は過去日を選び、判断と理由を保存してから翌日を表示します。判定には表示日までの足を使用。日付や銘柄を変えると練習の開始位置に戻ります。記録はアプリと同じフォルダに保存します。""")
