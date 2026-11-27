from datetime import date,timedelta
from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
view=d.tail(140)
fig=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.77,.23],vertical_spacing=.04)
fig.add_trace(go.Candlestick(x=view.index,open=view.Open,high=view.High,low=view.Low,close=view.Close,increasing_line_color="red",decreasing_line_color="green",name="日足"),1,1)
for n in (20,50,200): fig.add_scatter(x=view.index,y=view[f"MA{n}"],name=f"{n}日線",row=1,col=1)
if line is not None: fig.add_scatter(x=line.index,y=line,name="確定した谷の線",row=1,col=1)
if p:
    dates=[p[k] for k in ("left","bottom","right")]
    fig.add_scatter(x=dates,y=[d.High[dates[0]],d.Low[dates[1]],d.High[dates[2]]],mode="markers",name="カップ左右・底",row=1,col=1)
    for name,k in [("取っ手上限","upper"),("取っ手下限","lower")]:
        fig.add_scatter(x=[p["start"],d.index[-1]],y=[p[k]]*2,name=name,row=1,col=1)
fig.add_bar(x=view.index,y=view.Volume,name="出来高",row=2,col=1)
fig.update_layout(template="plotly_white",font_color="black",height=580,xaxis_rangeslider_visible=False,legend_orientation="h")
st.plotly_chart(fig,use_container_width=True)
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
from streamlit.components.v1 import html as embed_html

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
