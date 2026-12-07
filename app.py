import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import yfinance as yf

st.set_page_config(page_title='Vipin Market Intelligence',layout='wide',page_icon='📈')
GROUPS={'Banking':'HDFCBANK ICICIBANK SBIN AXISBANK KOTAKBANK INDUSINDBK BANKBARODA PNB','IT':'TCS INFY WIPRO HCLTECH TECHM LTIM','Energy':'RELIANCE ONGC BPCL IOC NTPC POWERGRID COALINDIA','Auto':'MARUTI M&M BAJAJ-AUTO EICHERMOT HEROMOTOCO TVSMOTOR','Metal':'JSWSTEEL TATASTEEL HINDALCO VEDL JINDALSTEL','Cement':'ULTRACEMCO SHREECEM ACC AMBUJACEM DALBHARAT','Consumer':'ITC HINDUNILVR NESTLEIND BRITANNIA TITAN ASIANPAINT','Pharma':'SUNPHARMA CIPLA DRREDDY DIVISLAB APOLLOHOSP','Infrastructure':'LT ADANIPORTS ADANIENT DLF','Finance':'BAJFINANCE BAJAJFINSV SBILIFE HDFCLIFE','Telecom':'BHARTIARTL','Index':'^NSEI ^NSEBANK'}
NSE={s if s.startswith('^') else s+'.NS':g for g,v in GROUPS.items() for s in v.split()}
CRYPTO={s+'-USD':'Crypto' for s in 'BTC ETH SOL SUI LINK XRP BNB ADA AVAX DOGE DOT NEAR TAO ONDO APT QNT'.split()}
@st.cache_data(ttl=300,show_spinner=False)
def fetch(symbols,interval,demo):
    out={}
    if demo:
        idx=pd.date_range('2025-01-01',periods=100,freq='D' if interval=='1d' else '15min',tz='UTC')
        for i,s in enumerate(symbols):
            r=np.random.default_rng(i+42); c=100*np.exp(np.cumsum(r.normal((i%5-2)*.001,.012,len(idx)))); o=np.r_[c[0],c[:-1]]
            out[s]=pd.DataFrame({'Open':o,'High':np.maximum(o,c)*1.003,'Low':np.minimum(o,c)*.997,'Close':c,'Volume':r.integers(100,10000,len(idx))},index=idx)
        return out
    for start in range(0,len(symbols),20):
        batch=list(symbols[start:start+20])
        try:
            raw=yf.download(batch,period='6mo' if interval=='1d' else '5d',interval=interval,group_by='ticker',auto_adjust=False,progress=False,threads=True,timeout=15)
            for s in batch:
                try:
                    d=raw[s] if isinstance(raw.columns,pd.MultiIndex) else raw
                    d=d[['Open','High','Low','Close','Volume']].dropna(subset=['Open','High','Low','Close']).sort_index()
                    if len(d)>=2: out[s]=d
                except (KeyError,ValueError): pass
        except Exception: continue
    return out

def indicators(d):
    d=d.copy(); c=d.Close; delta=c.diff(); up=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); down=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    d['RSI']=100-100/(1+up/down.replace(0,np.nan)); d.loc[(down==0)&(up>0),'RSI']=100; d.loc[(down==0)&(up==0),'RSI']=50
    d['EMA20']=c.ewm(span=20,adjust=False).mean(); d['EMA50']=c.ewm(span=50,adjust=False).mean(); d['RVOL']=d.Volume/d.Volume.shift(1).rolling(20).mean().replace(0,np.nan)
    d['Resistance']=d.High.shift(1).rolling(20).max(); d['Support']=d.Low.shift(1).rolling(20).min()
    return d

def zones(d):
    result=[]
    for i in range(20,len(d)-1):
        a,b=d.iloc[i-1],d.iloc[i]; body=(d.Close-d.Open).abs().iloc[i-20:i].median()
        if not body or abs(b.Close-b.Open)<1.5*body: continue
        bull=a.Close<a.Open and b.Close>b.Open and b.Close>b.Resistance
        bear=a.Close>a.Open and b.Close<b.Open and b.Close<b.Support
        if bull or bear:
            later=d.Close.iloc[i+1:]; active=not ((later<a.Low).any() if bull else (later>a.High).any())
            if active: result.append((d.index[i-1],float(a.Low),float(a.High),'Bullish' if bull else 'Bearish'))
    return result[-5:]

st.title('VIPIN / MARKET INTELLIGENCE')
market=st.sidebar.radio('Market',['NSE stocks','Crypto','Both']); interval=st.sidebar.selectbox('Candle interval',['15m','5m','1d']); demo=st.sidebar.checkbox('Offline demo (synthetic prices)',value=False)
universe=NSE if market=='NSE stocks' else CRYPTO if market=='Crypto' else {**NSE,**CRYPTO}
extra=st.sidebar.text_input('Additional Yahoo tickers (comma separated)',''); universe={**universe,**{x.strip().upper():'Custom' for x in extra.split(',') if x.strip()}}
chosen=st.sidebar.multiselect('Watchlist (empty = all)',list(universe)); symbols=tuple(chosen or universe)
if st.sidebar.button('Refresh now'): fetch.clear()
auto=st.sidebar.checkbox('Auto refresh every 5 minutes'); st.sidebar.caption('Personal research only. No broker login or trade execution.')
@st.fragment(run_every=300 if auto else None)
def dashboard():
    st.caption(('SYNTHETIC DEMO — NOT MARKET DATA' if demo else 'Yahoo Finance • unofficial, may be delayed or unavailable')+' | Returns measured from first to last candle in displayed session (daily: previous close).')
    with st.spinner('Loading market candles…'): raw=fetch(symbols,interval,demo)
    if not raw: st.error('No data received. Check internet, try fewer symbols, refresh later, or enable offline demo.'); return
    missing=sorted(set(symbols)-set(raw));
    if missing: st.warning('Unavailable: '+', '.join(missing))
    rows=[]; paths={}; enriched={}
    for s,d in raw.items():
        d=d.dropna(subset=['Open','High','Low','Close']).sort_index()
        d=d.loc[~d.index.isna()]
        if len(d)<2: continue
        d=indicators(d); enriched[s]=d; last=d.iloc[-1]
        if interval=='1d': session=d.tail(2); base=session.Close.iloc[0]
        else:
            idx=d.index.tz_convert('Asia/Kolkata') if d.index.tz is not None else d.index
            session=d.loc[idx.date==idx[-1].date()]
            if session.empty: continue
            base=session.Open.iloc[0]
        if not np.isfinite(base) or base<=0: continue
        path=(session.Close/base-1)*100; paths[s]=path
        rows.append({'Symbol':s,'Sector':universe[s],'Price':last.Close,'Change %':path.iloc[-1],'RSI':last.RSI,'RVOL':last.RVOL,'Trend':'Above EMA20' if last.Close>last.EMA20 else 'Below EMA20','Breakout':'Up' if last.Close>last.Resistance else 'Down' if last.Close<last.Support else '—','Last candle':str(d.index[-1])})
    if not rows: st.warning('No usable prices.'); return
    df=pd.DataFrame(rows).sort_values('Change %',ascending=False); a,b,c,e=st.columns(4); a.metric('Tracked',len(df)); b.metric('Advancing',int((df['Change %']>0).sum())); c.metric('Declining',int((df['Change %']<0).sum())); e.metric('Median return',f"{df['Change %'].median():+.2f}%")
    sector=st.selectbox('Sector',['All']+sorted(df.Sector.unique().tolist())); direction=st.radio('Momentum',['All','Advancing','Declining'],horizontal=True); view=df if sector=='All' else df[df.Sector==sector]; view=view if direction=='All' else view[view['Change %']>0] if direction=='Advancing' else view[view['Change %']<0]
    if view.empty: st.info('No matching symbols.'); return
    fig=go.Figure()
    for s in view.Symbol:
        p=paths[s]; fig.add_scatter(x=p.index,y=p.values,name=s,mode='lines',line=dict(color='#35e69a' if p.iloc[-1]>=0 else '#ff526c',width=1),opacity=.7)
    fig.add_hline(y=0,line_dash='dot'); fig.update_layout(template='plotly_dark',height=460,title='Market momentum fan',yaxis_title='Return (%)',showlegend=False); st.plotly_chart(fig,use_container_width=True)
    heat=px.treemap(view,path=['Sector','Symbol'],values=np.ones(len(view)),color='Change %',color_continuous_scale=['#b51f45','#172331','#0ab779'],color_continuous_midpoint=0,hover_data=['Price','RSI']); heat.update_layout(template='plotly_dark',height=350); st.plotly_chart(heat,use_container_width=True)
    st.dataframe(view,use_container_width=True,hide_index=True); st.download_button('Download scanner CSV',view.to_csv(index=False),'scanner.csv','text/csv')
    st.subheader('Technical analysis'); s=st.selectbox('Instrument',view.Symbol.tolist()); d=enriched[s]; fig=go.Figure(go.Candlestick(x=d.index,open=d.Open,high=d.High,low=d.Low,close=d.Close,name=s));
    for k in ['EMA20','EMA50']: fig.add_scatter(x=d.index,y=d[k],name=k,line=dict(width=1))
    for t,lo,hi,kind in zones(d): fig.add_shape(type='rect',x0=t,x1=d.index[-1],y0=lo,y1=hi,fillcolor='#19c88a' if kind=='Bullish' else '#ff526c',opacity=.2,line_width=0)
    fig.update_layout(template='plotly_dark',height=480,xaxis_rangeslider_visible=False,title=s+' • price and heuristic order-block zones'); st.plotly_chart(fig,use_container_width=True)
    st.plotly_chart(px.line(d,y='RSI',title='RSI (14)',template='plotly_dark'),use_container_width=True); st.caption('Order blocks are heuristic candle zones, not observed institutional orders. RVOL compares candle volume with previous 20 candles. Intraday last candle may be incomplete. NSE prices INR; crypto USD. Index volume may be unavailable.')
dashboard()
