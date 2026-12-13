"""
Quant Dashboard: ทุกอย่างในหน้าเดียว รีเฟรชอัตโนมัติ
รัน:  streamlit run app.py
ติดตั้ง:  pip install streamlit yfinance plotly pandas numpy
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Quant Dashboard", layout="wide")
st.title("Quant Dashboard")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("ตั้งค่า")
    tick_txt = st.text_input("Tickers (คั่นด้วยจุลภาค)", "SPY,QQQ,GLD")
    tickers = tuple(t.strip().upper() for t in tick_txt.split(",") if t.strip())
    period = st.selectbox("ข้อมูลย้อนหลัง", ["1y", "2y", "5y", "10y"], index=2)
    refresh = st.slider("รีเฟรชทุก (วินาที)", 15, 300, 30)
    st.subheader("น้ำหนักพอร์ต (%)")
    weights = {
        t: st.number_input(t, 0.0, 100.0, round(100 / max(len(tickers), 1), 1))
        for t in tickers
    }
    horizon = st.slider("Monte Carlo: จำนวนวัน", 21, 504, 252)
    n_sims = st.slider("Monte Carlo: จำนวนเส้น", 200, 3000, 1000, step=100)
    vol_ticker = st.selectbox("Volatility Surface ของ", tickers) if tickers else None

if len(tickers) < 2 or sum(weights.values()) <= 0:
    st.warning("ใส่อย่างน้อย 2 tickers และน้ำหนักรวมมากกว่า 0")
    st.stop()


# ---------------------------------------------------------------- data
@st.cache_data(ttl=3600)
def load_daily(tks, period):
    px = yf.download(list(tks), period=period, auto_adjust=True, progress=False)["Close"]
    return px.dropna(how="all")


@st.cache_data(ttl=20)
def load_live(tks):
    d = yf.download(list(tks), period="1d", interval="1m", auto_adjust=True, progress=False)["Close"]
    return d.ffill().dropna(how="all")


@st.cache_data(ttl=120)
def load_surface(tk):
    t = yf.Ticker(tk)
    spot = float(t.history(period="1d")["Close"].iloc[-1])
    rows = []
    for exp in t.options[:14]:
        dte = (pd.Timestamp(exp) - pd.Timestamp.today().normalize()).days
        if dte < 7 or dte > 365:
            continue
        ch = t.option_chain(exp)
        df = pd.concat([ch.puts[ch.puts.strike < spot], ch.calls[ch.calls.strike >= spot]])
        rows.append(df.assign(dte=dte)[["strike", "dte", "impliedVolatility", "openInterest"]])
    if not rows:
        return spot, pd.DataFrame()
    iv = pd.concat(rows)
    iv["moneyness"] = iv.strike / spot
    iv = iv[
        iv.moneyness.between(0.8, 1.2)
        & (iv.impliedVolatility > 0.01)
        & (iv.openInterest.fillna(0) > 10)
    ]
    return spot, iv


def stats(r):
    cum = (1 + r).cumprod()
    cagr = cum.iloc[-1] ** (252 / len(r)) - 1
    vol = r.std() * np.sqrt(252)
    maxdd = (cum / cum.cummax() - 1).min()
    return pd.Series({"CAGR %": cagr * 100, "Vol %": vol * 100,
                      "Sharpe": cagr / vol, "MaxDD %": maxdd * 100})


# ---------------------------------------------------------------- dashboard
@st.fragment(run_every=refresh)
def dashboard():
    daily = load_daily(tickers, period)
    live = load_live(tickers)

    # ใส่ราคาล่าสุดทับแถวสุดท้ายของข้อมูลรายวัน
    px = daily.copy()
    if not live.empty:
        last = live.iloc[-1].reindex(px.columns)
        px.iloc[-1] = last.fillna(px.iloc[-1]).values

    ret = px.pct_change().dropna()
    w = pd.Series(weights).reindex(ret.columns)
    w = w / w.sum()
    port = ret @ w

    # --- แถวที่ 1: ราคา live
    cols = st.columns(len(tickers) + 1)
    chg = (live.iloc[-1] / live.iloc[0] - 1) if not live.empty else pd.Series(0.0, index=tickers)
    for c, t in zip(cols, tickers):
        c.metric(t, f"{px[t].iloc[-1]:,.2f}", f"{chg.get(t, 0) * 100:+.2f}% วันนี้")
    cols[-1].metric("พอร์ตรวม", f"{(1 + port).cumprod().iloc[-1]:.3f}x",
                    f"{(w * chg.reindex(w.index).fillna(0)).sum() * 100:+.2f}% วันนี้")

    # --- แถวที่ 2: Portfolio Comparison + Correlation
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for t in ret.columns:
            fig.add_scatter(x=ret.index, y=(1 + ret[t]).cumprod(), name=t,
                            line=dict(width=1), opacity=0.6)
        fig.add_scatter(x=ret.index, y=(1 + port).cumprod(), name="Portfolio",
                        line=dict(width=3, color="black"))
        fig.update_layout(title="Portfolio Comparison (cumulative)", height=380,
                          margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        corr = ret.corr()
        fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index,
                                   zmin=-1, zmax=1, colorscale="RdBu_r",
                                   text=corr.round(2).values, texttemplate="%{text}"))
        fig.update_layout(title="Correlation Matrix", height=380, margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    # --- แถวที่ 3: Distribution + Monte Carlo
    c3, c4 = st.columns(2)
    with c3:
        var5 = np.percentile(port, 5) * 100
        fig = go.Figure(go.Histogram(x=port * 100, nbinsx=60))
        fig.add_vline(x=var5, line_dash="dash", line_color="red",
                      annotation_text=f"5% worst day: {var5:.2f}%")
        fig.update_layout(title="Return Distribution (portfolio, daily %)", height=380,
                          margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        rng = np.random.default_rng(42)
        sims = np.cumprod(1 + rng.choice(port.values, (horizon, n_sims)), axis=0)
        p5, p50, p95 = np.percentile(sims, [5, 50, 95], axis=1)
        x = np.arange(horizon)
        fig = go.Figure()
        for i in range(60):
            fig.add_scatter(x=x, y=sims[:, i], mode="lines",
                            line=dict(width=0.5, color="rgba(70,130,180,0.25)"),
                            showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=x, y=p95, name="95%", line=dict(color="green"))
        fig.add_scatter(x=x, y=p50, name="Median", line=dict(color="black", width=2))
        fig.add_scatter(x=x, y=p5, name="5%", line=dict(color="red"))
        fig.update_layout(title=f"Monte Carlo (bootstrap) | โอกาสขาดทุน {(sims[-1] < 1).mean():.0%}",
                          height=380, margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    # --- แถวที่ 4: ตารางสถิติ + Volatility Surface
    c5, c6 = st.columns([1, 2])
    with c5:
        tbl = pd.concat([ret.apply(stats), port.rename("Portfolio").pipe(stats).to_frame()], axis=1).T
        st.subheader("สถิติเปรียบเทียบ")
        st.dataframe(tbl.round(2), use_container_width=True)
    with c6:
        try:
            spot, iv = load_surface(vol_ticker)
            if iv.empty:
                st.info(f"{vol_ticker} ไม่มีข้อมูลออปชันที่ใช้ได้")
            else:
                fig = go.Figure(go.Mesh3d(x=iv.moneyness, y=iv.dte, z=iv.impliedVolatility * 100,
                                          intensity=iv.impliedVolatility * 100,
                                          colorscale="Viridis", opacity=0.9))
                fig.update_layout(title=f"{vol_ticker} Volatility Surface (spot {spot:,.2f})",
                                  height=450, margin=dict(t=40, b=10),
                                  scene=dict(xaxis_title="Moneyness K/S",
                                             yaxis_title="Days to expiry",
                                             zaxis_title="IV %"))
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.info(f"โหลด Volatility Surface ไม่ได้: {e}")

    st.caption(f"อัปเดตล่าสุด {pd.Timestamp.now():%H:%M:%S} | ข้อมูลจาก yfinance (ดีเลย์ได้ราว 15 นาที ไม่ใช่ tick จริง)")


dashboard()
