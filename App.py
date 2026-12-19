import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

st.set_page_config(page_title="多市场技术分析", layout="wide")
st.title("📈 港股 / 美股 / 英股 技术分析面板")

market = st.sidebar.selectbox("选择市场", ["港股", "美股", "英股"])
raw_code = st.sidebar.text_input("输入股票代码", value="0700")

def normalize_ticker(code, market):
    code = code.strip().upper()
    if market == "港股":
        pure = code.replace(".HK", "")
        return pure.zfill(4) + ".HK"
    elif market == "英股":
        return code if code.endswith(".L") else code + ".L"
    else:
        return code

ticker = normalize_ticker(raw_code, market)
st.sidebar.caption(f"实际查询代码：`{ticker}`")
period = st.sidebar.selectbox("数据区间", ["6mo", "1y", "2y", "5y"], index=1)

@st.cache_data(ttl=300)
def fetch_data(ticker, period):
    df = yf.download(ticker, period=period, interval="1d", progress=False)
    if df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

df = fetch_data(ticker, period)
if df is None or df.empty:
    st.error("未获取到数据。请检查代码格式，或换一个代码/市场试试。")
    st.stop()

close = df["Close"].astype(float).squeeze()
volume = df["Volume"].astype(float).squeeze()

# --- 均线 SMA / EMA ---
df["SMA_20"] = close.rolling(20).mean()
df["SMA_50"] = close.rolling(50).mean()
df["SMA_200"] = close.rolling(200).mean()
df["EMA_12"] = close.ewm(span=12, adjust=False).mean()
df["EMA_26"] = close.ewm(span=26, adjust=False).mean()

# --- RSI (14) ---
delta = close.diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()
rs = gain / loss.replace(0, np.nan)
df["RSI_14"] = 100 - (100 / (1 + rs))

# --- MACD (12, 26, 9) ---
df["MACD"] = df["EMA_12"] - df["EMA_26"]
df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

# --- 成交量均线 ---
df["Vol_MA20"] = volume.rolling(20).mean()
df["Vol_MA50"] = volume.rolling(50).mean()

latest = df.iloc[-1]
date_str = latest.name.strftime("%Y-%m-%d") if hasattr(latest.name, "strftime") else str(latest.name)
st.subheader(f"最新读数 — {ticker}（{date_str}）")

cols = st.columns(6)
cols[0].metric("收盘价", f"{latest['Close']:.2f}")
cols[1].metric("RSI (14)", f"{latest['RSI_14']:.1f}" if pd.notna(latest['RSI_14']) else "N/A")
cols[2].metric("MACD", f"{latest['MACD']:.3f}" if pd.notna(latest['MACD']) else "N/A")
cols[3].metric("SMA 20", f"{latest['SMA_20']:.2f}" if pd.notna(latest['SMA_20']) else "N/A")
cols[4].metric("SMA 50", f"{latest['SMA_50']:.2f}" if pd.notna(latest['SMA_50']) else "N/A")
cols[5].metric("SMA 200", f"{latest['SMA_200']:.2f}" if pd.notna(latest['SMA_200']) else "N/A")

if pd.notna(latest["RSI_14"]):
    if latest["RSI_14"] > 70:
        st.warning(f"⚠️ RSI = {latest['RSI_14']:.1f}，进入超买区间（>70）")
    elif latest["RSI_14"] < 30:
        st.info(f"ℹ️ RSI = {latest['RSI_14']:.1f}，进入超卖区间（<30）")

st.subheader("价格与移动平均线")
st.line_chart(df[["Close", "SMA_20", "SMA_50", "SMA_200", "EMA_12"]])

st.subheader("MACD")
st.line_chart(df[["MACD", "MACD_signal", "MACD_hist"]])

st.subheader("成交量 vs 20日 / 50日均量")
st.line_chart(df[["Volume", "Vol_MA20", "Vol_MA50"]])

with st.expander("查看历史数据表"):
    st.dataframe(df.sort_index(ascending=False).head(60))
