import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

st.set_page_config(page_title="多市場技術分析", layout="wide")
st.title("📈 港股 / 美股 / 英股 技術分析面板")

# ===== 主頁面頂部輸入區 =====
col1, col2, col3 = st.columns([1, 2, 1])

with col1:
    market = st.selectbox("選擇市場", ["港股", "美股", "英股"], index=0)

with col2:
    raw_code = st.text_input(
        "輸入股票代碼（按 Enter 生效）",
        value="0700",
        placeholder="港股如 0700 / 9988；美股如 AAPL；英股如 SPYL.L / VUSA.L"
    )

with col3:
    period_label = st.selectbox("數據區間", ["6個月", "1年", "2年", "5年"], index=3)

period_map = {"6個月": "6mo", "1年": "1y", "2年": "2y", "5年": "5y"}
period = period_map[period_label]

def normalize_ticker(code, market):
    code = code.strip().upper()
    if market == "港股":
        pure = code.replace(".HK", "").lstrip("0") or "0"
        return pure.zfill(4) + ".HK"
    elif market == "英股":
        return code if code.endswith(".L") else code + ".L"
    else:
        return code.replace(".US", "")

ticker = normalize_ticker(raw_code, market)
st.caption(f"當前查詢代碼：`{ticker}`　｜　修改代碼或市場後按 Enter 即可更新。")

@st.cache_data(ttl=300, show_spinner=False)
def fetch_data(ticker, period):
    # 先嘗試 repair=True；舊版 yfinance 不支援時回退
    try:
        df = yf.download(
            ticker,
            period=period,
            interval="1d",
            progress=False,
            auto_adjust=True,
            repair=True,
        )
    except TypeError:
        df = yf.download(
            ticker,
            period=period,
            interval="1d",
            progress=False,
            auto_adjust=True,
        )

    if df is None or df.empty:
        return None, "yfinance 返回空數據"

    # 處理 MultiIndex 欄名
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            df.columns = df.columns.get_level_values(0)
        elif "Close" in df.columns.get_level_values(1):
            df.columns = df.columns.get_level_values(1)
        else:
            df.columns = df.columns.get_level_values(0)

    # 去除重複欄名
    df = df.loc[:, ~df.columns.duplicated()]

    # 必要欄位檢查
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col not in df.columns:
            if col == "Volume":
                df[col] = np.nan
            else:
                return None, f"缺少必要欄位：{col}"

    raw_rows = len(df)

    # 強制轉換數值，非法值變 NaN
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 刪除沒有收盤價的無效行（包括 yfinance 的 NaN 佔位行）
    df = df.dropna(subset=["Close"])

    # 成交量缺值補 0，避免均量整列 NaN
    volume_missing = int(df["Volume"].isna().sum())
    df["Volume"] = df["Volume"].fillna(0)

    # 去除重複日期，排序
    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()

    if df.empty:
        return None, "清理 NaN 後無有效數據"

    info = {
        "raw_rows": raw_rows,
        "clean_rows": len(df),
        "volume_missing": volume_missing,
        "start": df.index[0].strftime("%Y-%m-%d") if hasattr(df.index[0], "strftime") else str(df.index[0]),
        "end": df.index[-1].strftime("%Y-%m-%d") if hasattr(df.index[-1], "strftime") else str(df.index[-1]),
    }
    return df, info

df, info = fetch_data(ticker, period)

if df is None:
    st.error(f"未能獲取有效數據：{info}。請檢查代碼格式或稍後重試。")
    st.stop()

# ===== 技術指標計算 =====
close = df["Close"].astype(float)
volume = df["Volume"].astype(float)

df["SMA_20"] = close.rolling(20, min_periods=20).mean()
df["SMA_50"] = close.rolling(50, min_periods=50).mean()
df["SMA_200"] = close.rolling(200, min_periods=200).mean()
df["EMA_12"] = close.ewm(span=12, adjust=False).mean()
df["EMA_26"] = close.ewm(span=26, adjust=False).mean()

# RSI 14
delta = close.diff()
gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
rs = gain / loss.replace(0, np.nan)
df["RSI_14"] = 100 - (100 / (1 + rs))

# MACD 12,26,9
df["MACD"] = df["EMA_12"] - df["EMA_26"]
df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

# 成交量均線
df["Vol_MA12"] = volume.rolling(12, min_periods=12).mean()
df["Vol_MA20"] = volume.rolling(20, min_periods=20).mean()
df["Vol_MA50"] = volume.rolling(50, min_periods=50).mean()

latest = df.iloc[-1]
prev = df.iloc[-2] if len(df) >= 2 else latest
date_str = latest.name.strftime("%Y-%m-%d") if hasattr(latest.name, "strftime") else str(latest.name)

rvol = (
    latest["Volume"] / latest["Vol_MA20"]
    if pd.notna(latest["Vol_MA20"]) and latest["Vol_MA20"] > 0
    else np.nan
)

st.subheader(f"最新讀數 — {ticker}（{date_str}）")

cols = st.columns(6)
cols[0].metric("最新收市價", f"{latest['Close']:.2f}")
cols[1].metric("RSI (14)", f"{latest['RSI_14']:.1f}" if pd.notna(latest["RSI_14"]) else "N/A")
cols[2].metric("MACD", f"{latest['MACD']:.3f}" if pd.notna(latest["MACD"]) else "N/A")
cols[3].metric("SMA 20", f"{latest['SMA_20']:.2f}" if pd.notna(latest["SMA_20"]) else "數據不足")
cols[4].metric("SMA 50", f"{latest['SMA_50']:.2f}" if pd.notna(latest["SMA_50"]) else "數據不足")
cols[5].metric("SMA 200", f"{latest['SMA_200']:.2f}" if pd.notna(latest["SMA_200"]) else "數據不足")

vcols = st.columns(5)
vcols[0].metric("當日成交量", f"{latest['Volume']:,.0f}")
vcols[1].metric("12日均量", f"{latest['Vol_MA12']:,.0f}" if pd.notna(latest["Vol_MA12"]) else "數據不足")
vcols[2].metric("20日均量", f"{latest['Vol_MA20']:,.0f}" if pd.notna(latest["Vol_MA20"]) else "數據不足")
vcols[3].metric("50日均量", f"{latest['Vol_MA50']:,.0f}" if pd.notna(latest["Vol_MA50"]) else "數據不足")
vcols[4].metric("相對成交量 (RVOL)", f"{rvol:.2f}x" if pd.notna(rvol) else "N/A")

# ===== 對照比較表 =====
def status_above(val, ref, need_label="日均線"):
    if pd.isna(val) or pd.isna(ref):
        return f"數據不足（不足{need_label}）"
    if val > ref:
        return f"✅ 現價高於 {ref:.2f}（偏多）"
    elif val < ref:
        return f"❌ 現價低於 {ref:.2f}（偏空）"
    else:
        return f"➖ 現價等於 {ref:.2f}（中性）"

ma20_vs_50 = "數據不足（SMA20/50）"
if pd.notna(latest["SMA_20"]) and pd.notna(latest["SMA_50"]):
    ma20_vs_50 = (
        "✅ SMA20 > SMA50（短中期多頭排列）"
        if latest["SMA_20"] > latest["SMA_50"]
        else "❌ SMA20 < SMA50（短中期空頭排列）"
    )

ma50_vs_200 = "數據不足（SMA50/200）"
if pd.notna(latest["SMA_50"]) and pd.notna(latest["SMA_200"]):
    ma50_vs_200 = (
        "✅ SMA50 > SMA200（長期偏多）"
        if latest["SMA_50"] > latest["SMA_200"]
        else "❌ SMA50 < SMA200（長期偏空）"
    )

macd_status = "N/A"
if pd.notna(latest["MACD"]) and pd.notna(latest["MACD_signal"]):
    if latest["MACD"] > latest["MACD_signal"] and latest["MACD"] > 0:
        macd_status = "✅ MACD 在零軸上且高於訊號線（強勢多頭）"
    elif latest["MACD"] > latest["MACD_signal"]:
        macd_status = "🟡 MACD 高於訊號線但仍在零軸下（反彈/弱轉強）"
    elif latest["MACD"] < latest["MACD_signal"] and latest["MACD"] < 0:
        macd_status = "❌ MACD 在零軸下且低於訊號線（強勢空頭）"
    else:
        macd_status = "🟡 MACD 低於訊號線但仍在零軸上（高位回調）"

rsi_val = latest["RSI_14"]
if pd.notna(rsi_val):
    if rsi_val >= 70:
        rsi_status = f"⚠️ RSI={rsi_val:.1f} 超買區（>70），短線過熱"
    elif 50 <= rsi_val < 70:
        rsi_status = f"✅ RSI={rsi_val:.1f} 偏強區（50–70），多頭動能健康"
    elif 30 <= rsi_val < 50:
        rsi_status = f"🟡 RSI={rsi_val:.1f} 偏弱區（30–50），反彈力度有限"
    else:
        rsi_status = f"ℹ️ RSI={rsi_val:.1f} 超賣區（<30），或有技術性反彈"
else:
    rsi_status = "數據不足（RSI 需14日）"

if pd.notna(rvol):
    if rvol >= 1.5:
        vol_status = f"🔊 成交量放大（RVOL={rvol:.2f}x），確認突破/異動"
    elif rvol >= 0.8:
        vol_status = f"➖ 成交量正常（RVOL={rvol:.2f}x）"
    else:
        vol_status = f"🔇 成交量萎縮（RVOL={rvol:.2f}x），動能不足/流動性偏低"
else:
    vol_status = "數據不足（20日均量）"

st.subheader("📊 指標對照與狀態比較")
compare_table = pd.DataFrame({
    "項目": [
        "現價 vs SMA20",
        "現價 vs SMA50",
        "現價 vs SMA200",
        "短期均線排列",
        "長期均線排列",
        "MACD 狀態",
        "RSI (14) 狀態",
        "成交量狀態",
    ],
    "比較結果": [
        status_above(latest["Close"], latest["SMA_20"], "20日"),
        status_above(latest["Close"], latest["SMA_50"], "50日"),
        status_above(latest["Close"], latest["SMA_200"], "200日"),
        ma20_vs_50,
        ma50_vs_200,
        macd_status,
        rsi_status,
        vol_status,
    ],
})
st.dataframe(compare_table, use_container_width=True, hide_index=True)

# ===== 綜合評分與最終建議 =====
score = 0
reasons = []

# 趨勢 3分
if pd.notna(latest["SMA_200"]):
    if latest["Close"] > latest["SMA_200"]:
        score += 1
        reasons.append("現價高於 SMA200（長期趨勢偏多）")
    else:
        score -= 1
        reasons.append("現價低於 SMA200（長期趨勢偏空）")
else:
    reasons.append("SMA200 數據不足，長期趨勢項不計分")

if pd.notna(latest["SMA_20"]) and pd.notna(latest["SMA_50"]):
    if latest["SMA_20"] > latest["SMA_50"]:
        score += 1
        reasons.append("SMA20 高於 SMA50（短中期多頭）")
    else:
        score -= 1
        reasons.append("SMA20 低於 SMA50（短中期空頭）")
else:
    reasons.append("SMA20/50 數據不足，短中期排列不計分")

if pd.notna(latest["SMA_50"]) and pd.notna(latest["SMA_200"]):
    if latest["SMA_50"] > latest["SMA_200"]:
        score += 1
        reasons.append("SMA50 高於 SMA200（長期結構向好）")
    else:
        score -= 1
        reasons.append("SMA50 低於 SMA200（長期結構偏弱）")
else:
    reasons.append("SMA50/200 數據不足，長期排列不計分")

# MACD 2分
if pd.notna(latest["MACD"]):
    if latest["MACD"] > 0:
        score += 1
        reasons.append("MACD 位於零軸上方（中期動能偏多）")
    else:
        score -= 1
        reasons.append("MACD 位於零軸下方（中期動能偏空）")

if pd.notna(latest["MACD_signal"]):
    if latest["MACD"] > latest["MACD_signal"]:
        score += 1
        reasons.append("MACD 高於訊號線（短線動能向上）")
    else:
        score -= 1
        reasons.append("MACD 低於訊號線（短線動能向下）")

# RSI 1分
if pd.notna(rsi_val):
    if 50 <= rsi_val < 70:
        score += 1
        reasons.append("RSI 處於 50–70 健康偏強區")
    elif rsi_val < 50:
        score -= 1
        reasons.append("RSI 低於 50 榮枯線（偏弱）")
    elif rsi_val >= 70:
        reasons.append("RSI 超買，動能強但不宜追高")
else:
    reasons.append("RSI 數據不足，不計分")

# 量價確認 1分
if len(df) >= 2 and pd.notna(rvol) and rvol >= 1.2:
    price_up = latest["Close"] > prev["Close"]
    if price_up:
        score += 1
        reasons.append("價升量增（量價配合）")
    else:
        score -= 1
        reasons.append("價跌量增（拋壓沉重）")

if score >= 4:
    final_rec = "🟢 強勢買入／持有（Strong Bullish）"
    action = "趨勢與動能全面向好，可持有；回調至 SMA20/SMA50 且量能萎縮時考慮吸納。"
elif score >= 2:
    final_rec = "🟢 偏多持有／小注部署（Mild Bullish）"
    action = "技術面偏多但未全面確認，可持有核心倉位，不宜高追。"
elif score >= -1:
    final_rec = "🟡 中性觀望（Neutral）"
    action = "多空訊號交錯，建議觀望或區間操作，等待突破/跌破確認。"
elif score >= -3:
    final_rec = "🟠 偏弱減持／趁反彈離場（Mild Bearish）"
    action = "趨勢偏弱，建議趁技術性反彈分批減持，不宜逆勢加倉。"
else:
    final_rec = "🔴 弱勢清倉／迴避（Strong Bearish）"
    action = "均線空頭排列、動能偏弱，建議清倉或嚴格迴避，等待長期趨勢扭轉。"

st.subheader("🎯 綜合技術評分與最終建議")
st.markdown(f"**綜合評分：`{score}` / 7**")
st.success(f"**最終技術建議：{final_rec}**\n\n{action}")

if market == "港股" and pd.notna(latest["Vol_MA20"]) and latest["Vol_MA20"] < 500000:
    st.warning(
        f"⚠️ 20日均量僅 {latest['Vol_MA20']:,.0f} 股，流動性偏低，"
        "買賣差價及退出衝擊成本可能較高。"
    )

if pd.notna(info.get("clean_rows")) and info["clean_rows"] < 200:
    st.info(
        f"ℹ️ 清理後只有 {info['clean_rows']} 個交易日，不足計算 SMA200。"
        "可嘗試選擇更長數據區間，或該標的上市時間較短。"
    )

with st.expander("查看評分依據"):
    for r in reasons:
        st.write(f"- {r}")

with st.expander("查看數據診斷"):
    st.write(f"原始下載行數：{info['raw_rows']}")
    st.write(f"清理後有效行數：{info['clean_rows']}")
    st.write(f"成交量缺失補 0 行數：{info['volume_missing']}")
    st.write(f"日期範圍：{info['start']} 至 {info['end']}")
    st.write("最近 5 行收盤價與成交量：")
    st.dataframe(df[["Close", "Volume"]].tail())

# ===== 圖表 =====
st.subheader("價格與移動平均線")
st.line_chart(df[["Close", "SMA_20", "SMA_50", "SMA_200", "EMA_12"]])

st.subheader("MACD")
st.line_chart(df[["MACD", "MACD_signal", "MACD_hist"]])

st.subheader("成交量 vs 12日 / 20日 / 50日均量")
st.line_chart(df[["Volume", "Vol_MA12", "Vol_MA20", "Vol_MA50"]])

with st.expander("查看歷史數據表"):
    st.dataframe(df.sort_index(ascending=False).head(60))
