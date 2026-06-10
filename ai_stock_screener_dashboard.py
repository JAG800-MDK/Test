
"""
AI Stock Screener Dashboard
Author: ChatGPT for Jake

What this does:
- Auto-downloads stock data using yfinance
- Scores stocks for:
  1) 5x speculative potential
  2) Long-term compounder quality
  3) Trading buy/sell/watch signals
  4) Dip / pullback risk
  5) Catalyst-style setup risk/reward
- Produces ranked tables and watchlists

Install:
    pip install streamlit yfinance pandas numpy plotly

Run:
    streamlit run ai_stock_screener_dashboard.py

Important:
This is an investment research tool, not financial advice.
It helps create a shortlist. It cannot guarantee returns or predict the market.
"""

import math
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="AI Stock Screener",
    page_icon="📈",
    layout="wide"
)

# -----------------------------
# Default stock universe
# -----------------------------

DEFAULT_TICKERS = [
    # Mega-cap / long-term compounders
    "MSFT", "NVDA", "AAPL", "GOOGL", "AMZN", "META", "AVGO", "TSM", "ASML", "COST",
    "V", "MA", "UNH", "LLY", "NVO", "ADBE", "CRM", "NFLX",

    # High-growth / AI / software / cyber
    "PLTR", "CRWD", "DDOG", "NET", "SNOW", "MDB", "ZS", "PANW", "S", "PATH",
    "HIMS", "DUOL", "TTD", "SHOP", "MELI", "SE", "APP",

    # Space / defence / speculative growth
    "RKLB", "LUNR", "ASTS", "RDW", "KTOS", "ACHR", "JOBY", "IONQ", "RGTI", "QBTS",
    "QUBT", "SOUN", "BBAI", "SERV", "OKLO", "SMR",

    # Fintech / crypto-linked / brokerages
    "COIN", "HOOD", "SOFI", "PYPL", "AFRM", "MSTR", "RIOT", "MARA",

    # Semis / infrastructure
    "AMD", "MU", "ARM", "SMCI", "DELL", "ORCL", "ANET", "MRVL", "ON", "KLAC", "LRCX"
]


# -----------------------------
# Helper functions
# -----------------------------

def safe_float(value, default=np.nan):
    try:
        if value is None:
            return default
        if isinstance(value, str):
            return default
        if math.isnan(value):
            return default
        return float(value)
    except Exception:
        return default


def pct(value):
    if pd.isna(value):
        return np.nan
    return value * 100


def money_billions(value):
    if pd.isna(value):
        return np.nan
    return value / 1_000_000_000


def calculate_rsi(data, period=14):
    delta = data["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def calculate_macd(data):
    ema12 = data["Close"].ewm(span=12, adjust=False).mean()
    ema26 = data["Close"].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal
    return macd, signal, hist


def calculate_atr(data, period=14):
    high_low = data["High"] - data["Low"]
    high_close = np.abs(data["High"] - data["Close"].shift())
    low_close = np.abs(data["Low"] - data["Close"].shift())

    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return true_range.rolling(period).mean()


def add_technical_indicators(data):
    data = data.copy()

    data["MA20"] = data["Close"].rolling(20).mean()
    data["MA50"] = data["Close"].rolling(50).mean()
    data["MA200"] = data["Close"].rolling(200).mean()
    data["RSI"] = calculate_rsi(data)
    data["MACD"], data["MACD_SIGNAL"], data["MACD_HIST"] = calculate_macd(data)
    data["ATR"] = calculate_atr(data)
    data["VOL20"] = data["Volume"].rolling(20).mean()

    data["52W_HIGH"] = data["Close"].rolling(252).max()
    data["52W_LOW"] = data["Close"].rolling(252).min()

    return data


def support_resistance(data, lookback=120):
    recent = data.tail(lookback)
    support = recent["Low"].min()
    resistance = recent["High"].max()
    return support, resistance


def technical_signal(data):
    latest = data.iloc[-1]

    buy_score = 0
    sell_score = 0
    reasons = []

    close = latest["Close"]
    ma20 = latest["MA20"]
    ma50 = latest["MA50"]
    ma200 = latest["MA200"]
    rsi = latest["RSI"]
    macd = latest["MACD"]
    macd_signal = latest["MACD_SIGNAL"]
    volume = latest["Volume"]
    vol20 = latest["VOL20"]

    if pd.notna(ma50) and close > ma50:
        buy_score += 2
        reasons.append("Price is above the 50-day moving average")
    elif pd.notna(ma50):
        sell_score += 2
        reasons.append("Price is below the 50-day moving average")

    if pd.notna(ma50) and pd.notna(ma200) and ma50 > ma200:
        buy_score += 2
        reasons.append("50-day moving average is above the 200-day moving average")
    elif pd.notna(ma50) and pd.notna(ma200):
        sell_score += 1
        reasons.append("50-day moving average is below the 200-day moving average")

    if pd.notna(rsi):
        if 45 <= rsi <= 65:
            buy_score += 2
            reasons.append("RSI is in a healthy buy/accumulation range")
        elif 30 <= rsi < 45:
            buy_score += 1
            reasons.append("RSI is cooling down and may be near a dip zone")
        elif rsi > 75:
            sell_score += 3
            reasons.append("RSI is very hot, increasing pullback risk")
        elif rsi < 30:
            buy_score += 1
            reasons.append("RSI is oversold, possible bounce setup but higher risk")

    if pd.notna(macd) and pd.notna(macd_signal):
        if macd > macd_signal:
            buy_score += 2
            reasons.append("MACD is bullish")
        else:
            sell_score += 2
            reasons.append("MACD is bearish")

    if pd.notna(volume) and pd.notna(vol20) and volume > vol20 * 1.5 and close > ma20:
        buy_score += 1
        reasons.append("Volume is above average on a strong price setup")

    if pd.notna(ma50) and close > ma50 * 1.30:
        sell_score += 2
        reasons.append("Price is more than 30% above the 50-day average")

    if buy_score >= 8 and sell_score <= 2:
        action = "BUY / ADD"
    elif buy_score >= 6 and sell_score <= 4:
        action = "WATCH / PARTIAL BUY"
    elif sell_score >= 7:
        action = "SELL / TAKE PROFIT"
    elif sell_score >= 5:
        action = "TRIM / WAIT"
    else:
        action = "HOLD / WAIT"

    return action, buy_score, sell_score, "; ".join(reasons)


def dip_risk(data):
    latest = data.iloc[-1]
    close = latest["Close"]
    ma50 = latest["MA50"]
    rsi = latest["RSI"]
    atr = latest["ATR"]

    if pd.isna(ma50) or pd.isna(rsi):
        return "Unknown", np.nan, "Not enough technical history"

    distance = (close / ma50) - 1

    if distance > 0.35 and rsi > 75:
        return "Very High", distance, "Very extended above the 50-day average with hot RSI"
    if distance > 0.25 and rsi > 70:
        return "High", distance, "Extended and likely vulnerable to a pullback"
    if distance > 0.15 and rsi > 65:
        return "Medium", distance, "Some pullback risk after a strong move"
    if distance < -0.15 and rsi < 40:
        return "Possible Dip Buy", distance, "Stock is below trend and may be forming a dip opportunity"
    return "Normal", distance, "No extreme pullback signal"


def get_buy_sell_zones(data):
    latest = data.iloc[-1]
    close = latest["Close"]
    atr = latest["ATR"]
    ma50 = latest["MA50"]
    support, resistance = support_resistance(data)

    if pd.isna(atr):
        atr = close * 0.05

    buy_zone_low = max(support, close - (2 * atr))
    buy_zone_high = min(close, ma50 if pd.notna(ma50) and ma50 > 0 else close)

    breakout_buy = resistance * 1.02
    stop_loss = max(support * 0.95, close - (2.5 * atr))

    target_1 = close + (2 * atr)
    target_2 = close + (4 * atr)

    return buy_zone_low, buy_zone_high, breakout_buy, stop_loss, target_1, target_2, support, resistance


def score_fundamentals_and_growth(ticker):
    stock = yf.Ticker(ticker)

    try:
        info = stock.info
    except Exception:
        info = {}

    price = safe_float(info.get("currentPrice", np.nan))
    market_cap = safe_float(info.get("marketCap", np.nan))
    revenue_growth = safe_float(info.get("revenueGrowth", np.nan))
    gross_margin = safe_float(info.get("grossMargins", np.nan))
    operating_margin = safe_float(info.get("operatingMargins", np.nan))
    profit_margin = safe_float(info.get("profitMargins", np.nan))
    debt_to_equity = safe_float(info.get("debtToEquity", np.nan))
    forward_pe = safe_float(info.get("forwardPE", np.nan))
    peg = safe_float(info.get("pegRatio", np.nan))
    free_cashflow = safe_float(info.get("freeCashflow", np.nan))
    short_ratio = safe_float(info.get("shortRatio", np.nan))
    recommendation = info.get("recommendationKey", "unknown")
    sector = info.get("sector", "Unknown")
    industry = info.get("industry", "Unknown")
    beta = safe_float(info.get("beta", np.nan))

    five_x_score = 0
    long_term_score = 0
    risk_points = 0
    catalyst_score = 0
    fundamental_notes = []

    # 5x score
    if pd.notna(market_cap):
        if market_cap < 2_000_000_000:
            five_x_score += 4
            catalyst_score += 1
        elif market_cap < 10_000_000_000:
            five_x_score += 3
        elif market_cap < 25_000_000_000:
            five_x_score += 1

    if pd.notna(revenue_growth):
        if revenue_growth > 0.50:
            five_x_score += 5
            long_term_score += 2
            catalyst_score += 1
            fundamental_notes.append("Very high revenue growth")
        elif revenue_growth > 0.25:
            five_x_score += 4
            long_term_score += 2
            fundamental_notes.append("Strong revenue growth")
        elif revenue_growth > 0.10:
            five_x_score += 1
            long_term_score += 2

    if pd.notna(gross_margin):
        if gross_margin > 0.60:
            five_x_score += 3
            long_term_score += 3
        elif gross_margin > 0.40:
            five_x_score += 2
            long_term_score += 2

    if pd.notna(operating_margin):
        if operating_margin > 0.20:
            long_term_score += 3
        elif operating_margin > 0:
            long_term_score += 1
        else:
            risk_points += 1

    if pd.notna(profit_margin):
        if profit_margin > 0.15:
            long_term_score += 3
        elif profit_margin > 0:
            long_term_score += 1
        else:
            risk_points += 1

    if pd.notna(free_cashflow):
        if free_cashflow > 0:
            five_x_score += 1
            long_term_score += 3
        else:
            risk_points += 2
            fundamental_notes.append("Negative free cash flow")

    if pd.notna(debt_to_equity):
        if debt_to_equity < 50:
            five_x_score += 2
            long_term_score += 2
        elif debt_to_equity < 100:
            five_x_score += 1
            long_term_score += 1
        elif debt_to_equity > 200:
            risk_points += 2
            fundamental_notes.append("High debt")

    if pd.notna(forward_pe):
        if 0 < forward_pe < 35:
            long_term_score += 2
        elif forward_pe > 80:
            risk_points += 1

    if pd.notna(peg):
        if 0 < peg < 2:
            long_term_score += 2
        elif peg > 3:
            risk_points += 1

    if pd.notna(short_ratio):
        if short_ratio > 7:
            catalyst_score += 2
            risk_points += 1
            fundamental_notes.append("High short interest / squeeze potential")
        elif short_ratio > 4:
            catalyst_score += 1

    hype_sectors = ["Technology", "Healthcare", "Communication Services", "Industrials"]
    hype_industry_words = [
        "Software", "Semiconductor", "Aerospace", "Defense", "Biotechnology",
        "Internet", "Data", "Artificial", "Solar", "Space", "Quantum"
    ]

    if sector in hype_sectors:
        catalyst_score += 1

    if any(word.lower() in str(industry).lower() for word in hype_industry_words):
        catalyst_score += 1

    # Risk label
    if risk_points >= 5:
        risk = "Very High"
    elif risk_points >= 3:
        risk = "High"
    elif risk_points >= 1:
        risk = "Medium"
    else:
        risk = "Lower"

    return {
        "Price": price,
        "Market Cap": market_cap,
        "Market Cap $bn": money_billions(market_cap),
        "Revenue Growth %": pct(revenue_growth),
        "Gross Margin %": pct(gross_margin),
        "Operating Margin %": pct(operating_margin),
        "Profit Margin %": pct(profit_margin),
        "Debt/Equity": debt_to_equity,
        "Forward PE": forward_pe,
        "PEG": peg,
        "Free Cash Flow $bn": money_billions(free_cashflow),
        "Short Ratio": short_ratio,
        "Beta": beta,
        "Analyst View": recommendation,
        "Sector": sector,
        "Industry": industry,
        "5x Score": five_x_score,
        "Long-Term Score": long_term_score,
        "Catalyst Score": catalyst_score,
        "Fundamental Risk": risk,
        "Fundamental Notes": "; ".join(fundamental_notes)
    }


def classify_final(row):
    five_x = row["5x Score"]
    long_term = row["Long-Term Score"]
    catalyst = row["Catalyst Score"]
    tech_buy = row["Technical Buy Score"]
    tech_sell = row["Technical Sell Score"]
    risk = row["Fundamental Risk"]

    if five_x >= 12 and catalyst >= 3 and risk in ["Medium", "High", "Very High"]:
        five_x_rating = "High 5x Potential / High Risk"
    elif five_x >= 9:
        five_x_rating = "Medium 5x Potential"
    else:
        five_x_rating = "Low 5x Potential"

    if long_term >= 13 and risk in ["Lower", "Medium"]:
        long_term_rating = "Strong Long-Term Candidate"
    elif long_term >= 9:
        long_term_rating = "Possible Long-Term Hold"
    else:
        long_term_rating = "Weak Long-Term Case"

    if tech_buy >= 8 and tech_sell <= 3:
        trade_rating = "Buy Setup"
    elif tech_sell >= 7:
        trade_rating = "Sell / Take Profit Setup"
    elif tech_buy >= 6:
        trade_rating = "Watch / Starter Position"
    else:
        trade_rating = "Wait"

    return five_x_rating, long_term_rating, trade_rating


@st.cache_data(ttl=3600)
def analyse_ticker(ticker):
    data = yf.download(ticker, period="18mo", interval="1d", progress=False, auto_adjust=True)

    if data is None or data.empty or len(data) < 60:
        raise ValueError("Not enough price data")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = add_technical_indicators(data)

    fundamentals = score_fundamentals_and_growth(ticker)

    latest = data.iloc[-1]
    action, buy_score, sell_score, tech_notes = technical_signal(data)
    dip_label, distance_ma50, dip_notes = dip_risk(data)
    zones = get_buy_sell_zones(data)

    one_m = data["Close"].iloc[-1] / data["Close"].iloc[-21] - 1 if len(data) > 21 else np.nan
    three_m = data["Close"].iloc[-1] / data["Close"].iloc[-63] - 1 if len(data) > 63 else np.nan
    one_y = data["Close"].iloc[-1] / data["Close"].iloc[-252] - 1 if len(data) > 252 else np.nan

    row = {
        "Ticker": ticker,
        "Last Close": latest["Close"],
        "1M Momentum %": pct(one_m),
        "3M Momentum %": pct(three_m),
        "1Y Momentum %": pct(one_y),
        "RSI": latest["RSI"],
        "MA50": latest["MA50"],
        "MA200": latest["MA200"],
        "ATR": latest["ATR"],
        "Technical Action": action,
        "Technical Buy Score": buy_score,
        "Technical Sell Score": sell_score,
        "Dip Risk": dip_label,
        "Distance From MA50 %": pct(distance_ma50),
        "Dip Notes": dip_notes,
        "Technical Notes": tech_notes,
        "Buy Zone Low": zones[0],
        "Buy Zone High": zones[1],
        "Breakout Buy Above": zones[2],
        "Suggested Stop": zones[3],
        "Target 1": zones[4],
        "Target 2": zones[5],
        "Support": zones[6],
        "Resistance": zones[7],
    }

    row.update(fundamentals)

    tmp = pd.Series(row)
    five_x_rating, long_term_rating, trade_rating = classify_final(tmp)

    row["5x Rating"] = five_x_rating
    row["Long-Term Rating"] = long_term_rating
    row["Trade Rating"] = trade_rating

    return row, data


def make_chart(ticker, data):
    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=data.index,
        open=data["Open"],
        high=data["High"],
        low=data["Low"],
        close=data["Close"],
        name="Price"
    ))

    fig.add_trace(go.Scatter(
        x=data.index,
        y=data["MA50"],
        mode="lines",
        name="MA50"
    ))

    fig.add_trace(go.Scatter(
        x=data.index,
        y=data["MA200"],
        mode="lines",
        name="MA200"
    ))

    fig.update_layout(
        title=f"{ticker} Price Chart",
        xaxis_title="Date",
        yaxis_title="Price",
        height=600,
        xaxis_rangeslider_visible=False
    )

    return fig


# -----------------------------
# Streamlit UI
# -----------------------------

st.title("📈 AI Stock Screener Dashboard")
st.caption("Find 5x candidates, long-term compounders, buy zones, sell zones, dip risk and catalyst-style setups.")

with st.sidebar:
    st.header("Settings")

    mode = st.radio(
        "Scan mode",
        ["Use default universe", "Enter my own tickers"],
        index=0
    )

    if mode == "Use default universe":
        tickers = DEFAULT_TICKERS
        st.caption(f"Scanning {len(tickers)} default tickers.")
    else:
        tickers_text = st.text_area(
            "Tickers separated by commas",
            "NVDA,PLTR,RKLB,IONQ,SOFI,HOOD,MSFT,GOOGL"
        )
        tickers = [t.strip().upper() for t in tickers_text.split(",") if t.strip()]

    max_tickers = st.slider("Max tickers to scan", 5, 100, min(50, len(tickers)))
    tickers = tickers[:max_tickers]

    run_scan = st.button("Run Scan", type="primary")

    st.divider()
    st.caption("Tip: Start with 30–50 tickers. Bigger scans take longer.")


if run_scan:
    results = []
    charts = {}
    failures = []

    progress = st.progress(0)
    status = st.empty()

    for i, ticker in enumerate(tickers):
        status.write(f"Scanning {ticker}...")
        try:
            row, data = analyse_ticker(ticker)
            results.append(row)
            charts[ticker] = data
        except Exception as e:
            failures.append((ticker, str(e)))

        progress.progress((i + 1) / len(tickers))

    status.write("Scan complete.")

    if not results:
        st.error("No valid results. Try fewer tickers or check ticker symbols.")
    else:
        df = pd.DataFrame(results)

        # Clean display columns
        display_cols = [
            "Ticker", "Last Close", "Technical Action", "Trade Rating",
            "5x Rating", "Long-Term Rating", "Dip Risk",
            "5x Score", "Long-Term Score", "Catalyst Score",
            "Technical Buy Score", "Technical Sell Score",
            "Revenue Growth %", "Gross Margin %", "Profit Margin %",
            "Market Cap $bn", "Free Cash Flow $bn", "Debt/Equity",
            "RSI", "1M Momentum %", "3M Momentum %", "1Y Momentum %",
            "Buy Zone Low", "Buy Zone High", "Breakout Buy Above",
            "Suggested Stop", "Target 1", "Target 2",
            "Fundamental Risk", "Sector", "Industry"
        ]

        df_display = df[[c for c in display_cols if c in df.columns]].copy()

        st.subheader("Master Ranked Table")
        st.dataframe(
            df_display.sort_values(
                ["5x Score", "Long-Term Score", "Technical Buy Score"],
                ascending=False
            ),
            use_container_width=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Top 5x Candidates")
            top_5x = df_display.sort_values(
                ["5x Score", "Catalyst Score", "Technical Buy Score"],
                ascending=False
            ).head(10)
            st.dataframe(top_5x, use_container_width=True)

        with col2:
            st.subheader("Top Long-Term Holds")
            top_lt = df_display.sort_values(
                ["Long-Term Score", "Technical Buy Score"],
                ascending=False
            ).head(10)
            st.dataframe(top_lt, use_container_width=True)

        with col3:
            st.subheader("Buy Setups Now")
            buy_setups = df_display[
                df_display["Trade Rating"].isin(["Buy Setup", "Watch / Starter Position"])
            ].sort_values(["Technical Buy Score", "5x Score"], ascending=False).head(10)
            st.dataframe(buy_setups, use_container_width=True)

        st.subheader("Sell / Take Profit / Overextended Watchlist")
        sell_watch = df_display[
            (df_display["Trade Rating"] == "Sell / Take Profit Setup") |
            (df_display["Dip Risk"].isin(["High", "Very High"]))
        ].sort_values(["Technical Sell Score"], ascending=False)
        st.dataframe(sell_watch, use_container_width=True)

        st.subheader("Detailed Stock View")
        selected = st.selectbox("Choose a ticker", df["Ticker"].tolist())

        selected_row = df[df["Ticker"] == selected].iloc[0]
        selected_data = charts[selected]

        st.plotly_chart(make_chart(selected, selected_data), use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Action", selected_row["Technical Action"])
        c2.metric("5x Score", int(selected_row["5x Score"]))
        c3.metric("Long-Term Score", int(selected_row["Long-Term Score"]))
        c4.metric("Dip Risk", selected_row["Dip Risk"])

        st.markdown("### Suggested Zones")
        zone_df = pd.DataFrame([{
            "Buy Zone Low": selected_row["Buy Zone Low"],
            "Buy Zone High": selected_row["Buy Zone High"],
            "Breakout Buy Above": selected_row["Breakout Buy Above"],
            "Suggested Stop": selected_row["Suggested Stop"],
            "Target 1": selected_row["Target 1"],
            "Target 2": selected_row["Target 2"],
            "Support": selected_row["Support"],
            "Resistance": selected_row["Resistance"],
        }])
        st.dataframe(zone_df, use_container_width=True)

        st.markdown("### Reasoning")
        st.write("**Technical notes:**", selected_row["Technical Notes"])
        st.write("**Dip notes:**", selected_row["Dip Notes"])
        st.write("**Fundamental notes:**", selected_row["Fundamental Notes"] if selected_row["Fundamental Notes"] else "No major warning notes.")

        st.markdown("### What the labels mean")
        st.info("""
        BUY / ADD = strongest technical setup.  
        WATCH / PARTIAL BUY = interesting, but not perfect.  
        TRIM / WAIT = risk is rising or setup is not ideal.  
        SELL / TAKE PROFIT = overextended, bearish signal, or downside risk increasing.  

        5x candidates are usually higher risk. Long-term compounders are usually better quality but may not move as explosively.
        """)

        if failures:
            st.warning("Some tickers failed to load:")
            st.write(failures)

else:
    st.info("Choose your settings on the left, then click **Run Scan**.")

st.caption("Disclaimer: This tool is for research and education only. It does not provide guaranteed predictions or financial advice.")
