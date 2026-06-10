
import numpy as np
import pandas as pd
import yfinance as yf

DEFAULT_TICKERS = [
    "NVDA","MSFT","GOOGL","AMZN","META","AVGO","AMD","TSLA","PLTR","CRWD",
    "RKLB","ASTS","LUNR","RDW","KTOS","IONQ","RGTI","QBTS","QUBT",
    "SOFI","HOOD","COIN","MSTR","APP","HIMS","DUOL","NET","DDOG","SNOW",
    "MDB","PANW","ZS","SHOP","MELI","ARM","SMCI","MU","MRVL","DELL",
    "ORCL","ANET","LLY","NVO","COST","V","MA","ASML","TSM"
]

def safe(v, default=np.nan):
    try:
        if v is None:
            return default
        return float(v)
    except Exception:
        return default

def rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def macd(close):
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    m = ema12 - ema26
    s = m.ewm(span=9, adjust=False).mean()
    return m, s

def atr(df, period=14):
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"] - df["Close"].shift()).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def analyse(ticker):
    tk = yf.Ticker(ticker)
    hist = yf.download(ticker, period="18mo", interval="1d", auto_adjust=True, progress=False)

    if hist is None or hist.empty or len(hist) < 80:
        return None

    if isinstance(hist.columns, pd.MultiIndex):
        hist.columns = hist.columns.get_level_values(0)

    try:
        info = tk.info
    except Exception:
        info = {}

    close = hist["Close"]
    latest = close.iloc[-1]
    ma20 = close.rolling(20).mean().iloc[-1]
    ma50 = close.rolling(50).mean().iloc[-1]
    ma200 = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else np.nan
    latest_rsi = rsi(close).iloc[-1]
    m, s = macd(close)
    latest_macd = m.iloc[-1]
    latest_macd_signal = s.iloc[-1]
    latest_atr = atr(hist).iloc[-1]

    volume = hist["Volume"].iloc[-1]
    vol20 = hist["Volume"].rolling(20).mean().iloc[-1]

    market_cap = safe(info.get("marketCap"))
    revenue_growth = safe(info.get("revenueGrowth"))
    gross_margin = safe(info.get("grossMargins"))
    operating_margin = safe(info.get("operatingMargins"))
    profit_margin = safe(info.get("profitMargins"))
    fcf = safe(info.get("freeCashflow"))
    debt_equity = safe(info.get("debtToEquity"))
    forward_pe = safe(info.get("forwardPE"))
    peg = safe(info.get("pegRatio"))
    short_ratio = safe(info.get("shortRatio"))
    sector = info.get("sector", "Unknown")
    industry = info.get("industry", "Unknown")

    five_x = 0
    long_term = 0
    quality = 0
    catalyst = 0
    risk = 0

    if not np.isnan(market_cap):
        if market_cap < 2e9:
            five_x += 4
            catalyst += 2
            risk += 2
        elif market_cap < 10e9:
            five_x += 3
            catalyst += 1
            risk += 1
        elif market_cap < 25e9:
            five_x += 1

    if not np.isnan(revenue_growth):
        if revenue_growth > 0.50:
            five_x += 5
            long_term += 2
            catalyst += 2
        elif revenue_growth > 0.25:
            five_x += 4
            long_term += 2
            catalyst += 1
        elif revenue_growth > 0.10:
            long_term += 2

    if not np.isnan(gross_margin):
        if gross_margin > 0.60:
            five_x += 3
            long_term += 3
            quality += 3
        elif gross_margin > 0.40:
            five_x += 2
            long_term += 2
            quality += 2

    if not np.isnan(operating_margin):
        if operating_margin > 0.20:
            long_term += 3
            quality += 3
        elif operating_margin > 0:
            long_term += 1
            quality += 1
        else:
            risk += 1

    if not np.isnan(profit_margin):
        if profit_margin > 0.15:
            long_term += 3
            quality += 3
        elif profit_margin > 0:
            long_term += 1
            quality += 1
        else:
            risk += 1

    if not np.isnan(fcf):
        if fcf > 0:
            long_term += 3
            quality += 3
            five_x += 1
        else:
            risk += 2

    if not np.isnan(debt_equity):
        if debt_equity < 50:
            long_term += 2
            quality += 2
            five_x += 1
        elif debt_equity > 200:
            risk += 2

    if not np.isnan(forward_pe):
        if 0 < forward_pe < 35:
            long_term += 2
        elif forward_pe > 80:
            risk += 1

    if not np.isnan(peg):
        if 0 < peg < 2:
            long_term += 2
        elif peg > 3:
            risk += 1

    if not np.isnan(short_ratio) and short_ratio > 5:
        catalyst += 2
        risk += 1

    buy = 0
    sell = 0

    if latest > ma50:
        buy += 2
    else:
        sell += 2

    if not np.isnan(ma200) and ma50 > ma200:
        buy += 2
    elif not np.isnan(ma200):
        sell += 1

    if 45 <= latest_rsi <= 65:
        buy += 2
    elif latest_rsi > 75:
        sell += 3
    elif latest_rsi < 35:
        buy += 1

    if latest_macd > latest_macd_signal:
        buy += 2
    else:
        sell += 2

    if volume > vol20 * 1.5 and latest > ma20:
        buy += 1

    distance_ma50 = (latest / ma50) - 1 if ma50 else np.nan
    if distance_ma50 > 0.30:
        sell += 2

    if buy >= 8 and sell <= 2:
        signal = "BUY"
    elif buy >= 6 and sell <= 4:
        signal = "WATCH / STARTER"
    elif sell >= 7:
        signal = "SELL / TAKE PROFIT"
    elif sell >= 5:
        signal = "TRIM / WAIT"
    else:
        signal = "HOLD / WAIT"

    support = hist["Low"].tail(120).min()
    resistance = hist["High"].tail(120).max()
    if np.isnan(latest_atr):
        latest_atr = latest * 0.05

    buy_low = max(support, latest - 2 * latest_atr)
    buy_high = min(latest, ma50 if ma50 > 0 else latest)
    breakout = resistance * 1.02
    stop = max(support * 0.95, latest - 2.5 * latest_atr)
    target1 = latest + 2 * latest_atr
    target2 = latest + 4 * latest_atr

    if distance_ma50 > 0.35 and latest_rsi > 75:
        dip_risk = "VERY HIGH"
    elif distance_ma50 > 0.25 and latest_rsi > 70:
        dip_risk = "HIGH"
    elif distance_ma50 > 0.15 and latest_rsi > 65:
        dip_risk = "MEDIUM"
    elif distance_ma50 < -0.15 and latest_rsi < 45:
        dip_risk = "POSSIBLE DIP BUY"
    else:
        dip_risk = "NORMAL"

    one_m = close.iloc[-1] / close.iloc[-21] - 1 if len(close) > 21 else np.nan
    three_m = close.iloc[-1] / close.iloc[-63] - 1 if len(close) > 63 else np.nan
    one_y = close.iloc[-1] / close.iloc[-252] - 1 if len(close) > 252 else np.nan

    return {
        "Ticker": ticker,
        "Price": round(latest, 2),
        "Signal": signal,
        "5x Score": five_x,
        "Long-Term Score": long_term,
        "Quality Score": quality,
        "Catalyst Score": catalyst,
        "Risk Score": risk,
        "Dip Risk": dip_risk,
        "RSI": round(latest_rsi, 1),
        "Distance MA50 %": round(distance_ma50 * 100, 1),
        "1M %": round(one_m * 100, 1) if not np.isnan(one_m) else np.nan,
        "3M %": round(three_m * 100, 1) if not np.isnan(three_m) else np.nan,
        "1Y %": round(one_y * 100, 1) if not np.isnan(one_y) else np.nan,
        "Market Cap $bn": round(market_cap / 1e9, 2) if not np.isnan(market_cap) else np.nan,
        "Revenue Growth %": round(revenue_growth * 100, 1) if not np.isnan(revenue_growth) else np.nan,
        "Gross Margin %": round(gross_margin * 100, 1) if not np.isnan(gross_margin) else np.nan,
        "Profit Margin %": round(profit_margin * 100, 1) if not np.isnan(profit_margin) else np.nan,
        "Free Cash Flow $bn": round(fcf / 1e9, 2) if not np.isnan(fcf) else np.nan,
        "Debt/Equity": round(debt_equity, 1) if not np.isnan(debt_equity) else np.nan,
        "Forward PE": round(forward_pe, 1) if not np.isnan(forward_pe) else np.nan,
        "PEG": round(peg, 2) if not np.isnan(peg) else np.nan,
        "Short Ratio": round(short_ratio, 1) if not np.isnan(short_ratio) else np.nan,
        "Buy Zone Low": round(buy_low, 2),
        "Buy Zone High": round(buy_high, 2),
        "Breakout Buy Above": round(breakout, 2),
        "Suggested Stop": round(stop, 2),
        "Target 1": round(target1, 2),
        "Target 2": round(target2, 2),
        "Support": round(support, 2),
        "Resistance": round(resistance, 2),
        "Sector": sector,
        "Industry": industry
    }

def scan_universe(tickers):
    rows = []
    for ticker in tickers:
        try:
            result = analyse(ticker)
            if result:
                rows.append(result)
        except Exception:
            continue

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["Total Opportunity Score"] = (
        df["5x Score"] * 1.2 +
        df["Long-Term Score"] +
        df["Catalyst Score"] * 0.8 +
        df["Quality Score"] * 0.7 -
        df["Risk Score"] * 0.8
    )

    return df.sort_values("Total Opportunity Score", ascending=False).reset_index(drop=True)
