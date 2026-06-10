
import streamlit as st
from scanner_core import scan_universe, DEFAULT_TICKERS

st.set_page_config(page_title="AI Stock Cloud Dashboard", page_icon="📈", layout="wide")

st.title("📈 AI Stock Cloud Dashboard")
st.caption("Automated stock scanner for 5x candidates, long-term holds, buy zones, sell zones and dip risk.")

with st.sidebar:
    st.header("Scan Settings")
    tickers_text = st.text_area("Tickers", ",".join(DEFAULT_TICKERS))
    tickers = [x.strip().upper() for x in tickers_text.split(",") if x.strip()]
    max_tickers = st.slider("Max tickers", 5, 150, min(75, len(tickers)))
    run = st.button("Run Scan", type="primary")

if run:
    with st.spinner("Scanning stocks..."):
        df = scan_universe(tickers[:max_tickers])

    if df.empty:
        st.error("No data returned. Check ticker list.")
    else:
        st.subheader("Master Ranking")
        st.dataframe(df, use_container_width=True)

        c1, c2, c3 = st.columns(3)

        with c1:
            st.subheader("Top 5x Candidates")
            st.dataframe(df.sort_values(["5x Score", "Catalyst Score"], ascending=False).head(10), use_container_width=True)

        with c2:
            st.subheader("Top Long-Term Holds")
            st.dataframe(df.sort_values(["Long-Term Score", "Quality Score"], ascending=False).head(10), use_container_width=True)

        with c3:
            st.subheader("Buy Setups")
            st.dataframe(df[df["Signal"].isin(["BUY", "WATCH / STARTER"])].head(10), use_container_width=True)

        st.subheader("Overextended / Sell Watch")
        st.dataframe(df[df["Signal"].isin(["SELL / TAKE PROFIT", "TRIM / WAIT"])], use_container_width=True)
else:
    st.info("Click **Run Scan** to start.")
