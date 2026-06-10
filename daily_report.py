
import os
import smtplib
from email.mime.text import MIMEText
from datetime import datetime
from scanner_core import scan_universe, DEFAULT_TICKERS

EMAIL_FROM = os.getenv("EMAIL_FROM")
EMAIL_TO = os.getenv("EMAIL_TO")
EMAIL_APP_PASSWORD = os.getenv("EMAIL_APP_PASSWORD")
SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))

def build_report():
    df = scan_universe(DEFAULT_TICKERS)

    if df.empty:
        return "AI Stock Scanner: No results returned."

    top_5x = df.sort_values(["5x Score", "Catalyst Score"], ascending=False).head(10)
    long_term = df.sort_values(["Long-Term Score", "Quality Score"], ascending=False).head(10)
    buy = df[df["Signal"].isin(["BUY", "WATCH / STARTER"])].head(10)
    sell = df[df["Signal"].isin(["SELL / TAKE PROFIT", "TRIM / WAIT"])].head(10)

    def table(title, frame):
        if frame.empty:
            return f"\n\n{title}\nNo stocks found.\n"
        cols = [
            "Ticker","Price","Signal","5x Score","Long-Term Score","Catalyst Score",
            "Dip Risk","Buy Zone Low","Buy Zone High","Breakout Buy Above",
            "Suggested Stop","Target 1","Target 2"
        ]
        use_cols = [c for c in cols if c in frame.columns]
        return f"\n\n{title}\n" + frame[use_cols].to_string(index=False)

    report = f"""
AI STOCK SCANNER DAILY REPORT
Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}

This is a research report only, not financial advice.
Do not buy automatically. Review position size, risk and news first.
"""

    report += table("TOP 5X CANDIDATES", top_5x)
    report += table("TOP LONG-TERM HOLDS", long_term)
    report += table("BUY / WATCH SETUPS", buy)
    report += table("SELL / TAKE PROFIT WATCH", sell)

    return report

def send_email(subject, body):
    if not EMAIL_FROM or not EMAIL_TO or not EMAIL_APP_PASSWORD:
        print(body)
        print("\nEmail not sent because EMAIL_FROM, EMAIL_TO or EMAIL_APP_PASSWORD is missing.")
        return

    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = EMAIL_FROM
    msg["To"] = EMAIL_TO

    with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
        server.starttls()
        server.login(EMAIL_FROM, EMAIL_APP_PASSWORD)
        server.send_message(msg)

if __name__ == "__main__":
    body = build_report()
    send_email("Daily AI Stock Scanner Report", body)
