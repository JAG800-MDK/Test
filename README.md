
# AI Stock Cloud Dashboard

## What this gives you

- Online Streamlit dashboard
- Automated scanner
- 5x candidate ranking
- Long-term hold ranking
- Buy / watch / sell signals
- Dip risk
- Buy zone, breakout level, stop loss and target areas
- Daily email report option

## Local test

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Cloud dashboard setup

1. Create a GitHub account.
2. Create a new repository called `ai-stock-cloud`.
3. Upload:
   - app.py
   - scanner_core.py
   - daily_report.py
   - requirements.txt
   - README.md
   - .github/workflows/daily_stock_scan.yml
4. Go to Streamlit Community Cloud.
5. Connect GitHub.
6. Select the repo.
7. Set main file to `app.py`.
8. Deploy.

## Daily email setup

In your GitHub repo, go to:

Settings → Secrets and variables → Actions → New repository secret

Add:

```text
EMAIL_FROM
EMAIL_TO
EMAIL_APP_PASSWORD
```

For Gmail, create a Gmail App Password and use that as EMAIL_APP_PASSWORD.

## Important

This is research software only. It does not guarantee 5x stocks and it should not auto-buy.
