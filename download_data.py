import json
import os
from datetime import date

import pandas as pd
import yfinance as yf

os.makedirs("data", exist_ok=True)

# 1. Daily prices (adjusted for splits and dividends) since 2010
for ticker in ["SPY", "AAPL", "TSLA"]:
    hist = yf.Ticker(ticker).history(start="2010-01-01", auto_adjust=True).dropna()
    hist.index = hist.index.tz_localize(None).normalize()
    hist.index.name = "Date"
    hist[["Close"]].to_csv(f"data/{ticker}_prices.csv")
    print(ticker, len(hist), "days saved")

# 2. Risk-free rate: 13-week US T-bill yield (^IRX, quoted in percent)
irx = yf.Ticker("^IRX").history(period="1mo")
r = float(irx["Close"].iloc[-1]) / 100

# 3. SPY option chains for expiries between 20 and 120 days
spy = yf.Ticker("SPY")
spot = float(spy.history(period="5d")["Close"].dropna().iloc[-1])
today = date.today()
frames = []
for expiry in spy.options:
    days = (date.fromisoformat(expiry) - today).days
    if 20 <= days <= 120:
        chain = spy.option_chain(expiry)
        for kind, df in [("call", chain.calls), ("put", chain.puts)]:
            df = df[["strike", "bid", "ask", "lastPrice", "volume", "openInterest"]].copy()
            df["type"] = kind
            df["expiry"] = expiry
            frames.append(df)
options = pd.concat(frames, ignore_index=True)
options.to_csv("data/SPY_options.csv", index=False)
print(len(options), "option quotes saved")

# 4. Metadata
meta = {"download_date": today.isoformat(), "spot": spot, "risk_free_rate": r}
with open("data/meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print(meta)


