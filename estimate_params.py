import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt

from pricer.gbm import simulate_gbm

dt = 1/252
results = {}

for ticker in ["SPY", "AAPL", "TSLA"]:
    prices = pd.read_csv(f"data/{ticker}_prices.csv",
                         index_col="Date", parse_dates=True)["Close"]
    log_returns = np.log(prices).diff().dropna()

    r_bar = log_returns.mean()
    s = log_returns.std(ddof=1)
    n = len(log_returns)
    years = n * dt

    sigma_hat = s / np.sqrt(dt)
    mu_hat = (r_bar / dt) + ((sigma_hat)**2/2)
    se_mu = sigma_hat / np.sqrt(years)
    se_sigma = sigma_hat / np.sqrt(2*n)

    results[ticker] = (mu_hat, sigma_hat)
    print(f"{ticker}: {n} days ({years:.1f} years)")
    print(f"  sigma = {sigma_hat:.2%}  (+/- {se_sigma:.2%})")
    print(f"  mu    = {mu_hat:.2%}  (+/- {se_mu:.2%})")



prices = pd.read_csv("data/SPY_prices.csv", index_col="Date", parse_dates=True)["Close"]
last_year = prices.iloc[-253:]
mu_hat, sigma_hat = results["SPY"]
sim = simulate_gbm(last_year.iloc[0], mu_hat, sigma_hat, 1, 252, 5, seed=1)
t = np.linspace(0, 1, 253)

plt.plot(t, sim.T, color ="grey")
plt.plot(t, last_year.values, color ="black", linewidth = 2, label = "SPY (real)")
plt.savefig("spy_real_vs_sim.png", dpi=150)
plt.title("SPY over the last year vs 5 simulated GBM paths")
plt.xlabel("Time (years)")
plt.ylabel("Price")
plt.legend()
plt.show()


