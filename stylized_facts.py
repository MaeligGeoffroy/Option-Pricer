import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt 
from scipy import stats 

prices = pd.read_csv("data/SPY_prices.csv", index_col = "Date", parse_dates=True)["Close"]
r = np.log(prices).diff().dropna()

print("Excess kurtosis:", stats.kurtosis(r))
print("Skewness:", stats.skew(r))
z = (r - r.mean()) / r.std()
n_extreme = (z.abs() > 4).sum()
expected = len(r) * stats.norm.sf(4)
print(f"Days beyon 4 std: {n_extreme} observed vs {expected:.2f} expected if normal")

x = np.linspace(r.min(), r.max(), 400)
plt.hist(r, bins=150, density=True, alpha=0.6, label="SPY daily log-returns")
plt.plot(x, stats.norm.pdf(x, r.mean(), r.std()), label="Normal fit")
plt.yscale("log")
plt.title("Fat tails: SPY returns vs normal (log scale)")
plt.legend()
plt.savefig("fat_tails.png", dpi=150)
plt.show()