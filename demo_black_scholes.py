import numpy as np
import matplotlib.pyplot as plt 
from pricer.black_scholes import bs_price
from pricer.gbm import simulate_gbm

S = 100
K = 100
T = 1
r = 0.05
sigma = 0.2
q = 0

call_1 = bs_price(S, K, T, r, sigma, q, option = "call")
put_1 = bs_price(S, K, T, r, sigma, q, option = "put")
print(call_1)
print(call_1 - put_1)
print(S-K*np.exp(-r*T))

call_2 = bs_price(S, 110, T, r, sigma, q, option = "call")
put_2 = bs_price(S, 110, T, r, sigma, q, option = "put")

print(call_2)
print(call_2 - put_2)
print(S-110*np.exp(-r*T))

paths = simulate_gbm(S, r, sigma, T, n_steps = 1, n_paths = 1_000_000, seed = 0)
S_T = paths[:, -1]
payoffs = np.exp(-r*T) * np.maximum(S_T - K, 0)
payoffs_mean = payoffs.mean()

print(payoffs_mean)

S_grid = np.linspace(50, 150, 200)
call_grid = bs_price(S_grid, K, T, r, sigma, q, option = "call")
put_grid = bs_price(S_grid, K, T, r, sigma, q, option = "put")
call_payoff = np.maximum(S_grid - K, 0)
put_payoff = np.maximum(K - S_grid, 0)

plt.plot(S_grid, call_grid, label = "Call Price", color = "green")
plt.plot(S_grid, call_payoff, label = "Call Payoff", color = "green", linestyle = "--")
plt.plot(S_grid, put_grid, label = "Put Price", color = "red")
plt.plot(S_grid, put_payoff, label = "Put Payoff", color = "red", linestyle = "--")
plt.title("Black-Scholes Prices vs Payoffs (K=100, r=5%, sigma=20%)")
plt.ylabel("Option Value")
plt.xlabel("Spot Price S")
plt.legend()
plt.savefig("bs_prices.png", dpi=150)
plt.show()








