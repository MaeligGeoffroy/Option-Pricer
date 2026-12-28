import numpy as np
from pricer.gbm import simulate_gbm

def monte_carlo_european(S0, K, T, r, sigma, n_paths, option = "call", seed= None):
    rng = np.random.default_rng(seed) 
    Z = rng.standard_normal(n_paths)
    S_T = S0 * np.exp((r - (sigma**2)/2) * T + sigma * np.sqrt(T) * Z)
    if option == "call":
        payoff = np.maximum(S_T - K, 0)
    else:
        payoff = np.maximum(K - S_T, 0)
    disc_payoff = np.exp(-r * T) * payoff
    price = disc_payoff.mean()
    std_err = disc_payoff.std(ddof=1) / np.sqrt(n_paths)
    return price, std_err
