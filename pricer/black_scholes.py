import numpy as np
from scipy.stats import norm 

def d1_d2(S, K, T, r, sigma, q = 0.0):
    d1 = (np.log(S/K) + (r - q + (sigma**2)/2)*T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2

def bs_price(S, K, T, r, sigma, q = 0.0, option = "call"):
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    if option == "call":
        return S * np.exp(-q*T) * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
    elif option == "put":
        return K * np.exp(-r*T) * norm.cdf(-d2) - S * np.exp(-q*T) * norm.cdf(-d1)
    else : 
        raise ValueError("option must be 'call' or 'put'")

