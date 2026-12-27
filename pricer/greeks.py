import numpy as np 
from scipy.stats import norm
from pricer.black_scholes import d1_d2, bs_price

def delta(S, K, T, r, sigma, q = 0.0, option = "call"):
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    if option == "call":
        return np.exp(-q*T) * norm.cdf(d1)
    return -np.exp(-q*T) * norm.cdf(-d1)

def gamma(S, K, T, r, sigma, q = 0.0):
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    return (np.exp(-q*T) * norm.pdf(d1)) / (S * sigma * np.sqrt(T))

def vega(S, K, T, r, sigma, q = 0.0):
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    return S * np.exp(-q*T) * norm.pdf(d1) * np.sqrt(T)

def theta(S, K, T, r, sigma, q = 0.0, option = "call"):
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    if option == "call":  
        return -(S * np.exp(-q * T) * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2) + q * S * np.exp(-q * T) * norm.cdf(d1)
    return -(S * np.exp(-q * T) * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2) - q * S * np.exp(-q * T) * norm.cdf(-d1)

def rho(S, K, T, r, sigma, q = 0.0, option = "call"):
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    if option == "call":
        return K * T * np.exp(-r * T) * norm.cdf(d2)
    return -K * T * np.exp(-r * T) * norm.cdf(-d2)


def fd_delta(S, K, T, r , sigma, q = 0.0, option = "call", h = 0.01):
    up = bs_price(S + h, K, T, r, sigma, q, option)
    down = bs_price(S - h, K, T, r, sigma, q, option)
    return (up - down) / (2 * h)

def fd_gamma(S, K, T, r , sigma, q = 0.0, h = 0.01):
    up = bs_price(S + h, K, T, r, sigma, q)
    mid = bs_price(S, K, T, r, sigma, q)
    down = bs_price(S - h, K, T, r, sigma, q)
    return (up - 2 * mid + down) / h ** 2

def fd_theta(S, K, T, r , sigma, q = 0.0, option = "call", h = 1e-4):
    up = bs_price(S, K, T + h, r, sigma, q, option)
    down = bs_price(S, K, T - h, r, sigma, q, option)
    return -(up - down) / (2 * h)

def fd_vega(S, K, T, r , sigma, q = 0.0, option = "call", h = 1e-4):
    up = bs_price(S, K, T, r, sigma + h, q, option)
    down = bs_price(S, K, T, r, sigma - h, q, option)
    return (up - down) / (2 * h)

def fd_rho(S, K, T, r , sigma, q = 0.0, option = "call", h = 1e-4):
    up = bs_price(S, K, T, r + h, sigma, q, option)
    down = bs_price(S, K, T, r - h, sigma, q, option)
    return (up - down) / (2 * h)

