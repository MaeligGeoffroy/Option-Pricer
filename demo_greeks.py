import numpy as np 
import matplotlib.pyplot as plt 
from pricer.greeks import delta, gamma, vega, theta, rho, fd_delta, fd_gamma
from pricer.black_scholes import bs_price
from scipy.stats import norm 


S = 100
K = 100
T = 1
r = 0.05
sigma = 0.2

delta_call = delta(S, K, T, r, sigma, q = 0.0, option = "call")
delta_put = delta(S, K, T, r, sigma, q = 0.0, option = "put")
print(delta_call)
print(delta_put)
fd_delta_call = fd_delta(S, K, T, r , sigma, q = 0.0, option = "call", h = 0.01)
fd_delta_put = fd_delta(S, K, T, r , sigma, q = 0.0, option = "put", h = 0.01)
print(fd_delta_call)
print(fd_delta_put)

gamma_call_and_put = gamma(S, K, T, r, sigma, q = 0.0)
print(gamma_call_and_put)
fd_gamma_call_and_put = fd_gamma(S, K, T, r , sigma, q = 0.0, h = 0.01)
print(fd_gamma_call_and_put)

vega_call_and_put = vega(S, K, T, r, sigma, q = 0.0)
print(vega_call_and_put)
fd_vega_call_and_put = vega(S, K, T, r, sigma, q = 0.0)

theta_call = theta(S, K, T, r, sigma, q = 0.0, option = "call")
theta_put = theta(S, K, T, r, sigma, q = 0.0, option = "put")
print(theta_call)
print(theta_put)

rho_call = rho(S, K, T, r, sigma, q = 0.0, option = "call")
rho_put = rho(S, K, T, r, sigma, q = 0.0, option = "put")
print(rho_call)
print(rho_put)

PDE = theta + 0.5 * sigma**2 * S**2 * gamma + r * S * delta - r * bs_price
print(PDE)

T = plt.linspace(50, 150, 200)




