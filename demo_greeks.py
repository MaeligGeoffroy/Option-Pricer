import numpy as np 
import matplotlib.pyplot as plt 
from pricer.greeks import delta, gamma, vega, theta, rho, fd_delta, fd_gamma, fd_rho, fd_theta, fd_vega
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
fd_vega_call_and_put = fd_vega(S, K, T, r, sigma, q = 0.0, h = 1e-4)
print(fd_vega_call_and_put)

theta_call = theta(S, K, T, r, sigma, q = 0.0, option = "call")
theta_put = theta(S, K, T, r, sigma, q = 0.0, option = "put")
print(theta_call)
print(theta_put)
fd_theta_call = fd_theta(S, K, T, r , sigma, q = 0.0, option = "call", h = 1e-4)
fd_theta_put = fd_theta(S, K, T, r , sigma, q = 0.0, option = "put", h = 1e-4)
print(fd_theta_call)
print(fd_theta_put)


rho_call = rho(S, K, T, r, sigma, q = 0.0, option = "call")
rho_put = rho(S, K, T, r, sigma, q = 0.0, option = "put")
print(rho_call)
print(rho_put)
fd_rho_call = fd_rho(S, K, T, r , sigma, q = 0.0, option = "call", h = 1e-4)
fd_rho_put = fd_rho(S, K, T, r , sigma, q = 0.0, option = "put", h = 1e-4)
print(fd_rho_call)
print(fd_rho_put)

call_black_scholes = bs_price(S, K, T, r, sigma, q = 0.0, option = "call")

PDE = theta_call + 0.5 * sigma**2 * S**2 * gamma_call_and_put + r * S * delta_call - r * call_black_scholes
print(PDE)

S_grid = np.linspace(50, 150, 200)
maturities = [0.1, 0.5, 1.0]
plt.figure(figsize=(10,7))

plt.subplot(2, 2, 1)
for T_i in maturities:
    plt.plot(S_grid, delta(S_grid, K, T_i, r, sigma, q = 0.0, option = "call"), label = "T =" + str(T_i))
plt.title("Delta")
plt.legend()

plt.subplot(2, 2, 2)
for T_i in maturities:
    plt.plot(S_grid, gamma(S_grid, K, T_i, r, sigma, q = 0.0), label = "T =" + str(T_i))
plt.title("Gamma")
plt.legend()

plt.subplot(2, 2, 3)
for T_i in maturities:
    plt.plot(S_grid, vega(S_grid, K, T_i, r, sigma, q = 0.0), label = "T =" + str(T_i))
plt.title("Vega")
plt.legend()

plt.subplot(2, 2, 4)
for T_i in maturities:
    plt.plot(S_grid, theta(S_grid, K, T_i, r, sigma, q = 0.0, option = "call"), label = "T =" + str(T_i))
plt.title("Theta")
plt.legend()

plt.tight_layout()
plt.savefig("greeks.png", dpi = 150)
plt.show()
























