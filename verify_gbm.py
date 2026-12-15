import numpy as np 
from scipy.stats import norm 
from pricer.gbm import simulate_gbm

S0 = 100
mu = 0.08
sigma = 0.2
T = 1
n_paths = 100000

paths = simulate_gbm(S0, mu, sigma, T, n_steps = 1, n_paths = n_paths, seed = 0)
ST = paths[:, -1]

mean_th = S0 * np.exp(mu * T)
median_th = S0 * np.exp((mu - sigma**2/2)*T)
var_th = S0**2 * np.exp(2*mu*T) * (np.exp(sigma**2 * T) - 1)
prob_th = norm.cdf(sigma*np.sqrt(T)/2)

mean_mc = np.mean(ST)
median_mc = np.median(ST)
var_mc = np.var(ST)
prob_mc = np.mean(ST < mean_th)


print("Mean     MC:", mean_mc,   " theory:", mean_th)
print("Median   MC:", median_mc, " theory:", median_th)
print("Variance MC:", var_mc,    " theory:", var_th)
print("P(ST<E)  MC:", prob_mc,   " theory:", prob_th)
