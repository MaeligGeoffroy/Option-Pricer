import numpy as np
from pricer.monte_carlo import monte_carlo_european
from pricer.black_scholes import bs_price

S0 = K = 100
T = 1
r = 0.05
sigma = 0.2
N = 100_000

bs_call = bs_price(S0, K, T, r, sigma, q = 0.0, option = "call")
mc_call, se_call = monte_carlo_european(S0, K, T, r, sigma, n_paths = N, option = "call", seed = 42)

print("Black-Scholes call:", bs_call)
print("Monte-Carlo European call:", mc_call, "Standard error call:", se_call)

gap_call = abs(mc_call - bs_call)
gap_in_SE_call = gap_call / se_call
print("Gap (euros):", gap_call)
print("Gap (in SE units):", gap_in_SE_call)
print("Gap below 3 SE:", gap_in_SE_call < 3)

lower = mc_call - 1.96 * se_call
upper = mc_call + 1.96 * se_call
is_in_range = lower <= bs_call <= upper
print("The price is inside the interval:", is_in_range)
print("The price is included in the following 95% interval:", "[",lower,";", upper,"]")



