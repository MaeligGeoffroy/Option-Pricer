from pricer.gbm import simulate_gbm
import matplotlib.pyplot as plt
import numpy as np

S0=100
mu=0.08
sigma=0.2
T=1
n_steps=252
n_paths=5

paths = simulate_gbm(S0, mu, sigma, T,
                     n_steps, n_paths, seed=42)

print(paths.shape)
print(paths[:, 0])
print(paths[:, -1])

t = np.linspace(0, T, n_steps + 1)

plt.plot(t, paths.T)
plt.title("5 simulated GBM paths (S0 = 100, mu = 8%, sigma = 20%, T = 1 year)")
plt.xlabel("Time (years)")
plt.ylabel("Stock price")
plt.show()