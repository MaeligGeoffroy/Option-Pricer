from pricer.gbm import simulate_gbm

paths = simulate_gbm(S0=100, mu=0.08, sigma=0.2, T=1,
                     n_steps=252, n_paths=5, seed=42)

print(paths.shape)
print(paths[:, 0])
print(paths[:, -1])
