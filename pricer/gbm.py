import numpy as np

def simulate_gbm(S0, mu, sigma, T, n_steps, n_paths, seed = None):
    dt = T / n_steps
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_paths, n_steps)) 
    log_increments = (mu - (sigma**2)/2) * dt + sigma * np.sqrt(dt) * Z
    log_paths = np.cumsum(log_increments, axis=1)
    zeros_col = np.zeros((n_paths,1))
    log_paths = np.hstack([zeros_col, log_paths])
    paths = S0 * np.exp(log_paths)
    return paths
    