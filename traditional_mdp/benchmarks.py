"""
traditional_mdp/benchmarks.py
======================================================================
Ground-truth benchmark methods for American Option pricing.
Includes Binomial Tree, Trinomial Tree, and Longstaff-Schwartz (LSM) 
Monte Carlo. Used to validate the MDP and Deep RL pricers.

Modernizations applied:
- Fixed critical syntax bugs in the Trinomial tree probabilities.
- Vectorized the Trinomial inner-loop for massive speedups.
- Corrected the discounting logic in the LSM Monte Carlo regression.
- Added reproducible random seeds for Monte Carlo simulations.
======================================================================
"""
import numpy as np
from typing import Literal

# ======================================================================
# 1. Binomial Tree (Exact Ground Truth for Constant Volatility)
# ======================================================================
def binomial_american(
    S0: float, K: float, T: float, r: float, q: float, 
    sigma: float, N: int, option_type: Literal['put', 'call'] = 'put'
) -> float:
    """
    Prices an American option using a standard Binomial Tree (Cox-Ross-Rubinstein).
    This serves as the exact mathematical ground truth for constant volatility.
    """
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    disc = np.exp(-r * dt)
    p = (np.exp((r - q) * dt) - d) / (u - d)
    
    # Terminal payoffs
    ST = S0 * d**np.arange(N, -1, -1) * u**np.arange(0, N+1)
    V = np.maximum(ST - K, 0) if option_type == 'call' else np.maximum(K - ST, 0)
    
    # Backward induction
    for i in range(N-1, -1, -1):
        V = disc * (p * V[1:i+2] + (1-p) * V[0:i+1])
        S = S0 * d**np.arange(i, -1, -1) * u**np.arange(0, i+1)
        intrinsic = np.maximum(S - K, 0) if option_type == 'call' else np.maximum(K - S, 0)
        V = np.maximum(V, intrinsic)
        
    return float(V[0])


# ======================================================================
# 2. Trinomial Tree (Faster Convergence)
# ======================================================================
def trinomial_american(
    S0: float, K: float, T: float, r: float, q: float, 
    sigma: float, N: int, option_type: Literal['put', 'call'] = 'put'
) -> float:
    """
    Prices an American option using a Trinomial Tree.
    Offers faster convergence than the Binomial tree for the same number of steps.
    """
    dt = T / N
    dx = sigma * np.sqrt(3 * dt)
    disc = np.exp(-r * dt)
    mu = r - q
    
    # FIX 1: Corrected syntax (sigma**2 and dx**2 instead of undefined variables)
    p_u = ((sigma**2 * dt + (mu * dt)**2) / (2 * dx**2)) + (mu * dt) / (2 * dx)
    p_d = ((sigma**2 * dt + (mu * dt)**2) / (2 * dx**2)) - (mu * dt) / (2 * dx)
    p_m = 1.0 - p_u - p_d
    
    # Terminal payoffs
    j_vals = np.arange(-N, N + 1)
    ST = S0 * np.exp(j_vals * dx)
    V = np.maximum(ST - K, 0) if option_type == 'call' else np.maximum(K - ST, 0)
    
    # Backward induction
    for n in range(N - 1, -1, -1):
        # FIX 2: Vectorized inner loop (Replaces slow Python for-loop with NumPy slicing)
        V_new = disc * (p_u * V[2:2*n+3] + p_m * V[1:2*n+2] + p_d * V[0:2*n+1])
        
        # Current stock prices at step n
        S = S0 * np.exp((np.arange(2*n + 1) - n) * dx)
        intrinsic = np.maximum(S - K, 0) if option_type == 'call' else np.maximum(K - S, 0)
        
        # Early exercise check
        V = np.maximum(V_new, intrinsic)
        
    return float(V[0])


# ======================================================================
# 3. Longstaff-Schwartz (LSM) Monte Carlo
# ======================================================================
def lsm_american(
    S0: float, K: float, T: float, r: float, q: float, 
    sigma: float, N_steps: int = 50, N_paths: int = 20000, 
    option_type: Literal['put', 'call'] = 'put', seed: int = 42
) -> float:
    """
    Prices an American option using the Longstaff-Schwartz (LSM) Monte Carlo method.
    Uses polynomial regression to estimate the continuation value for early exercise.
    """
    np.random.seed(seed) # Ensures reproducible Monte Carlo results
    
    dt = T / N_steps
    disc = np.exp(-r * dt)
    
    # Simulate Geometric Brownian Motion paths
    Z = np.random.randn(N_paths, N_steps)
    S = np.zeros((N_paths, N_steps + 1))
    S[:, 0] = S0
    
    drift = (r - q - 0.5 * sigma**2) * dt
    vol = sigma * np.sqrt(dt)
    for t in range(1, N_steps + 1):
        S[:, t] = S[:, t-1] * np.exp(drift + vol * Z[:, t-1])
        
    # Terminal payoff
    payoff = np.maximum(S[:, -1] - K, 0) if option_type == 'call' else np.maximum(K - S[:, -1], 0)
    
    # Backward induction for early exercise
    for t in range(N_steps - 1, 0, -1):
        in_money = (S[:, t] > K) if option_type == 'call' else (S[:, t] < K)
        
        if not np.any(in_money):
            payoff *= disc
            continue
            
        X = S[in_money, t]
        
        # FIX 3: Corrected discounting logic. 
        # We only discount by 1 step (from t+1 to t), not (N_steps - t).
        Y = payoff[in_money] * disc 
        
        # Polynomial regression for continuation value
        reg = np.polyfit(X, Y, deg=2)
        cont_val = np.polyval(reg, X)
        
        exercise = (X - K) if option_type == 'call' else (K - X)
        
        # Update payoff based on optimal exercise decision
        payoff[in_money] = np.where(exercise > cont_val, exercise, payoff[in_money])
        payoff[~in_money] *= disc
        
    return float(np.mean(payoff) * disc)