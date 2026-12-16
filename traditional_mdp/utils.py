import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import root_scalar, minimize_scalar
from typing import Dict, Literal
from .pricers import american_option_mdp

# ----------------------------------------------------------------------
# 1. Robust Greeks Calculation (Bump & Reprice Method)
# ----------------------------------------------------------------------
def compute_greeks_mdp(
    S0: float, K: float, T: float, r: float, q: float, sigma: float, 
    N_steps: int, option_type: Literal["put", "call"] = "put", h: float = 0.01
) -> Dict[str, float]:
    """
    Computes Delta, Gamma, and Theta using the 'Bump & Reprice' method.
    This is the industry standard for American options because it avoids 
    the 'kink' inaccuracies of finite differences on a fixed grid.
    """
    # Base price
    base_res = american_option_mdp(S0, K, T, r, q, sigma, N_steps, option_type)
    price = base_res["price"]
    V = base_res["V"]
    dt = base_res["dt"]
    
    # Find S0 index for Theta calculation
    grid = base_res["grid"]
    s0_idx = np.argmin(np.abs(grid - S0))
    
    # Bump & Reprice for Delta and Gamma
    S_up = S0 * (1 + h)
    S_down = S0 * (1 - h)
    
    up_res = american_option_mdp(S_up, K, T, r, q, sigma, N_steps, option_type)
    down_res = american_option_mdp(S_down, K, T, r, q, sigma, N_steps, option_type)
    
    price_up = up_res["price"]
    price_down = down_res["price"]
    
    delta = (price_up - price_down) / (2 * S0 * h)
    gamma = (price_up - 2 * price + price_down) / ((S0 * h) ** 2)
    
    # Theta (using the MDP time dimension)
    # V[:, 0] is t=0, V[:, 1] is t=dt. Theta = -dV/dt
    if V.shape[1] > 1:
        theta = -(V[s0_idx, 1] - V[s0_idx, 0]) / dt
    else:
        theta = 0.0
        
    return {
        "delta": float(delta), 
        "gamma": float(gamma), 
        "theta": float(theta), 
        "price": float(price)
    }

# ----------------------------------------------------------------------
# 2. Bulletproof Implied Volatility Calibration
# ----------------------------------------------------------------------
def calibrate_implied_volatility(
    market_price: float, S0: float, K: float, T: float, r: float, q: float,
    N_steps: int, option_type: Literal["put", "call"] = "put",
    sigma_guess: float = 0.2, tol: float = 1e-4
) -> float:
    """
    Calibrates implied volatility. Uses Brent's method with a bounded 
    minimization fallback to prevent crashes on edge-case market prices.
    """
    def error_fn(sigma):
        try:
            res = american_option_mdp(S0, K, T, r, q, sigma, N_steps, option_type)
            return res["price"] - market_price
        except Exception:
            return 1e6  # Penalize invalid sigma
            
    # Attempt 1: Fast Brent's method
    try:
        sol = root_scalar(error_fn, bracket=[0.01, 2.0], method="brentq", xtol=tol)
        if sol.converged:
            return float(sol.root)
    except ValueError:
        # Fallback: Bracket didn't have opposite signs (common near intrinsic value)
        pass
        
    # Attempt 2: Bounded minimization (Never crashes, finds the closest possible vol)
    res = minimize_scalar(lambda s: abs(error_fn(s)), bounds=(0.01, 2.0), method='bounded')
    return float(res.x)

# ----------------------------------------------------------------------
# 3. Visualization Utilities
# ----------------------------------------------------------------------
def plot_exercise_boundary(mdp_result: Dict, save_path: str = None):
    if "grid" not in mdp_result:
        print("Only 1D MDP supports boundary plot.")
        return
        
    grid = mdp_result["grid"]
    policy = mdp_result["policy"]
    T = mdp_result["T"]
    dt = mdp_result["dt"]
    opt_type = mdp_result["type"]
    
    boundary, times = [], []
    for t in range(policy.shape[1]):
        exercised = policy[:, t] == 1
        if np.any(exercised):
            idx = np.where(exercised)[0][-1] if opt_type == "put" else np.where(exercised)[0][0]
            boundary.append(grid[idx])
            times.append(T - t * dt)
            
    plt.figure(figsize=(8, 5))
    plt.plot(times, boundary, "o-", color="red", label="Exercise Boundary")
    plt.xlabel("Time to Maturity")
    plt.ylabel("Stock Price")
    plt.title(f"Early Exercise Boundary ({opt_type.capitalize()} Option)")
    plt.grid(True)
    plt.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_value_function(mdp_result: Dict, save_path: str = None):
    V = mdp_result["V"]
    grid = mdp_result["grid"]
    T = mdp_result["T"]
    
    time_axis = np.linspace(0, T, V.shape[1])
    S_mesh, T_mesh = np.meshgrid(time_axis, grid)
    
    plt.figure(figsize=(9, 6))
    contour = plt.contourf(T_mesh, S_mesh, V, levels=30, cmap="viridis")
    plt.colorbar(contour, label="Option Value")
    plt.xlabel("Time")
    plt.ylabel("Stock Price")
    plt.title("Value Function $V(S, t)$")
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_policy_map(mdp_result: Dict, save_path: str = None):
    policy = mdp_result["policy"]
    grid = mdp_result["grid"]
    T = mdp_result["T"]
    
    time_axis = np.linspace(0, T, policy.shape[1])
    S_mesh, T_mesh = np.meshgrid(time_axis, grid)
    
    plt.figure(figsize=(9, 6))
    mesh = plt.pcolormesh(T_mesh, S_mesh, policy, shading="auto", cmap="RdYlBu_r")
    plt.colorbar(mesh, label="Action (1=Exercise, 0=Continue)")
    plt.xlabel("Time")
    plt.ylabel("Stock Price")
    plt.title("Optimal Policy Map")
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

# ----------------------------------------------------------------------
# 4. I/O Utilities
# ----------------------------------------------------------------------
def save_results_to_csv(results: dict, filename: str = None):
    if filename is None:
        from datetime import datetime
        filename = f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
    pd.DataFrame([results]).to_csv(filename, index=False)
    print(f"✅ Results saved to {filename}")