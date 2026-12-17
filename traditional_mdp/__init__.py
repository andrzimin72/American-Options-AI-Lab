"""
traditional_mdp/__init__.py
======================================================================
Pillar 1: Classical Quantitative Finance Engine

This package contains the mathematically rigorous foundation of the 
American Options AI Lab:
- 1D MDP solver with constant volatility (reflecting boundaries)
- 2D MDP solver with Heston stochastic volatility (vectorized + cKDTree)
- Ground-truth benchmarks (Binomial, Trinomial, LSM Monte Carlo)
- Analytics utilities (Greeks, IV calibration, visualization)

Example:
    from traditional_mdp import american_option_mdp, binomial_american
    
    result = american_option_mdp(S0=100, K=100, T=1.0, r=0.05, 
                                  q=0.02, sigma=0.2, N_steps=50)
    print(f"Price: ${result['price']:.4f}")
======================================================================
"""

__version__ = "4.0.0"
__author__ = "Andre Zimin"

# --- Core Pricers ---
from .pricers import (
    american_option_mdp,
    american_option_mdp_stoch_vol,
)

# --- Analytics & Utilities ---
from .utils import (
    compute_greeks_mdp,
    calibrate_implied_volatility,
    plot_exercise_boundary,
    plot_value_function,
    plot_policy_map,
    save_results_to_csv,
)

# --- Ground-Truth Benchmarks ---
from .benchmarks import (
    binomial_american,
    trinomial_american,
    lsm_american,
)

__all__ = [
    # Pricers
    "american_option_mdp",
    "american_option_mdp_stoch_vol",
    # Analytics
    "compute_greeks_mdp",
    "calibrate_implied_volatility",
    "plot_exercise_boundary",
    "plot_value_function",
    "plot_policy_map",
    "save_results_to_csv",
    # Benchmarks
    "binomial_american",
    "trinomial_american",
    "lsm_american",
]
