"""
deep_rl_standard/__init__.py
======================================================================
Pillar 2: Deep RL & Market Frictions (Avenue 1 - Deep Hedging)

This package contains the friction-aware Reinforcement Learning 
environment for pricing standard American options.

Key Features:
- Custom Gymnasium environment supporting GBM and Heston dynamics
- Real-world market frictions (transaction costs, slippage, fixed fees)
- Financial discount factor alignment (γ = exp(-r·dt))
- Parallel vectorized training compatibility with Stable-Baselines3

Example:
    from deep_rl_standard import AmericanOptionEnv
    
    env = AmericanOptionEnv(
        S0=100, K=100, T=1.0, r=0.05, q=0.02, N_steps=50,
        vol_model="heston",
        transaction_cost_pct=0.001,  # 10 bps
        slippage_pct=0.0005,         # 5 bps
        fixed_fee=0.50               # $0.50 per exercise
    )
    obs, info = env.reset()
======================================================================
"""

__version__ = "4.0.0"
__author__ = "Andre Zimin"

# Lazy import to avoid crashing if gymnasium is not installed
try:
    from .option_env import AmericanOptionEnv
    _HAS_ENV = True
except ImportError as e:
    _HAS_ENV = False
    AmericanOptionEnv = None
    import warnings
    warnings.warn(
        f"Could not import AmericanOptionEnv: {e}. "
        "Install gymnasium with: pip install gymnasium"
    )

__all__ = [
    "AmericanOptionEnv",
]
