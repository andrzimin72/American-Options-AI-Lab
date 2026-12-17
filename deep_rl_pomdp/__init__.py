"""
deep_rl_pomdp/__init__.py
======================================================================
Pillar 4: Regime-Switching with Hidden Markov Models (Avenue 5)

This package implements a Partially Observable Markov Decision Process
(POMDP) where the market secretly switches between volatility regimes.

Key Features:
- Hidden Markov Model (HMM) with configurable transition matrix
- Agent receives sequences of log-returns (NO direct volatility observation)
- Uses Transformer from Pillar 3 to infer hidden regime from history
- Demonstrates volatility clustering awareness

Example:
    from deep_rl_pomdp import RegimeSwitchingEnv
    
    env = RegimeSwitchingEnv(
        S0=100, K=100, T=1.0, N_steps=50, window_size=10,
        regimes_vol=[0.15, 0.40],              # Low vs High vol regimes
        transition_matrix=[[0.95, 0.05],       # Regime persistence
                           [0.10, 0.90]]
    )
    obs, info = env.reset()
    print(f"Hidden regime: {info['regime']}")  # Agent cannot see this!
======================================================================
"""

__version__ = "4.0.0"
__author__ = "Andre Zimin"

try:
    from .regime_switching_env import RegimeSwitchingEnv
except ImportError as e:
    RegimeSwitchingEnv = None
    import warnings
    warnings.warn(f"Could not import RegimeSwitchingEnv: {e}")

__all__ = [
    "RegimeSwitchingEnv",
]
