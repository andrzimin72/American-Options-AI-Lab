"""
american_option_ai_lab/__init__.py
======================================================================
American Options AI Lab - Master Package
======================================================================

A comprehensive quantitative research platform for American Option pricing
using MDPs, Deep RL, Transformers, Generative AI, and Multi-Agent systems.

Author: Sara
Version: 4.0.0
License: MIT

Quick Start:
    # Classical pricing
    from traditional_mdp import american_option_mdp, binomial_american
    
    # Deep RL with frictions
    from deep_rl_standard import AmericanOptionEnv
    
    # Transformer for path-dependent options
    from deep_rl_transformer import LookbackOptionEnv, TransformerExtractor
    
    # Regime-switching POMDP
    from deep_rl_pomdp import RegimeSwitchingEnv
    
    # Generative AI for synthetic data
    from generative_ai import MarketDiffusionModel, DiffusionOptionEnv
    
    # Multi-agent market making
    from marl_market_making import AdversarialMarketMakingEnv
    
    # Live market data
    from live_pipeline import live_engine

Repository: https://github.com/yourusername/american_option_ai_lab
======================================================================
"""

__version__ = "4.0.0"
__author__ = "Sara"
__license__ = "MIT"
__description__ = (
    "A comprehensive quantitative research platform for American Option "
    "pricing using MDPs, Deep RL, Transformers, and Generative AI."
)

# Expose the most commonly used components at the top level
from traditional_mdp import (
    american_option_mdp,
    american_option_mdp_stoch_vol,
    binomial_american,
    trinomial_american,
    lsm_american,
    compute_greeks_mdp,
    calibrate_implied_volatility,
)

__all__ = [
    # Core pricers
    "american_option_mdp",
    "american_option_mdp_stoch_vol",
    # Benchmarks
    "binomial_american",
    "trinomial_american",
    "lsm_american",
    # Analytics
    "compute_greeks_mdp",
    "calibrate_implied_volatility",
]