"""
american_option_ai_lab/__init__.py
======================================================================
American Options AI Lab - Master Package
======================================================================

A comprehensive quantitative research platform for American Option pricing
using MDPs, Deep RL, Transformers, Generative AI, and Multi-Agent systems.

Author: Anrde Zimin
Version: 5.2.0
License: Apache-2.0
Repository: https://github.com/andrzimin72/American-Options-AI-Lab/tree/main

Quick Start:
    # Classical pricing
    from american_option_ai_lab import american_option_mdp, binomial_american
    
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

======================================================================
"""

__version__ = "5.2.0"
__author__ = "Andre Zimin"
__license__ = "Apache-2.0"
__description__ = (
    "A comprehensive quantitative research platform for American Option "
    "pricing using MDPs, Deep RL, Transformers, and Generative AI."
)
__email__ = "andrezimin@example.com"
__url__ = "https://github.com/andrzimin72/American-Options-AI-Lab/tree/main"

# ==============================================================================
# Lazy Imports with Graceful Degradation
# ==============================================================================

# --- Pillar 1: Traditional MDP (Always available) ---
try:
    from traditional_mdp import (
        american_option_mdp,
        american_option_mdp_stoch_vol,
        binomial_american,
        trinomial_american,
        lsm_american,
        compute_greeks_mdp,
        calibrate_implied_volatility,
        plot_exercise_boundary,
        plot_value_function,
        plot_policy_map,
        save_results_to_csv,
    )
    _TRADITIONAL_MDP_AVAILABLE = True
except ImportError as e:
    _TRADITIONAL_MDP_AVAILABLE = False
    import warnings
    warnings.warn(f"Traditional MDP module not available: {e}")

# --- Pillar 2: Deep RL Standard (Requires gymnasium, stable-baselines3) ---
try:
    from deep_rl_standard import AmericanOptionEnv
    _DEEP_RL_STANDARD_AVAILABLE = True
except ImportError as e:
    AmericanOptionEnv = None
    _DEEP_RL_STANDARD_AVAILABLE = False
    import warnings
    warnings.warn(f"Deep RL Standard module not available: {e}")

# --- Pillar 3: Deep RL Transformer (Requires torch, gymnasium) ---
try:
    from deep_rl_transformer import (
        LookbackOptionEnv,
        TransformerExtractor,
        CustomTransformerBlock,
    )
    _DEEP_RL_TRANSFORMER_AVAILABLE = True
except ImportError as e:
    LookbackOptionEnv = None
    TransformerExtractor = None
    CustomTransformerBlock = None
    _DEEP_RL_TRANSFORMER_AVAILABLE = False
    import warnings
    warnings.warn(f"Deep RL Transformer module not available: {e}")

# --- Pillar 4: Deep RL POMDP (Requires gymnasium) ---
try:
    from deep_rl_pomdp import RegimeSwitchingEnv
    _DEEP_RL_POMDP_AVAILABLE = True
except ImportError as e:
    RegimeSwitchingEnv = None
    _DEEP_RL_POMDP_AVAILABLE = False
    import warnings
    warnings.warn(f"Deep RL POMDP module not available: {e}")

# --- Pillar 5: Generative AI (Requires torch) ---
try:
    from generative_ai import (
        MarketDiffusionModel,
        MarketUNet,
        DiffusionOptionEnv,
    )
    _GENERATIVE_AI_AVAILABLE = True
except ImportError as e:
    MarketDiffusionModel = None
    MarketUNet = None
    DiffusionOptionEnv = None
    _GENERATIVE_AI_AVAILABLE = False
    import warnings
    warnings.warn(f"Generative AI module not available: {e}")

# --- Pillar 6: MARL Market Making (Requires pettingzoo) ---
try:
    from marl_market_making import AdversarialMarketMakingEnv
    _MARL_MARKET_MAKING_AVAILABLE = True
except ImportError as e:
    AdversarialMarketMakingEnv = None
    _MARL_MARKET_MAKING_AVAILABLE = False
    import warnings
    warnings.warn(f"MARL Market Making module not available: {e}")

# --- Pillar 7: Live Pipeline (Requires yfinance) ---
try:
    from live_pipeline import LiveMarketEngine, live_engine
    _LIVE_PIPELINE_AVAILABLE = True
except ImportError as e:
    LiveMarketEngine = None
    live_engine = None
    _LIVE_PIPELINE_AVAILABLE = False
    import warnings
    warnings.warn(f"Live Pipeline module not available: {e}")

# ==============================================================================
# Public API
# ==============================================================================
__all__ = [
    # Version info
    "__version__",
    "__author__",
    "__license__",
    "__description__",
    
    # Pillar 1: Traditional MDP
    "american_option_mdp",
    "american_option_mdp_stoch_vol",
    "binomial_american",
    "trinomial_american",
    "lsm_american",
    "compute_greeks_mdp",
    "calibrate_implied_volatility",
    "plot_exercise_boundary",
    "plot_value_function",
    "plot_policy_map",
    "save_results_to_csv",
    
    # Pillar 2: Deep RL Standard
    "AmericanOptionEnv",
    
    # Pillar 3: Deep RL Transformer
    "LookbackOptionEnv",
    "TransformerExtractor",
    "CustomTransformerBlock",
    
    # Pillar 4: Deep RL POMDP
    "RegimeSwitchingEnv",
    
    # Pillar 5: Generative AI
    "MarketDiffusionModel",
    "MarketUNet",
    "DiffusionOptionEnv",
    
    # Pillar 6: MARL Market Making
    "AdversarialMarketMakingEnv",
    
    # Pillar 7: Live Pipeline
    "LiveMarketEngine",
    "live_engine",
]

# ==============================================================================
# Utility Functions
# ==============================================================================
def get_version() -> str:
    """Returns the package version."""
    return __version__

def get_available_modules() -> dict:
    """Returns a dictionary of available modules and their status."""
    return {
        "traditional_mdp": _TRADITIONAL_MDP_AVAILABLE,
        "deep_rl_standard": _DEEP_RL_STANDARD_AVAILABLE,
        "deep_rl_transformer": _DEEP_RL_TRANSFORMER_AVAILABLE,
        "deep_rl_pomdp": _DEEP_RL_POMDP_AVAILABLE,
        "generative_ai": _GENERATIVE_AI_AVAILABLE,
        "marl_market_making": _MARL_MARKET_MAKING_AVAILABLE,
        "live_pipeline": _LIVE_PIPELINE_AVAILABLE,
    }

def print_status():
    """Prints the status of all modules."""
    print(f"\n{'='*60}")
    print(f"American Options AI Lab v{__version__}")
    print(f"{'='*60}")
    
    modules = get_available_modules()
    for module, available in modules.items():
        status = "✅ Available" if available else "❌ Not Available"
        print(f"  {module:<25} {status}")
    
    print(f"{'='*60}\n")
