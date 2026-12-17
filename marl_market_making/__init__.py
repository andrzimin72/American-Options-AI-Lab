"""
marl_market_making/__init__.py
======================================================================
Pillar 6: Multi-Agent Reinforcement Learning for Market Making (Avenue B)

This package implements an adversarial market making environment where
a Market Maker learns to defend against toxic flow from an Informed Trader.

Key Features:
- PettingZoo ParallelEnv for simultaneous multi-agent action
- Zero-sum game: Market Maker vs Informed Trader
- Hidden signal → price jumps (adverse selection)
- Inventory risk management via quadratic penalty
- Self-play training with Independent PPO (IPPO)

Example:
    from marl_market_making import AdversarialMarketMakingEnv
    
    env = AdversarialMarketMakingEnv(
        T_steps=100,
        tick_size=0.05,
        max_inventory=10
    )
    obs, info = env.reset()
    actions = {
        "market_maker": 2,      # Quote offset
        "informed_trader": 1    # Attack buy
    }
    obs, rewards, terms, truncs, infos = env.step(actions)
======================================================================
"""

__version__ = "4.0.0"
__author__ = "Andre Zimin"

try:
    from .adversarial_mm_env import AdversarialMarketMakingEnv
except ImportError as e:
    AdversarialMarketMakingEnv = None
    import warnings
    warnings.warn(f"Could not import AdversarialMarketMakingEnv: {e}. Install pettingzoo.")

__all__ = [
    "AdversarialMarketMakingEnv",
]
