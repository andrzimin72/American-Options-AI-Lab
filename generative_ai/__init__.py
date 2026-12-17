"""
generative_ai/__init__.py
======================================================================
Pillar 5: Synthetic Market Data via Diffusion Models (Avenue A)

This package solves the "sim-to-real gap" in RL by training a 
Time-Series Diffusion Model on real historical market data.

Key Features:
- 1D Denoising Diffusion Probabilistic Model (DDPM) with UNet
- Trained on real historical returns (BTC-USD, SPY, etc.)
- Captures fat tails and volatility clustering empirically
- Critical measure correction: Physical (P) → Risk-Neutral (Q)

Example:
    from generative_ai import MarketDiffusionModel, DiffusionOptionEnv
    
    # Generate realistic market trajectories
    model = MarketDiffusionModel(seq_len=20)
    model.load_state_dict(torch.load("market_diffusion_model.pth"))
    trajectories = model.sample(n_samples=100)
    
    # Use in RL environment
    env = DiffusionOptionEnv(S0=100, K=100, T=1.0, model_path="...")
======================================================================
"""

__version__ = "4.0.0"
__author__ = "Andre Zimin"

_HAS_TORCH = False

try:
    from .market_diffusion import (
        MarketDiffusionModel,
        MarketUNet,
        ConvBlock,
        TimeEmbedding,
    )
    _HAS_TORCH = True
except ImportError as e:
    MarketDiffusionModel = None
    MarketUNet = None
    ConvBlock = None
    TimeEmbedding = None
    import warnings
    warnings.warn(f"Could not import diffusion model: {e}. Install PyTorch.")

try:
    from .diffusion_env import DiffusionOptionEnv
except ImportError as e:
    DiffusionOptionEnv = None
    import warnings
    warnings.warn(f"Could not import DiffusionOptionEnv: {e}")

__all__ = [
    "MarketDiffusionModel",
    "MarketUNet",
    "ConvBlock",
    "TimeEmbedding",
    "DiffusionOptionEnv",
]
