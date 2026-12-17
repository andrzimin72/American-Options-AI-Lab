"""
deep_rl_transformer/__init__.py
======================================================================
Pillar 3: NLP Bridge & Path-Dependency (Avenue 3)

This package leverages Transformer architecture (from NLP/LLMs) to solve
path-dependent options like Lookback and Asian options.

Key Features:
- Sequence-based Gymnasium environment (windowed market history)
- Custom PyTorch Transformer with positional encoding
- Self-attention mechanism that autonomously discovers "running maximum"
- Explainable AI (XAI) via attention weight visualization

Example:
    from deep_rl_transformer import LookbackOptionEnv, TransformerExtractor
    
    env = LookbackOptionEnv(S0=100, T=1.0, N_steps=50, window_size=10)
    obs, info = env.reset()  # obs shape: (10, 3) - sequence of tokens
    
    # Use TransformerExtractor as SB3 feature extractor
    model = PPO("MlpPolicy", env, policy_kwargs=dict(
        features_extractor_class=TransformerExtractor,
        features_extractor_kwargs=dict(features_dim=64)
    ))
======================================================================
"""

__version__ = "4.0.0"
__author__ = "Andre Zimin"

# Lazy imports with graceful degradation
_HAS_TORCH = False
_HAS_ENV = False
_HAS_EXTRACTOR = False

try:
    from .lookback_env import LookbackOptionEnv
    _HAS_ENV = True
except ImportError as e:
    LookbackOptionEnv = None
    import warnings
    warnings.warn(f"Could not import LookbackOptionEnv: {e}")

try:
    from .transformer_extractor import (
        TransformerExtractor,
        CustomTransformerBlock,
    )
    _HAS_EXTRACTOR = True
    _HAS_TORCH = True
except ImportError as e:
    TransformerExtractor = None
    CustomTransformerBlock = None
    import warnings
    warnings.warn(f"Could not import Transformer components: {e}. Install PyTorch.")

__all__ = [
    "LookbackOptionEnv",
    "TransformerExtractor",
    "CustomTransformerBlock",
]
