"""
live_pipeline/__init__.py
======================================================================
Pillar 7: Live Market Data Pipeline & Dynamic Calibration (Avenue C)

This package provides a thread-safe background engine that continuously
fetches live market data and calibrates volatility parameters.

Key Features:
- Thread-safe Singleton pattern (only ONE background daemon runs)
- Fetches 5-minute candles via yfinance
- Calculates annualized realized volatility
- Non-blocking: runs in background daemon thread
- Used by FastAPI backend for real-time dashboard updates

Example:
    from live_pipeline import live_engine
    
    # Get current market state (thread-safe)
    state = live_engine.get_state()
    print(f"Price: ${state['last_price']:.2f}")
    print(f"Vol: {state['realized_vol']*100:.2f}%")
    print(f"Status: {state['status']}")
======================================================================
"""

__version__ = "4.0.0"
__author__ = "Andre Zimin"

try:
    from .live_engine import LiveMarketEngine, live_engine
except ImportError as e:
    LiveMarketEngine = None
    live_engine = None
    import warnings
    warnings.warn(f"Could not import live engine: {e}. Install yfinance.")

__all__ = [
    "LiveMarketEngine",
    "live_engine",
]
