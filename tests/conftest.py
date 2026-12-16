"""
tests/conftest.py
======================================================================
Shared pytest fixtures for the American Options AI Lab test suite.
Provides standardized market parameters and reusable test objects.
======================================================================
"""
import pytest
import numpy as np

# ======================================================================
# Standard Market Parameters (used across all tests)
# ======================================================================
@pytest.fixture
def standard_params():
    """Standard at-the-money option parameters for testing."""
    return {
        "S0": 100.0,
        "K": 100.0,
        "T": 1.0,
        "r": 0.05,
        "q": 0.02,
        "sigma": 0.20,
        "N_steps": 50,
        "option_type": "put"
    }

@pytest.fixture
def deep_itm_params():
    """Deep in-the-money put option parameters."""
    return {
        "S0": 70.0,
        "K": 100.0,
        "T": 1.0,
        "r": 0.05,
        "q": 0.02,
        "sigma": 0.20,
        "N_steps": 50,
        "option_type": "put"
    }

@pytest.fixture
def deep_otm_params():
    """Deep out-of-the-money put option parameters."""
    return {
        "S0": 130.0,
        "K": 100.0,
        "T": 1.0,
        "r": 0.05,
        "q": 0.02,
        "sigma": 0.20,
        "N_steps": 50,
        "option_type": "put"
    }

@pytest.fixture
def heston_params():
    """Heston stochastic volatility parameters."""
    return {
        "S0": 100.0,
        "K": 100.0,
        "T": 1.0,
        "r": 0.05,
        "q": 0.02,
        "v0": 0.04,
        "kappa": 2.0,
        "theta": 0.04,
        "xi": 0.3,
        "rho": -0.5,
        "N_steps": 50,
        "option_type": "put"
    }

# ======================================================================
# Tolerance Constants
# ======================================================================
@pytest.fixture
def pricing_tolerance():
    """Maximum acceptable pricing error vs. Binomial ground truth."""
    return 0.05  # $0.05 absolute error

@pytest.fixture
def relative_tolerance():
    """Maximum acceptable relative pricing error (percentage)."""
    return 0.02  # 2% relative error