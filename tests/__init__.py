"""
tests/__init__.py
======================================================================
Test suite for the American Options AI Lab.

This package contains pytest-based validation tests organized by pillar:
- test_mdp_pricers.py: Mathematical correctness (MDP vs Binomial ground truth)
- test_environments.py: RL environment functionality
- test_api.py: FastAPI endpoint validation
- test_live_engine.py: Live market data pipeline

Usage:
    pytest tests/ -v
    python tests/run_all_tests.py
======================================================================
"""

__version__ = "4.0.0"
__author__ = "Sara"

# Tests are discovered automatically by pytest - no explicit imports needed.
# This file exists to mark the directory as a Python package.