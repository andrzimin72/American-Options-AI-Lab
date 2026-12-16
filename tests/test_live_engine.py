"""
tests/test_live_engine.py
======================================================================
Tests for the Live Market Engine (background thread worker).
======================================================================
"""
import pytest
import time
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


# ======================================================================
# Test 1: Singleton Pattern
# ======================================================================
def test_live_engine_singleton():
    """Tests that LiveMarketEngine is a true singleton."""
    from live_pipeline.live_engine import LiveMarketEngine
    
    engine1 = LiveMarketEngine()
    engine2 = LiveMarketEngine()
    
    assert engine1 is engine2, "LiveMarketEngine should be a singleton"


# ======================================================================
# Test 2: State Dictionary Structure
# ======================================================================
def test_state_dictionary_structure():
    """Tests that state dict has all required keys."""
    from live_pipeline.live_engine import live_engine
    
    state = live_engine.get_state()
    
    required_keys = ["ticker", "last_price", "realized_vol", "last_update", "status"]
    for key in required_keys:
        assert key in state, f"Missing state key: {key}"


# ======================================================================
# Test 3: Thread Safety
# ======================================================================
def test_thread_safe_state_access():
    """Tests that get_state() returns a copy, not a reference."""
    from live_pipeline.live_engine import live_engine
    
    state1 = live_engine.get_state()
    state2 = live_engine.get_state()
    
    # Modifying state1 should not affect state2
    state1["last_price"] = 999999.0
    assert state2["last_price"] != 999999.0, "get_state() should return a copy"


# ======================================================================
# Test 4: Background Thread is Running
# ======================================================================
def test_background_thread_alive():
    """Tests that the background daemon thread is running."""
    from live_pipeline.live_engine import live_engine
    
    assert live_engine._thread.is_alive(), "Background thread should be alive"
    assert live_engine._thread.daemon, "Thread should be a daemon"


# ======================================================================
# Test 5: Data Fetching (Integration Test)
# ======================================================================
@pytest.mark.integration
def test_data_fetching_updates_state():
    """
    Integration test: waits for the background thread to fetch data.
    Marked as integration because it requires network access.
    """
    from live_pipeline.live_engine import live_engine
    
    # Wait up to 10 seconds for data to be fetched
    for _ in range(20):
        state = live_engine.get_state()
        if state["last_price"] > 0:
            break
        time.sleep(0.5)
    
    state = live_engine.get_state()
    assert state["last_price"] > 0, "Should have fetched a positive price"
    assert state["realized_vol"] >= 0, "Volatility should be non-negative"