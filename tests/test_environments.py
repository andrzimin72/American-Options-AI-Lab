"""
tests/test_environments.py
======================================================================
Tests for all custom Gymnasium RL environments.
Ensures environments reset, step, and produce valid rewards correctly.
======================================================================
"""
import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


# ======================================================================
# Test 1: Standard AmericanOptionEnv (Frictionless)
# ======================================================================
def test_standard_env_reset_and_step():
    """Tests basic reset/step functionality."""
    from deep_rl_standard.option_env import AmericanOptionEnv
    
    env = AmericanOptionEnv(S0=100, K=100, T=1.0, r=0.05, q=0.02, N_steps=50)
    
    obs, info = env.reset(seed=42)
    assert obs.shape == (3,), f"Expected obs shape (3,), got {obs.shape}"
    assert obs.dtype == np.float32
    
    # Take a HOLD action
    obs, reward, terminated, truncated, info = env.step(0)
    assert reward == 0.0, "HOLD action should give 0 reward"
    assert not terminated, "Should not terminate on HOLD"
    
    # Take an EXERCISE action
    obs, reward, terminated, truncated, info = env.step(1)
    assert reward >= 0.0, "EXERCISE reward should be non-negative"
    assert terminated, "Should terminate on EXERCISE"


# ======================================================================
# Test 2: Friction-Aware Environment
# ======================================================================
def test_friction_env_applies_costs():
    """Tests that frictions reduce the exercise payoff."""
    from deep_rl_standard.option_env import AmericanOptionEnv
    
    # Frictionless
    env_clean = AmericanOptionEnv(S0=80, K=100, T=1.0, r=0.05, q=0.02, N_steps=50)
    env_clean.reset(seed=42)
    _, reward_clean, _, _, _ = env_clean.step(1)
    
    # With frictions
    env_dirty = AmericanOptionEnv(
        S0=80, K=100, T=1.0, r=0.05, q=0.02, N_steps=50,
        transaction_cost_pct=0.01, slippage_pct=0.005, fixed_fee=1.0
    )
    env_dirty.reset(seed=42)
    _, reward_dirty, _, _, _ = env_dirty.step(1)
    
    assert reward_dirty < reward_clean, (
        f"Friction reward ${reward_dirty:.4f} should be less than "
        f"clean reward ${reward_clean:.4f}"
    )


# ======================================================================
# Test 3: Heston Stochastic Volatility Environment
# ======================================================================
def test_heston_env_produces_valid_paths():
    """Tests that Heston env produces realistic price paths."""
    from deep_rl_standard.option_env import AmericanOptionEnv
    
    env = AmericanOptionEnv(
        S0=100, K=100, T=1.0, r=0.05, q=0.02, N_steps=50,
        vol_model="heston", v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.5
    )
    
    obs, _ = env.reset(seed=42)
    
    prices = [env.S]
    for _ in range(50):
        obs, _, terminated, _, _ = env.step(0)
        prices.append(env.S)
        if terminated:
            break
    
    prices = np.array(prices)
    
    # Prices should be positive
    assert np.all(prices > 0), "Heston prices should remain positive"
    
    # Prices should have some variance (not stuck)
    assert np.std(prices) > 0.01, "Heston prices should vary"


# ======================================================================
# Test 4: Lookback Option Environment
# ======================================================================
def test_lookback_env_sequence_output():
    """Tests that Lookback env outputs 2D sequences."""
    from deep_rl_transformer.lookback_env import LookbackOptionEnv
    
    env = LookbackOptionEnv(S0=100, T=1.0, N_steps=50, window_size=10)
    
    obs, _ = env.reset(seed=42)
    assert obs.shape == (10, 3), f"Expected shape (10, 3), got {obs.shape}"
    
    obs, _, _, _, _ = env.step(0)
    assert obs.shape == (10, 3), "Shape should remain (10, 3) after step"


# ======================================================================
# Test 5: Lookback Payoff Calculation
# ======================================================================
def test_lookback_payoff_uses_historical_max():
    """Tests that Lookback payoff correctly uses historical max."""
    from deep_rl_transformer.lookback_env import LookbackOptionEnv
    
    env = LookbackOptionEnv(S0=100, T=1.0, N_steps=50, window_size=10)
    env.reset(seed=42)
    
    # Run several steps to build history
    for _ in range(10):
        env.step(0)
    
    # Exercise
    _, reward, terminated, _, _ = env.step(1)
    assert terminated
    assert reward >= 0
    assert reward == max(env.S_max - env.S, 0), "Lookback payoff incorrect"


# ======================================================================
# Test 6: Regime-Switching Environment
# ======================================================================
def test_regime_switching_env_has_hidden_state():
    """Tests that regime env has hidden state not in observation."""
    from deep_rl_pomdp.regime_switching_env import RegimeSwitchingEnv
    
    env = RegimeSwitchingEnv(
        S0=100, K=100, T=1.0, N_steps=50, window_size=10,
        regimes_vol=[0.15, 0.40]
    )
    
    obs, info = env.reset(seed=42)
    assert obs.shape == (10, 2), f"Expected shape (10, 2), got {obs.shape}"
    assert "regime" in info, "Info should contain hidden regime"
    assert info["regime"] in [0, 1], "Regime should be 0 or 1"


# ======================================================================
# Test 7: Environment Determinism with Seed
# ======================================================================
def test_env_deterministic_with_seed():
    """Tests that environments are reproducible with same seed."""
    from deep_rl_standard.option_env import AmericanOptionEnv
    
    env1 = AmericanOptionEnv(S0=100, K=100, T=1.0, N_steps=50)
    env2 = AmericanOptionEnv(S0=100, K=100, T=1.0, N_steps=50)
    
    obs1, _ = env1.reset(seed=123)
    obs2, _ = env2.reset(seed=123)
    assert np.allclose(obs1, obs2), "Same seed should produce same reset"
    
    # Step both envs identically
    for _ in range(10):
        obs1, r1, t1, _, _ = env1.step(0)
        obs2, r2, t2, _, _ = env2.step(0)
        assert np.allclose(obs1, obs2), "Same seed should produce same steps"
        assert r1 == r2
        assert t1 == t2


# ======================================================================
# Test 8: Maturity Termination
# ======================================================================
def test_env_terminates_at_maturity():
    """Tests that env forces exercise at maturity."""
    from deep_rl_standard.option_env import AmericanOptionEnv
    
    env = AmericanOptionEnv(S0=100, K=100, T=1.0, N_steps=10)
    env.reset(seed=42)
    
    # Take all HOLD actions until maturity
    terminated = False
    for _ in range(20):  # More than N_steps to ensure termination
        _, _, terminated, _, _ = env.step(0)
        if terminated:
            break
    
    assert terminated, "Environment should terminate at maturity"