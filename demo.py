#!/usr/bin/env python3
"""
demo.py
======================================================================
AMERICAN OPTIONS AI LAB - MASTER DEMONSTRATION
======================================================================
A single-script tour through all 8 pillars of the quantitative AI lab.

This script demonstrates:
  1. Classical MDP Pricing (1D Constant Vol + 2D Heston)
  2. Benchmark Validation (Binomial, Trinomial, LSM Monte Carlo)
  3. Greeks Computation (Delta, Gamma, Theta)
  4. Implied Volatility Calibration
  5. Deep RL Environment (Friction-Aware)
  6. Transformer Path-Dependency (Lookback Option)
  7. POMDP Regime-Switching (Hidden Markov Model)
  8. Generative AI (Diffusion Model Sampling)

Usage:
    python demo.py
    python demo.py --quick          # Skip slow demos
    python demo.py --output-dir ./demo_outputs

Author: Sara
Version: 4.0.0
======================================================================
"""

import os
import sys
import time
import argparse
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# ======================================================================
# Configuration
# ======================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="American Options AI Lab Demo")
    parser.add_argument("--quick", action="store_true", help="Skip slow demos")
    parser.add_argument("--output-dir", type=str, default="./demo_outputs",
                        help="Directory for generated outputs")
    return parser.parse_args()

def setup_output_dir(output_dir):
    """Create output directory with timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    full_path = os.path.join(output_dir, f"demo_{timestamp}")
    os.makedirs(full_path, exist_ok=True)
    return full_path

def print_header(title, emoji="🏛️"):
    """Print a beautiful section header."""
    print("\n" + "=" * 80)
    print(f"{emoji}  {title}")
    print("=" * 80)

def print_subheader(title):
    """Print a subsection header."""
    print(f"\n{'─' * 40}")
    print(f"  {title}")
    print(f"{'─' * 40}")

def print_metric(name, value, unit=""):
    """Print a formatted metric."""
    print(f"  • {name:<25}: {value}{unit}")

# ======================================================================
# DEMO 1: Classical MDP Pricing
# ======================================================================
def demo_classical_mdp(output_dir):
    print_header("DEMO 1: Classical MDP Pricing", "🧮")
    print("Pricing an American Put option using the 1D MDP solver with reflecting boundaries.")
    
    from traditional_mdp.pricers import american_option_mdp
    
    # Parameters
    params = {
        "S0": 100.0, "K": 100.0, "T": 1.0,
        "r": 0.05, "q": 0.02, "sigma": 0.20,
        "N_steps": 50, "option_type": "put", "N_states": 200
    }
    
    start = time.perf_counter()
    result = american_option_mdp(**params)
    elapsed = (time.perf_counter() - start) * 1000
    
    print_subheader("Results")
    print_metric("Option Price", f"${result['price']:.4f}")
    print_metric("Computation Time", f"{elapsed:.2f}", " ms")
    print_metric("Grid States", f"{len(result['grid'])}")
    print_metric("Time Steps", f"{result['V'].shape[1]}")
    
    # Visualize
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Plot 1: Value Function at t=0
    axes[0].plot(result['grid'], result['V'][:, 0], 'b-', linewidth=2, label='MDP Value')
    intrinsic = np.maximum(params['K'] - result['grid'], 0)
    axes[0].plot(result['grid'], intrinsic, 'r--', linewidth=2, label='Intrinsic')
    axes[0].axvline(x=params['K'], color='gray', linestyle=':', alpha=0.7, label='Strike')
    axes[0].set_xlabel("Stock Price ($)")
    axes[0].set_ylabel("Option Value ($)")
    axes[0].set_title("Value Function V(S, t=0)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Exercise Boundary
    policy = result['policy']
    grid = result['grid']
    T, dt = result['T'], result['dt']
    boundary, times = [], []
    for t in range(policy.shape[1]):
        exercised = policy[:, t] == 1
        if np.any(exercised):
            idx = np.where(exercised)[0][-1]
            boundary.append(grid[idx])
            times.append(T - t * dt)
    
    axes[1].plot(times, boundary, 'o-', color='red', linewidth=2, markersize=5)
    axes[1].axhline(y=params['K'], color='gray', linestyle='--', alpha=0.7)
    axes[1].set_xlabel("Time to Maturity (Years)")
    axes[1].set_ylabel("Stock Price ($)")
    axes[1].set_title("Early Exercise Boundary")
    axes[1].grid(True, alpha=0.3)
    
    # Plot 3: Policy Map
    time_axis = np.linspace(0, T, policy.shape[1])
    S_mesh, T_mesh = np.meshgrid(time_axis, grid)
    im = axes[2].pcolormesh(T_mesh, S_mesh, policy, shading='auto', cmap='RdYlBu_r')
    axes[2].set_xlabel("Time")
    axes[2].set_ylabel("Stock Price ($)")
    axes[2].set_title("Optimal Policy (1=Exercise)")
    plt.colorbar(im, ax=axes[2], label="Action")
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "01_classical_mdp.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  ✅ Saved: 01_classical_mdp.png")
    
    return result

# ======================================================================
# DEMO 2: Benchmark Validation
# ======================================================================
def demo_benchmarks(output_dir):
    print_header("DEMO 2: Benchmark Validation", "🎯")
    print("Validating MDP against Binomial, Trinomial, and LSM Monte Carlo ground truths.")
    
    from traditional_mdp.benchmarks import binomial_american, trinomial_american, lsm_american
    from traditional_mdp.pricers import american_option_mdp
    
    params = {
        "S0": 100.0, "K": 100.0, "T": 1.0,
        "r": 0.05, "q": 0.02, "sigma": 0.20,
        "N_steps": 100, "option_type": "put"
    }
    
    results = {}
    
    # Binomial
    start = time.perf_counter()
    binom_price = binomial_american(**params, N=params['N_steps'])
    binom_time = (time.perf_counter() - start) * 1000
    results['Binomial Tree'] = {'price': binom_price, 'time_ms': binom_time}
    
    # Trinomial
    start = time.perf_counter()
    trinom_price = trinomial_american(**params, N=params['N_steps'])
    trinom_time = (time.perf_counter() - start) * 1000
    results['Trinomial Tree'] = {'price': trinom_price, 'time_ms': trinom_time}
    
    # MDP
    start = time.perf_counter()
    mdp_result = american_option_mdp(**params, N_states=200)
    mdp_price = mdp_result['price']
    mdp_time = (time.perf_counter() - start) * 1000
    results['1D MDP'] = {'price': mdp_price, 'time_ms': mdp_time}
    
    # LSM Monte Carlo
    start = time.perf_counter()
    lsm_price = lsm_american(**params, N_steps=50, N_paths=50000, seed=42)
    lsm_time = (time.perf_counter() - start) * 1000
    results['LSM Monte Carlo'] = {'price': lsm_price, 'time_ms': lsm_time}
    
    print_subheader("Comparison Table")
    print(f"  {'Method':<20} {'Price ($)':<12} {'Error vs Binomial':<20} {'Time (ms)':<12}")
    print(f"  {'─' * 64}")
    
    binom_truth = results['Binomial Tree']['price']
    for name, data in results.items():
        error = abs(data['price'] - binom_truth) / binom_truth * 100
        marker = "✅" if error < 2.0 else "⚠️"
        print(f"  {marker} {name:<18} ${data['price']:<11.4f} {error:<19.4f}% {data['time_ms']:<11.2f}")
    
    # Visualization
    fig, ax = plt.subplots(figsize=(10, 5))
    methods = list(results.keys())
    prices = [results[m]['price'] for m in methods]
    colors = ['blue', 'green', 'purple', 'orange']
    
    bars = ax.bar(methods, prices, color=colors, alpha=0.7, edgecolor='black')
    ax.axhline(y=binom_truth, color='red', linestyle='--', linewidth=2, label=f'Binomial Truth: ${binom_truth:.4f}')
    ax.set_ylabel("Option Price ($)")
    ax.set_title("Benchmark Comparison: All Methods vs Binomial Ground Truth")
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, price in zip(bars, prices):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'${price:.4f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "02_benchmarks.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  ✅ Saved: 02_benchmarks.png")
    
    return results

# ======================================================================
# DEMO 3: Greeks Computation
# ======================================================================
def demo_greeks(output_dir, mdp_result):
    print_header("DEMO 3: Greeks Computation", "📊")
    print("Computing Delta, Gamma, and Theta using the MDP value function.")
    
    from traditional_mdp.utils import compute_greeks_mdp
    
    S0 = 100.0
    greeks = compute_greeks_mdp(mdp_result, S0)
    
    print_subheader("Greeks at S0 = $100")
    print_metric("Price", f"${greeks['price']:.4f}")
    print_metric("Delta (Δ)", f"{greeks['delta']:.4f}")
    print_metric("Gamma (Γ)", f"{greeks['gamma']:.6f}")
    
    # Interpretation
    print("\n  💡 Interpretation:")
    print(f"     • Delta = {greeks['delta']:.4f}: For every $1 increase in stock price,")
    print(f"       the option value changes by ${greeks['delta']:.4f}")
    print(f"     • Gamma = {greeks['gamma']:.6f}: Delta changes by this amount per $1 stock move")
    
    # Visualize Greeks across stock prices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    S_range = np.linspace(70, 130, 50)
    deltas, gammas, prices = [], [], []
    
    for S in S_range:
        g = compute_greeks_mdp(mdp_result, S)
        deltas.append(g['delta'])
        gammas.append(g['gamma'])
        prices.append(g['price'])
    
    axes[0].plot(S_range, prices, 'b-', linewidth=2)
    axes[0].axvline(x=100, color='red', linestyle='--', alpha=0.7, label='S0=100')
    axes[0].set_xlabel("Stock Price ($)")
    axes[0].set_ylabel("Option Price ($)")
    axes[0].set_title("Option Price vs Stock Price")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(S_range, deltas, 'g-', linewidth=2)
    axes[1].axvline(x=100, color='red', linestyle='--', alpha=0.7)
    axes[1].set_xlabel("Stock Price ($)")
    axes[1].set_ylabel("Delta")
    axes[1].set_title("Delta vs Stock Price")
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(S_range, gammas, 'purple', linewidth=2)
    axes[2].axvline(x=100, color='red', linestyle='--', alpha=0.7)
    axes[2].set_xlabel("Stock Price ($)")
    axes[2].set_ylabel("Gamma")
    axes[2].set_title("Gamma vs Stock Price")
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "03_greeks.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  ✅ Saved: 03_greeks.png")

# ======================================================================
# DEMO 4: Implied Volatility Calibration
# ======================================================================
def demo_calibration(output_dir):
    print_header("DEMO 4: Implied Volatility Calibration", "🎚️")
    print("Calibrating implied volatility to match a hypothetical market price.")
    
    from traditional_mdp.utils import calibrate_implied_volatility
    from traditional_mdp.pricers import american_option_mdp
    
    # Hypothetical market price
    market_price = 7.50
    params = {"S0": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "q": 0.02, "N_steps": 50}
    
    print(f"\n  📈 Hypothetical Market Price: ${market_price:.2f}")
    print("  🔍 Calibrating implied volatility...")
    
    start = time.perf_counter()
    sigma_imp = calibrate_implied_volatility(market_price, **params)
    elapsed = (time.perf_counter() - start) * 1000
    
    # Verify
    verify_result = american_option_mdp(**params, sigma=sigma_imp, option_type='put', N_states=200)
    model_price = verify_result['price']
    error = abs(model_price - market_price)
    
    print_subheader("Calibration Result")
    print_metric("Implied Volatility", f"{sigma_imp*100:.2f}", " %")
    print_metric("Model Price", f"${model_price:.4f}")
    print_metric("Calibration Error", f"${error:.6f}")
    print_metric("Computation Time", f"{elapsed:.2f}", " ms")
    
    # Visualize: Price vs Volatility curve
    fig, ax = plt.subplots(figsize=(10, 5))
    
    sigmas = np.linspace(0.05, 0.8, 50)
    prices = []
    for s in sigmas:
        res = american_option_mdp(**params, sigma=s, option_type='put', N_states=100)
        prices.append(res['price'])
    
    ax.plot(sigmas * 100, prices, 'b-', linewidth=2, label='MDP Price Curve')
    ax.axhline(y=market_price, color='red', linestyle='--', linewidth=2, label=f'Market Price: ${market_price:.2f}')
    ax.axvline(x=sigma_imp*100, color='green', linestyle='--', linewidth=2, label=f'Implied σ: {sigma_imp*100:.2f}%')
    ax.scatter([sigma_imp*100], [model_price], color='purple', s=200, zorder=5, edgecolor='black', label='Calibration Point')
    
    ax.set_xlabel("Volatility (%)")
    ax.set_ylabel("Option Price ($)")
    ax.set_title("Implied Volatility Calibration")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "04_calibration.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  ✅ Saved: 04_calibration.png")

# ======================================================================
# DEMO 5: Deep RL Environment (Friction-Aware)
# ======================================================================
def demo_rl_environment(output_dir, quick_mode=False):
    print_header("DEMO 5: Deep RL Environment (Friction-Aware)", "🧠")
    print("Demonstrating the friction-aware Gymnasium environment with transaction costs.")
    
    try:
        from deep_rl_standard.option_env import AmericanOptionEnv
    except ImportError as e:
        print(f"  ⚠️  Skipping: {e}")
        return
    
    # Frictionless vs Friction-Aware comparison
    envs = {
        "Frictionless": AmericanOptionEnv(
            S0=100, K=100, T=1.0, r=0.05, q=0.02, N_steps=50,
            transaction_cost_pct=0.0, slippage_pct=0.0, fixed_fee=0.0
        ),
        "With Frictions": AmericanOptionEnv(
            S0=100, K=100, T=1.0, r=0.05, q=0.02, N_steps=50,
            transaction_cost_pct=0.001, slippage_pct=0.0005, fixed_fee=0.50
        )
    }
    
    n_episodes = 100 if quick_mode else 500
    
    print_subheader(f"Simulating {n_episodes} episodes per environment")
    print(f"  Frictions: 10 bps transaction cost + 5 bps slippage + $0.50 fixed fee\n")
    
    results = {}
    for name, env in envs.items():
        payoffs = []
        for _ in range(n_episodes):
            obs, _ = env.reset(seed=42)
            done = False
            total_reward = 0.0
            discount = 1.0
            
            while not done:
                # Simple heuristic: exercise when ITM by > 5%
                intrinsic = max(100 - env.S, 0)
                if intrinsic > 5 or env.t >= env.T - 1e-9:
                    action = 1
                else:
                    action = 0
                
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                total_reward += discount * reward
                discount *= np.exp(-env.r * env.dt)
            
            payoffs.append(total_reward)
        
        results[name] = {
            'mean': np.mean(payoffs),
            'std': np.std(payoffs),
            'min': np.min(payoffs),
            'max': np.max(payoffs)
        }
        
        print(f"  {name}:")
        print_metric("  Mean Payoff", f"${results[name]['mean']:.4f}")
        print_metric("  Std Dev", f"${results[name]['std']:.4f}")
        print()
    
    # Impact of frictions
    impact = (results['Frictionless']['mean'] - results['With Frictions']['mean'])
    impact_pct = impact / results['Frictionless']['mean'] * 100
    
    print_subheader("Impact of Market Frictions")
    print_metric("Price Reduction", f"${impact:.4f}")
    print_metric("Relative Impact", f"{impact_pct:.2f}", " %")
    print("\n  💡 Insight: Frictions reduce option value because the holder")
    print("     must wait for a larger ITM margin to justify exercise costs.")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # Plot 1: Distribution of payoffs
    for name, env in envs.items():
        payoffs = []
        for _ in range(n_episodes):
            obs, _ = env.reset(seed=42)
            done = False
            total_reward = 0.0
            discount = 1.0
            while not done:
                intrinsic = max(100 - env.S, 0)
                if intrinsic > 5 or env.t >= env.T - 1e-9:
                    action = 1
                else:
                    action = 0
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                total_reward += discount * reward
                discount *= np.exp(-env.r * env.dt)
            payoffs.append(total_reward)
        
        axes[0].hist(payoffs, bins=30, alpha=0.6, label=name, edgecolor='black')
    
    axes[0].set_xlabel("Episode Payoff ($)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Distribution of Payoffs")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Price path example
    env = envs['With Frictions']
    obs, _ = env.reset(seed=42)
    prices = [env.S]
    times = [0.0]
    done = False
    while not done:
        intrinsic = max(100 - env.S, 0)
        if intrinsic > 5 or env.t >= env.T - 1e-9:
            action = 1
        else:
            action = 0
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        prices.append(env.S)
        times.append(env.t)
    
    axes[1].plot(times, prices, 'b-', linewidth=2)
    axes[1].axhline(y=100, color='gray', linestyle='--', alpha=0.7, label='Strike (K=100)')
    axes[1].scatter([times[-1]], [prices[-1]], color='red', s=100, zorder=5, label=f'Exercise @ ${prices[-1]:.2f}')
    axes[1].set_xlabel("Time (Years)")
    axes[1].set_ylabel("Stock Price ($)")
    axes[1].set_title("Example Price Path with Exercise Point")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "05_rl_environment.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  ✅ Saved: 05_rl_environment.png")

# ======================================================================
# DEMO 6: Transformer for Path-Dependency
# ======================================================================
def demo_transformer(output_dir):
    print_header("DEMO 6: Transformer for Path-Dependency", "🤖")
    print("Demonstrating the sequence-based environment for Lookback options.")
    
    try:
        from deep_rl_transformer.lookback_env import LookbackOptionEnv
    except ImportError as e:
        print(f"  ⚠️  Skipping: {e}")
        return
    
    env = LookbackOptionEnv(S0=100, T=1.0, N_steps=50, window_size=10)
    
    # Simulate a path
    obs, _ = env.reset(seed=42)
    print_subheader("Observation Structure")
    print(f"  • Shape: {obs.shape} (window_size × features)")
    print(f"  • Features: [log_price, time_frac, vol]")
    print(f"  • This is a SEQUENCE, not a flat vector!")
    
    # Run a full episode
    prices = [env.S]
    S_max_history = [env.S_max]
    observations = [obs.copy()]
    done = False
    
    while not done:
        # Random policy for demonstration
        action = 0  # Always hold
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        prices.append(env.S)
        S_max_history.append(env.S_max)
        observations.append(obs.copy())
    
    # Exercise at the end
    _, final_reward, _, _, _ = env.step(1)
    
    print_subheader("Lookback Option Path Summary")
    print_metric("Initial Price", f"${prices[0]:.2f}")
    print_metric("Final Price", f"${prices[-1]:.2f}")
    print_metric("Historical Maximum", f"${max(prices):.2f}")
    print_metric("Final Payoff", f"${final_reward:.4f}")
    
    print("\n  💡 The Transformer will learn to attend to the historical maximum")
    print("     price in the sequence to make optimal exercise decisions.")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # Plot 1: Price path with running maximum
    time_axis = np.linspace(0, 1.0, len(prices))
    axes[0].plot(time_axis, prices, 'b-', linewidth=2, label='Stock Price')
    axes[0].plot(time_axis, S_max_history, 'r--', linewidth=2, label='Running Maximum')
    axes[0].set_xlabel("Time (Years)")
    axes[0].set_ylabel("Price ($)")
    axes[0].set_title("Lookback Option: Price Path vs Running Maximum")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Sequence window visualization
    last_obs = observations[-1]
    feature_names = ['Log Price', 'Time Fraction', 'Volatility']
    
    im = axes[1].imshow(last_obs, aspect='auto', cmap='viridis')
    axes[1].set_yticks(range(3))
    axes[1].set_yticklabels(feature_names)
    axes[1].set_xlabel("Time Step (within window)")
    axes[1].set_title("Last Observation Window (10 × 3)")
    plt.colorbar(im, ax=axes[1])
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "06_transformer.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  ✅ Saved: 06_transformer.png")

# ======================================================================
# DEMO 7: POMDP Regime-Switching
# ======================================================================
def demo_pomdp(output_dir):
    print_header("DEMO 7: POMDP Regime-Switching", "🎭")
    print("Demonstrating the Hidden Markov Model environment.")
    
    try:
        from deep_rl_pomdp.regime_switching_env import RegimeSwitchingEnv
    except ImportError as e:
        print(f"  ⚠️  Skipping: {e}")
        return
    
    env = RegimeSwitchingEnv(
        S0=100, K=100, T=1.0, N_steps=50, window_size=10,
        regimes_vol=[0.15, 0.40],
        transition_matrix=[[0.95, 0.05], [0.10, 0.90]]
    )
    
    print_subheader("HMM Configuration")
    print_metric("Regime 0 Volatility", "15%", " (Low Vol)")
    print_metric("Regime 1 Volatility", "40%", " (High Vol)")
    print_metric("Persistence (Low→Low)", "95%")
    print_metric("Persistence (High→High)", "90%")
    
    # Simulate and track hidden regime
    obs, info = env.reset(seed=42)
    regimes = [info['regime']]
    prices = [env.S]
    returns = []
    done = False
    
    while not done:
        action = 0
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        regimes.append(info['regime'])
        prices.append(env.S)
        if len(prices) > 1:
            returns.append(np.log(prices[-1] / prices[-2]))
    
    # Analyze regime behavior
    regime_0_returns = [r for r, reg in zip(returns, regimes[1:]) if reg == 0]
    regime_1_returns = [r for r, reg in zip(returns, regimes[1:]) if reg == 1]
    
    print_subheader("Observed Regime Behavior")
    if regime_0_returns:
        print_metric("Regime 0 Realized Vol", f"{np.std(regime_0_returns)*np.sqrt(252)*100:.2f}", " %")
    if regime_1_returns:
        print_metric("Regime 1 Realized Vol", f"{np.std(regime_1_returns)*np.sqrt(252)*100:.2f}", " %")
    
    print("\n  💡 The Transformer must INFER the hidden regime from observed returns.")
    print("     This is a Partially Observable MDP (POMDP).")
    
    # Visualization
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    
    time_axis = np.linspace(0, 1.0, len(prices))
    
    # Plot 1: Price path
    axes[0].plot(time_axis, prices, 'b-', linewidth=2)
    axes[0].set_ylabel("Stock Price ($)")
    axes[0].set_title("POMDP: Price Path with Hidden Regime Transitions")
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Hidden regime over time
    regime_colors = ['green' if r == 0 else 'red' for r in regimes]
    for i in range(len(regimes) - 1):
        axes[1].axvspan(time_axis[i], time_axis[min(i+1, len(time_axis)-1)],
                        color=regime_colors[i], alpha=0.3)
    
    axes[1].plot(time_axis, [r for r in regimes] + [regimes[-1]], 'k-', linewidth=2)
    axes[1].set_xlabel("Time (Years)")
    axes[1].set_ylabel("Hidden Regime")
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(['Low Vol (0)', 'High Vol (1)'])
    axes[1].set_title("Hidden Regime Sequence (Agent Cannot Observe This!)")
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "07_pomdp.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  ✅ Saved: 07_pomdp.png")

# ======================================================================
# DEMO 8: Generative AI (Diffusion Model)
# ======================================================================
def demo_diffusion(output_dir, quick_mode=False):
    print_header("DEMO 8: Generative AI (Diffusion Model)", "🌌")
    print("Demonstrating synthetic market data generation (without full training).")
    
    try:
        import torch
        from generative_ai.market_diffusion import MarketDiffusionModel
    except ImportError as e:
        print(f"  ⚠️  Skipping: {e}")
        return
    
    # Use a randomly initialized model for demonstration
    # (In production, you'd load a trained model)
    print("\n  ⚠️  Using UNTRAINED model for demonstration.")
    print("     In production, load a trained model from market_diffusion_model.pth")
    
    model = MarketDiffusionModel(seq_len=20, base_dim=32, timesteps=50 if quick_mode else 100)
    model.eval()
    
    # Generate synthetic trajectories
    n_samples = 100
    print(f"\n  🎨 Generating {n_samples} synthetic return trajectories...")
    
    start = time.perf_counter()
    with torch.no_grad():
        trajectories = model.sample(n_samples=n_samples, device='cpu')
    elapsed = (time.perf_counter() - start) * 1000
    
    print_metric("Generated Trajectories", f"{n_samples}")
    print_metric("Sequence Length", "20 days")
    print_metric("Generation Time", f"{elapsed:.2f}", " ms")
    
    print("\n  💡 In production, these trajectories capture real market fat tails")
    print("     and volatility clustering learned from historical data.")
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    
    # Plot 1: Sample trajectories
    for i in range(min(20, n_samples)):
        axes[0, 0].plot(trajectories[i], alpha=0.4, linewidth=1)
    axes[0, 0].set_xlabel("Time Step")
    axes[0, 0].set_ylabel("Normalized Return")
    axes[0, 0].set_title("Sample Synthetic Return Trajectories")
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Distribution of final returns
    final_returns = trajectories[:, -1]
    axes[0, 1].hist(final_returns, bins=30, alpha=0.7, color='purple', edgecolor='black')
    axes[0, 1].axvline(x=0, color='red', linestyle='--', label='Mean=0')
    axes[0, 1].set_xlabel("Final Return")
    axes[0, 1].set_ylabel("Frequency")
    axes[0, 1].set_title("Distribution of Final Returns")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Volatility clustering (autocorrelation of squared returns)
    squared_returns = trajectories ** 2
    mean_vol_path = np.mean(squared_returns, axis=0)
    axes[1, 0].plot(mean_vol_path, 'b-', linewidth=2)
    axes[1, 0].set_xlabel("Time Step")
    axes[1, 0].set_ylabel("Mean Squared Return")
    axes[1, 0].set_title("Volatility Clustering Pattern")
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Heatmap of all trajectories
    im = axes[1, 1].imshow(trajectories.T, aspect='auto', cmap='RdBu_r',
                           vmin=-3, vmax=3)
    axes[1, 1].set_xlabel("Time Step")
    axes[1, 1].set_ylabel("Trajectory Index")
    axes[1, 1].set_title("All Trajectories Heatmap")
    plt.colorbar(im, ax=axes[1, 1], label="Normalized Return")
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "08_diffusion.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  ✅ Saved: 08_diffusion.png")

# ======================================================================
# FINAL SUMMARY REPORT
# ======================================================================
def print_final_summary(output_dir, start_time):
    print_header("DEMONSTRATION COMPLETE!", "🎉")
    
    total_time = time.perf_counter() - start_time
    
    print(f"""
  📂 All outputs saved to: {output_dir}
  
  📊 Generated Files:
     • 01_classical_mdp.png        - MDP pricing & exercise boundary
     • 02_benchmarks.png           - Benchmark comparison chart
     • 03_greeks.png               - Greeks visualization
     • 04_calibration.png          - Implied volatility calibration
     • 05_rl_environment.png       - Friction-aware RL environment
     • 06_transformer.png          - Path-dependent Transformer input
     • 07_pomdp.png                - Hidden Markov Model regime
     • 08_diffusion.png            - Generative AI trajectories
  
  ⏱️  Total Demo Time: {total_time:.2f} seconds
  
  🚀 Next Steps:
     1. Train the Deep RL agent:     make train-rl
     2. Train the Transformer:       make train-transformer
     3. Train the Diffusion model:   make train-diffusion
     4. Launch the dashboard:        make dashboard
     5. Run the full test suite:     make test
  
  📖 Full documentation: README.md
  🏛️  Architecture: ARCHITECTURE.md (C4 Model)
  
  🌟 Thank you for exploring the American Options AI Lab!
""")

# ======================================================================
# MAIN ENTRY POINT
# ======================================================================
def main():
    args = parse_args()
    
    print("""
╔════════════════════════════════════════════════════════════════════════════╗
║                                                                            ║
║         ️    AMERICAN OPTIONS AI LAB  MASTER DEMONSTRATION                ║
║                                                                            ║
║         A comprehensive tour through 8 pillars of quantitative AI          ║
║                                                                            ║
╚════════════════════════════════════════════════════════════════════════════╝
    """)
    
    start_time = time.perf_counter()
    output_dir = setup_output_dir(args.output_dir)
    
    print(f"📂 Output directory: {output_dir}")
    if args.quick:
        print("⚡ Quick mode enabled (reduced episode counts)")
    
    try:
        # Demo 1: Classical MDP
        mdp_result = demo_classical_mdp(output_dir)
        
        # Demo 2: Benchmarks
        demo_benchmarks(output_dir)
        
        # Demo 3: Greeks
        demo_greeks(output_dir, mdp_result)
        
        # Demo 4: Calibration
        demo_calibration(output_dir)
        
        # Demo 5: RL Environment
        demo_rl_environment(output_dir, args.quick)
        
        # Demo 6: Transformer
        demo_transformer(output_dir)
        
        # Demo 7: POMDP
        demo_pomdp(output_dir)
        
        # Demo 8: Diffusion
        demo_diffusion(output_dir, args.quick)
        
        # Final summary
        print_final_summary(output_dir, start_time)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error during demo: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
