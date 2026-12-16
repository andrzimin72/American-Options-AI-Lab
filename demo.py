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
  9. Live Market Pipeline
  10. API Health Check

Usage:
    python demo.py
    python demo.py --quick          # Skip slow demos
    python demo.py --output-dir ./demo_outputs
    python demo.py --skip 5 7 8     # Skip specific demos
    python demo.py --list           # List available demos

Author: Andre Zimin
Version: 5.2.0
License: Apache-2.0
======================================================================
"""

import os
import sys
import time
import json
import argparse
import logging
import warnings
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# ==============================================================================
# Configuration & Constants
# ==============================================================================
VERSION = "5.2.0"
PROJECT_NAME = "American Options AI Lab"

# Demo registry
DEMOS = {
    1: "Classical MDP Pricing",
    2: "Benchmark Validation",
    3: "Greeks Computation",
    4: "Implied Volatility Calibration",
    5: "Deep RL Environment (Friction-Aware)",
    6: "Transformer Path-Dependency",
    7: "POMDP Regime-Switching",
    8: "Generative AI (Diffusion Model)",
    9: "Live Market Pipeline",
    10: "API Health Check",
}

# Matplotlib style for consistent visuals
plt.style.use('seaborn-v0_8-darkgrid')
COLORS = {
    'primary': '#1f77b4',
    'secondary': '#9467bd',
    'accent': '#d62728',
    'success': '#2ca02c',
    'warning': '#ff7f0e',
    'background': '#f8f9fa',
}

# ==============================================================================
# Command-Line Arguments
# ==============================================================================
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="American Options AI Lab - Master Demonstration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python demo.py                    # Run all demos
  python demo.py --quick            # Run with reduced episode counts
  python demo.py --skip 5 7 8       # Skip specific demos
  python demo.py --output-dir ./out # Custom output directory
  python demo.py --list             # List available demos
        """
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run with reduced episode counts (faster)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./demo_outputs",
        help="Directory for generated outputs (default: ./demo_outputs)"
    )
    parser.add_argument(
        "--skip",
        type=int,
        nargs="+",
        default=[],
        help="Demo numbers to skip (e.g., --skip 5 7 8)"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available demos and exit"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    return parser.parse_args()

# ==============================================================================
# Utility Functions
# ==============================================================================
def setup_output_dir(output_dir: str) -> Path:
    """Create timestamped output directory."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    full_path = Path(output_dir) / f"demo_{timestamp}"
    full_path.mkdir(parents=True, exist_ok=True)
    return full_path

def print_banner():
    """Print the main banner."""
    banner = f"""
╔════════════════════════════════════════════════════════════════════════════╗
║                                                                            ║
║         🏛️   {PROJECT_NAME.upper()}   🏛️
║                                                                            ║
║         Version {VERSION} - Master Demonstration                           ║
║         A comprehensive tour through 10 demonstrations                     ║
║                                                                            ║
╚════════════════════════════════════════════════════════════════════════════╝
    """
    print(banner)

def print_header(demo_num: int, title: str, emoji: str = "🏛️"):
    """Print a beautiful section header."""
    print("\n" + "=" * 80)
    print(f"  {emoji}  DEMO {demo_num}: {title}")
    print("=" * 80)

def print_subheader(title: str):
    """Print a subsection header."""
    print(f"\n{'─' * 40}")
    print(f"  {title}")
    print(f"{'─' * 40}")

def print_metric(name: str, value: Any, unit: str = ""):
    """Print a formatted metric."""
    print(f"  • {name:<30}: {value}{unit}")

def print_success(message: str):
    """Print a success message."""
    print(f"\n  ✅ {message}")

def print_warning(message: str):
    """Print a warning message."""
    print(f"\n  ⚠️  {message}")

def print_error(message: str):
    """Print an error message."""
    print(f"\n  ❌ {message}")

def safe_import(module_path: str, class_name: str) -> Optional[Any]:
    """Safely import a class, returning None on failure."""
    try:
        module = __import__(module_path, fromlist=[class_name])
        return getattr(module, class_name)
    except (ImportError, AttributeError) as e:
        logger.debug(f"Could not import {class_name} from {module_path}: {e}")
        return None

# ==============================================================================
# DEMO 1: Classical MDP Pricing
# ==============================================================================
def demo_1_classical_mdp(output_dir: Path) -> Dict:
    """Demo 1: Classical MDP Pricing with 1D and 2D solvers."""
    print_header(1, "Classical MDP Pricing", "🧮")
    print("Pricing an American Put option using the 1D MDP solver with reflecting boundaries.")
    
    from traditional_mdp.pricers import american_option_mdp, american_option_mdp_stoch_vol
    
    # Parameters
    params = {
        "S0": 100.0, "K": 100.0, "T": 1.0,
        "r": 0.05, "q": 0.02, "sigma": 0.20,
        "N_steps": 50, "option_type": "put", "N_states": 200
    }
    
    start = time.perf_counter()
    result = american_option_mdp(**params)
    elapsed = (time.perf_counter() - start) * 1000
    
    print_subheader("1D MDP Results")
    print_metric("Option Price", f"${result['price']:.4f}")
    print_metric("Computation Time", f"{elapsed:.2f}", " ms")
    print_metric("Grid States", f"{len(result['grid'])}")
    print_metric("Time Steps", f"{result['V'].shape[1]}")
    
    # Try 2D Heston (stochastic volatility)
    print_subheader("2D Heston Stochastic Volatility")
    try:
        heston_params = {
            "S0": 100.0, "K": 100.0, "T": 1.0,
            "r": 0.05, "q": 0.02,
            "v0": 0.04, "kappa": 2.0, "theta": 0.04, "xi": 0.3, "rho": -0.5,
            "N_steps": 30, "option_type": "put",
            "N_S": 25, "N_v": 15
        }
        start = time.perf_counter()
        heston_result = american_option_mdp_stoch_vol(**heston_params)
        heston_elapsed = (time.perf_counter() - start) * 1000
        
        print_metric("Heston Price", f"${heston_result['price']:.4f}")
        print_metric("Computation Time", f"{heston_elapsed:.2f}", " ms")
        print_metric("State Space Size", f"{len(heston_result['states'])}")
    except Exception as e:
        print_warning(f"2D Heston skipped: {e}")
        heston_result = None
    
    # Visualization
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
    
    if times:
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
    plt.savefig(output_dir / "01_classical_mdp.png", dpi=150, bbox_inches='tight')
    plt.close()
    print_success("Saved: 01_classical_mdp.png")
    
    return {
        "price": result['price'],
        "computation_time_ms": elapsed,
        "heston_price": heston_result['price'] if heston_result else None,
    }

# ==============================================================================
# DEMO 2: Benchmark Validation
# ==============================================================================
def demo_2_benchmarks(output_dir: Path) -> Dict:
    """Demo 2: Validate MDP against ground-truth benchmarks."""
    print_header(2, "Benchmark Validation", "🎯")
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
    colors = [COLORS['primary'], COLORS['success'], COLORS['secondary'], COLORS['warning']]
    
    bars = ax.bar(methods, prices, color=colors, alpha=0.7, edgecolor='black')
    ax.axhline(y=binom_truth, color='red', linestyle='--', linewidth=2, 
               label=f'Binomial Truth: ${binom_truth:.4f}')
    ax.set_ylabel("Option Price ($)")
    ax.set_title("Benchmark Comparison: All Methods vs Binomial Ground Truth")
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, price in zip(bars, prices):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'${price:.4f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / "02_benchmarks.png", dpi=150, bbox_inches='tight')
    plt.close()
    print_success("Saved: 02_benchmarks.png")
    
    return {
        "prices": {k: v['price'] for k, v in results.items()},
        "times_ms": {k: v['time_ms'] for k, v in results.items()},
    }

# ==============================================================================
# DEMO 3: Greeks Computation
# ==============================================================================
def demo_3_greeks(output_dir: Path, mdp_result: Dict = None) -> Dict:
    """Demo 3: Compute Greeks using Bump & Reprice method."""
    print_header(3, "Greeks Computation", "📊")
    print("Computing Delta, Gamma, and Theta using the Bump & Reprice method.")
    
    from traditional_mdp.pricers import american_option_mdp
    from traditional_mdp.utils import compute_greeks_mdp
    
    S0 = 100.0
    params = {
        "S0": S0, "K": 100.0, "T": 1.0,
        "r": 0.05, "q": 0.02, "sigma": 0.20,
        "N_steps": 50, "option_type": "put", "N_states": 200
    }
    
    result = american_option_mdp(**params)
    greeks = compute_greeks_mdp(result, S0)
    
    print_subheader("Greeks at S0 = $100")
    print_metric("Price", f"${greeks['price']:.4f}")
    print_metric("Delta (Δ)", f"{greeks['delta']:.4f}")
    print_metric("Gamma (Γ)", f"{greeks['gamma']:.6f}")
    print_metric("Theta (Θ)", f"{greeks['theta']:.4f}")
    
    print("\n  💡 Interpretation:")
    print(f"     • Delta = {greeks['delta']:.4f}: For every $1 increase in stock price,")
    print(f"       the option value changes by ${greeks['delta']:.4f}")
    print(f"     • Gamma = {greeks['gamma']:.6f}: Delta changes by this amount per $1 stock move")
    
    # Visualize Greeks across stock prices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    S_range = np.linspace(70, 130, 50)
    deltas, gammas, prices = [], [], []
    
    for S in S_range:
        g = compute_greeks_mdp(result, S)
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
    
    axes[2].plot(S_range, gammas, color='purple', linewidth=2)
    axes[2].axvline(x=100, color='red', linestyle='--', alpha=0.7)
    axes[2].set_xlabel("Stock Price ($)")
    axes[2].set_ylabel("Gamma")
    axes[2].set_title("Gamma vs Stock Price")
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "03_greeks.png", dpi=150, bbox_inches='tight')
    plt.close()
    print_success("Saved: 03_greeks.png")
    
    return {
        "delta": greeks['delta'],
        "gamma": greeks['gamma'],
        "theta": greeks['theta'],
        "price": greeks['price'],
    }

# ==============================================================================
# DEMO 4: Implied Volatility Calibration
# ==============================================================================
def demo_4_calibration(output_dir: Path) -> Dict:
    """Demo 4: Calibrate implied volatility to a market price."""
    print_header(4, "Implied Volatility Calibration", "🎚️")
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
    ax.axhline(y=market_price, color='red', linestyle='--', linewidth=2, 
               label=f'Market Price: ${market_price:.2f}')
    ax.axvline(x=sigma_imp*100, color='green', linestyle='--', linewidth=2, 
               label=f'Implied σ: {sigma_imp*100:.2f}%')
    ax.scatter([sigma_imp*100], [model_price], color='purple', s=200, zorder=5, 
               edgecolor='black', label='Calibration Point')
    
    ax.set_xlabel("Volatility (%)")
    ax.set_ylabel("Option Price ($)")
    ax.set_title("Implied Volatility Calibration")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "04_calibration.png", dpi=150, bbox_inches='tight')
    plt.close()
    print_success("Saved: 04_calibration.png")
    
    return {
        "implied_vol": sigma_imp,
        "model_price": model_price,
        "market_price": market_price,
        "calibration_time_ms": elapsed,
    }

# ==============================================================================
# DEMO 5: Deep RL Environment (Friction-Aware)
# ==============================================================================
def demo_5_rl_environment(output_dir: Path, quick_mode: bool = False) -> Dict:
    """Demo 5: Demonstrate friction-aware RL environment."""
    print_header(5, "Deep RL Environment (Friction-Aware)", "🧠")
    print("Demonstrating the friction-aware Gymnasium environment with transaction costs.")
    
    try:
        from deep_rl_standard.option_env import AmericanOptionEnv
    except ImportError as e:
        print_warning(f"Skipping: {e}")
        return {"status": "skipped", "reason": str(e)}
    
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
    
    n_episodes = 50 if quick_mode else 200
    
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
            'max': np.max(payoffs),
            'payoffs': payoffs,
        }
        
        print(f"  {name}:")
        print_metric("  Mean Payoff", f"${results[name]['mean']:.4f}")
        print_metric("  Std Dev", f"${results[name]['std']:.4f}")
        print()
    
    # Impact of frictions
    impact = results['Frictionless']['mean'] - results['With Frictions']['mean']
    impact_pct = impact / results['Frictionless']['mean'] * 100
    
    print_subheader("Impact of Market Frictions")
    print_metric("Price Reduction", f"${impact:.4f}")
    print_metric("Relative Impact", f"{impact_pct:.2f}", " %")
    print("\n  💡 Insight: Frictions reduce option value because the holder")
    print("     must wait for a larger ITM margin to justify exercise costs.")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # Plot 1: Distribution of payoffs
    for name, data in results.items():
        axes[0].hist(data['payoffs'], bins=30, alpha=0.6, label=name, edgecolor='black')
    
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
    axes[1].scatter([times[-1]], [prices[-1]], color='red', s=100, zorder=5, 
                    label=f'Exercise @ ${prices[-1]:.2f}')
    axes[1].set_xlabel("Time (Years)")
    axes[1].set_ylabel("Stock Price ($)")
    axes[1].set_title("Example Price Path with Exercise Point")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "05_rl_environment.png", dpi=150, bbox_inches='tight')
    plt.close()
    print_success("Saved: 05_rl_environment.png")
    
    return {
        "frictionless_mean": results['Frictionless']['mean'],
        "friction_aware_mean": results['With Frictions']['mean'],
        "impact_pct": impact_pct,
    }

# ==============================================================================
# DEMO 6: Transformer for Path-Dependency
# ==============================================================================
def demo_6_transformer(output_dir: Path) -> Dict:
    """Demo 6: Demonstrate Transformer-based path-dependent pricing."""
    print_header(6, "Transformer for Path-Dependency", "🤖")
    print("Demonstrating the sequence-based environment for Lookback options.")
    
    try:
        from deep_rl_transformer.lookback_env import LookbackOptionEnv
    except ImportError as e:
        print_warning(f"Skipping: {e}")
        return {"status": "skipped", "reason": str(e)}
    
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
    plt.savefig(output_dir / "06_transformer.png", dpi=150, bbox_inches='tight')
    plt.close()
    print_success("Saved: 06_transformer.png")
    
    return {
        "final_payoff": final_reward,
        "historical_max": max(prices),
        "final_price": prices[-1],
    }

# ==============================================================================
# DEMO 7: POMDP Regime-Switching
# ==============================================================================
def demo_7_pomdp(output_dir: Path) -> Dict:
    """Demo 7: Demonstrate Hidden Markov Model regime-switching."""
    print_header(7, "POMDP Regime-Switching", "🎭")
    print("Demonstrating the Hidden Markov Model environment.")
    
    try:
        from deep_rl_pomdp.regime_switching_env import RegimeSwitchingEnv
    except ImportError as e:
        print_warning(f"Skipping: {e}")
        return {"status": "skipped", "reason": str(e)}
    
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
    
    axes[1].plot(time_axis, regimes + [regimes[-1]], 'k-', linewidth=2)
    axes[1].set_xlabel("Time (Years)")
    axes[1].set_ylabel("Hidden Regime")
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(['Low Vol (0)', 'High Vol (1)'])
    axes[1].set_title("Hidden Regime Sequence (Agent Cannot Observe This!)")
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "07_pomdp.png", dpi=150, bbox_inches='tight')
    plt.close()
    print_success("Saved: 07_pomdp.png")
    
    return {
        "num_regime_transitions": sum(1 for i in range(len(regimes)-1) if regimes[i] != regimes[i+1]),
        "total_steps": len(prices),
    }

# ==============================================================================
# DEMO 8: Generative AI (Diffusion Model)
# ==============================================================================
def demo_8_diffusion(output_dir: Path, quick_mode: bool = False) -> Dict:
    """Demo 8: Demonstrate synthetic market data generation."""
    print_header(8, "Generative AI (Diffusion Model)", "🌌")
    print("Demonstrating synthetic market data generation (without full training).")
    
    try:
        import torch
        from generative_ai.market_diffusion import MarketDiffusionModel
    except ImportError as e:
        print_warning(f"Skipping: {e}")
        return {"status": "skipped", "reason": str(e)}
    
    # Use a randomly initialized model for demonstration
    print("\n  ⚠️  Using UNTRAINED model for demonstration.")
    print("     In production, load a trained model from market_diffusion_model.pth")
    
    timesteps = 20 if quick_mode else 50
    model = MarketDiffusionModel(seq_len=20, base_dim=32, timesteps=timesteps)
    model.eval()
    
    # Generate synthetic trajectories
    n_samples = 50 if quick_mode else 100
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
    
    # Plot 3: Volatility clustering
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
    plt.savefig(output_dir / "08_diffusion.png", dpi=150, bbox_inches='tight')
    plt.close()
    print_success("Saved: 08_diffusion.png")
    
    return {
        "num_trajectories": n_samples,
        "generation_time_ms": elapsed,
        "mean_return": float(np.mean(final_returns)),
        "std_return": float(np.std(final_returns)),
    }

# ==============================================================================
# DEMO 9: Live Market Pipeline
# ==============================================================================
def demo_9_live_pipeline(output_dir: Path) -> Dict:
    """Demo 9: Demonstrate live market data pipeline."""
    print_header(9, "Live Market Pipeline", "📡")
    print("Demonstrating the thread-safe live market data engine.")
    
    try:
        from live_pipeline.live_engine import live_engine
    except ImportError as e:
        print_warning(f"Skipping: {e}")
        return {"status": "skipped", "reason": str(e)}
    
    print_subheader("Engine Configuration")
    state = live_engine.get_state()
    print_metric("Ticker", state.get('ticker', 'N/A'))
    print_metric("Status", state.get('status', 'Unknown'))
    
    # Wait for initial data (up to 10 seconds)
    print("\n  🔄 Waiting for live data (up to 10 seconds)...")
    for _ in range(20):
        state = live_engine.get_state()
        if state.get('last_price', 0) > 0:
            break
        time.sleep(0.5)
    
    state = live_engine.get_state()
    
    print_subheader("Live Market Data")
    if state.get('last_price', 0) > 0:
        print_metric("Last Price", f"${state['last_price']:.2f}")
        print_metric("Realized Volatility", f"{state.get('realized_vol', 0)*100:.2f}", " %")
        print_metric("Last Update", state.get('last_update', 'Unknown'))
        print_metric("Status", state.get('status', 'Unknown'))
        
        # Visualization
        fig, ax = plt.subplots(figsize=(10, 4))
        
        categories = ['Last Price ($)', 'Realized Vol (%)']
        values = [state['last_price'], state.get('realized_vol', 0) * 100]
        colors = [COLORS['primary'], COLORS['secondary']]
        
        bars = ax.bar(categories, values, color=colors, alpha=0.7, edgecolor='black')
        ax.set_title(f"Live Market Data: {state.get('ticker', 'Unknown')}")
        ax.grid(True, alpha=0.3, axis='y')
        
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.02,
                    f'{value:.2f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_dir / "09_live_pipeline.png", dpi=150, bbox_inches='tight')
        plt.close()
        print_success("Saved: 09_live_pipeline.png")
        
        return {
            "last_price": state['last_price'],
            "realized_vol": state.get('realized_vol', 0),
            "status": state.get('status', 'Unknown'),
        }
    else:
        print_warning("No live data available (network issue or market closed)")
        return {
            "status": "no_data",
            "message": state.get('status', 'Unknown'),
        }

# ==============================================================================
# DEMO 10: API Health Check
# ==============================================================================
def demo_10_api_health(output_dir: Path) -> Dict:
    """Demo 10: Check API health (if running)."""
    print_header(10, "API Health Check", "🚀")
    print("Checking the FastAPI backend health (if running).")
    
    try:
        import requests
    except ImportError:
        print_warning("requests library not available")
        return {"status": "skipped", "reason": "requests not installed"}
    
    endpoints = [
        ("Health Check", "http://localhost:8000/"),
        ("Live Status", "http://localhost:8000/live_status"),
        ("Cache Stats", "http://localhost:8000/cache/stats"),
        ("API Docs", "http://localhost:8000/docs"),
    ]
    
    print_subheader("Endpoint Status")
    results = {}
    
    for name, url in endpoints:
        try:
            start = time.perf_counter()
            response = requests.get(url, timeout=2)
            elapsed = (time.perf_counter() - start) * 1000
            
            if response.status_code == 200:
                print(f"  ✅ {name:<20} HTTP {response.status_code} ({elapsed:.1f} ms)")
                results[name] = {
                    "status": "ok",
                    "http_code": response.status_code,
                    "response_time_ms": elapsed,
                }
            else:
                print(f"  ⚠️  {name:<20} HTTP {response.status_code}")
                results[name] = {
                    "status": "error",
                    "http_code": response.status_code,
                }
        except requests.exceptions.ConnectionError:
            print(f"  ❌ {name:<20} Connection refused")
            results[name] = {"status": "unreachable"}
            break  # No point checking more endpoints
        except Exception as e:
            print(f"  ❌ {name:<20} {str(e)[:40]}")
            results[name] = {"status": "error", "message": str(e)}
    
    if not results:
        print("\n  💡 To start the API, run: make backend")
        print("     Then visit: http://localhost:8000/docs")
    
    return results

# ==============================================================================
# FINAL SUMMARY REPORT
# ==============================================================================
def generate_summary_report(
    output_dir: Path,
    demo_results: Dict,
    demo_times: Dict,
    total_time: float,
    skipped_demos: List[int]
) -> None:
    """Generate a comprehensive summary report."""
    print_header(0, "DEMONSTRATION COMPLETE!", "🎉")
    
    # Console summary
    print(f"""
  📂 All outputs saved to: {output_dir}
  
  📊 Generated Files:""")
    
    for i in range(1, 11):
        if i in skipped_demos:
            continue
        filename = f"{i:02d}_{['classical_mdp', 'benchmarks', 'greeks', 'calibration', 
                                'rl_environment', 'transformer', 'pomdp', 'diffusion',
                                'live_pipeline', 'api_health'][i-1]}.png"
        filepath = output_dir / filename
        if filepath.exists():
            print(f"     • {filename}")
    
    print(f"""
  ⏱️  Timing Summary:""")
    
    for demo_num, elapsed in demo_times.items():
        status = "✅" if demo_num not in skipped_demos else "⏭️"
        print(f"     {status} Demo {demo_num}: {elapsed:.2f} seconds")
    
    print(f"""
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
    
    # Save JSON report
    report = {
        "version": VERSION,
        "timestamp": datetime.now().isoformat(),
        "total_time_seconds": total_time,
        "demo_times": demo_times,
        "skipped_demos": skipped_demos,
        "results": demo_results,
        "output_directory": str(output_dir),
    }
    
    report_path = output_dir / "demo_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"  📄 JSON report saved to: {report_path}")

# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================
def main():
    """Main entry point for the demonstration."""
    args = parse_args()
    
    # Handle --list flag
    if args.list:
        print("\nAvailable Demonstrations:")
        print("=" * 60)
        for num, title in DEMOS.items():
            print(f"  {num:>2}. {title}")
        print("=" * 60)
        return 0
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    print_banner()
    
    start_time = time.perf_counter()
    output_dir = setup_output_dir(args.output_dir)
    
    print(f"📂 Output directory: {output_dir}")
    if args.quick:
        print("⚡ Quick mode enabled (reduced episode counts)")
    if args.skip:
        print(f"⏭️  Skipping demos: {args.skip}")
    
    # Results storage
    demo_results = {}
    demo_times = {}
    mdp_result = None
    
    # Demo execution map
    demos_to_run = [
        (1, lambda: demo_1_classical_mdp(output_dir)),
        (2, lambda: demo_2_benchmarks(output_dir)),
        (3, lambda: demo_3_greeks(output_dir, mdp_result)),
        (4, lambda: demo_4_calibration(output_dir)),
        (5, lambda: demo_5_rl_environment(output_dir, args.quick)),
        (6, lambda: demo_6_transformer(output_dir)),
        (7, lambda: demo_7_pomdp(output_dir)),
        (8, lambda: demo_8_diffusion(output_dir, args.quick)),
        (9, lambda: demo_9_live_pipeline(output_dir)),
        (10, lambda: demo_10_api_health(output_dir)),
    ]
    
    try:
        for demo_num, demo_func in demos_to_run:
            if demo_num in args.skip:
                print(f"\n⏭️  Skipping Demo {demo_num}: {DEMOS[demo_num]}")
                continue
            
            demo_start = time.perf_counter()
            
            try:
                result = demo_func()
                demo_results[demo_num] = result
            except KeyboardInterrupt:
                print("\n\n⚠️  Demo interrupted by user.")
                break
            except Exception as e:
                print_error(f"Demo {demo_num} failed: {e}")
                if args.verbose:
                    import traceback
                    traceback.print_exc()
                demo_results[demo_num] = {"status": "error", "error": str(e)}
            
            demo_times[demo_num] = time.perf_counter() - demo_start
        
        # Generate summary
        total_time = time.perf_counter() - start_time
        generate_summary_report(
            output_dir, demo_results, demo_times, total_time, args.skip
        )
        
        return 0
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrupted by user.")
        return 1
    except Exception as e:
        print_error(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
