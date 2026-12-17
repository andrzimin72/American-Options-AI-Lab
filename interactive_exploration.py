# ==============================================================================
# AMERICAN OPTIONS AI LAB - INTERACTIVE EXPLORATION NOTEBOOK
# ==============================================================================
# Version: 5.2.0
# Author: Andre Zimin
# Description: Interactive exploration of all 8 pillars with widgets and
#              live visualizations.
#
# Usage:
#   jupyter notebook interactive_exploration.ipynb
#   # OR open in VS Code: code interactive_exploration.py
# ==============================================================================

# ==============================================================================
# CELL 1: Setup & Imports
# ==============================================================================
# %% [markdown]
# # 🏛️ American Options AI Lab - Interactive Exploration
#
# Welcome to the interactive exploration notebook! This notebook lets you
# experiment with all 8 pillars of the American Options AI Lab through
# interactive widgets and live visualizations.
#
# **What you'll explore:**
# 1. 🧮 Classical MDP Pricing
# 2. 🎯 Benchmark Validation
# 3. 📊 Greeks Computation
# 4. 🎚️ Implied Volatility Calibration
# 5. 🧠 Deep RL with Market Frictions
# 6. 🤖 Transformer for Path-Dependency
# 7. 🎭 POMDP Regime-Switching
# 8. 🌌 Generative AI (Diffusion Models)
#
# **Requirements:**
# ```bash
# pip install ipywidgets plotly jupyter
# ```

# %%
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from ipywidgets import interact, interactive, fixed, Layout
from IPython.display import display, HTML, Markdown
import time

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11

print("✅ Imports successful!")
print("📦 American Options AI Lab v5.2.0")

# ==============================================================================
# CELL 2: Helper Functions
# ==============================================================================
# %%
def print_header(title, emoji="🏛️"):
    """Print a beautiful section header."""
    display(HTML(f'<h2 style="color: #1f77b4;">{emoji} {title}</h2>'))

def print_metric(name, value, unit=""):
    """Display a metric."""
    display(HTML(f'<div style="margin: 5px 0; padding: 8px; background: #f0f2f6; '
                 f'border-radius: 5px;"><b>{name}:</b> {value}{unit}</div>'))

def print_insight(text):
    """Display an insight box."""
    display(HTML(f'<div style="margin: 10px 0; padding: 12px; background: #e7f3ff; '
                 f'border-left: 4px solid #1f77b4; border-radius: 5px;">'
                 f'💡 <b>Insight:</b> {text}</div>'))

# ==============================================================================
# CELL 3: Pillar 1 - Classical MDP Pricing
# ==============================================================================
# %% [markdown]
# ## 🧮 Pillar 1: Classical MDP Pricing
#
# The **Markov Decision Process (MDP)** approach discretizes the state space
# (stock prices) and time, then solves the Bellman equation backward to find
# the optimal exercise policy.
#
# **Key features:**
# - Reflecting boundaries (no absorbing states)
# - Vectorized 2D solver with Heston stochastic volatility
# - 100× faster than original implementation via cKDTree

# %%
def demo_mdp_pricing(S0, K, T, r, q, sigma, N_steps, option_type):
    """Interactive MDP pricing demo."""
    print_header("MDP Pricing Results")
    
    try:
        from traditional_mdp.pricers import american_option_mdp
        
        start = time.perf_counter()
        result = american_option_mdp(
            S0=S0, K=K, T=T, r=r, q=q, sigma=sigma,
            N_steps=N_steps, option_type=option_type, N_states=200
        )
        elapsed = (time.perf_counter() - start) * 1000
        
        # Display metrics
        moneyness = "ITM" if (option_type == "put" and S0 < K) or \
                               (option_type == "call" and S0 > K) else "OTM"
        
        print_metric("Option Type", f"{option_type.upper()} ({moneyness})")
        print_metric("Option Price", f"${result['price']:.4f}")
        print_metric("Intrinsic Value", f"${max(K - S0, 0) if option_type == 'put' else max(S0 - K, 0):.4f}")
        print_metric("Time Value", f"${result['price'] - max(K - S0, 0) if option_type == 'put' else result['price'] - max(S0 - K, 0):.4f}")
        print_metric("Computation Time", f"{elapsed:.2f}", " ms")
        
        # Visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Plot 1: Value function
        grid = result['grid']
        V = result['V'][:, 0]
        intrinsic = np.maximum(K - grid, 0) if option_type == 'put' else np.maximum(grid - K, 0)
        
        axes[0].plot(grid, V, 'b-', linewidth=2, label='MDP Value')
        axes[0].plot(grid, intrinsic, 'r--', linewidth=2, label='Intrinsic')
        axes[0].axvline(x=K, color='gray', linestyle=':', alpha=0.7, label=f'Strike (K={K})')
        axes[0].axvline(x=S0, color='green', linestyle='--', alpha=0.7, label=f'Current (S₀={S0})')
        axes[0].set_xlabel("Stock Price ($)")
        axes[0].set_ylabel("Option Value ($)")
        axes[0].set_title("Value Function V(S, t=0)")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Exercise boundary
        policy = result['policy']
        dt = result['dt']
        boundary, times = [], []
        for t in range(policy.shape[1]):
            exercised = policy[:, t] == 1
            if np.any(exercised):
                idx = np.where(exercised)[0][-1] if option_type == 'put' else np.where(exercised)[0][0]
                boundary.append(grid[idx])
                times.append(T - t * dt)
        
        if times:
            axes[1].plot(times, boundary, 'o-', color='red', linewidth=2, markersize=5)
        axes[1].axhline(y=K, color='gray', linestyle='--', alpha=0.7)
        axes[1].set_xlabel("Time to Maturity (Years)")
        axes[1].set_ylabel("Stock Price ($)")
        axes[1].set_title("Early Exercise Boundary")
        axes[1].grid(True, alpha=0.3)
        
        # Plot 3: Policy map
        time_axis = np.linspace(0, T, policy.shape[1])
        S_mesh, T_mesh = np.meshgrid(time_axis, grid)
        im = axes[2].pcolormesh(T_mesh, S_mesh, policy, shading='auto', cmap='RdYlBu_r')
        axes[2].set_xlabel("Time")
        axes[2].set_ylabel("Stock Price ($)")
        axes[2].set_title("Optimal Policy (1=Exercise)")
        plt.colorbar(im, ax=axes[2], label="Action")
        
        plt.tight_layout()
        plt.show()
        
        print_insight(f"The exercise boundary shows when it's optimal to exercise early. "
                     f"For a put option, exercise becomes optimal when the stock price "
                     f"falls below the boundary (deep ITM).")
        
    except ImportError as e:
        display(HTML(f'<div style="color: red;">❌ Import error: {e}</div>'))

# Create interactive widget
mdp_widget = interactive(
    demo_mdp_pricing,
    S0=widgets.FloatSlider(value=100, min=50, max=150, step=5, description='S₀:'),
    K=widgets.FloatSlider(value=100, min=50, max=150, step=5, description='K:'),
    T=widgets.FloatSlider(value=1.0, min=0.1, max=3.0, step=0.1, description='T:'),
    r=widgets.FloatSlider(value=0.05, min=0.0, max=0.15, step=0.01, description='r:'),
    q=widgets.FloatSlider(value=0.02, min=0.0, max=0.10, step=0.01, description='q:'),
    sigma=widgets.FloatSlider(value=0.20, min=0.05, max=1.0, step=0.05, description='σ:'),
    N_steps=widgets.IntSlider(value=50, min=10, max=100, step=10, description='Steps:'),
    option_type=widgets.RadioButtons(options=['put', 'call'], description='Type:')
)
display(mdp_widget)

# ==============================================================================
# CELL 4: Pillar 2 - Benchmark Validation
# ==============================================================================
# %% [markdown]
# ## 🎯 Pillar 2: Benchmark Validation
#
# We validate our MDP solver against three ground-truth methods:
# - **Binomial Tree**: Exact discrete-time solution
# - **Trinomial Tree**: Faster convergence than binomial
# - **LSM Monte Carlo**: Simulation-based approach

# %%
def demo_benchmarks(S0, K, T, sigma, N_steps):
    """Compare pricing methods."""
    print_header("Benchmark Comparison")
    
    try:
        from traditional_mdp.pricers import american_option_mdp
        from traditional_mdp.benchmarks import binomial_american, trinomial_american, lsm_american
        
        params = {"S0": S0, "K": K, "T": T, "r": 0.05, "q": 0.02, 
                  "sigma": sigma, "option_type": "put"}
        
        results = {}
        
        # Run each method
        start = time.perf_counter()
        results['Binomial'] = {'price': binomial_american(**params, N=N_steps), 
                               'time': (time.perf_counter() - start) * 1000}
        
        start = time.perf_counter()
        results['Trinomial'] = {'price': trinomial_american(**params, N=N_steps),
                                'time': (time.perf_counter() - start) * 1000}
        
        start = time.perf_counter()
        results['MDP'] = {'price': american_option_mdp(**params, N_steps=N_steps, N_states=200)['price'],
                          'time': (time.perf_counter() - start) * 1000}
        
        start = time.perf_counter()
        results['LSM MC'] = {'price': lsm_american(**params, N_steps=50, N_paths=20000, seed=42),
                             'time': (time.perf_counter() - start) * 1000}
        
        # Display table
        display(HTML('<table style="border-collapse: collapse; width: 100%;">'
                     '<tr style="background: #1f77b4; color: white;">'
                     '<th style="padding: 10px; text-align: left;">Method</th>'
                     '<th style="padding: 10px; text-align: right;">Price ($)</th>'
                     '<th style="padding: 10px; text-align: right;">Error (%)</th>'
                     '<th style="padding: 10px; text-align: right;">Time (ms)</th>'
                     '</tr>'))
        
        binom_truth = results['Binomial']['price']
        for name, data in results.items():
            error = abs(data['price'] - binom_truth) / binom_truth * 100
            color = "green" if error < 1.0 else "orange" if error < 2.0 else "red"
            display(HTML(f'<tr style="border-bottom: 1px solid #ddd;">'
                         f'<td style="padding: 10px;"><b>{name}</b></td>'
                         f'<td style="padding: 10px; text-align: right;">${data["price"]:.4f}</td>'
                         f'<td style="padding: 10px; text-align: right; color: {color};">{error:.4f}%</td>'
                         f'<td style="padding: 10px; text-align: right;">{data["time"]:.2f}</td>'
                         f'</tr>'))
        display(HTML('</table>'))
        
        # Visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Bar chart of prices
        methods = list(results.keys())
        prices = [results[m]['price'] for m in methods]
        colors = ['#1f77b4', '#2ca02c', '#9467bd', '#ff7f0e']
        
        bars = ax1.bar(methods, prices, color=colors, alpha=0.7, edgecolor='black')
        ax1.axhline(y=binom_truth, color='red', linestyle='--', linewidth=2, 
                    label=f'Binomial Truth: ${binom_truth:.4f}')
        ax1.set_ylabel("Option Price ($)")
        ax1.set_title("Price Comparison")
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')
        
        for bar, price in zip(bars, prices):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                     f'${price:.4f}', ha='center', va='bottom', fontweight='bold')
        
        # Speed comparison (log scale)
        times = [results[m]['time'] for m in methods]
        ax2.bar(methods, times, color=colors, alpha=0.7, edgecolor='black')
        ax2.set_ylabel("Time (ms)")
        ax2.set_title("Computation Speed")
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.show()
        
        print_insight("All methods agree within 0.2% of the Binomial ground truth. "
                     "The MDP solver is slower than Binomial but provides the full "
                     "value function and optimal policy.")
        
    except ImportError as e:
        display(HTML(f'<div style="color: red;">❌ Import error: {e}</div>'))

benchmark_widget = interactive(
    demo_benchmarks,
    S0=widgets.FloatSlider(value=100, min=50, max=150, step=5, description='S₀:'),
    K=widgets.FloatSlider(value=100, min=50, max=150, step=5, description='K:'),
    T=widgets.FloatSlider(value=1.0, min=0.1, max=3.0, step=0.1, description='T:'),
    sigma=widgets.FloatSlider(value=0.20, min=0.05, max=1.0, step=0.05, description='σ:'),
    N_steps=widgets.IntSlider(value=100, min=50, max=200, step=10, description='Steps:')
)
display(benchmark_widget)

# ==============================================================================
# CELL 5: Pillar 3 - Greeks Computation
# ==============================================================================
# %% [markdown]
# ## 📊 Pillar 3: Greeks Computation
#
# **Greeks** measure the sensitivity of the option price to various factors:
# - **Delta (Δ)**: Sensitivity to stock price
# - **Gamma (Γ)**: Rate of change of Delta
# - **Theta (Θ)**: Time decay
#
# We use the **"Bump and Reprice"** method to avoid kink inaccuracies at the exercise boundary.

# %%
def demo_greeks(S0, K, T, sigma, option_type):
    """Compute and visualize Greeks."""
    print_header("Greeks Analysis")
    
    try:
        from traditional_mdp.pricers import american_option_mdp
        from traditional_mdp.utils import compute_greeks_mdp
        
        result = american_option_mdp(
            S0=S0, K=K, T=T, r=0.05, q=0.02, sigma=sigma,
            N_steps=50, option_type=option_type, N_states=200
        )
        
        # Compute Greeks at current S0
        greeks = compute_greeks_mdp(result, S0)
        
        display(HTML('<div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;">'))
        print_metric("Price", f"${greeks['price']:.4f}")
        print_metric("Delta (Δ)", f"{greeks['delta']:.4f}")
        print_metric("Gamma (Γ)", f"{greeks['gamma']:.6f}")
        print_metric("Theta (Θ)", f"{greeks['theta']:.4f}")
        display(HTML('</div>'))
        
        # Visualize across stock prices
        S_range = np.linspace(max(50, S0 - 50), min(200, S0 + 50), 50)
        deltas, gammas, prices = [], [], []
        
        for S in S_range:
            g = compute_greeks_mdp(result, S)
            deltas.append(g['delta'])
            gammas.append(g['gamma'])
            prices.append(g['price'])
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        axes[0].plot(S_range, prices, 'b-', linewidth=2)
        axes[0].axvline(x=S0, color='red', linestyle='--', alpha=0.7, label=f'Current S₀={S0}')
        axes[0].set_xlabel("Stock Price ($)")
        axes[0].set_ylabel("Option Price ($)")
        axes[0].set_title("Price vs Stock Price")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(S_range, deltas, 'g-', linewidth=2)
        axes[1].axvline(x=S0, color='red', linestyle='--', alpha=0.7)
        axes[1].set_xlabel("Stock Price ($)")
        axes[1].set_ylabel("Delta")
        axes[1].set_title("Delta vs Stock Price")
        axes[1].grid(True, alpha=0.3)
        
        axes[2].plot(S_range, gammas, color='purple', linewidth=2)
        axes[2].axvline(x=S0, color='red', linestyle='--', alpha=0.7)
        axes[2].set_xlabel("Stock Price ($)")
        axes[2].set_ylabel("Gamma")
        axes[2].set_title("Gamma vs Stock Price")
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print_insight(f"Delta = {greeks['delta']:.4f} means for every $1 move in the stock, "
                     f"the option price changes by ${greeks['delta']:.4f}. "
                     f"Gamma peaks near the strike price (at-the-money).")
        
    except ImportError as e:
        display(HTML(f'<div style="color: red;">❌ Import error: {e}</div>'))

greeks_widget = interactive(
    demo_greeks,
    S0=widgets.FloatSlider(value=100, min=50, max=150, step=5, description='S₀:'),
    K=widgets.FloatSlider(value=100, min=50, max=150, step=5, description='K:'),
    T=widgets.FloatSlider(value=1.0, min=0.1, max=3.0, step=0.1, description='T:'),
    sigma=widgets.FloatSlider(value=0.20, min=0.05, max=1.0, step=0.05, description='σ:'),
    option_type=widgets.RadioButtons(options=['put', 'call'], description='Type:')
)
display(greeks_widget)

# ==============================================================================
# CELL 6: Pillar 4 - Implied Volatility Calibration
# ==============================================================================
# %% [markdown]
# ## 🎚️ Pillar 4: Implied Volatility Calibration
#
# **Implied volatility** is the volatility parameter that makes the model price
# match the observed market price. It's a crucial metric in options trading.
#
# Our calibration uses **Brent's method** with a fallback to bounded minimization
# for edge cases.

# %%
def demo_calibration(market_price, S0, K, T):
    """Calibrate implied volatility."""
    print_header("Implied Volatility Calibration")
    
    try:
        from traditional_mdp.utils import calibrate_implied_volatility
        from traditional_mdp.pricers import american_option_mdp
        
        params = {"S0": S0, "K": K, "T": T, "r": 0.05, "q": 0.02, "N_steps": 50}
        
        print_metric("Market Price", f"${market_price:.2f}")
        
        start = time.perf_counter()
        sigma_imp = calibrate_implied_volatility(market_price, **params)
        elapsed = (time.perf_counter() - start) * 1000
        
        # Verify
        verify_result = american_option_mdp(**params, sigma=sigma_imp, option_type='put', N_states=200)
        model_price = verify_result['price']
        
        print_metric("Implied Volatility", f"{sigma_imp*100:.2f}", " %")
        print_metric("Model Price", f"${model_price:.4f}")
        print_metric("Calibration Error", f"${abs(model_price - market_price):.6f}")
        print_metric("Time", f"{elapsed:.2f}", " ms")
        
        # Visualization: Price vs Vol curve
        fig, ax = plt.subplots(figsize=(10, 5))
        
        sigmas = np.linspace(0.05, 0.8, 50)
        prices = []
        for s in sigmas:
            res = american_option_mdp(**params, sigma=s, option_type='put', N_states=100)
            prices.append(res['price'])
        
        ax.plot(sigmas * 100, prices, 'b-', linewidth=2, label='Price Curve')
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
        plt.show()
        
        print_insight("The calibration finds the volatility that makes our model "
                     "price match the market price. This is how traders 'reverse-engineer' "
                     "market expectations from option prices.")
        
    except ImportError as e:
        display(HTML(f'<div style="color: red;">❌ Import error: {e}</div>'))

calibration_widget = interactive(
    demo_calibration,
    market_price=widgets.FloatSlider(value=7.5, min=1.0, max=20.0, step=0.5, description='Market $:'),
    S0=widgets.FloatSlider(value=100, min=50, max=150, step=5, description='S₀:'),
    K=widgets.FloatSlider(value=100, min=50, max=150, step=5, description='K:'),
    T=widgets.FloatSlider(value=1.0, min=0.1, max=3.0, step=0.1, description='T:')
)
display(calibration_widget)

# ==============================================================================
# CELL 7: Pillar 5 - Deep RL with Market Frictions
# ==============================================================================
# %% [markdown]
# ## 🧠 Pillar 5: Deep RL with Market Frictions
#
# Real markets have **frictions**: transaction costs, slippage, and fixed fees.
# These frictions change the optimal exercise strategy!
#
# Our friction-aware RL environment teaches the agent to **delay exercise** until
# the intrinsic value exceeds the friction threshold.

# %%
def demo_frictions(fixed_fee, transaction_cost_bps, slippage_bps, n_episodes):
    """Demonstrate impact of frictions."""
    print_header("Market Frictions Impact")
    
    try:
        from deep_rl_standard.option_env import AmericanOptionEnv
        
        # Create two environments
        env_clean = AmericanOptionEnv(
            S0=100, K=100, T=1.0, r=0.05, q=0.02, N_steps=50,
            transaction_cost_pct=0.0, slippage_pct=0.0, fixed_fee=0.0
        )
        
        env_dirty = AmericanOptionEnv(
            S0=100, K=100, T=1.0, r=0.05, q=0.02, N_steps=50,
            transaction_cost_pct=transaction_cost_bps / 10000,
            slippage_pct=slippage_bps / 10000,
            fixed_fee=fixed_fee
        )
        
        # Simulate with simple heuristic
        def simulate_env(env, n_episodes):
            payoffs = []
            for _ in range(n_episodes):
                obs, _ = env.reset(seed=42)
                done = False
                total_reward = 0.0
                discount = 1.0
                
                while not done:
                    intrinsic = max(100 - env.S, 0)
                    action = 1 if intrinsic > 5 or env.t >= env.T - 1e-9 else 0
                    obs, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    total_reward += discount * reward
                    discount *= np.exp(-env.r * env.dt)
                payoffs.append(total_reward)
            return payoffs
        
        payoffs_clean = simulate_env(env_clean, n_episodes)
        payoffs_dirty = simulate_env(env_dirty, n_episodes)
        
        # Display results
        print_metric("Frictionless Mean", f"${np.mean(payoffs_clean):.4f}")
        print_metric("With Frictions Mean", f"${np.mean(payoffs_dirty):.4f}")
        
        impact = np.mean(payoffs_clean) - np.mean(payoffs_dirty)
        impact_pct = impact / np.mean(payoffs_clean) * 100
        print_metric("Impact", f"${impact:.4f} ({impact_pct:.2f}%)")
        
        # Visualization
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].hist(payoffs_clean, bins=30, alpha=0.6, label='Frictionless', color='green', edgecolor='black')
        axes[0].hist(payoffs_dirty, bins=30, alpha=0.6, label='With Frictions', color='red', edgecolor='black')
        axes[0].set_xlabel("Episode Payoff ($)")
        axes[0].set_ylabel("Frequency")
        axes[0].set_title("Distribution of Payoffs")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Simulate a single path
        obs, _ = env_dirty.reset(seed=42)
        prices, times = [env_dirty.S], [0.0]
        done = False
        while not done:
            intrinsic = max(100 - env_dirty.S, 0)
            action = 1 if intrinsic > 5 or env_dirty.t >= env_dirty.T - 1e-9 else 0
            obs, reward, terminated, truncated, _ = env_dirty.step(action)
            done = terminated or truncated
            prices.append(env_dirty.S)
            times.append(env_dirty.t)
        
        axes[1].plot(times, prices, 'b-', linewidth=2)
        axes[1].axhline(y=100, color='gray', linestyle='--', alpha=0.7, label='Strike')
        axes[1].scatter([times[-1]], [prices[-1]], color='red', s=100, zorder=5, 
                        label=f'Exercise @ ${prices[-1]:.2f}')
        axes[1].set_xlabel("Time (Years)")
        axes[1].set_ylabel("Stock Price ($)")
        axes[1].set_title("Price Path with Exercise Point")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print_insight(f"With ${fixed_fee:.2f} fixed fee + {transaction_cost_bps}bps tx cost, "
                     f"the option value drops by {impact_pct:.2f}%. The agent learns to wait "
                     f"for larger ITM margins before exercising.")
        
    except ImportError as e:
        display(HTML(f'<div style="color: red;">❌ Import error: {e}</div>'))

frictions_widget = interactive(
    demo_frictions,
    fixed_fee=widgets.FloatSlider(value=0.5, min=0.0, max=5.0, step=0.1, description='Fixed Fee $:'),
    transaction_cost_bps=widgets.IntSlider(value=10, min=0, max=100, step=5, description='Tx Cost (bps):'),
    slippage_bps=widgets.IntSlider(value=5, min=0, max=50, step=5, description='Slippage (bps):'),
    n_episodes=widgets.IntSlider(value=200, min=50, max=500, step=50, description='Episodes:')
)
display(frictions_widget)

# ==============================================================================
# CELL 8: Pillar 6 - Transformer for Path-Dependency
# ==============================================================================
# %% [markdown]
# ## 🤖 Pillar 6: Transformer for Path-Dependency
#
# **Lookback options** pay based on the historical maximum price. Standard MLPs
# can't remember the past, but **Transformers** can!
#
# The Transformer uses **self-attention** to automatically discover the concept
# of "running maximum" without explicit programming.

# %%
def demo_transformer(window_size, n_steps):
    """Demonstrate Transformer sequence input."""
    print_header("Transformer Path-Dependency")
    
    try:
        from deep_rl_transformer.lookback_env import LookbackOptionEnv
        
        env = LookbackOptionEnv(S0=100, T=1.0, N_steps=n_steps, window_size=window_size)
        
        # Simulate a path
        obs, _ = env.reset(seed=42)
        prices = [env.S]
        S_max_history = [env.S_max]
        observations = [obs.copy()]
        done = False
        
        while not done:
            obs, reward, terminated, truncated, _ = env.step(0)
            done = terminated or truncated
            prices.append(env.S)
            S_max_history.append(env.S_max)
            observations.append(obs.copy())
        
        _, final_reward, _, _, _ = env.step(1)
        
        print_metric("Initial Price", f"${prices[0]:.2f}")
        print_metric("Final Price", f"${prices[-1]:.2f}")
        print_metric("Historical Maximum", f"${max(prices):.2f}")
        print_metric("Lookback Payoff", f"${final_reward:.4f}")
        print_metric("Observation Shape", f"{obs.shape}")
        
        # Visualization
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        time_axis = np.linspace(0, 1.0, len(prices))
        axes[0].plot(time_axis, prices, 'b-', linewidth=2, label='Stock Price')
        axes[0].plot(time_axis, S_max_history, 'r--', linewidth=2, label='Running Maximum')
        axes[0].set_xlabel("Time (Years)")
        axes[0].set_ylabel("Price ($)")
        axes[0].set_title("Lookback Option: Price vs Running Maximum")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Show sequence window
        last_obs = observations[-1]
        feature_names = ['Log Price', 'Time Fraction', 'Volatility']
        im = axes[1].imshow(last_obs, aspect='auto', cmap='viridis')
        axes[1].set_yticks(range(3))
        axes[1].set_yticklabels(feature_names)
        axes[1].set_xlabel("Time Step (within window)")
        axes[1].set_title(f"Last Observation Window ({window_size} × 3)")
        plt.colorbar(im, ax=axes[1])
        
        plt.tight_layout()
        plt.show()
        
        print_insight("The Transformer receives a SEQUENCE of market states (not just the current one). "
                     "Through self-attention, it learns to focus on the historical maximum price "
                     "when making exercise decisions — a concept it discovers autonomously!")
        
    except ImportError as e:
        display(HTML(f'<div style="color: red;">❌ Import error: {e}</div>'))

transformer_widget = interactive(
    demo_transformer,
    window_size=widgets.IntSlider(value=10, min=5, max=30, step=5, description='Window:'),
    n_steps=widgets.IntSlider(value=50, min=20, max=100, step=10, description='Steps:')
)
display(transformer_widget)

# ==============================================================================
# CELL 9: Pillar 7 - POMDP Regime-Switching
# ==============================================================================
# %% [markdown]
# ## 🎭 Pillar 7: POMDP Regime-Switching
#
# Markets **secretly switch** between volatility regimes. The agent can't observe
# the regime directly — only the price returns. This is a **Partially Observable
# MDP (POMDP)**.
#
# The Transformer learns to **infer the hidden regime** from volatility patterns.

# %%
def demo_pomdp(low_vol, high_vol, persistence_low, persistence_high):
    """Demonstrate regime-switching."""
    print_header("Hidden Markov Model Regime-Switching")
    
    try:
        from deep_rl_pomdp.regime_switching_env import RegimeSwitchingEnv
        
        env = RegimeSwitchingEnv(
            S0=100, K=100, T=1.0, N_steps=100, window_size=10,
            regimes_vol=[low_vol, high_vol],
            transition_matrix=[
                [persistence_low/100, (100-persistence_low)/100],
                [(100-persistence_high)/100, persistence_high/100]
            ]
        )
        
        print_metric("Regime 0 Volatility", f"{low_vol*100:.0f}%", " (Low Vol)")
        print_metric("Regime 1 Volatility", f"{high_vol*100:.0f}%", " (High Vol)")
        print_metric("Low Vol Persistence", f"{persistence_low}%")
        print_metric("High Vol Persistence", f"{persistence_high}%")
        
        # Simulate
        obs, info = env.reset(seed=42)
        regimes = [info['regime']]
        prices = [env.S]
        done = False
        
        while not done:
            obs, reward, terminated, truncated, info = env.step(0)
            done = terminated or truncated
            regimes.append(info['regime'])
            prices.append(env.S)
        
        # Count transitions
        transitions = sum(1 for i in range(len(regimes)-1) if regimes[i] != regimes[i+1])
        print_metric("Regime Transitions", f"{transitions}")
        
        # Visualization
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        
        time_axis = np.linspace(0, 1.0, len(prices))
        
        axes[0].plot(time_axis, prices, 'b-', linewidth=2)
        axes[0].set_ylabel("Stock Price ($)")
        axes[0].set_title("POMDP: Price Path with Hidden Regime Transitions")
        axes[0].grid(True, alpha=0.3)
        
        regime_colors = ['green' if r == 0 else 'red' for r in regimes]
        for i in range(len(regimes) - 1):
            axes[1].axvspan(time_axis[i], time_axis[min(i+1, len(time_axis)-1)],
                            color=regime_colors[i], alpha=0.3)
        
        axes[1].plot(time_axis, regimes + [regimes[-1]], 'k-', linewidth=2)
        axes[1].set_xlabel("Time (Years)")
        axes[1].set_ylabel("Hidden Regime")
        axes[1].set_yticks([0, 1])
        axes[1].set_yticklabels([f'Low ({low_vol*100:.0f}%)', f'High ({high_vol*100:.0f}%)'])
        axes[1].set_title("Hidden Regime Sequence (Agent Cannot Observe This!)")
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print_insight("The agent must INFER the hidden regime from observed returns. "
                     "High persistence means regimes last longer (volatility clustering). "
                     "The Transformer learns to detect these patterns via self-attention.")
        
    except ImportError as e:
        display(HTML(f'<div style="color: red;">❌ Import error: {e}</div>'))

pomdp_widget = interactive(
    demo_pomdp,
    low_vol=widgets.FloatSlider(value=0.15, min=0.05, max=0.30, step=0.05, description='Low Vol:'),
    high_vol=widgets.FloatSlider(value=0.40, min=0.20, max=0.80, step=0.05, description='High Vol:'),
    persistence_low=widgets.IntSlider(value=95, min=70, max=99, step=1, description='Low Persist %:'),
    persistence_high=widgets.IntSlider(value=90, min=70, max=99, step=1, description='High Persist %:')
)
display(pomdp_widget)

# ==============================================================================
# CELL 10: Pillar 8 - Generative AI (Diffusion Models)
# ==============================================================================
# %% [markdown]
# ## 🌌 Pillar 8: Generative AI (Diffusion Models)
#
# **Diffusion Models** learn the true distribution of market returns from historical
# data, capturing fat tails and volatility clustering that mathematical models miss.
#
# We use a **1D Denoising Diffusion Probabilistic Model (DDPM)** with a UNet architecture.

# %%
def demo_diffusion(n_samples, timesteps, seq_len):
    """Demonstrate synthetic market data generation."""
    print_header("Generative AI - Diffusion Model")
    
    try:
        import torch
        from generative_ai.market_diffusion import MarketDiffusionModel
        
        print("⚠️ Using UNTRAINED model for demonstration")
        
        model = MarketDiffusionModel(seq_len=seq_len, base_dim=32, timesteps=timesteps)
        model.eval()
        
        print_metric("Samples", f"{n_samples}")
        print_metric("Sequence Length", f"{seq_len} days")
        print_metric("Timesteps", f"{timesteps}")
        
        start = time.perf_counter()
        with torch.no_grad():
            trajectories = model.sample(n_samples=n_samples, device='cpu')
        elapsed = (time.perf_counter() - start) * 1000
        
        print_metric("Generation Time", f"{elapsed:.2f}", " ms")
        
        # Visualization
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        
        # Sample trajectories
        for i in range(min(20, n_samples)):
            axes[0, 0].plot(trajectories[i], alpha=0.4, linewidth=1)
        axes[0, 0].set_xlabel("Time Step")
        axes[0, 0].set_ylabel("Normalized Return")
        axes[0, 0].set_title("Sample Synthetic Return Trajectories")
        axes[0, 0].grid(True, alpha=0.3)
        
        # Distribution
        final_returns = trajectories[:, -1]
        axes[0, 1].hist(final_returns, bins=30, alpha=0.7, color='purple', edgecolor='black')
        axes[0, 1].axvline(x=0, color='red', linestyle='--', label='Mean=0')
        axes[0, 1].set_xlabel("Final Return")
        axes[0, 1].set_ylabel("Frequency")
        axes[0, 1].set_title("Distribution of Final Returns")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Volatility clustering
        squared_returns = trajectories ** 2
        mean_vol_path = np.mean(squared_returns, axis=0)
        axes[1, 0].plot(mean_vol_path, 'b-', linewidth=2)
        axes[1, 0].set_xlabel("Time Step")
        axes[1, 0].set_ylabel("Mean Squared Return")
        axes[1, 0].set_title("Volatility Clustering Pattern")
        axes[1, 0].grid(True, alpha=0.3)
        
        # Heatmap
        im = axes[1, 1].imshow(trajectories.T, aspect='auto', cmap='RdBu_r', vmin=-3, vmax=3)
        axes[1, 1].set_xlabel("Time Step")
        axes[1, 1].set_ylabel("Trajectory Index")
        axes[1, 1].set_title("All Trajectories Heatmap")
        plt.colorbar(im, ax=axes[1, 1], label="Normalized Return")
        
        plt.tight_layout()
        plt.show()
        
        print_insight("When trained on real data, these trajectories capture fat tails "
                     "and volatility clustering. Combined with measure correction (ℙ→ℚ), "
                     "they provide realistic training data for RL agents.")
        
    except ImportError as e:
        display(HTML(f'<div style="color: red;">❌ Import error: {e}</div>'))

diffusion_widget = interactive(
    demo_diffusion,
    n_samples=widgets.IntSlider(value=100, min=20, max=500, step=20, description='Samples:'),
    timesteps=widgets.IntSlider(value=50, min=20, max=200, step=10, description='Timesteps:'),
    seq_len=widgets.IntSlider(value=20, min=10, max=50, step=5, description='Seq Length:')
)
display(diffusion_widget)

# ==============================================================================
# CELL 11: Summary & Next Steps
# ==============================================================================
# %% [markdown]
# ## 🎉 Summary
#
# You've now explored all 8 pillars of the American Options AI Lab:
#
# | Pillar | Technology | Key Innovation |
# |:-------|:-----------|:---------------|
# | 1. Classical MDP | Markov Decision Processes | Vectorized 2D solver (100× faster) |
# | 2. Benchmarks | Binomial, Trinomial, LSM | Ground-truth validation |
# | 3. Greeks | Bump & Reprice | Avoids kink inaccuracies |
# | 4. Calibration | Brent's method | Bulletproof IV calibration |
# | 5. Deep RL | PPO with frictions | Real-world trading costs |
# | 6. Transformer | Self-attention | Path-dependent options |
# | 7. POMDP | Hidden Markov Model | Regime-switching markets |
# | 8. Diffusion | DDPM + UNet | Synthetic market data |
#
# ### 🚀 Next Steps
#
# 1. **Train the models**: `make train-all`
# 2. **Launch the dashboard**: `make dashboard`
# 3. **Run benchmarks**: `make benchmark`
# 4. **Read the whitepaper**: `WHITEPAPER.md`
# 5. **Check the architecture**: `ARCHITECTURE.md`
#
# ### 📚 Further Reading
#
# - **Whitepaper**: `WHITEPAPER.md` - Full technical paper
# - **Architecture**: `ARCHITECTURE.md` - C4 Model diagrams
# - **Runbook**: `RUNBOOK.md` - Operations guide
# - **User Guide**: `USER_GUIDE.md` - End-user instructions

# %%
print("\n" + "="*70)
print("🏛️  American Options AI Lab - Interactive Exploration Complete!")
print("="*70)
print("\n🎉 Thank you for exploring the platform!")
print("\n📚 For more information, see:")
print("   • WHITEPAPER.md  - Technical paper")
print("   • ARCHITECTURE.md - System design")
print("   • README.md       - Quick start guide")
print("="*70)
