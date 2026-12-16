"""
Step 3: Benchmarking Deep RL vs. Traditional MDP vs. Binomial Tree
Compares Pricing Accuracy and Inference Speed.
"""
import time
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

# 1. Import the Custom RL Environment
from option_env import AmericanOptionEnv

# 2. Import the Traditional Models from your original project
from american_option_mdp.pricers import american_option_mdp
from american_option_mdp_v1 import binomial_american

# ======================================================================
# 1. Helper: Evaluate RL Agent Price via Monte Carlo
# ======================================================================
def evaluate_rl_price(model, env_params, n_episodes=2000):
    """Runs the RL agent and returns the average discounted payoff."""
    env = AmericanOptionEnv(**env_params)
    total_payoffs = []
    
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0.0
        discount = 1.0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += discount * reward
            discount *= np.exp(-env.r * env.dt)
            
        total_payoffs.append(episode_reward)
        
    return np.mean(total_payoffs)

# ======================================================================
# 2. Market Parameters (Frictionless GBM for direct comparison)
# ======================================================================
S0_base, K, T = 100.0, 100.0, 1.0
r, q = 0.05, 0.02
sigma = 0.20
N_steps = 50

# Frictionless GBM Environment
env_params = {
    "S0": S0_base, "K": K, "T": T, "r": r, "q": q, "N_steps": N_steps,
    "option_type": "put", "vol_model": "gbm",
    "transaction_cost_pct": 0.0, "slippage_pct": 0.0, "fixed_fee": 0.0
}

# Load the trained PPO model
print("🧠 Loading Trained Deep RL Agent...")
# (Ensure this matches the filename you saved in Step 2)
model = PPO.load("ppo_american_option_gbm") 

# ======================================================================
# 3. Benchmark A: Pricing Accuracy across different Moneyness levels
# ======================================================================
print("\n📊 Running Accuracy Benchmarks across different Stock Prices...")
test_prices = np.linspace(80, 120, 15)

results = {"S0": [], "Binomial": [], "MDP": [], "RL": []}

for test_S0 in test_prices:
    results["S0"].append(test_S0)
    current_env_params = env_params.copy()
    current_env_params["S0"] = test_S0
    
    # 1. Binomial Tree (Exact Ground Truth)
    binom_price = binomial_american(test_S0, K, T, r, q, sigma, N_steps, 'put')
    results["Binomial"].append(binom_price)
    
    # 2. Traditional 1D MDP (From your original pricers.py)
    mdp_res = american_option_mdp(test_S0, K, T, r, q, sigma, N_steps, 'put', N_states=200)
    results["MDP"].append(mdp_res["price"])
    
    # 3. Deep RL Agent
    rl_price = evaluate_rl_price(model, current_env_params, n_episodes=1000)
    results["RL"].append(rl_price)

# Calculate Errors (Relative to Binomial Ground Truth)
results["MDP_Error_%"] = [abs(m - b) / b * 100 for m, b in zip(results["MDP"], results["Binomial"])]
results["RL_Error_%"] = [abs(r - b) / b * 100 for r, b in zip(results["RL"], results["Binomial"])]

# ======================================================================
# 4. Benchmark B: Inference Speed (Time to price 1 option)
# ======================================================================
print("\n⏱️ Running Speed Benchmarks...")

# 1. Binomial Speed
start = time.perf_counter()
for _ in range(100):
    binomial_american(S0_base, K, T, r, q, sigma, N_steps, 'put')
binom_time_ms = (time.perf_counter() - start) / 100 * 1000

# 2. MDP Speed
start = time.perf_counter()
for _ in range(10): # MDP is slower, so we run fewer iterations
    american_option_mdp(S0_base, K, T, r, q, sigma, N_steps, 'put', N_states=200)
mdp_time_ms = (time.perf_counter() - start) / 10 * 1000

# 3. RL Speed (Forward pass through Neural Network)
obs, _ = AmericanOptionEnv(**env_params).reset()
start = time.perf_counter()
for _ in range(10000):
    model.predict(obs, deterministic=True)
rl_time_ms = (time.perf_counter() - start) / 10000 * 1000

# ======================================================================
# 5. Print Results Summary
# ======================================================================
print("\n" + "="*60)
print("🏆 BENCHMARK RESULTS SUMMARY (At-The-Money: S0=100)")
print("="*60)
print(f"{'MODEL':<25} | {'PRICE ($)':<12} | {'ERROR (%)':<12} | {'SPEED (ms)':<12}")
print("-" * 60)
print(f"{'Binomial Tree (Truth)':<25} | ${results['Binomial'][7]:<11.4f} | {'0.0000%':<12} | {binom_time_ms:<12.4f}")
print(f"{'Traditional 1D MDP':<25} | ${results['MDP'][7]:<11.4f} | {results['MDP_Error_%'][7]:<11.4f}% | {mdp_time_ms:<12.4f}")
print(f"{'Deep RL Agent (PPO)':<25} | ${results['RL'][7]:<11.4f} | {results['RL_Error_%'][7]:<11.4f}% | {rl_time_ms:<12.6f}")
print("="*60)

# ======================================================================
# 6. Visualization: Accuracy & Error Surface
# ======================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))

# Plot 1: Option Prices
ax1.plot(results["S0"], results["Binomial"], 'k-', linewidth=3, label='Binomial Tree (Ground Truth)')
ax1.plot(results["S0"], results["MDP"], 'b--', linewidth=2, label='Traditional 1D MDP')
ax1.plot(results["S0"], results["RL"], 'o', color='purple', markersize=6, label='Deep RL (PPO)')
ax1.axvline(x=K, color='red', linestyle=':', alpha=0.7, label=f'Strike (K={K})')
ax1.set_title('Pricing Accuracy: Deep RL vs. Traditional MDP vs. Binomial', fontsize=14)
ax1.set_ylabel('American Put Option Price ($)', fontsize=12)
ax1.legend(fontsize=11)
ax1.grid(True, linestyle='--', alpha=0.6)

# Plot 2: Relative Pricing Error
ax2.plot(results["S0"], results["MDP_Error_%"], 'b--', linewidth=2, marker='s', label='1D MDP Error')
ax2.plot(results["S0"], results["RL_Error_%"], 'o-', color='purple', linewidth=2, markersize=6, label='Deep RL Error')
ax2.axvline(x=K, color='red', linestyle=':', alpha=0.7, label=f'Strike (K={K})')
ax2.set_title('Relative Pricing Error (% vs. Binomial Ground Truth)', fontsize=14)
ax2.set_xlabel('Initial Stock Price ($S_0$)', fontsize=12)
ax2.set_ylabel('Relative Error (%)', fontsize=12)
ax2.legend(fontsize=11)
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig("rl_vs_mdp_benchmark.png", dpi=300)
plt.show()

print("\n✅ Step 3 Complete! Benchmarking finished.")