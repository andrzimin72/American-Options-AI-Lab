"""
deep_rl_standard/train_rl_agent.py
======================================================================
Training and Evaluation Pipeline for the Standard American Option 
Deep RL Agent (PPO). 

Features:
- Supports both Geometric Brownian Motion (GBM) and Heston Stochastic Volatility.
- Integrates Real-World Market Frictions (Deep Hedging).
- Maps the financial risk-free rate to the RL discount factor.
- Extracts and visualizes the learned early-exercise boundary.
======================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from option_env import AmericanOptionEnv

def train_and_evaluate():
    """
    Main execution block: Initializes the environment, trains the PPO agent,
    and evaluates the learned exercise boundary.
    """
    # ======================================================================
    # 1. Financial & Market Friction Hyperparameters
    # ======================================================================
    # Base Market Parameters
    S0, K, T = 100.0, 100.0, 1.0
    r, q = 0.05, 0.02
    N_steps = 50
    dt = T / N_steps

    # Heston Stochastic Volatility Parameters
    # (Note: If using GBM, v0 acts as the constant variance, e.g., 0.04 = 20% vol)
    v0, kappa, theta, xi, rho = 0.04, 2.0, 0.04, 0.3, -0.5

    # --- AVENUE 1: REAL-WORLD FRICTIONS (Deep Hedging) ---
    transaction_cost_pct = 0.001  # 10 bps (0.10%) proportional fee
    slippage_pct = 0.0005         # 5 bps (0.05%) market impact
    fixed_fee = 0.50              # $0.50 flat fee per exercise

    # ======================================================================
    # 2. Environment Initialization
    # ======================================================================
    print("🏗️ Initializing Friction-Aware Gymnasium Environment...")
    env = AmericanOptionEnv(
        S0=S0, K=K, T=T, r=r, q=q, N_steps=N_steps, 
        option_type="put", 
        vol_model="heston", # Change to "gbm" if you want constant volatility
        v0=v0, kappa=kappa, theta=theta, xi=xi, rho=rho,
        # Friction parameters
        transaction_cost_pct=transaction_cost_pct,
        slippage_pct=slippage_pct,
        fixed_fee=fixed_fee
    )

    # Stable-Baselines3 requires a vectorized environment for parallel training
    vec_env = make_vec_env(lambda: env, n_envs=4) 

    # ======================================================================
    # 3. Neural Network Agent Setup (PPO)
    # ======================================================================
    # CRITICAL: Map the financial risk-free rate to the RL discount factor.
    # This forces the Neural Network to value future money exactly as the 
    # risk-neutral pricing measure (Q) does.
    gamma_rl = np.exp(-r * dt)

    print("🧠 Initializing PPO Agent...")
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,     
        n_steps=2048,           # Rollout buffer size
        batch_size=128,         # Mini-batch size
        n_epochs=10,            # PPO epochs per update
        gamma=gamma_rl,         # <--- THE FINANCIAL DISCOUNT FACTOR
        gae_lambda=0.95,        # Generalized Advantage Estimation
        clip_range=0.2,         # PPO clipping parameter
        ent_coef=0.01,          # Slight entropy bonus to encourage exploration
        verbose=1,
        device="auto"           # Uses GPU if available, otherwise CPU
    )

    # ======================================================================
    # 4. Training the Agent
    # ======================================================================
    print("\n🚀 Starting Training... (Learning to navigate market frictions)")
    # Train for 200,000 timesteps. With 4 parallel envs, this is very fast.
    model.learn(total_timesteps=200_000)

    # Save the trained model
    model_path = "ppo_american_option_heston_frictions"
    model.save(model_path)
    print(f"✅ Model trained and saved as '{model_path}.zip'\n")

    # ======================================================================
    # 5. Evaluation: Extracting the Learned Exercise Boundary
    # ======================================================================
    print("📊 Evaluating the trained agent to map the Exercise Boundary...")

    # Create a single, non-vectorized env for clean evaluation
    eval_env = AmericanOptionEnv(
        S0=S0, K=K, T=T, r=r, q=q, N_steps=N_steps, 
        option_type="put", vol_model="heston",
        v0=v0, kappa=kappa, theta=theta, xi=xi, rho=rho,
        transaction_cost_pct=transaction_cost_pct,
        slippage_pct=slippage_pct,
        fixed_fee=fixed_fee
    )

    N_eval_episodes = 2000
    boundary_points_time = []
    boundary_points_price = []

    for _ in range(N_eval_episodes):
        obs, _ = eval_env.reset()
        done = False
        
        while not done:
            # Predict action (deterministic for evaluation)
            action, _states = model.predict(obs, deterministic=True)
            
            # If the AI chooses to EXERCISE, record the boundary point
            if action == 1:
                time_to_maturity = T - eval_env.t
                boundary_points_time.append(time_to_maturity)
                boundary_points_price.append(eval_env.S)
                break
                
            obs, reward, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated

    # ======================================================================
    # 6. Visualization: The Friction-Adjusted Boundary
    # ======================================================================
    print("\n🎨 Plotting the learned exercise boundary...")
    plt.figure(figsize=(10, 6))

    # Plot the scatter points of where the RL agent exercised
    if len(boundary_points_time) > 0:
        plt.scatter(
            boundary_points_time, boundary_points_price, 
            color='purple', alpha=0.3, s=15, label='RL Exercise Points'
        )

        # Overlay a smoothed line using a rolling median to show the clear boundary trend
        time_bins = np.linspace(0, T, 20)
        bin_indices = np.digitize(boundary_points_time, time_bins)
        smoothed_prices = []
        smoothed_times = []
        
        for i in range(1, len(time_bins)):
            mask = bin_indices == i
            if np.any(mask):
                smoothed_prices.append(np.median(np.array(boundary_points_price)[mask]))
                smoothed_times.append(time_bins[i])
                
        plt.plot(smoothed_times, smoothed_prices, 'r-', linewidth=3, label='Smoothed RL Boundary')

    plt.axhline(y=K, color='gray', linestyle='--', alpha=0.7, label=f'Strike Price (K={K})')
    plt.xlabel('Time to Maturity (Years)', fontsize=12)
    plt.ylabel('Stock Price ($)', fontsize=12)
    plt.title('Deep RL Learned Exercise Boundary (Heston + Market Frictions)', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()

    # Save and show
    plt.savefig("rl_exercise_boundary_frictions.png", dpi=300)
    plt.show()

    print("\n🎉 Training & Evaluation Complete!")


if __name__ == "__main__":
    train_and_evaluate()