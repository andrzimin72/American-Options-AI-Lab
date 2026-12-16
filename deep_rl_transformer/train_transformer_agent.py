"""
deep_rl_transformer/train_transformer_agent.py
======================================================================
Training Pipeline for the Transformer-based Deep RL Agent.
Uses PPO to learn the optimal exercise boundary for a Path-Dependent 
(Lookback) Option.
======================================================================
"""
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from lookback_env import LookbackOptionEnv
from transformer_extractor import TransformerExtractor

def train_transformer_agent():
    """
    Main execution block: Initializes the Lookback environment, 
    trains the PPO agent with a Transformer extractor, and evaluates it.
    """
    # ======================================================================
    # 1. Environment Setup
    # ======================================================================
    print("🏗️ Initializing Path-Dependent Lookback Environment...")
    env = LookbackOptionEnv(
        S0=100.0, T=1.0, r=0.05, q=0.02, 
        N_steps=50, sigma=0.20, window_size=10
    )
    
    # Vectorize for parallel training
    vec_env = make_vec_env(lambda: env, n_envs=4)

    # ======================================================================
    # 2. Transformer Agent Setup
    # ======================================================================
    # Financial discount factor
    dt = env.T / 50
    gamma_rl = np.exp(-env.r * dt)

    print("🧠 Initializing PPO Agent with Transformer Extractor...")
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        gamma=gamma_rl,
        verbose=1,
        device="auto",
        # --- THE NLP BRIDGE ---
        policy_kwargs=dict(
            features_extractor_class=TransformerExtractor,
            features_extractor_kwargs=dict(features_dim=64),
            net_arch=[64, 64] # Small MLP head on top of the Transformer output
        )
    )

    # ======================================================================
    # 3. Training
    # ======================================================================
    print("\n🚀 Training Transformer Agent to find the Lookback Exercise Boundary...")
    # Because Lookback options are complex, we train a bit longer
    model.learn(total_timesteps=300_000)
    
    model_path = "ppo_lookback_transformer"
    model.save(model_path)
    print(f"✅ Model trained and saved as '{model_path}.zip'")

    # ======================================================================
    # 4. Quick Evaluation
    # ======================================================================
    print("\n📊 Evaluating Agent...")
    eval_env = LookbackOptionEnv(S0=100.0, T=1.0, r=0.05, q=0.02, N_steps=50, sigma=0.20, window_size=10)

    total_payoffs = []
    for _ in range(1000):
        obs, _ = eval_env.reset()
        done = False
        episode_reward = 0.0
        discount = 1.0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = eval_env.step(action)
            done = terminated or truncated
            episode_reward += discount * reward
            discount *= np.exp(-eval_env.r * eval_env.dt)
            
        total_payoffs.append(episode_reward)

    avg_price = np.mean(total_payoffs)
    print(f"🏆 Average Lookback Option Price (Transformer RL): ${avg_price:.4f}")
    print("(Note: A standard European Lookback Put is ~$12.50. An American Lookback should be slightly higher due to early exercise premium!)")

if __name__ == "__main__":
    train_transformer_agent()