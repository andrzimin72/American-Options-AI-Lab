"""
deep_rl_pomdp/train_pomdp_agent.py
======================================================================
Training Pipeline for the POMDP (Regime-Switching) Agent.
Uses the Transformer from Avenue 3 to infer the hidden HMM regime 
from the sequence of observed log-returns.
======================================================================
"""
import sys
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from regime_switching_env import RegimeSwitchingEnv

# Import the Transformer Extractor from our previous NLP bridge!
# (Ensure your Python path can find the deep_rl_transformer folder)
sys.path.append('../deep_rl_transformer')
from transformer_extractor import TransformerExtractor

def train_pomdp_agent():
    """
    Trains a PPO agent to price American options under hidden regime-switching.
    """
    # ======================================================================
    # 1. Environment Setup (The Hidden Markov Model)
    # ======================================================================
    print("🏗️ Initializing POMDP Regime-Switching Environment...")
    env = RegimeSwitchingEnv(
        S0=100.0, K=100.0, T=1.0, r=0.05, q=0.02, 
        N_steps=50, option_type="put", window_size=10,
        regimes_vol=[0.15, 0.40],             # 15% vs 40% Volatility
        transition_matrix=[[0.95, 0.05],      # Low Vol stays Low Vol 95% of the time
                           [0.10, 0.90]]      # High Vol stays High Vol 90% of the time
    )
    
    vec_env = make_vec_env(lambda: env, n_envs=4)

    # ======================================================================
    # 2. Transformer Agent Setup (Solving the POMDP)
    # ======================================================================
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
        # Reusing the Transformer to infer the hidden regime!
        policy_kwargs=dict(
            features_extractor_class=TransformerExtractor,
            features_extractor_kwargs=dict(features_dim=64),
            net_arch=[64, 64]
        )
    )

    # ======================================================================
    # 3. Training
    # ======================================================================
    print("\n🚀 Training POMDP Agent to infer hidden regimes...")
    model.learn(total_timesteps=300_000)
    
    model_path = "ppo_pomdp_regime_switching"
    model.save(model_path)
    print(f"✅ Model trained and saved as '{model_path}.zip'")

    # ======================================================================
    # 4. Evaluation: Did the AI learn to detect the regimes?
    # ======================================================================
    print("\n📊 Evaluating Agent's regime detection...")
    eval_env = RegimeSwitchingEnv(
        S0=100.0, K=100.0, T=1.0, r=0.05, q=0.02, N_steps=50, 
        option_type="put", window_size=10,
        regimes_vol=[0.15, 0.40], transition_matrix=[[0.95, 0.05], [0.10, 0.90]]
    )

    exercises_in_low_vol = 0
    exercises_in_high_vol = 0
    total_episodes = 1000

    for _ in range(total_episodes):
        obs, info = eval_env.reset()
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
            
            if action == 1: # If the agent exercised
                if info["regime"] == 0:
                    exercises_in_low_vol += 1
                else:
                    exercises_in_high_vol += 1

    print(f"🏆 Total Exercises in Low Vol Regime: {exercises_in_low_vol}")
    print(f"🏆 Total Exercises in High Vol Regime: {exercises_in_high_vol}")
    print("(Note: A smart agent will exercise LESS in high volatility to capture the volatility premium!)")

if __name__ == "__main__":
    train_pomdp_agent()