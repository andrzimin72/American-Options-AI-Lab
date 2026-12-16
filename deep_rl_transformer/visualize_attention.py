"""
deep_rl_transformer/visualize_attention.py
======================================================================
Explainable AI (XAI) Script.
Extracts and visualizes the Transformer's Attention Weights to prove 
that the AI autonomously discovered the concept of a "Historical Maximum".
======================================================================
"""
import numpy as np
import matplotlib.pyplot as plt
import torch as th
from stable_baselines3 import PPO

from lookback_env import LookbackOptionEnv
from transformer_extractor import TransformerExtractor

def visualize_attention():
    """
    Runs a single market path, captures the attention weights at the 
    moment of exercise, and plots them against the historical price path.
    """
    # ======================================================================
    # 1. Load the trained Transformer Agent
    # ======================================================================
    print("🧠 Loading trained Transformer Agent...")
    model = PPO.load("ppo_lookback_transformer")

    # Create environment
    env = LookbackOptionEnv(S0=100.0, T=1.0, r=0.05, q=0.02, N_steps=50, sigma=0.20, window_size=10)
    obs, _ = env.reset()
    done = False

    # Tracking variables
    prices = []
    attention_history = []

    # ======================================================================
    # 2. Run Episode & Extract Attention Weights
    # ======================================================================
    print("📊 Simulating market path and extracting attention weights...")
    while not done:
        # Convert observation to PyTorch tensor (add batch dimension)
        obs_tensor = th.tensor(obs, dtype=th.float32).unsqueeze(0)
        
        # Extract the feature extractor from the SB3 policy
        extractor = model.policy.pi_features_extractor
        
        # Forward pass to trigger the attention weight capture
        with th.no_grad():
            _ = extractor(obs_tensor)
            
            # Get attention weights from the LAST layer
            # Shape: (batch_size, seq_len, seq_len) 
            # We want the attention from the CURRENT token (last in sequence) to all past tokens
            current_attn = extractor.blocks[-1].attn_weights[0, -1, :].detach().cpu().numpy()
            
        # Get AI's decision
        action, _ = model.predict(obs, deterministic=True)
        
        # Store data
        prices.append(env.S)
        attention_history.append(current_attn)
        
        # Step environment
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

    # ======================================================================
    # 3. Visualize the "Thought Process" at the Moment of Exercise
    # ======================================================================
    print("\n🎨 Plotting Attention Weights vs. Historical Prices...")

    # We look at the final decision (the moment the AI chose to EXERCISE)
    final_attn = attention_history[-1]
    price_window = prices[-env.window_size:]
    time_axis = np.arange(-env.window_size + 1, 1) # e.g., -9 to 0

    fig, ax1 = plt.subplots(figsize=(12, 6))

    # --- Plot 1: Stock Price Path ---
    color_price = 'tab:blue'
    ax1.set_xlabel('Time Step (Relative to Exercise Decision)', fontsize=12)
    ax1.set_ylabel('Stock Price ($)', color=color_price, fontsize=12)
    ax1.plot(time_axis, price_window, color=color_price, marker='o', linewidth=2, markersize=6, label='Stock Price Path')
    ax1.tick_params(axis='y', labelcolor=color_price)

    # Highlight the true historical maximum in the window
    max_idx = np.argmax(price_window)
    ax1.axvline(x=time_axis[max_idx], color='red', linestyle='--', linewidth=2, alpha=0.8, 
                label=f'True Historical Max (Step {time_axis[max_idx]})')

    # --- Plot 2: Attention Weights (The AI's Focus) ---
    ax2 = ax1.twinx()
    color_attn = 'tab:purple'
    ax2.set_ylabel('Transformer Attention Weight', color=color_attn, fontsize=12)
    ax2.bar(time_axis, final_attn, color=color_attn, alpha=0.6, label='AI Attention to Past Prices')
    ax2.tick_params(axis='y', labelcolor=color_attn)

    # Final formatting
    plt.title('Transformer Interpretability: Did the AI find the Historical Max?', fontsize=14, fontweight='bold')
    fig.tight_layout()
    
    save_path = "transformer_attention_interpretability.png"
    plt.savefig(save_path, dpi=300)
    print(f"✅ Visualization saved to {save_path}")
    plt.show()

if __name__ == "__main__":
    visualize_attention()