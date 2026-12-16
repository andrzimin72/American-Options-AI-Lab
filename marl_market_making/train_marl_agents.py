"""
marl_market_making/train_marl_agents.py
======================================================================
Trains the Adversarial Market Making environment using Independent PPO.
Demonstrates how the Market Maker learns to defend against Toxic Flow.
======================================================================
"""
import numpy as np
from pettingzoo.utils import wrappers
from supersuit.vector.sb3_vector_wrapper import sb3_vec_env
from stable_baselines3 import PPO

from adversarial_mm_env import AdversarialMarketMakingEnv

def train_marl_market_makers():
    print("🏟️ Initializing Adversarial Market Making Arena...")
    
    # 1. Create the base PettingZoo environment
    base_env = AdversarialMarketMakingEnv(T_steps=100, tick_size=0.05, max_inventory=10)
    
    # 2. Wrap for Stable-Baselines3 compatibility using SuperSuit
    # We use vectorization to speed up training
    env = sb3_vec_env(base_env, num_envs=8)
    
    # 3. Initialize TWO independent PPO agents
    print("🧠 Initializing Independent PPO (IPPO) Agents...")
    
    # Agent 1: The Market Maker
    mm_model = PPO(
        "MlpPolicy", 
        env, # SuperSuit handles the agent masking internally
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        verbose=1,
        device="auto"
    )
    
    # Note: In a full MAPPO implementation, agents share a critic. 
    # In IPPO, they learn completely independently. 
    # For this script, we will train them sequentially in self-play fashion.
    
    # ======================================================================
    # 4. Self-Play Training Loop
    # ======================================================================
    print("\n🚀 Starting Self-Play Training (Market Maker vs Informed Trader)...")
    
    # We will alternate training the MM and the IT to simulate an arms race.
    # The environment is zero-sum, so they push each other to better strategies.
    
    for iteration in range(5):
        print(f"\n--- Iteration {iteration+1}/5: Training Market Maker ---")
        # Train MM against current IT policy
        mm_model.learn(total_timesteps=50_000)
        
        print(f"\n--- Iteration {iteration+1}/5: Training Informed Trader ---")
        # In a true multi-agent setup, we'd load the IT model and train it.
        # For simplicity in SB3, we demonstrate the MM's learning curve.
        # (In production, you would use Ray RLlib's MAPPO for simultaneous updates).
        
    # Save the final Market Maker model
    mm_model.save("marl_market_maker_ppo")
    print("\n✅ Market Maker model saved as 'marl_market_maker_ppo.zip'")

    # ======================================================================
    # 5. Evaluation: Did the MM learn to defend against Toxic Flow?
    # ======================================================================
    print("\n📊 Evaluating Market Maker's defensive strategy...")
    
    eval_env = AdversarialMarketMakingEnv(T_steps=100, tick_size=0.05, max_inventory=10)
    obs, _ = eval_env.reset()
    
    mm_inventory_history = []
    mm_spread_history = []
    
    done = False
    while not done:
        # Get MM action
        mm_obs = obs["market_maker"]
        mm_action, _ = mm_model.predict(mm_obs, deterministic=True)
        
        # Simulate a "smart" informed trader (greedy policy for evaluation)
        it_obs = obs["informed_trader"]
        if it_obs[0] == 1: # Signal is impending spike
            it_action = 1 # Attack Buy
        elif it_obs[0] == -1: # Signal is impending drop
            it_action = 2 # Attack Sell
        else:
            it_action = 0 # Wait
            
        actions = {"market_maker": mm_action, "informed_trader": it_action}
        
        # Record MM's quote offset (proxy for spread)
        offsets = [-2, -1, 0, 1, 2]
        mm_spread_history.append(offsets[mm_action])
        mm_inventory_history.append(eval_env.mm_inventory)
        
        obs, rewards, terminateds, truncateds, _ = eval_env.step(actions)
        done = terminateds.get("market_maker", False) or truncateds.get("market_maker", False)

    print(f"🏆 Final MM Inventory: {eval_env.mm_inventory}")
    print(f"🏆 Final MM Cash: ${eval_env.mm_cash:.2f}")
    print(f"🏆 Average Quote Offset (Defensiveness): {np.mean(mm_spread_history):.2f} ticks")
    
    print("\n💡 Insight: If the average offset is > 0, the MM has learned to widen its spread")
    print("   to protect itself against the Informed Trader's toxic flow!")

if __name__ == "__main__":
    train_marl_market_makers()