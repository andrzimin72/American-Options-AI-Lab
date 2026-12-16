"""
marl_market_making/adversarial_mm_env.py
======================================================================
Multi-Agent Adversarial Market Making Environment (PettingZoo).
Agent 1: Market Maker (Maximizes wealth, manages inventory).
Agent 2: Informed Trader (Minimizes MM wealth, exploits adverse selection).
======================================================================
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv
from typing import Dict, Any

class AdversarialMarketMakingEnv(ParallelEnv):
    metadata = {"render_modes": [], "name": "adversarial_mm_v0"}

    def __init__(self, T_steps=100, tick_size=0.01, max_inventory=10):
        super().__init__()
        self.T_steps = T_steps
        self.tick_size = tick_size
        self.max_inventory = max_inventory
        
        # Define the agents
        self.possible_agents = ["market_maker", "informed_trader"]
        self.agents = self.possible_agents[:]
        
        # Action Spaces
        # MM chooses quote offset: [-2, -1, 0, 1, 2] ticks away from fair value
        self.action_spaces = {
            "market_maker": spaces.Discrete(5), 
            # Informed trader chooses: [0: Wait, 1: Attack Buy, 2: Attack Sell]
            "informed_trader": spaces.Discrete(3) 
        }
        
        # Observation Spaces: [inventory, cash, mid_price, time_remaining, volatility]
        obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)
        self.observation_spaces = {agent: obs_space for agent in self.possible_agents}

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        self.t = 0
        
        # Market Maker State
        self.mm_inventory = 0
        self.mm_cash = 0.0
        
        # Market State (Random Walk with occasional jumps)
        self.mid_price = 100.0
        self.price_history = [self.mid_price]
        self.hidden_signal = 0 # 0: neutral, 1: impending drop, -1: impending spike
        
        return {agent: self._get_obs(agent) for agent in self.agents}, {}

    def _get_obs(self, agent):
        time_frac = (self.T_steps - self.t) / self.T_steps
        vol = np.std(np.diff(self.price_history[-10:])) if len(self.price_history) > 10 else 0.0
        
        if agent == "market_maker":
            return np.array([
                self.mm_inventory / self.max_inventory, 
                self.mm_cash / 100.0, 
                self.mid_price / 100.0, 
                time_frac, 
                vol
            ], dtype=np.float32)
        else: # Informed trader observes the hidden signal + price
            return np.array([
                self.hidden_signal, 
                self.mid_price / 100.0, 
                time_frac, 
                vol,
                0.0 # Padding to match shape
            ], dtype=np.float32)

    def step(self, actions):
        if not self.agents:
            return {}, {}, {}, {}, {}

        # 1. Market Maker Action: Set Quotes
        mm_offset_idx = actions["market_maker"]
        offsets = [-2, -1, 0, 1, 2]
        quote_offset = offsets[mm_offset_idx] * self.tick_size
        
        # MM quotes: Bid is below mid, Ask is above mid. 
        # Offset shifts both (negative offset = wider spread / more defensive)
        bid_price = self.mid_price - 0.05 - max(0, -quote_offset)
        ask_price = self.mid_price + 0.05 + max(0, quote_offset)

        # 2. Informed Trader Action: Attack or Wait
        it_action = actions["informed_trader"]
        
        mm_reward = 0.0
        it_reward = 0.0
        
        # Execution Logic
        if it_action == 1: # Attack Buy (Hits MM's Ask)
            self.mm_inventory -= 1
            self.mm_cash += ask_price
            it_reward -= ask_price # IT pays the ask
        elif it_action == 2: # Attack Sell (Hits MM's Bid)
            self.mm_inventory += 1
            self.mm_cash -= bid_price
            it_reward += bid_price # IT receives the bid

        # 3. Market Dynamics (Price Evolution)
        # 10% chance of a regime shift (generating the hidden signal)
        if np.random.rand() < 0.10:
            self.hidden_signal = np.random.choice([-1, 0, 1], p=[0.4, 0.2, 0.4])
            
        # Price moves based on the hidden signal (Adverse Selection!)
        shock = np.random.normal(0, 0.05)
        if self.hidden_signal == 1:
            shock += 0.30 # Impending spike
        elif self.hidden_signal == -1:
            shock -= 0.30 # Impending drop
            
        self.mid_price += shock
        self.mid_price = max(self.mid_price, 1.0) # Prevent negative prices
        self.price_history.append(self.mid_price)
        
        # 4. Calculate Rewards (Mark-to-Market Wealth)
        mm_wealth = self.mm_cash + self.mm_inventory * self.mid_price
        
        # MM Reward: Change in wealth - Inventory Risk Penalty
        # The penalty forces the MM to widen spreads when inventory is high
        inventory_penalty = 0.01 * (self.mm_inventory ** 2)
        mm_reward = mm_wealth - inventory_penalty 
        
        # IT Reward: Negative of MM's wealth change (Zero-sum game)
        # We use a simple PnL for the IT based on the shock it captured
        it_reward = - (shock * self.mm_inventory) 

        self.t += 1
        
        # 5. Check Termination
        terminated = self.t >= self.T_steps or abs(self.mm_inventory) > self.max_inventory
        truncated = False
        
        if terminated:
            # Terminal reward: Liquidate inventory at mid price (with a small penalty)
            liquidation_value = self.mm_inventory * self.mid_price - 0.10 * abs(self.mm_inventory)
            mm_reward = self.mm_cash + liquidation_value - inventory_penalty
            it_reward = -mm_reward # Zero-sum termination
            
            self.agents = []

        rewards = {"market_maker": mm_reward, "informed_trader": it_reward}
        terminateds = {agent: terminated for agent in self.possible_agents}
        truncateds = {agent: truncated for agent in self.possible_agents}
        infos = {agent: {} for agent in self.possible_agents}
        
        obs = {agent: self._get_obs(agent) for agent in self.agents} if self.agents else {}

        return obs, rewards, terminateds, truncateds, infos