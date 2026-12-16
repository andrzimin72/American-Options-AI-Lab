"""
deep_rl_transformer/lookback_env.py
======================================================================
Custom Gymnasium Environment for an American Lookback Put Option.
Payoff = max(Historical_Max_Price - Current_Price, 0)
Observation is a 2D sequence (Window Size x Features) of past market states.
======================================================================
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from collections import deque
from typing import Dict, Any, Tuple

class LookbackOptionEnv(gym.Env):
    """
    Deep RL Environment for Path-Dependent (Lookback) Options.
    """
    metadata = {"render_modes": []}

    def __init__(
        self, 
        S0: float = 100.0, 
        T: float = 1.0, 
        r: float = 0.05, 
        q: float = 0.02, 
        N_steps: int = 50, 
        sigma: float = 0.20, 
        window_size: int = 10
    ):
        super().__init__()
        
        self.S0 = S0
        self.T = T
        self.r = r
        self.q = q
        self.dt = T / N_steps
        self.sigma = sigma
        self.window_size = window_size
        self.n_features = 3  # [log_price, time_frac, vol]
        
        # Action Space: 0 = Hold, 1 = Exercise
        self.action_space = spaces.Discrete(2)
        
        # Observation Space: A 2D sequence (Window Size x Features)
        # This is the "NLP" bridge: the agent sees a sequence of tokens, not a single state.
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(self.window_size, self.n_features), 
            dtype=np.float32
        )
        
        # Internal buffers
        self.S: float = 0.0
        self.t: float = 0.0
        self.S_max: float = 0.0
        self.history_buffer: deque = None

    def reset(self, seed: int | None = None, options: Dict[str, Any] | None = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        self.S = self.S0
        self.t = 0.0
        self.S_max = self.S0
        
        # Initialize the sequence buffer with the initial state (padded to window_size)
        initial_state = self._get_current_features()
        self.history_buffer = deque([initial_state] * self.window_size, maxlen=self.window_size)
        
        return np.array(self.history_buffer, dtype=np.float32), {}

    def _get_current_features(self) -> np.ndarray:
        """Extracts the feature 'token' for the current timestep."""
        log_price = np.log(self.S / self.S0) # Normalized log price
        time_frac = (self.T - self.t) / self.T
        vol = self.sigma
        return np.array([log_price, time_frac, vol], dtype=np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        # Calculate Lookback Payoff
        lookback_payoff = max(self.S_max - self.S, 0.0)
            
        # --- ACTION: EXERCISE ---
        if action == 1:
            reward = lookback_payoff
            terminated = True
            truncated = False
            return np.array(self.history_buffer, dtype=np.float32), reward, terminated, truncated, {}
            
        # --- ACTION: HOLD ---
        # Simulate Geometric Brownian Motion
        Z = self.np_random.standard_normal()
        self.S *= np.exp((self.r - self.q - 0.5 * self.sigma**2) * self.dt + self.sigma * np.sqrt(self.dt) * Z)
        self.t += self.dt
        
        # Update the running maximum (The path-dependent feature!)
        self.S_max = max(self.S_max, self.S)
        
        # Update the sequence buffer (appends new token, drops oldest)
        self.history_buffer.append(self._get_current_features())
        
        # Check maturity
        if self.t >= self.T - 1e-9:
            reward = max(self.S_max - self.S, 0.0) # Forced exercise at maturity
            terminated = True
            truncated = False
        else:
            reward = 0.0
            terminated = False
            truncated = False
            
        return np.array(self.history_buffer, dtype=np.float32), reward, terminated, truncated, {}