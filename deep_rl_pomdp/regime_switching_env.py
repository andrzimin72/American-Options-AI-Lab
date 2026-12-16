"""
deep_rl_pomdp/regime_switching_env.py
======================================================================
POMDP Environment for American Options under Regime-Switching (HMM).
The market secretly switches between different volatility regimes.
The agent receives a sequence of recent log-returns and must use 
its attention mechanism to infer the hidden regime.
======================================================================
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from collections import deque
from typing import Dict, Any, Tuple, List

class RegimeSwitchingEnv(gym.Env):
    """
    Hidden Markov Model (HMM) Environment for Regime-Switching Volatility.
    """
    metadata = {"render_modes": []}

    def __init__(
        self, 
        S0: float = 100.0, K: float = 100.0, T: float = 1.0, 
        r: float = 0.05, q: float = 0.02, N_steps: int = 50, 
        option_type: str = "put",
        window_size: int = 10,
        # HMM Parameters
        regimes_vol: List[float] = [0.15, 0.40], # Regime 0: Low Vol, Regime 1: High Vol
        transition_matrix: List[List[float]] = [[0.95, 0.05], [0.10, 0.90]] # Persistence probabilities
    ):
        super().__init__()
        
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.q = q
        self.dt = T / N_steps
        self.option_type = option_type
        self.window_size = window_size
        
        # HMM Parameters
        self.regimes_vol = np.array(regimes_vol, dtype=np.float32)
        self.transition_matrix = np.array(transition_matrix, dtype=np.float32)
        self.n_regimes = len(regimes_vol)
        self.current_regime = 0
        
        # Action Space: 0 = Hold, 1 = Exercise
        self.action_space = spaces.Discrete(2)
        
        # Observation Space: Sequence of [log_return, time_frac]
        # We intentionally DO NOT give the agent the true volatility.
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(self.window_size, 2), 
            dtype=np.float32
        )
        
        self.S = 0.0
        self.prev_S = 0.0
        self.t = 0.0
        self.history_buffer = None

    def reset(self, seed: int | None = None, options: Dict[str, Any] | None = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        self.S = self.S0
        self.prev_S = self.S0
        self.t = 0.0
        
        # Randomly initialize the hidden regime
        self.current_regime = self.np_random.choice(self.n_regimes)
        
        # Initialize buffer with zeros (no returns yet)
        initial_token = np.array([0.0, 1.0], dtype=np.float32) # 0 return, 100% time left
        self.history_buffer = deque([initial_token] * self.window_size, maxlen=self.window_size)
        
        return np.array(self.history_buffer, dtype=np.float32), {"regime": self.current_regime}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        intrinsic = max(self.K - self.S, 0.0) if self.option_type == "put" else max(self.S - self.K, 0.0)
            
        # --- ACTION: EXERCISE ---
        if action == 1:
            return np.array(self.history_buffer, dtype=np.float32), intrinsic, True, False, {"regime": self.current_regime}
            
        # --- ACTION: HOLD ---
        # 1. HMM Regime Transition (Secretly happens before the price move)
        transition_probs = self.transition_matrix[self.current_regime]
        self.current_regime = self.np_random.choice(self.n_regimes, p=transition_probs)
        
        # 2. Get the hidden volatility for the current regime
        hidden_vol = self.regimes_vol[self.current_regime]
        
        # 3. Simulate Price Move (GBM) using the hidden volatility
        Z = self.np_random.standard_normal()
        self.prev_S = self.S
        self.S *= np.exp((self.r - self.q - 0.5 * hidden_vol**2) * self.dt + hidden_vol * np.sqrt(self.dt) * Z)
        self.t += self.dt
        
        # Calculate log return for the agent to observe
        log_return = np.log(self.S / self.prev_S)
        time_frac = (self.T - self.t) / self.T
        
        # Update sequence buffer
        self.history_buffer.append(np.array([log_return, time_frac], dtype=np.float32))
        
        # Check maturity
        if self.t >= self.T - 1e-9:
            intrinsic = max(self.K - self.S, 0.0) if self.option_type == "put" else max(self.S - self.K, 0.0)
            return np.array(self.history_buffer, dtype=np.float32), intrinsic, True, False, {"regime": self.current_regime}
            
        return np.array(self.history_buffer, dtype=np.float32), 0.0, False, False, {"regime": self.current_regime}