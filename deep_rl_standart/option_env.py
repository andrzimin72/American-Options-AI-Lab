"""
deep_rl_standard/option_env.py
======================================================================
Custom Gymnasium Environment for American Option Pricing using Deep RL.
Supports Constant Volatility (GBM) and Stochastic Volatility (Heston).
Includes Real-World Market Frictions (Transaction Costs, Slippage, Fixed Fees).

Observation Space: [log_moneyness, time_to_maturity_fraction, volatility]
Action Space: Discrete(2) -> 0: HOLD, 1: EXERCISE
======================================================================
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Literal, Dict, Any, Tuple

class AmericanOptionEnv(gym.Env):
    """
    Deep Reinforcement Learning Environment for American Option Pricing.
    
    State Space (Observation):
        - log_moneyness: ln(S_t / K)
        - time_frac: (T - t) / T
        - vol: sqrt(v_t)
        
    Action Space:
        - 0: HOLD (Continue holding the option)
        - 1: EXERCISE (Kill the option, take the net intrinsic value)
        
    Reward:
        - 0.0 if HOLD
        - Net Intrinsic Value (after frictions) if EXERCISE or at maturity.
    """
    
    metadata = {"render_modes": [], "render_fps": 4}

    def __init__(
        self, 
        S0: float = 100.0, 
        K: float = 100.0, 
        T: float = 1.0, 
        r: float = 0.05, 
        q: float = 0.02, 
        N_steps: int = 50, 
        option_type: Literal["put", "call"] = "put",
        vol_model: Literal["gbm", "heston"] = "gbm",
        
        # Heston specific parameters
        v0: float = 0.04, 
        kappa: float = 2.0, 
        theta: float = 0.04, 
        xi: float = 0.3, 
        rho: float = -0.5,
        
        # Real-World Market Frictions (Deep Hedging)
        transaction_cost_pct: float = 0.0,  # Proportional cost (e.g., 0.001 = 10 bps)
        slippage_pct: float = 0.0,          # Market impact/slippage
        fixed_fee: float = 0.0              # Fixed dollar amount per exercise
    ):
        super().__init__()
        
        # Financial Parameters
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.q = q
        self.dt = T / N_steps
        self.option_type = option_type
        self.vol_model = vol_model
        
        # Heston Parameters
        self.v0 = v0
        self.kappa = kappa
        self.theta = theta
        self.xi = xi
        self.rho = rho
        
        # Friction Parameters
        self.transaction_cost_pct = transaction_cost_pct
        self.slippage_pct = slippage_pct
        self.fixed_fee = fixed_fee
        
        # Action Space: 0 = Hold, 1 = Exercise
        self.action_space = spaces.Discrete(2)
        
        # Observation Space: [log_moneyness, time_to_maturity_fraction, volatility]
        # Bounds are set to help the Neural Network stabilize during PPO training.
        self.observation_space = spaces.Box(
            low=np.array([-10.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([10.0, 1.0, 5.0], dtype=np.float32),
            dtype=np.float32
        )
        
        # Internal state variables (initialized in reset)
        self.S: float = 0.0
        self.t: float = 0.0
        self.v: float = 0.0

    def reset(self, seed: int | None = None, options: Dict[str, Any] | None = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        
        self.S = self.S0
        self.t = 0.0
        self.v = self.v0 if self.vol_model == "heston" else 0.04 # Default fallback for GBM
        
        return self._get_obs(), {}

    def _calculate_raw_intrinsic(self) -> float:
        """Calculates the raw, frictionless intrinsic value."""
        if self.option_type == "put":
            return max(self.K - self.S, 0.0)
        else:
            return max(self.S - self.K, 0.0)

    def _apply_frictions(self, raw_intrinsic: float) -> float:
        """
        Applies real-world market frictions to the exercise payoff.
        This is the core of the "Deep Hedging" upgrade.
        """
        if raw_intrinsic <= 0.0:
            return 0.0
            
        # 1. Proportional costs (Transaction fees + Slippage)
        proportional_multiplier = 1.0 - self.transaction_cost_pct - self.slippage_pct
        
        # 2. Apply proportional costs, then subtract fixed fee
        net_payoff = (raw_intrinsic * proportional_multiplier) - self.fixed_fee
        
        # Ensure payoff doesn't go negative (if fixed fee > intrinsic)
        return max(net_payoff, 0.0)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        raw_intrinsic = self._calculate_raw_intrinsic()
            
        # --- ACTION: EXERCISE ---
        if action == 1:
            reward = self._apply_frictions(raw_intrinsic)
            terminated = True
            truncated = False
            info = {"raw_intrinsic": raw_intrinsic, "net_payoff": reward}
            return self._get_obs(), reward, terminated, truncated, info
            
        # --- ACTION: HOLD ---
        # 1. Simulate next market state under the Risk-Neutral Measure (Q)
        Z1 = self.np_random.standard_normal()
        
        if self.vol_model == "gbm":
            # Exact log-normal step for Geometric Brownian Motion
            self.S *= np.exp((self.r - self.q - 0.5 * self.v) * self.dt + np.sqrt(self.v * self.dt) * Z1)
            
        elif self.vol_model == "heston":
            # Euler-Maruyama discretization for Heston with correlated Brownian motions
            Z2 = self.rho * Z1 + np.sqrt(1.0 - self.rho**2) * self.np_random.standard_normal()
            
            self.S *= np.exp((self.r - self.q - 0.5 * self.v) * self.dt + np.sqrt(self.v * self.dt) * Z1)
            
            # Full truncation scheme to prevent negative variance
            self.v = max(
                self.v + self.kappa * (self.theta - self.v) * self.dt + self.xi * np.sqrt(max(self.v, 0.0) * self.dt) * Z2, 
                1e-6
            )
            
        self.t += self.dt
        
        # 2. Check if maturity has been reached (Forced Exercise with Frictions)
        # Using a small epsilon (1e-9) to handle floating-point accumulation errors
        if self.t >= self.T - 1e-9: 
            final_intrinsic = self._calculate_raw_intrinsic()
            reward = self._apply_frictions(final_intrinsic)
            terminated = True
            truncated = False
            info = {"raw_intrinsic": final_intrinsic, "net_payoff": reward}
        else:
            reward = 0.0
            terminated = False
            truncated = False
            info = {"raw_intrinsic": raw_intrinsic, "net_payoff": 0.0}
            
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        """Constructs the normalized state vector for the Neural Network."""
        log_moneyness = np.log(self.S / self.K)
        time_frac = (self.T - self.t) / self.T
        vol = np.sqrt(max(self.v, 0.0))
        
        return np.array([log_moneyness, time_frac, vol], dtype=np.float32)