"""
generative_ai/diffusion_env.py
======================================================================
Gymnasium Environment driven by the Generative Diffusion Model.
Includes the crucial "Measure Change" from Physical (P) to Risk-Neutral (Q).
======================================================================
"""
import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from market_diffusion import MarketDiffusionModel

class DiffusionOptionEnv(gym.Env):
    def __init__(self, S0=100.0, K=100.0, T=1.0, r=0.05, q=0.02, 
                 N_steps=20, option_type="put", model_path="market_diffusion_model.pth"):
        super().__init__()
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.q = q
        self.dt = T / N_steps
        self.option_type = option_type
        self.seq_len = N_steps
        
        # Load Diffusion Model
        self.device = "cpu" 
        self.diffusion_model = MarketDiffusionModel(seq_len=self.seq_len, base_dim=32)
        self.diffusion_model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.diffusion_model.eval()
        
        # Load historical statistics for measure correction
        stats = np.load("return_stats.npy", allow_pickle=True).item()
        self.hist_mean = stats["mean"]
        self.hist_std = stats["std"]
        
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(low=-10, high=10, shape=(3,), dtype=np.float32)
        
        self.S = 0.0
        self.t = 0.0
        self.current_trajectory = None
        self.traj_idx = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.S = self.S0
        self.t = 0.0
        
        # Generate a realistic market trajectory using the Diffusion Model
        # The output is normalized, so we scale it back to real returns
        with torch.no_grad():
            norm_traj = self.diffusion_model.sample(n_samples=1, device=self.device)[0]
            self.current_trajectory = (norm_traj * self.hist_std) + self.hist_mean
            
        self.traj_idx = 0
        return self._get_obs(), {}

    def step(self, action):
        intrinsic = max(self.K - self.S, 0.0) if self.option_type == "put" else max(self.S - self.K, 0.0)
        if action == 1:
            return self._get_obs(), intrinsic, True, False, {}
            
        # Get the next log-return from the generated trajectory
        physical_log_ret = self.current_trajectory[self.traj_idx]
        self.traj_idx += 1
        
        # ======================================================================
        # THE QUANT FINANCE "GOTCHA": Measure Correction (P -> Q)
        # ======================================================================
        # The diffusion model learned the Physical Measure (P), which includes 
        # the market's risk premium (historical drift).
        # To price derivatives, we must strip this drift and apply the risk-free rate.
        risk_neutral_log_ret = (physical_log_ret - self.hist_mean) + (self.r - self.q) * self.dt
        
        # Update price
        self.S *= np.exp(risk_neutral_log_ret)
        self.t += self.dt
        
        # Check maturity
        if self.t >= self.T - 1e-9 or self.traj_idx >= self.seq_len:
            intrinsic = max(self.K - self.S, 0.0) if self.option_type == "put" else max(self.S - self.K, 0.0)
            return self._get_obs(), intrinsic, True, False, {}
            
        return self._get_obs(), 0.0, False, False, {}

    def _get_obs(self):
        log_moneyness = np.log(self.S / self.K)
        time_frac = (self.T - self.t) / self.T
        # Estimate realized vol from the generated trajectory so far
        vol = np.std(self.current_trajectory[:max(self.traj_idx, 1)]) * np.sqrt(252) 
        return np.array([log_moneyness, time_frac, vol], dtype=np.float32)