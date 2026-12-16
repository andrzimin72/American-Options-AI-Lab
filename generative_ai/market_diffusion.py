"""
generative_ai/market_diffusion.py
======================================================================
1D Time-Series Diffusion Model (DDPM) for Financial Returns.
Uses a lightweight 1D UNet to learn the empirical distribution of 
market log-returns (capturing fat tails and volatility clustering).
======================================================================
"""
import torch
import torch.nn as nn
import math

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.block1 = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.Mish()
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.Mish()
        )
        self.res_conv = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, time_emb):
        h = self.block1(x)
        h += self.time_mlp(time_emb)[:, :, None]
        h = self.block2(h)
        return h + self.res_conv(x)

class MarketUNet(nn.Module):
    def __init__(self, seq_len=20, base_dim=32):
        super().__init__()
        time_dim = base_dim * 4
        self.time_mlp = nn.Sequential(
            TimeEmbedding(base_dim),
            nn.Linear(base_dim, time_dim),
            nn.Mish(),
            nn.Linear(time_dim, time_dim)
        )
        
        self.init_conv = nn.Conv1d(1, base_dim, 3, padding=1)
        self.mid_block1 = ConvBlock(base_dim, base_dim, time_dim)
        self.mid_block2 = ConvBlock(base_dim, base_dim, time_dim)
        self.final_conv = nn.Conv1d(base_dim, 1, 1)

    def forward(self, x, time):
        # x shape: (batch, 1, seq_len)
        t = self.time_mlp(time)
        x = self.init_conv(x)
        x = self.mid_block1(x, t)
        x = self.mid_block2(x, t)
        return self.final_conv(x)

class MarketDiffusionModel(nn.Module):
    def __init__(self, seq_len=20, base_dim=32, timesteps=100):
        super().__init__()
        self.model = MarketUNet(seq_len, base_dim)
        self.seq_len = seq_len
        self.timesteps = timesteps
        
        # Linear beta schedule for the forward diffusion process
        self.register_buffer('beta', torch.linspace(1e-4, 0.02, timesteps))
        self.register_buffer('alpha', 1. - self.beta)
        self.register_buffer('alpha_hat', torch.cumprod(self.alpha, dim=0))
        
    def forward(self, x, t):
        return self.model(x, t)
        
    @torch.no_grad()
    def sample(self, n_samples, device='cpu'):
        """Generates realistic sequences of log-returns."""
        self.eval()
        x = torch.randn(n_samples, 1, self.seq_len).to(device)
        
        for i in range(self.timesteps-1, -1, -1):
            t = torch.full((n_samples,), i, device=device, dtype=torch.long)
            predicted_noise = self(x, t)
            
            alpha = self.alpha[i].to(device)
            alpha_hat = self.alpha_hat[i].to(device)
            beta = self.beta[i].to(device)
            
            noise = torch.randn_like(x).to(device) if i > 0 else 0
            
            x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / torch.sqrt(1 - alpha_hat)) * predicted_noise) + torch.sqrt(beta) * noise
            
        self.train()
        return x.squeeze(1).cpu().numpy()