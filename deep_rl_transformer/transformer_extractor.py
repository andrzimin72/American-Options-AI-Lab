"""
deep_rl_transformer/transformer_extractor.py
======================================================================
Custom PyTorch Transformer Feature Extractor for Stable-Baselines3.
Maps NLP concepts (Tokens, Positional Encoding, Self-Attention) to Finance.
Explicitly exposes Attention Weights for Explainable AI (XAI) visualization.
======================================================================
"""
import torch as th
import torch.nn as nn
import gymnasium as gym
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class CustomTransformerBlock(nn.Module):
    """
    Custom Transformer Block that explicitly exposes the Attention Weights.
    """
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int):
        super().__init__()
        # MultiheadAttention allows us to capture the weights via need_weights=True
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Linear(dim_feedforward, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.attn_weights = None # Will store the weights during forward pass

    def forward(self, x: th.Tensor) -> th.Tensor:
        # need_weights=True returns the attention matrix
        # average_attn_weights=True averages across all attention heads
        attn_out, attn_weights = self.attn(x, x, x, need_weights=True, average_attn_weights=True)
        
        # Save the weights for visualization later!
        self.attn_weights = attn_weights 
        
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ff(x))
        return x

class TransformerExtractor(BaseFeaturesExtractor):
    """
    A Transformer-based feature extractor for sequential market data.
    """
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 64):
        super().__init__(observation_space, features_dim)
        
        seq_len, n_features = observation_space.shape
        self.embedding_dim = 64
        self.nhead = 4
        self.num_layers = 2
        
        # 1. Token Embedding (Projects market features to Transformer dimension)
        self.input_proj = nn.Linear(n_features, self.embedding_dim)
        
        # 2. Positional Encoding (Crucial: Tells the model the chronological order of prices)
        self.pos_encoder = nn.Parameter(th.zeros(1, seq_len, self.embedding_dim))
        nn.init.normal_(self.pos_encoder, std=0.02)
        
        # 3. Custom Transformer Encoder (Exposes Attention Weights)
        self.blocks = nn.ModuleList([
            CustomTransformerBlock(self.embedding_dim, self.nhead, self.embedding_dim * 2)
            for _ in range(self.num_layers)
        ])
        
        # 4. Output projection to the policy network
        self.fc_out = nn.Linear(self.embedding_dim, features_dim)

    def forward(self, observations: th.Tensor) -> th.Tensor:
        # observations shape: (batch_size, seq_len, n_features)
        
        # Embed the "tokens" (market states)
        x = self.input_proj(observations)
        
        # Add Positional Encoding (Time awareness)
        x = x + self.pos_encoder
        
        # Pass through custom blocks (this updates block.attn_weights)
        for block in self.blocks:
            x = block(x)
            
        # Global Average Pooling over the sequence dimension
        x = th.mean(x, dim=1)
        
        # Final projection
        return th.relu(self.fc_out(x))