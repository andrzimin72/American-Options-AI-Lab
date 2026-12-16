"""
generative_ai/train_diffusion.py
======================================================================
Fetches real market data and trains the 1D Diffusion Model to learn 
the empirical distribution of log-returns.
======================================================================
"""
import yfinance as yf
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from market_diffusion import MarketDiffusionModel

def train_market_diffusion():
    # ======================================================================
    # 1. Fetch Real Historical Data
    # ======================================================================
    print("📡 Fetching historical market data...")
    # You can change "BTC-USD" to "SPY", "ETH-USD", etc.
    data = yf.download("BTC-USD", start="2020-01-01", end="2023-12-31", interval="1d", progress=False)
    
    # Calculate log-returns
    returns = np.diff(np.log(data['Close'].values))
    returns = returns[~np.isnan(returns)] # Clean any NaNs
    
    print(f"✅ Loaded {len(returns)} daily returns.")
    
    # ======================================================================
    # 2. Create Sliding Windows for Sequence Generation
    # ======================================================================
    seq_len = 20 # Generate 20-day trajectories
    windows = np.array([returns[i:i+seq_len] for i in range(len(returns)-seq_len)])
    
    # Normalize returns to have zero mean and unit variance (Diffusion models prefer this)
    mean_ret = np.mean(windows)
    std_ret = np.std(windows)
    windows_norm = (windows - mean_ret) / std_ret
    
    dataset = TensorDataset(torch.tensor(windows_norm, dtype=torch.float32).unsqueeze(1))
    loader = DataLoader(dataset, batch_size=128, shuffle=True)
    
    # ======================================================================
    # 3. Train the Diffusion Model
    # ======================================================================
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🧠 Training 1D DDPM on {device}...")
    
    model = MarketDiffusionModel(seq_len=seq_len, base_dim=32, timesteps=100).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    epochs = 50
    for epoch in range(epochs):
        total_loss = 0
        for batch in loader:
            x0 = batch[0].to(device)
            t = torch.randint(0, model.timesteps, (x0.shape[0],), device=device).long()
            
            # Forward process: Add noise
            noise = torch.randn_like(x0).to(device)
            alpha_hat = model.alpha_hat[t][:, None, None].to(device)
            xt = torch.sqrt(alpha_hat) * x0 + torch.sqrt(1 - alpha_hat) * noise
            
            # Predict noise
            predicted_noise = model(xt, t)
            loss = F.mse_loss(predicted_noise, noise)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(loader):.5f}")
        
    # ======================================================================
    # 4. Save Model & Statistics
    # ======================================================================
    torch.save(model.state_dict(), "market_diffusion_model.pth")
    np.save("return_stats.npy", {"mean": mean_ret, "std": std_ret})
    print("✅ Model and statistics saved!")

if __name__ == "__main__":
    train_market_diffusion()