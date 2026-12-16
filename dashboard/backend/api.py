"""
dashboard/backend/api.py
======================================================================
FastAPI Backend with Live Market Data Integration.
======================================================================
"""
import sys
import os
import time
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Ensure the backend can import from the root project directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from traditional_mdp.pricers import american_option_mdp
from traditional_mdp.utils import compute_greeks_mdp

# IMPORT THE LIVE ENGINE
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../live_pipeline')))
from live_engine import live_engine

# ======================================================================
# 1. FastAPI App Initialization
# ======================================================================
app = FastAPI(title="American Option Quant API", version="3.0.0-Live")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ======================================================================
# 2. Pydantic Models
# ======================================================================
class PricingRequest(BaseModel):
    S0: float = 100.0
    K: float = 100.0
    T: float = 1.0
    r: float = 0.05
    q: float = 0.02
    sigma: float = 0.20
    N_steps: int = 50
    option_type: str = "put"
    model_type: str = "mdp"

class PricingResponse(BaseModel):
    model_type: str
    price: float
    delta: float = 0.0
    gamma: float = 0.0
    inference_time_ms: float
    boundary_times: list[float]
    boundary_prices: list[float]
    notes: str = ""

# ======================================================================
# 3. API Endpoints
# ======================================================================
@app.get("/")
def health_check():
    return {"status": "online", "version": "3.0.0-Live"}

@app.get("/live_status")
def get_live_status():
    """Returns the current live market data and calibrated volatility."""
    return live_engine.get_state()

@app.post("/price", response_model=PricingResponse)
def price_option(request: PricingRequest):
    """
    Universal pricing endpoint. 
    If model_type is 'mdp', it uses the requested sigma.
    """
    try:
        if request.model_type == "mdp":
            start_time = time.perf_counter()
            
            mdp_result = american_option_mdp(
                S0=request.S0, K=request.K, T=request.T, 
                r=request.r, q=request.q, sigma=request.sigma, 
                N_steps=request.N_steps, option_type=request.option_type,
                N_states=200
            )
            
            inference_time_ms = (time.perf_counter() - start_time) * 1000
            greeks = compute_greeks_mdp(mdp_result, request.S0)
            
            policy = mdp_result["policy"]
            grid = mdp_result["grid"]
            dt = mdp_result["dt"]
            
            boundary_times, boundary_prices = [], []
            for t in range(policy.shape[1]):
                exercised = policy[:, t] == 1
                if np.any(exercised):
                    idx = np.where(exercised)[0][-1] if request.option_type == "put" else np.where(exercised)[0][0]
                    boundary_prices.append(float(grid[idx]))
                    boundary_times.append(float(request.T - t * dt))
                    
            return PricingResponse(
                model_type="mdp",
                price=greeks["price"],
                delta=greeks["delta"],
                gamma=greeks["gamma"],
                inference_time_ms=inference_time_ms,
                boundary_times=boundary_times,
                boundary_prices=boundary_prices,
                notes=f"Classical MDP solver (Vol: {request.sigma*100:.1f}%)"
            )
            
        else:
            raise HTTPException(status_code=400, detail=f"Model {request.model_type} not implemented in this endpoint yet.")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))