"""
dashboard/backend/api.py
======================================================================
FastAPI Backend with Redis Caching & Horizontal Scaling Support
======================================================================
"""
import os
import sys
import json
import time
import hashlib
import logging
import numpy as np
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import redis

# Ensure the backend can import from the root project directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from traditional_mdp.pricers import american_option_mdp
from traditional_mdp.utils import compute_greeks_mdp

# ==============================================================================
# Logging Configuration
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ==============================================================================
# Redis Connection
# ==============================================================================
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "your_strong_redis_password_here")
REDIS_DB = int(os.getenv("REDIS_DB", "0"))

# Redis client (synchronous for simplicity)
redis_client = redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    password=REDIS_PASSWORD,
    db=REDIS_DB,
    decode_responses=True,
    socket_connect_timeout=5,
    socket_timeout=5,
    retry_on_timeout=True
)

# Cache TTL (Time To Live) in seconds
CACHE_TTL_PRICING = 300  # 5 minutes for pricing results
CACHE_TTL_LIVE_STATUS = 30  # 30 seconds for live status

def generate_cache_key(request_data: dict) -> str:
    """Generate a unique cache key based on request parameters."""
    # Create a deterministic string from request data
    key_data = json.dumps(request_data, sort_keys=True)
    # Hash it to create a fixed-length key
    key_hash = hashlib.sha256(key_data.encode()).hexdigest()
    return f"price:{key_hash}"

def get_cached_result(cache_key: str) -> Optional[dict]:
    """Retrieve cached result from Redis."""
    try:
        cached = redis_client.get(cache_key)
        if cached:
            logger.info(f"Cache HIT: {cache_key}")
            return json.loads(cached)
        else:
            logger.info(f"Cache MISS: {cache_key}")
            return None
    except Exception as e:
        logger.warning(f"Redis error (cache read): {e}")
        return None

def set_cached_result(cache_key: str, result: dict, ttl: int = CACHE_TTL_PRICING):
    """Store result in Redis cache."""
    try:
        redis_client.setex(cache_key, ttl, json.dumps(result))
        logger.info(f"Cached result: {cache_key} (TTL: {ttl}s)")
    except Exception as e:
        logger.warning(f"Redis error (cache write): {e}")

# ==============================================================================
# FastAPI App with Lifespan (for startup/shutdown events)
# ==============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # Startup
    logger.info("🚀 Starting American Options AI Lab API...")
    
    # Test Redis connection
    try:
        redis_client.ping()
        logger.info("✅ Redis connection established")
    except Exception as e:
        logger.error(f"❌ Redis connection failed: {e}")
        logger.warning("⚠️  Running without cache (performance will be degraded)")
    
    # Load models (if using RL/Transformer)
    # ... (model loading code from previous version)
    
    yield  # App is running
    
    # Shutdown
    logger.info("🛑 Shutting down API...")
    redis_client.close()

app = FastAPI(
    title="American Options AI Lab API",
    version="5.0.0-Scalable",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==============================================================================
# Pydantic Models
# ==============================================================================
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
    cached: bool = False  # Indicates if result was served from cache

# ==============================================================================
# API Endpoints
# ==============================================================================
@app.get("/")
def health_check():
    """Health check endpoint."""
    redis_status = "connected"
    try:
        redis_client.ping()
    except:
        redis_status = "disconnected"
    
    return {
        "status": "online",
        "version": "5.0.0-Scalable",
        "redis": redis_status,
        "server_id": os.getenv("SERVER_ID", "unknown")
    }

@app.post("/price", response_model=PricingResponse)
def price_option(request: PricingRequest, req: Request):
    """
    Universal pricing endpoint with Redis caching.
    """
    # Generate cache key
    request_dict = request.dict()
    cache_key = generate_cache_key(request_dict)
    
    # Check cache first
    cached_result = get_cached_result(cache_key)
    if cached_result:
        cached_result["cached"] = True
        return cached_result
    
    # Cache miss - compute result
    try:
        start_time = time.perf_counter()
        
        if request.model_type == "mdp":
            # Compute MDP price
            mdp_result = american_option_mdp(
                S0=request.S0, K=request.K, T=request.T,
                r=request.r, q=request.q, sigma=request.sigma,
                N_steps=request.N_steps, option_type=request.option_type,
                N_states=200
            )
            
            inference_time_ms = (time.perf_counter() - start_time) * 1000
            greeks = compute_greeks_mdp(mdp_result, request.S0)
            
            # Extract boundary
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
            
            result = PricingResponse(
                model_type="mdp",
                price=greeks["price"],
                delta=greeks["delta"],
                gamma=greeks["gamma"],
                inference_time_ms=inference_time_ms,
                boundary_times=boundary_times,
                boundary_prices=boundary_prices,
                notes=f"Classical MDP solver (Vol: {request.sigma*100:.1f}%)",
                cached=False
            )
            
        else:
            raise HTTPException(status_code=400, detail=f"Model {request.model_type} not implemented")
        
        # Cache the result
        result_dict = result.dict()
        set_cached_result(cache_key, result_dict, CACHE_TTL_PRICING)
        
        # Log request
        client_ip = req.client.host if req.client else "unknown"
        logger.info(f"Pricing request from {client_ip}: {request.model_type}, S0={request.S0}, K={request.K}")
        
        return result
        
    except Exception as e:
        logger.error(f"Pricing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/live_status")
def get_live_status():
    """Returns current live market data (with short cache)."""
    cache_key = "live_status:current"
    
    # Check cache
    cached = get_cached_result(cache_key)
    if cached:
        return cached
    
    # Import live engine
    try:
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../live_pipeline')))
        from live_engine import live_engine
        status = live_engine.get_state()
        
        # Cache for 30 seconds
        set_cached_result(cache_key, status, CACHE_TTL_LIVE_STATUS)
        
        return status
    except Exception as e:
        logger.error(f"Live status error: {e}")
        return {
            "status": "error",
            "message": str(e),
            "last_price": 0.0,
            "realized_vol": 0.0,
            "last_update": "never"
        }

@app.get("/cache/stats")
def cache_stats():
    """Returns Redis cache statistics."""
    try:
        info = redis_client.info()
        return {
            "connected_clients": info.get("connected_clients", 0),
            "used_memory_human": info.get("used_memory_human", "0B"),
            "keyspace_hits": info.get("keyspace_hits", 0),
            "keyspace_misses": info.get("keyspace_misses", 0),
            "hit_rate": (
                info.get("keyspace_hits", 0) / 
                max(1, info.get("keyspace_hits", 0) + info.get("keyspace_misses", 0))
            ) * 100
        }
    except Exception as e:
        return {"error": str(e)}

@app.post("/cache/clear")
def clear_cache():
    """Clear all cached pricing results (admin endpoint)."""
    try:
        # Only clear price:* keys, not live_status
        keys = redis_client.keys("price:*")
        if keys:
            redis_client.delete(*keys)
        return {"status": "cleared", "keys_deleted": len(keys)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))