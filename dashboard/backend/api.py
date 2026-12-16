"""
dashboard/backend/api.py
======================================================================
FastAPI Backend with Prometheus Metrics & Redis Caching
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

# Prometheus imports
from prometheus_client import (
    Counter, Histogram, Gauge, Summary,
    generate_latest, CONTENT_TYPE_LATEST
)
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_fastapi_instrumentator.metrics import Info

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
# Prometheus Custom Metrics
# ==============================================================================

# Pricing request counters
PRICING_REQUESTS = Counter(
    'ai_lab_pricing_requests_total',
    'Total number of pricing requests',
    ['model_type', 'option_type', 'status']
)

# Pricing latency histogram (in seconds)
PRICING_LATENCY = Histogram(
    'ai_lab_pricing_latency_seconds',
    'Time spent computing option prices',
    ['model_type'],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
)

# Cache metrics
CACHE_HITS = Counter('ai_lab_cache_hits_total', 'Total cache hits', ['endpoint'])
CACHE_MISSES = Counter('ai_lab_cache_misses_total', 'Total cache misses', ['endpoint'])

# Active gauge metrics
ACTIVE_REQUESTS = Gauge(
    'ai_lab_active_requests',
    'Number of currently processing requests'
)

LIVE_PRICE = Gauge(
    'ai_lab_live_price_usd',
    'Current live market price',
    ['ticker']
)

LIVE_VOLATILITY = Gauge(
    'ai_lab_live_volatility',
    'Current realized volatility',
    ['ticker']
)

LIVE_DATA_AGE = Gauge(
    'ai_lab_live_data_age_seconds',
    'Age of last live data update in seconds',
    ['ticker']
)

# Model inference metrics
MODEL_INFERENCE_TIME = Summary(
    'ai_lab_model_inference_seconds',
    'Model inference time',
    ['model_type']
)

GREEKS_COMPUTATION_TIME = Summary(
    'ai_lab_greeks_computation_seconds',
    'Time to compute Greeks',
    ['greeks_type']
)

# System metrics
MEMORY_USAGE_MB = Gauge(
    'ai_lab_memory_usage_mb',
    'Memory usage of the application in MB'
)

BOUNDARY_POINTS = Gauge(
    'ai_lab_boundary_points_count',
    'Number of exercise boundary points computed',
    ['model_type', 'option_type']
)

# ==============================================================================
# Custom Instrumentator Metrics
# ==============================================================================
def custom_metrics(info: Info):
    """Custom metrics for prometheus-fastapi-instrumentator."""
    # Track request size
    if info.request and hasattr(info.request, 'content_length'):
        if info.request.content_length:
            Gauge('ai_lab_request_size_bytes', 'Request size in bytes').set(
                info.request.content_length
            )

# ==============================================================================
# Redis Connection
# ==============================================================================
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "your_strong_redis_password_here")
REDIS_DB = int(os.getenv("REDIS_DB", "0"))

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

CACHE_TTL_PRICING = 300
CACHE_TTL_LIVE_STATUS = 30

def generate_cache_key(request_data: dict) -> str:
    key_data = json.dumps(request_data, sort_keys=True)
    key_hash = hashlib.sha256(key_data.encode()).hexdigest()
    return f"price:{key_hash}"

def get_cached_result(cache_key: str) -> Optional[dict]:
    try:
        cached = redis_client.get(cache_key)
        if cached:
            CACHE_HITS.labels(endpoint='pricing').inc()
            return json.loads(cached)
        else:
            CACHE_MISSES.labels(endpoint='pricing').inc()
            return None
    except Exception as e:
        logger.warning(f"Redis error (cache read): {e}")
        return None

def set_cached_result(cache_key: str, result: dict, ttl: int = CACHE_TTL_PRICING):
    try:
        redis_client.setex(cache_key, ttl, json.dumps(result))
    except Exception as e:
        logger.warning(f"Redis error (cache write): {e}")

# ==============================================================================
# FastAPI App with Prometheus Instrumentation
# ==============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Starting American Options AI Lab API with Prometheus metrics...")
    
    try:
        redis_client.ping()
        logger.info("✅ Redis connection established")
    except Exception as e:
        logger.error(f"❌ Redis connection failed: {e}")
    
    yield
    
    logger.info("🛑 Shutting down API...")
    redis_client.close()

app = FastAPI(
    title="American Options AI Lab API",
    version="5.1.0-Monitoring",
    lifespan=lifespan
)

# Instrument the app with Prometheus
Instrumentator().instrument(app).expose(
    app,
    endpoint="/metrics",
    tags=["prometheus"],
    should_gzip=False,
    name="prometheus_metrics"
)

# Add custom metrics function
Instrumentator().add(custom_metrics).instrument(app)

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
    cached: bool = False

# ==============================================================================
# API Endpoints
# ==============================================================================
@app.get("/")
def health_check():
    redis_status = "connected"
    try:
        redis_client.ping()
    except:
        redis_status = "disconnected"
    
    return {
        "status": "online",
        "version": "5.1.0-Monitoring",
        "redis": redis_status,
        "server_id": os.getenv("SERVER_ID", "unknown")
    }

@app.post("/price", response_model=PricingResponse)
def price_option(request: PricingRequest, req: Request):
    ACTIVE_REQUESTS.inc()
    
    try:
        # Generate cache key
        request_dict = request.dict()
        cache_key = generate_cache_key(request_dict)
        
        # Check cache first
        cached_result = get_cached_result(cache_key)
        if cached_result:
            PRICING_REQUESTS.labels(
                model_type=request.model_type,
                option_type=request.option_type,
                status='cached'
            ).inc()
            cached_result["cached"] = True
            return cached_result
        
        # Cache miss - compute result
        start_time = time.perf_counter()
        
        if request.model_type == "mdp":
            mdp_result = american_option_mdp(
                S0=request.S0, K=request.K, T=request.T,
                r=request.r, q=request.q, sigma=request.sigma,
                N_steps=request.N_steps, option_type=request.option_type,
                N_states=200
            )
            
            inference_time_ms = (time.perf_counter() - start_time) * 1000
            
            # Record metrics
            PRICING_LATENCY.labels(model_type='mdp').observe(inference_time_ms / 1000)
            MODEL_INFERENCE_TIME.labels(model_type='mdp').observe(inference_time_ms / 1000)
            
            # Compute Greeks with timing
            greeks_start = time.perf_counter()
            greeks = compute_greeks_mdp(mdp_result, request.S0)
            greeks_time = time.perf_counter() - greeks_start
            GREEKS_COMPUTATION_TIME.labels(greeks_type='delta_gamma').observe(greeks_time)
            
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
            
            BOUNDARY_POINTS.labels(
                model_type='mdp',
                option_type=request.option_type
            ).set(len(boundary_times))
            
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
            
            PRICING_REQUESTS.labels(
                model_type=request.model_type,
                option_type=request.option_type,
                status='computed'
            ).inc()
            
        else:
            PRICING_REQUESTS.labels(
                model_type=request.model_type,
                option_type=request.option_type,
                status='error'
            ).inc()
            raise HTTPException(status_code=400, detail=f"Model {request.model_type} not implemented")
        
        # Cache the result
        result_dict = result.dict()
        set_cached_result(cache_key, result_dict, CACHE_TTL_PRICING)
        
        client_ip = req.client.host if req.client else "unknown"
        logger.info(f"Pricing request from {client_ip}: {request.model_type}, S0={request.S0}, K={request.K}")
        
        return result
        
    except Exception as e:
        logger.error(f"Pricing error: {e}")
        PRICING_REQUESTS.labels(
            model_type=request.model_type,
            option_type=request.option_type,
            status='error'
        ).inc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        ACTIVE_REQUESTS.dec()

@app.get("/live_status")
def get_live_status():
    cache_key = "live_status:current"
    
    cached = get_cached_result(cache_key)
    if cached:
        return cached
    
    try:
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../live_pipeline')))
        from live_engine import live_engine
        status = live_engine.get_state()
        
        # Update Prometheus gauges
        if status.get('last_price', 0) > 0:
            LIVE_PRICE.labels(ticker=status.get('ticker', 'unknown')).set(status['last_price'])
            LIVE_VOLATILITY.labels(ticker=status.get('ticker', 'unknown')).set(status['realized_vol'])
            
            # Calculate data age
            from datetime import datetime
            try:
                last_update = datetime.strptime(status['last_update'], '%Y-%m-%d %H:%M:%S')
                age_seconds = (datetime.now() - last_update).total_seconds()
                LIVE_DATA_AGE.labels(ticker=status.get('ticker', 'unknown')).set(age_seconds)
            except:
                pass
        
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

@app.get("/metrics")
def metrics():
    """Prometheus metrics endpoint."""
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    from fastapi.responses import Response
    
    # Update memory usage
    import resource
    memory_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    MEMORY_USAGE_MB.set(memory_mb)
    
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )

@app.get("/cache/stats")
def cache_stats():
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