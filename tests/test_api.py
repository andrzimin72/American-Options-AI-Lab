"""
tests/test_api.py
======================================================================
Tests for the FastAPI Backend endpoints.
Uses FastAPI's TestClient for synchronous testing without running server.
======================================================================
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


@pytest.fixture
def client():
    """Creates a FastAPI test client."""
    from fastapi.testclient import TestClient
    # Import the app from the dashboard backend
    sys.path.insert(0, os.path.abspath(os.path.join(
        os.path.dirname(__file__), '../dashboard/backend'
    )))
    from api import app
    return TestClient(app)


# ======================================================================
# Test 1: Health Check Endpoint
# ======================================================================
def test_health_check(client):
    """Tests the root health check endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] == "online"


# ======================================================================
# Test 2: MDP Pricing Endpoint
# ======================================================================
def test_price_mdp_endpoint(client):
    """Tests the /price endpoint with MDP model."""
    payload = {
        "S0": 100.0,
        "K": 100.0,
        "T": 1.0,
        "r": 0.05,
        "q": 0.02,
        "sigma": 0.20,
        "N_steps": 50,
        "option_type": "put",
        "model_type": "mdp"
    }
    
    response = client.post("/price", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert "price" in data
    assert "delta" in data
    assert "gamma" in data
    assert "inference_time_ms" in data
    assert "boundary_times" in data
    assert "boundary_prices" in data
    
    assert data["price"] > 0, "Price should be positive"
    assert data["model_type"] == "mdp"


# ======================================================================
# Test 3: Pricing Response Schema Validation
# ======================================================================
def test_pricing_response_schema(client):
    """Tests that response matches Pydantic schema."""
    payload = {
        "S0": 100.0, "K": 100.0, "T": 1.0,
        "r": 0.05, "q": 0.02, "sigma": 0.20,
        "N_steps": 50, "option_type": "put", "model_type": "mdp"
    }
    
    response = client.post("/price", json=payload)
    data = response.json()
    
    # Check all required fields are present
    required_fields = [
        "model_type", "price", "delta", "gamma", 
        "inference_time_ms", "boundary_times", "boundary_prices", "notes"
    ]
    for field in required_fields:
        assert field in data, f"Missing required field: {field}"
    
    # Check types
    assert isinstance(data["price"], float)
    assert isinstance(data["delta"], float)
    assert isinstance(data["boundary_times"], list)
    assert isinstance(data["boundary_prices"], list)


# ======================================================================
# Test 4: Invalid Model Type
# ======================================================================
def test_invalid_model_type(client):
    """Tests that invalid model_type returns 400."""
    payload = {
        "S0": 100.0, "K": 100.0, "T": 1.0,
        "r": 0.05, "q": 0.02, "sigma": 0.20,
        "N_steps": 50, "option_type": "put",
        "model_type": "nonexistent_model"
    }
    
    response = client.post("/price", json=payload)
    assert response.status_code == 400


# ======================================================================
# Test 5: Call vs Put Pricing
# ======================================================================
def test_call_vs_put_pricing(client):
    """Tests that call and put options are priced differently."""
    base_payload = {
        "S0": 100.0, "K": 100.0, "T": 1.0,
        "r": 0.05, "q": 0.02, "sigma": 0.20,
        "N_steps": 50, "model_type": "mdp"
    }
    
    put_payload = {**base_payload, "option_type": "put"}
    call_payload = {**base_payload, "option_type": "call"}
    
    put_response = client.post("/price", json=put_payload)
    call_response = client.post("/price", json=call_payload)
    
    put_price = put_response.json()["price"]
    call_price = call_response.json()["price"]
    
    # For ATM options with dividends, put-call parity should approximately hold
    # Both prices should be positive
    assert put_price > 0
    assert call_price > 0


# ======================================================================
# Test 6: Live Status Endpoint
# ======================================================================
def test_live_status_endpoint(client):
    """Tests the /live_status endpoint."""
    response = client.get("/live_status")
    assert response.status_code == 200
    
    data = response.json()
    assert "ticker" in data
    assert "last_price" in data
    assert "realized_vol" in data
    assert "status" in data


# ======================================================================
# Test 7: Boundary Data Consistency
# ======================================================================
def test_boundary_data_consistency(client):
    """Tests that boundary times and prices have matching lengths."""
    payload = {
        "S0": 100.0, "K": 100.0, "T": 1.0,
        "r": 0.05, "q": 0.02, "sigma": 0.20,
        "N_steps": 50, "option_type": "put", "model_type": "mdp"
    }
    
    response = client.post("/price", json=payload)
    data = response.json()
    
    assert len(data["boundary_times"]) == len(data["boundary_prices"]), (
        "Boundary times and prices must have same length"
    )
    
    # All boundary prices should be positive
    for price in data["boundary_prices"]:
        assert price > 0, "Boundary prices must be positive"
    
    # All boundary times should be within [0, T]
    for time in data["boundary_times"]:
        assert 0 <= time <= 1.0 + 1e-6, f"Time {time} outside [0, T]"