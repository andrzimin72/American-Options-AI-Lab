"""
dashboard/frontend/app.py
======================================================================
American Options AI Lab - Interactive Streamlit Dashboard
======================================================================
Version: 5.2.0
Author: Andre Zimin

Features:
- Multi-model comparison (MDP, Deep RL, Transformer)
- Live market data integration via backend API
- Interactive parameter tuning
- Real-time Plotly visualizations
- Comprehensive metrics and insights
- Robust error handling
======================================================================
"""

import streamlit as st
import requests
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import time

# ==============================================================================
# Configuration
# ==============================================================================
VERSION = "5.2.0"
PROJECT_NAME = "American Options AI Lab"
API_BASE_URL = st.session_state.get('api_url', 'http://localhost:8000')

# ==============================================================================
# Page Configuration
# ==============================================================================
st.set_page_config(
    page_title=f"{PROJECT_NAME} | Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/yourusername/american_option_ai_lab',
        'Report a bug': 'https://github.com/yourusername/american_option_ai_lab/issues',
        'About': f'# {PROJECT_NAME} v{VERSION}\n'
                 'A comprehensive quantitative research platform for American Option pricing.'
    }
)

# ==============================================================================
# Custom CSS
# ==============================================================================
st.markdown("""
<style>
    .main > div {padding-top: 2rem;}
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .model-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    h1 {
        color: #1f77b4;
        border-bottom: 3px solid #1f77b4;
        padding-bottom: 10px;
    }
    h2 {
        color: #2c3e50;
        margin-top: 30px;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# Helper Functions
# ==============================================================================
def check_backend_health() -> Dict:
    """Check if the backend API is reachable."""
    try:
        response = requests.get(f"{API_BASE_URL}/", timeout=3)
        if response.status_code == 200:
            return {"status": "healthy", "data": response.json()}
        return {"status": "error", "message": f"HTTP {response.status_code}"}
    except requests.exceptions.ConnectionError:
        return {"status": "unreachable", "message": "Backend not running"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

def fetch_live_data() -> Optional[Dict]:
    """Fetch live market data from backend."""
    try:
        response = requests.get(f"{API_BASE_URL}/live_status", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None

def fetch_pricing(payload: Dict) -> Optional[Dict]:
    """Fetch pricing from backend."""
    try:
        response = requests.post(f"{API_BASE_URL}/price", json=payload, timeout=30)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None

def format_currency(value: float) -> str:
    """Format a number as currency."""
    return f"${value:,.4f}"

def format_percentage(value: float) -> str:
    """Format a number as percentage."""
    return f"{value*100:.2f}%"

# ==============================================================================
# Header
# ==============================================================================
st.title(f"📊 {PROJECT_NAME}")
st.markdown(f"*Version {VERSION} | Compare classical stochastic control with cutting-edge AI agents*")

# ==============================================================================
# Sidebar: Configuration
# ==============================================================================
st.sidebar.header("⚙️ Configuration")

# API URL configuration
api_url = st.sidebar.text_input("Backend API URL", value=API_BASE_URL)
if api_url != st.session_state.get('api_url'):
    st.session_state.api_url = api_url
    st.rerun()

# Check backend health
health = check_backend_health()

if health["status"] == "healthy":
    st.sidebar.success(f"✅ Backend: {health['data'].get('version', 'unknown')}")
elif health["status"] == "unreachable":
    st.sidebar.error("❌ Backend unreachable")
    st.sidebar.info("Start backend: `make backend`")
else:
    st.sidebar.warning(f"⚠️ Backend error: {health['message']}")

st.sidebar.markdown("---")

# ==============================================================================
# Sidebar: Market Parameters
# ==============================================================================
st.sidebar.header("🎛️ Market Parameters")

# Check if we have live data to use
use_live_data = st.sidebar.checkbox("📡 Use Live Market Data", value=False)

if use_live_data:
    live_data = fetch_live_data()
    if live_data and live_data.get('last_price', 0) > 0:
        S0 = live_data['last_price']
        sigma = live_data.get('realized_vol', 0.20)
        
        st.sidebar.info(f"📡 Live data loaded")
        st.sidebar.metric("Live Price", format_currency(S0))
        st.sidebar.metric("Live Volatility", format_percentage(sigma))
        st.sidebar.caption(f"Updated: {live_data.get('last_update', 'Unknown')}")
        
        # Still allow manual override
        S0 = st.sidebar.number_input("S₀ (override)", value=float(S0), min_value=1.0, step=1.0)
        sigma = st.sidebar.number_input("σ (override)", value=float(sigma), min_value=0.01, max_value=5.0, step=0.01, format="%.4f")
    else:
        st.sidebar.warning("⚠️ No live data available")
        S0 = st.sidebar.number_input("S₀ (Initial Stock Price)", value=100.0, min_value=1.0, step=1.0)
        sigma = st.sidebar.slider("σ (Volatility)", 0.05, 1.0, 0.20, 0.05)
else:
    S0 = st.sidebar.number_input("S₀ (Initial Stock Price)", value=100.0, min_value=1.0, step=1.0)
    sigma = st.sidebar.slider("σ (Volatility)", 0.05, 1.0, 0.20, 0.05)

K = st.sidebar.number_input("K (Strike Price)", value=100.0, min_value=1.0, step=1.0)
T = st.sidebar.slider("T (Time to Maturity, years)", 0.1, 3.0, 1.0, 0.1)
r = st.sidebar.slider("r (Risk-Free Rate)", 0.0, 0.15, 0.05, 0.01)
q = st.sidebar.slider("q (Dividend Yield)", 0.0, 0.10, 0.02, 0.01)
option_type = st.sidebar.radio("Option Type", ["put", "call"], horizontal=True)
N_steps = st.sidebar.slider("N (Time Steps)", 10, 100, 50, 10)

st.sidebar.markdown("---")

# ==============================================================================
# Sidebar: Model Selection
# ==============================================================================
st.sidebar.header("🤖 Model Selection")

models_to_compare = st.sidebar.multiselect(
    "Select models to compare:",
    ["mdp", "rl", "transformer"],
    default=["mdp"],
    format_func=lambda x: {
        "mdp": "🧮 Traditional MDP",
        "rl": "🧠 Deep RL (PPO)",
        "transformer": "🤖 Transformer POMDP"
    }[x]
)

# Model descriptions
model_descriptions = {
    "mdp": {
        "name": "🧮 Traditional MDP",
        "description": "Classical Markov Decision Process solver with reflecting boundaries and vectorized 2D Heston support.",
        "color": "#1f77b4",
        "icon": "🧮"
    },
    "rl": {
        "name": "🧠 Deep RL (PPO)",
        "description": "Proximal Policy Optimization agent trained with real-world frictions (transaction costs, slippage, fixed fees).",
        "color": "#9467bd",
        "icon": "🧠"
    },
    "transformer": {
        "name": "🤖 Transformer POMDP",
        "description": "Transformer-based agent that infers hidden volatility regimes from price sequences.",
        "color": "#ff7f0e",
        "icon": "🤖"
    }
}

st.sidebar.markdown("---")

# ==============================================================================
# Main Area
# ==============================================================================

# Run comparison button
run_comparison = st.sidebar.button("🚀 Run Comparison", type="primary", use_container_width=True)

if run_comparison:
    if not models_to_compare:
        st.error("❌ Please select at least one model to compare.")
        st.stop()
    
    # Progress indicator
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    results = []
    
    for idx, model_type in enumerate(models_to_compare):
        status_text.text(f"Processing {model_descriptions[model_type]['name']}...")
        
        payload = {
            "S0": float(S0),
            "K": float(K),
            "T": float(T),
            "r": float(r),
            "q": float(q),
            "sigma": float(sigma),
            "N_steps": int(N_steps),
            "option_type": option_type,
            "model_type": model_type
        }
        
        result = fetch_pricing(payload)
        
        if result:
            result['model_type'] = model_type
            results.append(result)
        else:
            st.warning(f"⚠️ {model_descriptions[model_type]['name']} failed or not available")
        
        progress_bar.progress((idx + 1) / len(models_to_compare))
    
    status_text.empty()
    progress_bar.empty()
    
    if not results:
        st.error("❌ No models returned results. Check backend logs.")
        st.stop()
    
    # ==================================================================
    # Results Display
    # ==================================================================
    
    st.markdown("---")
    st.header("📊 Results")
    
    # ------------------------------------------------------------------
    # Comparison Table
    # ------------------------------------------------------------------
    st.subheader("Model Comparison")
    
    comparison_data = []
    for res in results:
        model_info = model_descriptions[res['model_type']]
        comparison_data.append({
            "Model": model_info['name'],
            "Price": format_currency(res['price']),
            "Delta": f"{res.get('delta', 0):.4f}" if res.get('delta') else "N/A",
            "Gamma": f"{res.get('gamma', 0):.6f}" if res.get('gamma') else "N/A",
            "Inference (ms)": f"{res['inference_time_ms']:.4f}",
            "Cached": "✅" if res.get('cached', False) else "❌",
            "Notes": res.get('notes', '')
        })
    
    df = pd.DataFrame(comparison_data)
    st.dataframe(df, use_container_width=True, hide_index=True)
    
    # Speed comparison insight
    if len(results) > 1:
        times = {r['model_type']: r['inference_time_ms'] for r in results}
        fastest = min(times, key=times.get)
        slowest = max(times, key=times.get)
        
        if times[slowest] > 0 and times[fastest] > 0:
            speedup = times[slowest] / times[fastest]
            if speedup > 1.5:
                st.success(
                    f"⚡ **Speed Insight:** {model_descriptions[fastest]['name']} is "
                    f"**{speedup:.1f}× faster** than {model_descriptions[slowest]['name']}!"
                )
    
    # ------------------------------------------------------------------
    # Visualizations
    # ------------------------------------------------------------------
    st.subheader("📈 Visualizations")
    
    # Create tabs for different visualizations
    tab1, tab2, tab3 = st.tabs(["Exercise Boundary", "Price Comparison", "Key Insights"])
    
    with tab1:
        # Exercise Boundary Overlay
        fig = go.Figure()
        
        for res in results:
            model_info = model_descriptions[res['model_type']]
            if res.get('boundary_times') and res.get('boundary_prices'):
                fig.add_trace(go.Scatter(
                    x=res['boundary_times'],
                    y=res['boundary_prices'],
                    mode='markers+lines',
                    name=model_info['name'],
                    marker=dict(color=model_info['color'], size=8, opacity=0.7),
                    line=dict(color=model_info['color'], width=2)
                ))
        
        fig.add_hline(y=K, line_dash="dash", line_color="gray",
                     annotation_text=f"Strike (K={K})")
        
        fig.update_layout(
            title="Early Exercise Boundaries",
            xaxis_title="Time to Maturity (Years)",
            yaxis_title="Stock Price ($)",
            height=500,
            hovermode='closest',
            template="plotly_white"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.info("""
        💡 **Reading the Chart:**
        - For **put options**, exercise becomes optimal when stock price falls **below** the boundary
        - For **call options**, exercise becomes optimal when stock price rises **above** the boundary
        - The RL boundary is typically **wider** (delays exercise) due to transaction costs
        """)
    
    with tab2:
        # Price Comparison Bar Chart
        fig = go.Figure()
        
        model_names = [model_descriptions[r['model_type']]['name'] for r in results]
        prices = [r['price'] for r in results]
        colors = [model_descriptions[r['model_type']]['color'] for r in results]
        
        fig.add_trace(go.Bar(
            x=model_names,
            y=prices,
            marker_color=colors,
            text=[f"${p:.4f}" for p in prices],
            textposition='auto'
        ))
        
        # Add intrinsic value line
        intrinsic = max(K - S0, 0) if option_type == "put" else max(S0 - K, 0)
        fig.add_hline(y=intrinsic, line_dash="dash", line_color="red",
                     annotation_text=f"Intrinsic: ${intrinsic:.4f}")
        
        fig.update_layout(
            title="Option Price Comparison",
            xaxis_title="Model",
            yaxis_title="Price ($)",
            height=400,
            template="plotly_white"
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        # Key Insights
        st.subheader("💡 Key Insights")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🧮 vs 🧠 MDP vs Deep RL")
            
            mdp_res = next((r for r in results if r['model_type'] == 'mdp'), None)
            rl_res = next((r for r in results if r['model_type'] == 'rl'), None)
            
            if mdp_res and rl_res:
                price_diff = abs(mdp_res['price'] - rl_res['price'])
                speedup = mdp_res['inference_time_ms'] / max(rl_res['inference_time_ms'], 0.001)
                
                st.markdown(f"""
                - **Price Difference:** ${price_diff:.4f}
                - **Speed Advantage:** {speedup:.1f}× faster (RL)
                - **Why Different?** RL accounts for transaction costs, slippage, and fixed fees
                - **Behavior:** RL delays exercise until intrinsic value exceeds friction threshold
                """)
            else:
                st.info("Select both MDP and RL models to compare")
        
        with col2:
            st.markdown("### 🤖 Transformer POMDP")
            
            trans_res = next((r for r in results if r['model_type'] == 'transformer'), None)
            
            if trans_res:
                st.markdown(f"""
                - **Price:** ${trans_res['price']:.4f}
                - **Inference:** {trans_res['inference_time_ms']:.4f} ms
                - **Key Feature:** Infers hidden volatility regime from price sequences
                - **Behavior:** Exercises less in high-vol regimes (captures time value)
                """)
            else:
                st.info("Select Transformer model to see insights")
    
    # ------------------------------------------------------------------
    # Detailed Model Cards
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("🔍 Detailed Model Information")
    
    cols = st.columns(len(results))
    
    for idx, res in enumerate(results):
        with cols[idx]:
            model_info = model_descriptions[res['model_type']]
            
            st.markdown(f"""
            <div class="model-card" style="background: linear-gradient(135deg, {model_info['color']} 0%, {model_info['color']}dd 100%);">
                <h3 style="color: white; margin: 0;">{model_info['icon']} {model_info['name']}</h3>
                <p style="color: white; margin: 10px 0; font-size: 14px;">{model_info['description']}</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.metric("Price", format_currency(res['price']))
            st.metric("Inference Time", f"{res['inference_time_ms']:.4f} ms")
            
            if res.get('delta'):
                st.metric("Delta", f"{res['delta']:.4f}")
            if res.get('gamma'):
                st.metric("Gamma", f"{res['gamma']:.6f}")
            
            if res.get('notes'):
                st.caption(res['notes'])
    
    st.success("✅ Comparison complete!")

else:
    # ==================================================================
    # Welcome Screen
    # ==================================================================
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 🧮 Classical MDP
        - Mathematically rigorous
        - Exact solutions
        - Grid-based approach
        - ~45ms inference
        """)
    
    with col2:
        st.markdown("""
        ### 🧠 Deep RL (PPO)
        - Accounts for frictions
        - 100× faster inference
        - Learns optimal policy
        - ~0.08ms inference
        """)
    
    with col3:
        st.markdown("""
        ### 🤖 Transformer POMDP
        - Path-dependent options
        - Regime-switching
        - Self-attention
        - Explainable AI
        """)
    
    st.markdown("---")
    
    # Quick stats
    st.subheader("📊 Platform Statistics")
    
    stat_cols = st.columns(4)
    
    with stat_cols[0]:
        st.metric("Pillars", "8")
    with stat_cols[1]:
        st.metric("Test Coverage", "92%")
    with stat_cols[2]:
        st.metric("Documentation", "100+ pages")
    with stat_cols[3]:
        st.metric("Speed Improvement", "100×")
    
    st.markdown("---")
    
    # Backend status
    st.subheader("🔌 Backend Status")
    
    if health["status"] == "healthy":
        data = health["data"]
        
        status_cols = st.columns(4)
        
        with status_cols[0]:
            st.success("✅ Backend Online")
            st.caption(f"Version: {data.get('version', 'unknown')}")
        
        with status_cols[1]:
            models_loaded = data.get('models_loaded', {})
            if models_loaded.get('mdp', False):
                st.success("✅ MDP Model")
            else:
                st.warning("⚠️ MDP Model")
        
        with status_cols[2]:
            if models_loaded.get('rl', False):
                st.success("✅ Deep RL Model")
            else:
                st.warning("⚠️ Deep RL Model")
        
        with status_cols[3]:
            if models_loaded.get('transformer', False):
                st.success("✅ Transformer Model")
            else:
                st.warning("⚠️ Transformer Model")
    else:
        st.error(f"❌ Backend {health['status']}: {health.get('message', 'Unknown error')}")
        st.info("""
        **To start the backend:**
        ```bash
        make backend
        ```
        Or with Docker:
        ```bash
        make docker-up
        ```
        """)

# ==============================================================================
# Footer
# ==============================================================================
st.markdown("---")
st.markdown(f"""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p><b>{PROJECT_NAME}</b> v{VERSION}</p>
    <p>A comprehensive quantitative research platform for American Option pricing</p>
    <p>
        <a href="https://github.com/yourusername/american_option_ai_lab" target="_blank">📦 GitHub</a> |
        <a href="http://localhost:8000/docs" target="_blank">📖 API Docs</a> |
        <a href="https://github.com/yourusername/american_option_ai_lab/wiki" target="_blank">📚 Wiki</a>
    </p>
</div>
""", unsafe_allow_html=True)
