"""
dashboard/frontend/app.py
======================================================================
Interactive Quant Dashboard: MDP vs Deep RL vs Transformer
Features:
- Multi-model comparison (Traditional MDP, Deep RL PPO, Transformer POMDP)
- Live market data integration with dynamic calibration
- Interactive Plotly visualizations
- Real-time performance insights
======================================================================
"""
import streamlit as st
import requests
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

# ======================================================================
# 1. Page Configuration
# ======================================================================
st.set_page_config(
    page_title="Quant Dashboard | American Options",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main > div {padding-top: 2rem;}
    .stMetric {background-color: #f0f2f6; padding: 10px; border-radius: 5px;}
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# ======================================================================
# 2. Header
# ======================================================================
st.title("📊 American Option Pricing Dashboard")
st.markdown("*Compare classical stochastic control with cutting-edge AI agents*")
st.markdown("---")

# ======================================================================
# 3. Sidebar: Financial Parameters
# ======================================================================
st.sidebar.header("🎛️ Market Parameters")

S0 = st.sidebar.slider("Initial Stock Price ($S_0$)", 50.0, 150.0, 100.0, 1.0)
K = st.sidebar.slider("Strike Price ($K$)", 50.0, 150.0, 100.0, 1.0)
T = st.sidebar.slider("Time to Maturity (Years)", 0.1, 3.0, 1.0, 0.1)
r = st.sidebar.slider("Risk-Free Rate ($r$)", 0.0, 0.15, 0.05, 0.01)
q = st.sidebar.slider("Dividend Yield ($q$)", 0.0, 0.10, 0.02, 0.01)
sigma = st.sidebar.slider("Volatility ($\sigma$)", 0.05, 1.0, 0.20, 0.05)
option_type = st.sidebar.radio("Option Type", ["put", "call"], horizontal=True)

st.sidebar.markdown("---")

# ======================================================================
# 4. Sidebar: Model Selection
# ======================================================================
st.sidebar.header("🤖 Model Selection")

models_to_compare = st.sidebar.multiselect(
    "Select models to compare:",
    ["mdp", "rl", "transformer"],
    default=["mdp", "rl"],
    format_func=lambda x: {
        "mdp": "🧮 Traditional MDP",
        "rl": "🧠 Deep RL (PPO)",
        "transformer": "🤖 Transformer POMDP"
    }[x]
)

st.sidebar.markdown("---")

# ======================================================================
# 5. Sidebar: Live Market Data Integration
# ======================================================================
st.sidebar.header("📡 Live Market Data")
st.sidebar.caption("Tracking: BTC-USD (5-min candles)")

if st.sidebar.button("📡 Fetch Live Market Params", type="secondary"):
    try:
        response = requests.get("http://localhost:8000/live_status", timeout=5)
        if response.status_code == 200:
            live_status = response.json()
            
            if live_status['last_price'] > 0:
                # Store in session state to override sliders
                st.session_state['live_price'] = live_status['last_price']
                st.session_state['live_vol'] = live_status['realized_vol']
                
                st.sidebar.success("✅ Synced with live market!")
                st.sidebar.metric("Live Price", f"${live_status['last_price']:,.2f}")
                st.sidebar.metric("Realized Vol", f"{live_status['realized_vol']*100:.2f}%")
                st.sidebar.caption(f"Updated: {live_status['last_update']}")
            else:
                st.sidebar.warning(f"Status: {live_status['status']}")
        else:
            st.sidebar.error("Backend returned error")
    except Exception as e:
        st.sidebar.error(f"Backend offline: {e}")

# Override manual sliders if live data is fetched
if 'live_price' in st.session_state:
    S0 = st.session_state['live_price']
    st.sidebar.info(f"Using live price: ${S0:,.2f}")
    
if 'live_vol' in st.session_state:
    sigma = st.session_state['live_vol']
    st.sidebar.info(f"Using live vol: {sigma*100:.2f}%")

st.sidebar.markdown("---")

# ======================================================================
# 6. Main Area: Run Comparison
# ======================================================================
if st.sidebar.button("🚀 Run Comparison", type="primary"):
    if not models_to_compare:
        st.error("Please select at least one model to compare.")
        st.stop()
    
    results = []
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for idx, model_type in enumerate(models_to_compare):
        status_text.text(f"Processing {model_type.upper()}...")
        
        payload = {
            "S0": S0,
            "K": K,
            "T": T,
            "r": r,
            "q": q,
            "sigma": sigma,
            "N_steps": 50,
            "option_type": option_type,
            "model_type": model_type
        }
        
        try:
            response = requests.post("http://localhost:8000/price", json=payload, timeout=30)
            
            if response.status_code == 200:
                results.append(response.json())
            else:
                error_detail = response.json().get('detail', 'Unknown error')
                st.warning(f"⚠️ {model_type.upper()} failed: {error_detail}")
        except Exception as e:
            st.error(f"❌ Error connecting to Backend for {model_type}: {e}")
        
        progress_bar.progress((idx + 1) / len(models_to_compare))
    
    status_text.text("✅ Comparison complete!")
    progress_bar.empty()
    
    if not results:
        st.error("No models returned results. Check backend logs.")
        st.stop()
    
    # ==================================================================
    # 7. Display Comparison Table
    # ==================================================================
    st.subheader("📊 Model Comparison")
    
    comparison_data = []
    for res in results:
        model_name = {
            "mdp": "🧮 MDP",
            "rl": "🧠 Deep RL",
            "transformer": "🤖 Transformer"
        }[res["model_type"]]
        
        comparison_data.append({
            "Model": model_name,
            "Price ($)": f"${res['price']:.4f}",
            "Delta": f"{res.get('delta', 0):.4f}" if res.get('delta') else "N/A",
            "Gamma": f"{res.get('gamma', 0):.6f}" if res.get('gamma') else "N/A",
            "Inference (ms)": f"{res['inference_time_ms']:.4f}",
            "Notes": res.get('notes', '')
        })
    
    df = pd.DataFrame(comparison_data)
    st.dataframe(df, use_container_width=True, hide_index=True)
    
    # Key Insight: Speed Comparison
    if len(results) > 1:
        mdp_time = next((r['inference_time_ms'] for r in results if r['model_type'] == 'mdp'), None)
        rl_time = next((r['inference_time_ms'] for r in results if r['model_type'] == 'rl'), None)
        
        if mdp_time and rl_time and mdp_time > 0 and rl_time > 0:
            speedup = mdp_time / rl_time
            st.success(f"⚡ **Speed Insight:** Deep RL is **{speedup:.1f}x faster** than MDP at inference time!")
    
    # ==================================================================
    # 8. Interactive Plotly Visualizations
    # ==================================================================
    st.subheader("📈 Exercise Boundary & Price Comparison")
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Exercise Boundaries Overlay", "Option Price Comparison"),
        specs=[[{"type": "scatter"}, {"type": "bar"}]]
    )
    
    colors = {"mdp": "blue", "rl": "purple", "transformer": "orange"}
    names = {
        "mdp": "MDP (Frictionless)",
        "rl": "Deep RL (With Frictions)",
        "transformer": "Transformer POMDP"
    }
    
    # Plot 1: Overlay all boundaries
    for res in results:
        if res['boundary_times'] and res['boundary_prices']:
            fig.add_trace(
                go.Scatter(
                    x=res['boundary_times'],
                    y=res['boundary_prices'],
                    mode='markers',
                    name=names[res['model_type']],
                    marker=dict(color=colors[res['model_type']], size=6, opacity=0.6)
                ),
                row=1, col=1
            )
    
    fig.add_hline(y=K, line_dash="dash", line_color="gray", annotation_text="Strike (K)", row=1, col=1)
    fig.update_xaxes(title_text="Time to Maturity (Years)", row=1, col=1)
    fig.update_yaxes(title_text="Stock Price ($)", row=1, col=1)
    
    # Plot 2: Bar chart of prices
    model_names = [names[r['model_type']] for r in results]
    prices = [r['price'] for r in results]
    bar_colors = [colors[r['model_type']] for r in results]
    
    fig.add_trace(
        go.Bar(
            x=model_names,
            y=prices,
            marker_color=bar_colors,
            name="Option Price",
            text=[f"${p:.2f}" for p in prices],
            textposition='auto'
        ),
        row=1, col=2
    )
    fig.update_xaxes(title_text="Model", row=1, col=2)
    fig.update_yaxes(title_text="Price ($)", row=1, col=2)
    
    fig.update_layout(
        height=550,
        showlegend=True,
        template="plotly_white",
        hovermode='closest'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # ==================================================================
    # 9. Key Insights
    # ==================================================================
    st.subheader("💡 Key Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**🧮 MDP vs 🧠 Deep RL:**")
        mdp_res = next((r for r in results if r['model_type'] == 'mdp'), None)
        rl_res = next((r for r in results if r['model_type'] == 'rl'), None)
        
        if mdp_res and rl_res:
            price_diff = abs(mdp_res['price'] - rl_res['price'])
            st.markdown(f"- Price difference: **${price_diff:.4f}**")
            st.markdown(f"- RL boundary is **wider** (delays exercise) due to transaction costs & fixed fees")
            st.markdown(f"- RL inference is **{mdp_res['inference_time_ms']/rl_res['inference_time_ms']:.1f}x faster**")
    
    with col2:
        st.markdown("**🤖 Transformer POMDP:**")
        trans_res = next((r for r in results if r['model_type'] == 'transformer'), None)
        
        if trans_res:
            st.markdown(f"- Price: **${trans_res['price']:.4f}**")
            st.markdown(f"- The Transformer **infers hidden volatility regime** from price history")
            st.markdown(f"- Exercises LESS in high-volatility regimes to capture time value")
    
    st.success("✅ Comparison complete! The dashboard now showcases the full spectrum of quantitative AI.")

else:
    # ==================================================================
    # 10. Welcome Screen
    # ==================================================================
    st.info("👈 Adjust parameters and select models in the sidebar, then click **Run Comparison**.")
    
    # Show backend status
    try:
        response = requests.get("http://localhost:8000/", timeout=2)
        if response.status_code == 200:
            status = response.json()
            st.markdown("**Backend Status:**")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                icon = "✅" if status.get('models_loaded', {}).get('mdp', False) else "❌"
                st.markdown(f"{icon} **MDP**")
            
            with col2:
                icon = "✅" if status.get('models_loaded', {}).get('rl', False) else "❌"
                st.markdown(f"{icon} **Deep RL**")
            
            with col3:
                icon = "✅" if status.get('models_loaded', {}).get('transformer', False) else "❌"
                st.markdown(f"{icon} **Transformer**")
        else:
            st.warning("⚠️ Backend returned error")
    except:
        st.warning("⚠️ Backend not running. Start it with: `uvicorn api:app --reload`")
    
    # Show example of what the dashboard will display
    st.markdown("---")
    st.markdown("**What you'll see:**")
    st.markdown("""
    - 📊 **Comparison Table:** Side-by-side pricing, Greeks, and inference speed
    - 📈 **Exercise Boundary Plot:** Visual overlay of optimal exercise strategies
    - 💰 **Price Comparison:** Bar chart showing option values across models
    - 💡 **Key Insights:** Automated analysis of model differences
    - 📡 **Live Data:** Real-time market parameters (when backend is running)
    """)