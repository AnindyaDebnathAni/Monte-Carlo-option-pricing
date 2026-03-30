"""
Web UI for Monte Carlo Option Pricing

Interactive dashboard using Streamlit to visualize and price options
with real-time market data.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

from models.option import EuropeanCall, EuropeanPut, AsianCall, AsianPut, BarrierCall, BarrierPut
from monte_carlo import MonteCarloPricer
from utils.black_scholes import black_scholes_call, black_scholes_put
from utils.market_data import get_stock_parameters
from utils.plotting import plot_price_paths, plot_price_histogram, plot_comparison


# Page configuration
st.set_page_config(
    page_title="Anindya's Monte Carlo Pricer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Theme definitions
THEMES = {
    "🌑 Dark (Pitch Black)": {
        "bg": "#000000",
        "sidebar_bg": "#0a0a0a",
        "text": "#ffffff",
        "accent": "#00ff88",
        "accent_glow": "rgba(0, 255, 136, 0.4)",
        "secondary_text": "#888888",
        "tab_bg": "#111111",
        "divider": "#222222",
        "success_bg": "rgba(0, 255, 136, 0.15)",
        "error_bg": "rgba(255, 68, 68, 0.15)",
        "info_bg": "rgba(0, 255, 136, 0.1)",
    },
    "🌙 Dark (Professional)": {
        "bg": "#1a1a2e",
        "sidebar_bg": "#16213e",
        "text": "#ffffff",
        "accent": "#00d4ff",
        "accent_glow": "rgba(0, 212, 255, 0.3)",
        "secondary_text": "#b0b0b0",
        "tab_bg": "#16213e",
        "divider": "#0f3460",
        "success_bg": "rgba(0, 200, 81, 0.2)",
        "error_bg": "rgba(255, 68, 68, 0.2)",
        "info_bg": "rgba(0, 212, 255, 0.1)",
    },
    "☀️ Light": {
        "bg": "#f8f9fa",
        "sidebar_bg": "#ffffff",
        "text": "#1a1a2e",
        "accent": "#0066cc",
        "accent_glow": "rgba(0, 102, 204, 0.2)",
        "secondary_text": "#6c757d",
        "tab_bg": "#e9ecef",
        "divider": "#dee2e6",
        "success_bg": "rgba(40, 167, 69, 0.15)",
        "error_bg": "rgba(220, 53, 69, 0.15)",
        "info_bg": "rgba(0, 123, 255, 0.1)",
    }
}


def apply_theme(theme_name: str):
    """Apply the selected theme CSS."""
    theme = THEMES[theme_name]
    st.markdown(f"""
        <style>
        /* Main app styling */
        .stApp {{
            background-color: {theme['bg']} !important;
        }}
        
        /* Sidebar styling */
        [data-testid="stSidebar"] {{
            background-color: {theme['sidebar_bg']} !important;
        }}
        [data-testid="stSidebar"] * {{
            color: {theme['text']} !important;
        }}
        
        /* Main content text */
        .stMarkdown, .stText, p, span, label, h1, h2, h3, h4, h5, h6 {{
            color: {theme['text']} !important;
        }}
        
        /* Title styling */
        h1 {{
            color: {theme['accent']} !important;
            text-shadow: 0 0 10px {theme['accent_glow']};
        }}
        
        /* Metric cards */
        [data-testid="stMetricValue"] {{
            color: {theme['accent']} !important;
            font-size: 28px !important;
            font-weight: bold !important;
        }}
        [data-testid="stMetricLabel"] {{
            color: {theme['secondary_text']} !important;
        }}
        
        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {{
            background-color: {theme['tab_bg']};
            border-radius: 10px;
        }}
        .stTabs [data-baseweb="tab"] {{
            color: {theme['text']} !important;
        }}
        
        /* Success/Error messages */
        .stSuccess {{
            background-color: {theme['success_bg']} !important;
        }}
        .stError {{
            background-color: {theme['error_bg']} !important;
        }}
        
        /* Divider */
        hr {{
            border-color: {theme['divider']} !important;
        }}
        
        /* Info boxes */
        .stInfo {{
            background-color: {theme['info_bg']} !important;
        }}
        
        /* Input fields for light theme */
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stSelectbox"] > div {{
            background-color: {theme['sidebar_bg']} !important;
            color: {theme['text']} !important;
        }}
        </style>
    """, unsafe_allow_html=True)


def main():
    # Theme selector at the very top of sidebar (before other content)
    with st.sidebar:
        theme = st.selectbox(
            "🎨 Theme:",
            list(THEMES.keys()),
            index=1,  # Default to Professional Dark
            key="theme_selector"
        )
    
    # Apply the selected theme
    apply_theme(theme)
    
    st.title("📈 Monte Carlo Pricing System")
    st.markdown("Real-time option pricing with live market data")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Data source selection
        data_source = st.radio(
            "Data Source:",
            ["Live Market Data", "Manual Input"]
        )
        
        if data_source == "Live Market Data":
            st.subheader("Stock Selection")
            ticker_display = st.selectbox(
                "Select Stock Ticker:",
                ["APPLE", "MICROSOFT", "GOOGLE", "AMAZON", "TESLA", "META", "NVIDIA"]
            )
            # Map display names to ticker symbols
            ticker_map = {
                "APPLE": "AAPL",
                "MICROSOFT": "MSFT",
                "GOOGLE": "GOOGL",
                "AMAZON": "AMZN",
                "TESLA": "TSLA",
                "META": "META",
                "NVIDIA": "NVDA"
            }
            ticker = ticker_map[ticker_display]
            
            with st.spinner(f"Fetching data for {ticker}..."):
                try:
                    market_params = get_stock_parameters(ticker, period="1y")
                    spot_price = market_params['spot_price']
                    volatility = market_params['volatility']
                    st.success(f"✓ Data fetched successfully")
                except Exception as e:
                    st.error(f"Error fetching {ticker}: {e}")
                    return
        else:
            st.subheader("Manual Parameters")
            spot_price = st.number_input("Spot Price (S):", value=100.0, min_value=1.0)
            volatility = st.number_input("Volatility (%):", value=20.0, min_value=0.1) / 100
        
        # Option parameters
        st.subheader("Option Parameters")
        option_type = st.selectbox(
            "Option Type:",
            ["European Call", "European Put", "Asian Call", "Asian Put", "Barrier Call", "Barrier Put"]
        )
        
        strike_price = st.number_input("Strike Price (K):", value=spot_price, min_value=1.0)
        
        days_to_expiry = st.slider("Days to Expiry:", 1, 365, 30)
        maturity = days_to_expiry / 365.0
        
        risk_free_rate = st.number_input("Risk-free Rate (%):", value=5.0, min_value=0.0) / 100
        
        # Barrier level (if applicable)
        if "Barrier" in option_type:
            barrier_level = st.number_input("Barrier Level (B):", value=spot_price * 1.3, min_value=1.0)
        
        # Simulation parameters
        st.subheader("Simulation Parameters")
        n_paths = st.select_slider(
            "Number of Paths:",
            options=[1000, 5000, 10000, 50000, 100000, 500000],
            value=100000
        )
        
        n_steps = st.select_slider(
            "Time Steps:",
            options=[50, 100, 126, 252, 504],
            value=252
        )
        
        use_numba = st.checkbox("Use Numba Acceleration", value=False)
    
    # Main content
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Current Price", f"${spot_price:.2f}")
    with col2:
        st.metric("Volatility", f"{volatility*100:.2f}%")
    with col3:
        st.metric("Risk-free Rate", f"{risk_free_rate*100:.2f}%")
    
    st.divider()
    
    # Pricing calculation
    st.subheader("📊 Option Pricing Results")
    
    try:
        # Create option
        if option_type == "European Call":
            option = EuropeanCall(strike=strike_price, maturity=maturity)
            bs_price = black_scholes_call(spot_price, strike_price, maturity, risk_free_rate, volatility)
        elif option_type == "European Put":
            option = EuropeanPut(strike=strike_price, maturity=maturity)
            bs_price = black_scholes_put(spot_price, strike_price, maturity, risk_free_rate, volatility)
        elif option_type == "Asian Call":
            option = AsianCall(strike=strike_price, maturity=maturity)
            bs_price = None  # No closed-form solution
        elif option_type == "Asian Put":
            option = AsianPut(strike=strike_price, maturity=maturity)
            bs_price = None
        elif option_type == "Barrier Call":
            option = BarrierCall(strike=strike_price, maturity=maturity, barrier=barrier_level)
            bs_price = None
        elif option_type == "Barrier Put":
            option = BarrierPut(strike=strike_price, maturity=maturity, barrier=barrier_level)
            bs_price = None
        
        # Create pricer
        pricer = MonteCarloPricer(
            spot_price=spot_price,
            risk_free_rate=risk_free_rate,
            volatility=volatility,
            seed=42
        )
        
        # Price option
        with st.spinner("Running Monte Carlo simulation..."):
            mc_price, mc_std, paths = pricer.price(
                option=option,
                n_paths=n_paths,
                n_steps=n_steps,
                use_numba=use_numba,
                return_paths=True
            )
        
        # Display results
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("MC Price", f"${mc_price:.4f}")
        with col2:
            st.metric("Std Error", f"${mc_std:.4f}")
        if bs_price is not None:
            with col3:
                st.metric("BS Price", f"${bs_price:.4f}")
            with col4:
                diff_pct = (abs(mc_price - bs_price) / bs_price) * 100
                st.metric("Difference", f"{diff_pct:.2f}%")
        
        st.divider()
        
        # Visualizations
        st.subheader("📈 Visualizations")
        
        tab1, tab2, tab3 = st.tabs(["Price Paths", "Final Distribution", "Comparison"])
        
        with tab1:
            st.write("Sample of simulated price paths")
            time_grid = np.linspace(0, maturity, paths.shape[1])
            
            n_to_plot = min(100, paths.shape[0])
            indices = np.random.choice(paths.shape[0], size=n_to_plot, replace=False)
            
            fig = go.Figure()
            for idx in indices:
                fig.add_trace(go.Scatter(
                    x=time_grid, 
                    y=paths[idx, :], 
                    mode='lines', 
                    line=dict(width=1, color='rgba(31, 119, 180, 0.1)'),
                    hoverinfo='none',
                    showlegend=False
                ))
            
            fig.update_layout(
                title=f"{option_type} - Price Paths (Sample of {n_to_plot})",
                xaxis_title="Time (years)",
                yaxis_title="Asset Price",
                template="plotly_white",
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.write("Distribution of final asset prices")
            final_prices = paths[:, -1]
            
            fig = px.histogram(
                x=final_prices, 
                nbins=100, 
                title="Distribution of Final Prices",
                labels={'x': 'Final Asset Price', 'y': 'Frequency'},
                template="plotly_white",
                color_discrete_sequence=['#1f77b4']
            )
            
            fig.add_vline(x=strike_price, line_dash="dash", line_color="red", annotation_text=f"Strike: ${strike_price:.2f}")
            fig.add_vline(x=np.mean(final_prices), line_dash="dash", line_color="green", annotation_text=f"Mean: ${np.mean(final_prices):.2f}")
            
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            if bs_price is not None:
                st.write("Monte Carlo vs Black-Scholes comparison")
                
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=['Monte Carlo', 'Black-Scholes'],
                    y=[mc_price, bs_price],
                    text=[f"${mc_price:.4f}", f"${bs_price:.4f}"],
                    textposition='auto',
                    marker_color=['#1f77b4', '#ff7f0e'],
                    error_y=dict(type='data', array=[mc_std, 0], visible=True)
                ))
                
                fig.update_layout(
                    title=f"{option_type} - Price Comparison",
                    yaxis_title="Option Price",
                    template="plotly_white",
                    height=500
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Black-Scholes price not available for this option type (no closed-form solution)")
        
        st.divider()
        
        # Convergence analysis
        if st.checkbox("Show Convergence Analysis", value=False):
            st.subheader("🔄 Convergence Analysis")
            with st.spinner("Running convergence analysis..."):
                n_sims, prices = pricer.price_convergence(
                    option,
                    n_steps=n_steps,
                    max_paths=min(100000, n_paths),
                    n_points=15,
                    use_numba=use_numba
                )
                
                fig_conv = go.Figure()
                fig_conv.add_trace(go.Scatter(
                    x=n_sims, y=prices, mode='lines+markers', name='Monte Carlo',
                    line=dict(color='#1f77b4')
                ))
                if bs_price is not None:
                    fig_conv.add_hline(y=bs_price, line_dash="dash", line_color="red", annotation_text=f"BS: ${bs_price:.4f}")
                
                fig_conv.update_layout(
                    title="Price Convergence",
                    xaxis_title="Number of Simulations",
                    yaxis_title="Option Price",
                    xaxis_type="log",
                    template="plotly_white",
                    height=400
                )
                st.plotly_chart(fig_conv, use_container_width=True)
                
                # Error convergence
                if bs_price is not None:
                    errors = np.abs(prices - bs_price)
                    
                    fig_err = go.Figure()
                    fig_err.add_trace(go.Scatter(
                        x=n_sims, y=errors, mode='lines+markers', name='Absolute Error',
                        line=dict(color='green')
                    ))
                    
                    ref_line = errors[0] * np.sqrt(n_sims[0] / n_sims)
                    fig_err.add_trace(go.Scatter(
                        x=n_sims, y=ref_line, mode='lines', name='1/√N reference',
                        line=dict(color='red', dash='dash')
                    ))
                    
                    fig_err.update_layout(
                        title="Error Convergence",
                        xaxis_title="Number of Simulations",
                        yaxis_title="Absolute Error",
                        xaxis_type="log",
                        yaxis_type="log",
                        template="plotly_white",
                        height=400
                    )
                    st.plotly_chart(fig_err, use_container_width=True)
    
    except Exception as e:
        st.error(f"Error during pricing: {str(e)}")
        st.info("Please check your parameters and try again.")
    
    # Footer
    st.divider()
    st.markdown("""
    ---
    **Monte Carlo Pricing System** | Real-time market data from Yahoo Finance
    
    Made by Anindya Debnath Ani
    """)


if __name__ == "__main__":
    main()
