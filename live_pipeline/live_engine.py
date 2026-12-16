"""
live_pipeline/live_engine.py
======================================================================
Background Thread-Safe Engine for Live Market Data & Dynamic Calibration.
Fetches intraday data and calculates Realized Volatility in real-time.
======================================================================
"""
import threading
import time
import logging
import numpy as np
import pandas as pd
import yfinance as yf

class LiveMarketEngine:
    """
    Singleton background worker that continuously fetches market data 
    and updates the calibrated volatility parameters.
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(LiveMarketEngine, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        
        # Configuration
        self.ticker = "BTC-USD"       # Change to "SPY", "ETH-USD", etc.
        self.interval = "5m"          # 5-minute candles
        self.period = "1d"            # Last 24 hours
        self.vol_window = 50          # Number of returns to use for vol calculation
        
        # Thread-safe state dictionary
        self.state = {
            "ticker": self.ticker,
            "last_price": 0.0,
            "realized_vol": 0.0,
            "last_update": "Never",
            "status": "Initializing..."
        }
        self._initialized = True
        
        # Start the background daemon thread
        self._thread = threading.Thread(target=self._background_loop, daemon=True)
        self._thread.start()
        logging.info("🚀 LiveMarketEngine background thread started.")

    def _background_loop(self):
        """Runs continuously in the background, updating market state."""
        while True:
            try:
                self.state["status"] = "Fetching data..."
                
                # Fetch live intraday data
                df = yf.download(self.ticker, interval=self.interval, period=self.period, progress=False)
                
                if not df.empty:
                    # Handle yfinance multi-level columns (if applicable)
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                        
                    closes = df['Close'].dropna()
                    
                    if len(closes) > 1:
                        # Calculate log returns
                        log_returns = np.diff(np.log(closes))
                        
                        # Update state
                        self.state["last_price"] = float(closes.iloc[-1])
                        self.state["last_update"] = str(closes.index[-1].strftime('%Y-%m-%d %H:%M:%S'))
                        
                        # Dynamic Calibration: Calculate Annualized Realized Volatility
                        if len(log_returns) >= self.vol_window:
                            recent_returns = log_returns[-self.vol_window:]
                        else:
                            recent_returns = log_returns
                            
                        # Annualization factor for 5-minute candles (288 candles per day * 252 trading days)
                        # For crypto (24/7), we use 365 days. Let's use 252 for traditional, or 365 for crypto.
                        ann_factor = np.sqrt(365 * 24 * 12) 
                        self.state["realized_vol"] = float(np.std(recent_returns) * ann_factor)
                        
                        self.state["status"] = "Live"
                else:
                    self.state["status"] = "No data received (Market closed?)"
                    
            except Exception as e:
                self.state["status"] = f"Error: {str(e)}"
                logging.error(f"Live engine error: {e}")
                
            # Sleep for 60 seconds before next update
            time.sleep(60)

    def get_state(self) -> dict:
        """Returns a thread-safe copy of the current market state."""
        return self.state.copy()

# Initialize the engine when the module is imported
live_engine = LiveMarketEngine()