#!/usr/bin/env python3
"""
hybrid_market_data.py - Hybrid data provider
Uses Yahoo Finance for historical data (always works)
Uses Alpaca for real-time quotes and trading
Seamlessly switches to Alpaca when it's working
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union
import yfinance as yf

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame

logger = logging.getLogger(__name__)

class HybridMarketDataProvider:
    """
    Hybrid market data provider that intelligently uses multiple sources
    - Yahoo Finance for historical data (always works, free)
    - Alpaca for real-time quotes and trade execution
    - Automatic fallback if one source fails
    """
    
    def __init__(self, trading_client=None, alpaca_api_key: str = None, 
                 feed: str = 'sip'):
        """Initialize with multiple data sources"""
        
        self.trading_client = trading_client
        self.alpaca_key = alpaca_api_key
        self.alpaca_secret = alpaca_api_secret
        self.feed = feed  # Keep for when Alpaca works
        
        # Initialize Alpaca client (for when it works)
        self.alpaca_available = False
        if alpaca_api_key and alpaca_api_secret:
            try:
                self.data_client = StockHistoricalDataClient(
                    api_key=alpaca_api_key,
                    secret_key=alpaca_api_secret
                )
                # Test if Alpaca works
                self._test_alpaca()
            except Exception as e:
                logger.warning(f"Alpaca initialization failed: {e}")
                self.data_client = None
        
        # Cache for data
        self.cache = {}
        self.cache_duration = 300  # 5 minutes
        
        logger.info(f"Hybrid Market Data Provider initialized")
        logger.info(f"  Yahoo Finance: ✓ Available (primary for historical)")
        logger.info(f"  Alpaca: {'✓ Available' if self.alpaca_available else '✗ Not available (will retry)'}")
    
    def _test_alpaca(self):
        """Test if Alpaca data is available"""
        try:
            request = StockLatestQuoteRequest(
                symbol_or_symbols=['SPY'],
                feed='iex'  # Try IEX first
            )
            quotes = self.data_client.get_stock_latest_quote(request)
            if quotes and 'SPY' in quotes:
                self.alpaca_available = True
                logger.info("Alpaca quotes are working")
        except Exception as e:
            self.alpaca_available = False
            logger.debug(f"Alpaca not available: {e}")
    
    def get_price_data(self, symbol: str, timeframe: str = 'Day', limit: int = 100) -> pd.DataFrame:
        """
        Get historical price data - tries Alpaca first, falls back to Yahoo
        This ensures compatibility with existing code
        """
        
        # Try Alpaca first (for when it starts working)
        if self.alpaca_available and self.data_client:
            try:
                df = self._get_alpaca_data(symbol, timeframe, limit)
                if not df.empty:
                    return df
            except Exception as e:
                logger.debug(f"Alpaca data failed, using Yahoo: {e}")
        
        # Fall back to Yahoo Finance (always works)
        return self._get_yahoo_data(symbol, timeframe, limit)
    
    def _get_yahoo_data(self, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
        """Get data from Yahoo Finance"""
        try:
            # Map timeframes to Yahoo periods
            if timeframe == 'Day':
                period = '3mo' if limit > 60 else '1mo'
                interval = '1d'
            elif timeframe == 'Hour':
                period = '5d'
                interval = '1h'
            elif timeframe == '5Min':
                period = '1d'
                interval = '5m'
            else:
                period = '1mo'
                interval = '1d'
            
            # Fetch from Yahoo
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)
            
            if df.empty:
                logger.warning(f"No Yahoo data for {symbol}")
                return pd.DataFrame()
            
            # Standardize column names
            df.columns = [c.lower() for c in df.columns]
            
            # Remove timezone if present
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            
            # Rename index to timestamp for compatibility
            df.index.name = 'timestamp'
            
            # Limit rows if needed
            if len(df) > limit:
                df = df.iloc[-limit:]
            
            logger.debug(f"Got {len(df)} bars from Yahoo for {symbol}")
            return df
            
        except Exception as e:
            logger.error(f"Yahoo data error for {symbol}: {e}")
            return pd.DataFrame()
    
    def _get_alpaca_data(self, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
        """Get data from Alpaca when available"""
        try:
            # Map timeframe strings to Alpaca TimeFrame
            timeframe_map = {
                'Minute': TimeFrame.Minute,
                '5Min': TimeFrame(5, 'Min'),
                '15Min': TimeFrame(15, 'Min'),
                'Hour': TimeFrame.Hour,
                'Day': TimeFrame.Day
            }
            
            tf = timeframe_map.get(timeframe, TimeFrame.Day)
            
            # Calculate date range
            end = datetime.now()
            if timeframe in ['Minute', '5Min', '15Min']:
                start = end - timedelta(days=5)
            elif timeframe == 'Hour':
                start = end - timedelta(days=30)
            else:
                start = end - timedelta(days=365)
            
            # Request data with configured feed
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=tf,
                start=start,
                end=end,
                limit=limit,
                feed=self.feed  # Use configured feed (sip when working)
            )
            
            bars = self.data_client.get_stock_bars(request)
            
            if symbol not in bars or bars[symbol] is None or len(bars[symbol]) == 0:
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame([{
                'timestamp': bar.timestamp,
                'open': bar.open,
                'high': bar.high,
                'low': bar.low,
                'close': bar.close,
                'volume': bar.volume
            } for bar in bars[symbol]])
            
            if not df.empty:
                df.set_index('timestamp', inplace=True)
                df.index = pd.to_datetime(df.index)
                df = df.sort_index()
            
            return df
            
        except Exception as e:
            logger.debug(f"Alpaca data failed: {e}")
            return pd.DataFrame()
    
    def get_latest_quote(self, symbol: str) -> Dict:
        """Get latest quote - tries Alpaca first, falls back to Yahoo"""
        
        # Try Alpaca first (more real-time)
        if self.alpaca_available and self.data_client:
            try:
                request = StockLatestQuoteRequest(
                    symbol_or_symbols=[symbol],
                    feed='iex'  # IEX for quotes even on free tier
                )
                quotes = self.data_client.get_stock_latest_quote(request)
                
                if symbol in quotes and quotes[symbol]:
                    quote = quotes[symbol]
                    return {
                        'bid': float(quote.bid_price) if quote.bid_price else 0,
                        'ask': float(quote.ask_price) if quote.ask_price else 0,
                        'bid_size': int(quote.bid_size) if quote.bid_size else 0,
                        'ask_size': int(quote.ask_size) if quote.ask_size else 0,
                        'timestamp': quote.timestamp,
                        'source': 'alpaca'
                    }
            except Exception as e:
                logger.debug(f"Alpaca quote failed: {e}")
        
        # Fall back to Yahoo
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            return {
                'bid': info.get('bid', 0),
                'ask': info.get('ask', 0),
                'bid_size': info.get('bidSize', 0),
                'ask_size': info.get('askSize', 0),
                'timestamp': datetime.now(),
                'source': 'yahoo'
            }
        except Exception as e:
            logger.error(f"Quote error for {symbol}: {e}")
            return {}
    
    def get_market_status(self) -> Dict:
        """Check if market is open"""
        if self.trading_client:
            try:
                clock = self.trading_client.get_clock()
                return {
                    'is_open': clock.is_open,
                    'next_open': clock.next_open,
                    'next_close': clock.next_close
                }
            except Exception as e:
                logger.error(f"Error getting market status: {e}")
        
        # Fallback to time-based check
        now = datetime.now()
        weekday = now.weekday()
        current_time = now.time()
        
        # Market hours: 9:30 AM - 4:00 PM ET, Monday-Friday
        market_open = weekday < 5 and current_time >= datetime.strptime('09:30', '%H:%M').time() and \
                     current_time <= datetime.strptime('16:00', '%H:%M').time()
        
        return {'is_open': market_open}
    
    def get_tradable_assets(self) -> List[str]:
        """Get list of tradable assets"""
        if self.trading_client:
            try:
                assets = self.trading_client.get_all_assets()
                tradable = [
                    asset.symbol for asset in assets
                    if asset.tradable and asset.status == 'active' 
                    and asset.exchange in ['NASDAQ', 'NYSE', 'ARCA', 'AMEX']
                ]
                return tradable[:1000]
            except Exception as e:
                logger.error(f"Error getting tradable assets: {e}")
        
        # Return popular stocks as fallback
        return ['SPY', 'QQQ', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 
                'TSLA', 'AMD', 'INTC', 'NFLX', 'DIS', 'PYPL', 'SQ', 'ROKU']
    
    def get_news_sentiment(self, symbol: str) -> Dict:
        """Get news sentiment from EOD HD if available"""
            return {'sentiment': 0.5, 'confidence': 0}
        
        try:
            import requests
            params = {
                's': symbol,
                'limit': 10,
                'fmt': 'json'
            }
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                news = response.json()
                if news:
                    sentiments = [item.get('sentiment', 0.5) for item in news if 'sentiment' in item]
                    if sentiments:
                        return {
                            'sentiment': np.mean(sentiments),
                            'confidence': len(sentiments) / 10
                        }
            return {'sentiment': 0.5, 'confidence': 0}
        except Exception as e:
            logger.error(f"Error getting sentiment for {symbol}: {e}")
            return {'sentiment': 0.5, 'confidence': 0}