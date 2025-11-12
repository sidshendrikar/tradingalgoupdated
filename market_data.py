#!/usr/bin/env python3
"""
market_data.py - Market Data Provider for Algo Trader Plus
Properly accesses BarSet objects and uses SIP feed
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union
import time

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest, StockLatestBarRequest
from alpaca.data.timeframe import TimeFrame

logger = logging.getLogger(__name__)

class MarketDataProvider:
    """Market data provider using SIP feed for Algo Trader Plus"""
    
    def __init__(self, trading_client, alpaca_api_key: str, alpaca_api_secret: str,
                 use_sip: bool = True):
        """
        Initialize market data provider with SIP feed access
        
        Args:
            trading_client: Alpaca trading client instance
            alpaca_api_key: Alpaca API key
            alpaca_api_secret: Alpaca API secret
            use_sip: Whether to use SIP feed (True for Algo Trader Plus)
        """
        self.trading_client = trading_client
        self.api_key = alpaca_api_key
        self.api_secret = alpaca_api_secret
        self.use_sip = use_sip
        
        # Initialize data clients
        from alpaca.data import StockHistoricalDataClient, StockDataStream
        from alpaca.data.requests import (
            StockBarsRequest, StockQuotesRequest, 
            StockSnapshotRequest, StockTradesRequest
        )
        
        # Historical data client
        self.historical_client = StockHistoricalDataClient(
            api_key=alpaca_api_key,
            api_secret=alpaca_api_secret
        )
        
        # Real-time data stream (SIP or IEX)
        if use_sip:
            # SIP feed for Algo Trader Plus subscribers
            self.stream = StockDataStream(
                api_key=alpaca_api_key,
                api_secret=alpaca_api_secret,
                feed='sip'  # SIP feed for best quality
            )
            logger.info("Using SIP feed (Algo Trader Plus)")
        else:
            # IEX feed for free/basic plans
            self.stream = StockDataStream(
                api_key=alpaca_api_key,
                api_secret=alpaca_api_secret,
                feed='iex'  # IEX feed for basic plans
            )
            logger.info("Using IEX feed (Basic)")
        
        # Cache for recent data
        self.cache = {}
        self.cache_expiry = {}
        self.cache_duration = timedelta(seconds=5)  # 5 second cache
        
        # Subscription tracking
        self.subscribed_symbols = set()
        self.quote_handlers = {}
        self.trade_handlers = {}
        self.bar_handlers = {}
        
        logger.info(f"Market data provider initialized with {'SIP' if use_sip else 'IEX'} feed")
    
    async def get_snapshot(self, symbols: Union[str, List[str]]) -> Dict:
        """
        Get current snapshot for symbols
        
        Args:
            symbols: Single symbol or list of symbols
            
        Returns:
            Dictionary of snapshots by symbol
        """
        try:
            if isinstance(symbols, str):
                symbols = [symbols]
            
            request = StockSnapshotRequest(symbol_or_symbols=symbols)
            snapshots = self.historical_client.get_stock_snapshot(request)
            
            result = {}
            for symbol, snapshot in snapshots.items():
                if snapshot:
                    result[symbol] = {
                        'symbol': symbol,
                        'price': float(snapshot.latest_trade.price) if snapshot.latest_trade else 0,
                        'bid': float(snapshot.latest_quote.bid_price) if snapshot.latest_quote else 0,
                        'ask': float(snapshot.latest_quote.ask_price) if snapshot.latest_quote else 0,
                        'bid_size': int(snapshot.latest_quote.bid_size) if snapshot.latest_quote else 0,
                        'ask_size': int(snapshot.latest_quote.ask_size) if snapshot.latest_quote else 0,
                        'volume': int(snapshot.daily_bar.volume) if snapshot.daily_bar else 0,
                        'vwap': float(snapshot.daily_bar.vwap) if snapshot.daily_bar else 0,
                        'open': float(snapshot.daily_bar.open) if snapshot.daily_bar else 0,
                        'high': float(snapshot.daily_bar.high) if snapshot.daily_bar else 0,
                        'low': float(snapshot.daily_bar.low) if snapshot.daily_bar else 0,
                        'close': float(snapshot.daily_bar.close) if snapshot.daily_bar else 0,
                        'timestamp': snapshot.latest_trade.timestamp if snapshot.latest_trade else None
                    }
            
            return result
            
        except Exception as e:
            logger.error(f"Error getting snapshot: {str(e)}")
            return {}
    
    async def get_bars(self, symbols: Union[str, List[str]], 
                      timeframe: TimeFrame = TimeFrame.Day,
                      limit: int = 100,
                      start: datetime = None,
                      end: datetime = None) -> Dict[str, pd.DataFrame]:
        """
        Get historical bars for symbols
        
        Args:
            symbols: Single symbol or list of symbols
            timeframe: Bar timeframe
            limit: Number of bars to retrieve
            start: Start datetime
            end: End datetime
            
        Returns:
            Dictionary of DataFrames by symbol
        """
        try:
            if isinstance(symbols, str):
                symbols = [symbols]
            
            # Set default date range if not provided
            if not end:
                end = datetime.now()
            if not start:
                start = end - timedelta(days=30)
            
            request = StockBarsRequest(
                symbol_or_symbols=symbols,
                timeframe=timeframe,
                start=start,
                end=end,
                limit=limit,
                feed='sip' if self.use_sip else 'iex'
            )
            
            bars_data = self.historical_client.get_stock_bars(request)
            
            result = {}
            for symbol in symbols:
                if symbol in bars_data.data:
                    bars = bars_data.data[symbol]
                    if bars:
                        df_data = []
                        for bar in bars:
                            df_data.append({
                                'timestamp': bar.timestamp,
                                'open': float(bar.open),
                                'high': float(bar.high),
                                'low': float(bar.low),
                                'close': float(bar.close),
                                'volume': int(bar.volume),
                                'vwap': float(bar.vwap) if hasattr(bar, 'vwap') else 0,
                                'trade_count': int(bar.trade_count) if hasattr(bar, 'trade_count') else 0
                            })
                        
                        df = pd.DataFrame(df_data)
                        df.set_index('timestamp', inplace=True)
                        result[symbol] = df
            
            return result
            
        except Exception as e:
            logger.error(f"Error getting bars: {str(e)}")
            return {}
    
    async def get_latest_quote(self, symbol: str) -> Dict:
        """
        Get latest quote for a symbol
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Quote dictionary
        """
        try:
            # Check cache first
            if self._is_cached(symbol, 'quote'):
                return self.cache[f'quote_{symbol}']
            
            request = StockQuotesRequest(
                symbol_or_symbols=symbol,
                feed='sip' if self.use_sip else 'iex',
                limit=1
            )
            
            quotes = self.historical_client.get_stock_latest_quote(request)
            
            if symbol in quotes:
                quote = quotes[symbol]
                result = {
                    'symbol': symbol,
                    'bid': float(quote.bid_price),
                    'ask': float(quote.ask_price),
                    'bid_size': int(quote.bid_size),
                    'ask_size': int(quote.ask_size),
                    'spread': float(quote.ask_price - quote.bid_price),
                    'spread_pct': ((quote.ask_price - quote.bid_price) / quote.ask_price) * 100,
                    'timestamp': quote.timestamp
                }
                
                # Cache the result
                self._cache_data(symbol, 'quote', result)
                
                return result
            
            return {}
            
        except Exception as e:
            logger.error(f"Error getting quote for {symbol}: {str(e)}")
            return {}
    
    async def get_latest_trade(self, symbol: str) -> Dict:
        """
        Get latest trade for a symbol
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Trade dictionary
        """
        try:
            # Check cache first
            if self._is_cached(symbol, 'trade'):
                return self.cache[f'trade_{symbol}']
            
            request = StockTradesRequest(
                symbol_or_symbols=symbol,
                feed='sip' if self.use_sip else 'iex',
                limit=1
            )
            
            trades = self.historical_client.get_stock_latest_trade(request)
            
            if symbol in trades:
                trade = trades[symbol]
                result = {
                    'symbol': symbol,
                    'price': float(trade.price),
                    'size': int(trade.size),
                    'timestamp': trade.timestamp,
                    'conditions': trade.conditions if hasattr(trade, 'conditions') else [],
                    'exchange': trade.exchange if hasattr(trade, 'exchange') else ''
                }
                
                # Cache the result
                self._cache_data(symbol, 'trade', result)
                
                return result
            
            return {}
            
        except Exception as e:
            logger.error(f"Error getting trade for {symbol}: {str(e)}")
            return {}
    
    async def subscribe_quotes(self, symbols: List[str], handler: callable):
        """
        Subscribe to real-time quotes
        
        Args:
            symbols: List of symbols to subscribe
            handler: Callback function for quote updates
        """
        try:
            for symbol in symbols:
                self.quote_handlers[symbol] = handler
                self.subscribed_symbols.add(symbol)
            
            # Subscribe to quote stream
            async def quote_callback(quote):
                symbol = quote.symbol
                if symbol in self.quote_handlers:
                    await self.quote_handlers[symbol](quote)
            
            self.stream.subscribe_quotes(quote_callback, *symbols)
            logger.info(f"Subscribed to quotes for: {symbols}")
            
        except Exception as e:
            logger.error(f"Error subscribing to quotes: {str(e)}")
    
    async def subscribe_trades(self, symbols: List[str], handler: callable):
        """
        Subscribe to real-time trades
        
        Args:
            symbols: List of symbols to subscribe
            handler: Callback function for trade updates
        """
        try:
            for symbol in symbols:
                self.trade_handlers[symbol] = handler
                self.subscribed_symbols.add(symbol)
            
            # Subscribe to trade stream
            async def trade_callback(trade):
                symbol = trade.symbol
                if symbol in self.trade_handlers:
                    await self.trade_handlers[symbol](trade)
            
            self.stream.subscribe_trades(trade_callback, *symbols)
            logger.info(f"Subscribed to trades for: {symbols}")
            
        except Exception as e:
            logger.error(f"Error subscribing to trades: {str(e)}")
    
    async def subscribe_bars(self, symbols: List[str], handler: callable):
        """
        Subscribe to real-time bars
        
        Args:
            symbols: List of symbols to subscribe
            handler: Callback function for bar updates
        """
        try:
            for symbol in symbols:
                self.bar_handlers[symbol] = handler
                self.subscribed_symbols.add(symbol)
            
            # Subscribe to bar stream
            async def bar_callback(bar):
                symbol = bar.symbol
                if symbol in self.bar_handlers:
                    await self.bar_handlers[symbol](bar)
            
            self.stream.subscribe_bars(bar_callback, *symbols)
            logger.info(f"Subscribed to bars for: {symbols}")
            
        except Exception as e:
            logger.error(f"Error subscribing to bars: {str(e)}")
    
    async def unsubscribe(self, symbols: List[str]):
        """
        Unsubscribe from real-time data
        
        Args:
            symbols: List of symbols to unsubscribe
        """
        try:
            # Unsubscribe from streams
            if any(s in self.quote_handlers for s in symbols):
                self.stream.unsubscribe_quotes(*symbols)
            
            if any(s in self.trade_handlers for s in symbols):
                self.stream.unsubscribe_trades(*symbols)
            
            if any(s in self.bar_handlers for s in symbols):
                self.stream.unsubscribe_bars(*symbols)
            
            # Clean up handlers
            for symbol in symbols:
                self.quote_handlers.pop(symbol, None)
                self.trade_handlers.pop(symbol, None)
                self.bar_handlers.pop(symbol, None)
                self.subscribed_symbols.discard(symbol)
            
            logger.info(f"Unsubscribed from: {symbols}")
            
        except Exception as e:
            logger.error(f"Error unsubscribing: {str(e)}")
    
    async def start_stream(self):
        """Start the real-time data stream"""
        try:
            await self.stream.run()
            logger.info("Real-time data stream started")
        except Exception as e:
            logger.error(f"Error starting stream: {str(e)}")
    
    async def stop_stream(self):
        """Stop the real-time data stream"""
        try:
            await self.stream.stop()
            logger.info("Real-time data stream stopped")
        except Exception as e:
            logger.error(f"Error stopping stream: {str(e)}")
    
    def _is_cached(self, symbol: str, data_type: str) -> bool:
        """Check if data is cached and valid"""
        cache_key = f"{data_type}_{symbol}"
        if cache_key in self.cache_expiry:
            if datetime.now() < self.cache_expiry[cache_key]:
                return True
        return False
    
    def _cache_data(self, symbol: str, data_type: str, data: Dict):
        """Cache data with expiry"""
        cache_key = f"{data_type}_{symbol}"
        self.cache[cache_key] = data
        self.cache_expiry[cache_key] = datetime.now() + self.cache_duration
    
    async def get_market_status(self) -> Dict:
        """Get current market status"""
        try:
            clock = self.trading_client.get_clock()
            return {
                'is_open': clock.is_open,
                'next_open': clock.next_open,
                'next_close': clock.next_close,
                'timestamp': clock.timestamp
            }
        except Exception as e:
            logger.error(f"Error getting market status: {str(e)}")
            return {}