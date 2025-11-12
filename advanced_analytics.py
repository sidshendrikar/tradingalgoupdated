"""
Advanced Analytics using Alpaca's available data capabilities
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from alpaca.data.requests import (
    StockTradesRequest, 
    NewsRequest, 
    StockBarsRequest,
    StockQuotesRequest,
    StockSnapshotRequest
)
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)

class AdvancedAnalytics:
    def __init__(self, data_client, trading_client=None):
        self.data_client = data_client
        self.trading_client = trading_client  # Add trading client
        
    def get_news_sentiment(self, symbol: str) -> Dict:
        """Get Alpaca's built-in news sentiment"""
        try:
            if not self.trading_client:
                return {
                    'average_sentiment': 0,
                    'articles': [],
                    'bullish_count': 0,
                    'bearish_count': 0,
                    'article_count': 0
                }
            
            # Use trading client for news
            from datetime import datetime, timedelta
            
            # Get news for the last 7 days
            news = self.trading_client.get_news(
                symbol=symbol,
                start=(datetime.now() - timedelta(days=7)).isoformat() + 'Z',
                limit=50
            )
            
            if not news:
                return {
                    'average_sentiment': 0,
                    'articles': [],
                    'bullish_count': 0,
                    'bearish_count': 0,
                    'article_count': 0
                }
            
            sentiments = []
            articles = []
            
            for article in news:
                # Check if article has sentiment
                if hasattr(article, 'sentiment') and article.sentiment is not None:
                    sentiments.append(article.sentiment)
                    articles.append({
                        'headline': article.headline if hasattr(article, 'headline') else '',
                        'sentiment': article.sentiment,
                        'source': article.source if hasattr(article, 'source') else '',
                        'timestamp': article.created_at if hasattr(article, 'created_at') else datetime.now()
                    })
            
            # Calculate metrics
            if sentiments:
                avg_sentiment = np.mean(sentiments)
                bullish_count = sum(1 for s in sentiments if s > 0.5)
                bearish_count = sum(1 for s in sentiments if s < -0.5)
            else:
                avg_sentiment = 0
                bullish_count = 0
                bearish_count = 0
            
            return {
                'average_sentiment': avg_sentiment,
                'articles': articles[:10],
                'bullish_count': bullish_count,
                'bearish_count': bearish_count,
                'article_count': len(articles)
            }
            
        except Exception as e:
            logger.error(f"News sentiment error for {symbol}: {e}")
            return {
                'average_sentiment': 0,
                'articles': [],
                'bullish_count': 0,
                'bearish_count': 0,
                'article_count': 0
            }
        
    def analyze_tape(self, symbol: str, minutes: int = 30) -> Dict:
        """Advanced tape reading with trade conditions"""
        try:
            request = StockTradesRequest(
                symbol_or_symbols=symbol,
                start=datetime.now() - timedelta(minutes=minutes),
                feed=DataFeed.SIP,
                limit=10000  # Changed from page_limit
            )
            
            trades_response = self.data_client.get_stock_trades(request)
            
            # Handle the response properly
            if hasattr(trades_response, 'data'):
                trades = trades_response.data.get(symbol, [])
            elif isinstance(trades_response, dict):
                trades = trades_response.get(symbol, [])
            else:
                trades = []
            
            if not trades:
                return {
                    'total_trades': 0,
                    'total_volume': 0,
                    'sweep_percentage': 0,
                    'dark_pool_percentage': 0,
                    'block_trades': 0,
                    'vwap': 0,
                    'current_price': 0,
                    'vwap_deviation': 0
                }
            
            # Analyze conditions
            sweep_orders = []
            dark_pool = []
            odd_lots = []
            block_trades = []
            
            for trade in trades:
                conditions = trade.conditions if hasattr(trade, 'conditions') else []
                
                if conditions:
                    # Intermarket sweep
                    if 'I' in conditions:
                        sweep_orders.append(trade)
                    
                    # Dark pool indicators
                    if 'D' in conditions or '4' in conditions:
                        dark_pool.append(trade)
                    
                    # Odd lot
                    if 'O' in conditions:
                        odd_lots.append(trade)
                
                # Block trade (10k+ shares)
                if hasattr(trade, 'size') and trade.size >= 10000:
                    block_trades.append(trade)
            
            # Calculate metrics
            total_volume = sum(t.size for t in trades if hasattr(t, 'size'))
            
            if total_volume == 0:
                return {
                    'total_trades': len(trades),
                    'total_volume': 0,
                    'sweep_percentage': 0,
                    'dark_pool_percentage': 0,
                    'block_trades': 0,
                    'vwap': 0,
                    'current_price': 0,
                    'vwap_deviation': 0
                }
            
            sweep_volume = sum(t.size for t in sweep_orders if hasattr(t, 'size'))
            dark_volume = sum(t.size for t in dark_pool if hasattr(t, 'size'))
            
            # VWAP calculation
            vwap_numerator = sum(t.price * t.size for t in trades if hasattr(t, 'price') and hasattr(t, 'size'))
            vwap = vwap_numerator / total_volume if total_volume > 0 else 0
            
            # Current price
            current_price = trades[-1].price if trades and hasattr(trades[-1], 'price') else 0
            
            return {
                'total_trades': len(trades),
                'total_volume': total_volume,
                'sweep_percentage': sweep_volume / total_volume if total_volume > 0 else 0,
                'dark_pool_percentage': dark_volume / total_volume if total_volume > 0 else 0,
                'block_trades': len(block_trades),
                'vwap': vwap,
                'current_price': current_price,
                'vwap_deviation': (current_price - vwap) / vwap if vwap > 0 else 0,
                'large_trades': len([t for t in trades if hasattr(t, 'size') and t.size >= 5000])
            }
            
        except Exception as e:
            logger.error(f"Tape analysis error for {symbol}: {e}")
            return {
                'total_trades': 0,
                'total_volume': 0,
                'sweep_percentage': 0,
                'dark_pool_percentage': 0,
                'block_trades': 0,
                'vwap': 0,
                'current_price': 0,
                'vwap_deviation': 0
            }
    
    def get_volume_profile(self, symbol: str, days: int = 5) -> Dict:
        """Analyze volume at different price levels"""
        try:
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame(1, TimeFrame.Unit.Minute),
                start=datetime.now() - timedelta(days=days),
                feed=DataFeed.SIP
            )
            
            bars_response = self.data_client.get_stock_bars(request)
            
            if hasattr(bars_response, 'data'):
                bars = bars_response.data.get(symbol, [])
            else:
                bars = []
            
            if not bars:
                return {}
            
            # Create price buckets
            prices = [bar.close for bar in bars if hasattr(bar, 'close')]
            volumes = [bar.volume for bar in bars if hasattr(bar, 'volume')]
            
            if not prices or not volumes:
                return {}
            
            min_price = min(prices)
            max_price = max(prices)
            price_range = max_price - min_price
            
            # Create 20 price levels
            levels = 20
            bucket_size = price_range / levels
            
            volume_profile = {}
            for i in range(levels):
                level_price = min_price + (i * bucket_size)
                level_volume = sum(
                    vol for price, vol in zip(prices, volumes)
                    if level_price <= price < level_price + bucket_size
                )
                volume_profile[f"{level_price:.2f}"] = level_volume
            
            # Find high volume nodes (support/resistance)
            sorted_levels = sorted(volume_profile.items(), key=lambda x: x[1], reverse=True)
            
            return {
                'profile': volume_profile,
                'high_volume_nodes': sorted_levels[:3],
                'low_volume_nodes': sorted_levels[-3:],
                'point_of_control': sorted_levels[0] if sorted_levels else None
            }
            
        except Exception as e:
            logger.error(f"Volume profile error for {symbol}: {e}")
            return {}
    
    def get_quote_analysis(self, symbol: str) -> Dict:
        """Analyze bid/ask quotes for order flow"""
        try:
            # Get recent quotes
            request = StockQuotesRequest(
                symbol_or_symbols=symbol,
                start=datetime.now() - timedelta(minutes=5),
                feed=DataFeed.SIP,
                limit=1000
            )
            
            quotes_response = self.data_client.get_stock_quotes(request)
            
            if hasattr(quotes_response, 'data'):
                quotes = quotes_response.data.get(symbol, [])
            else:
                quotes = []
            
            if not quotes:
                return {
                    'avg_spread': 0,
                    'bid_pressure': 0,
                    'ask_pressure': 0,
                    'quote_imbalance': 0
                }
            
            spreads = []
            bid_sizes = []
            ask_sizes = []
            
            for quote in quotes:
                if hasattr(quote, 'bid_price') and hasattr(quote, 'ask_price'):
                    spread = quote.ask_price - quote.bid_price
                    spreads.append(spread)
                    
                    if hasattr(quote, 'bid_size'):
                        bid_sizes.append(quote.bid_size)
                    if hasattr(quote, 'ask_size'):
                        ask_sizes.append(quote.ask_size)
            
            avg_spread = np.mean(spreads) if spreads else 0
            total_bid_size = sum(bid_sizes)
            total_ask_size = sum(ask_sizes)
            
            imbalance = (total_bid_size - total_ask_size) / (total_bid_size + total_ask_size) if (total_bid_size + total_ask_size) > 0 else 0
            
            return {
                'avg_spread': avg_spread,
                'bid_pressure': total_bid_size,
                'ask_pressure': total_ask_size,
                'quote_imbalance': imbalance,
                'tight_spread': avg_spread < 0.02  # Tight spread indicates liquidity
            }
            
        except Exception as e:
            logger.error(f"Quote analysis error for {symbol}: {e}")
            return {
                'avg_spread': 0,
                'bid_pressure': 0,
                'ask_pressure': 0,
                'quote_imbalance': 0
            }
    
    def get_auction_imbalance(self, symbol: str, days: int = 5) -> Dict:
        """
        Simulate auction imbalance analysis using opening/closing bars
        Since StockAuctionsRequest doesn't exist, we'll analyze opening/closing price action
        """
        try:
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Day,
                start=datetime.now() - timedelta(days=days),
                feed=DataFeed.SIP
            )
            
            bars_response = self.data_client.get_stock_bars(request)
            
            if hasattr(bars_response, 'data'):
                bars = bars_response.data.get(symbol, [])
            else:
                bars = []
            
            if not bars:
                return {'opening_imbalances': [], 'closing_imbalances': []}
            
            imbalances = []
            
            for bar in bars:
                if hasattr(bar, 'open') and hasattr(bar, 'close'):
                    # Estimate opening imbalance from gap
                    gap = (bar.open - bar.close) / bar.close if hasattr(bar, 'close') and bar.close > 0 else 0
                    
                    # Estimate closing imbalance from close vs high/low
                    close_position = (bar.close - bar.low) / (bar.high - bar.low) if (bar.high - bar.low) > 0 else 0.5
                    
                    imbalances.append({
                        'date': bar.timestamp if hasattr(bar, 'timestamp') else datetime.now(),
                        'opening_gap': gap,
                        'closing_strength': close_position,
                        'volume': bar.volume if hasattr(bar, 'volume') else 0
                    })
            
            return {
                'opening_imbalances': imbalances,
                'closing_imbalances': imbalances,
                'avg_opening_gap': np.mean([i['opening_gap'] for i in imbalances]) if imbalances else 0,
                'avg_closing_strength': np.mean([i['closing_strength'] for i in imbalances]) if imbalances else 0
            }
            
        except Exception as e:
            logger.error(f"Auction imbalance error for {symbol}: {e}")
            return {'opening_imbalances': [], 'closing_imbalances': []}