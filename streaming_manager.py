"""
Real-Time Streaming Manager for Alpaca WebSocket
"""
from alpaca.data.live import StockDataStream
from alpaca.data.enums import DataFeed
from collections import defaultdict
import logging
from datetime import datetime
import numpy as np

logger = logging.getLogger(__name__)

class StreamingManager:
    def __init__(self, api_key: str, api_secret: str, trading_system):
        self.trading_system = trading_system
        self.stream = StockDataStream(api_key, api_secret, feed=DataFeed.SIP)
        
        # Tracking
        self.cumulative_delta = defaultdict(int)
        self.trade_flow = defaultdict(list)
        self.large_trades = []
        self.current_quotes = {}
        
    async def start(self, symbols: list):
        """Start streaming for symbols"""
        try:
            # Initialize stream if not exists
            if not self.stream:
                self.stream = StockDataStream(self.api_key, self.api_secret, feed=DataFeed.SIP)
            
            # Subscribe to data
            self.stream.subscribe_trades(self.handle_trade, *symbols)
            self.stream.subscribe_quotes(self.handle_quote, *symbols)
            self.stream.subscribe_bars(self.handle_bar, *symbols)
            
            # Start the stream
            await self.stream.run()
        except Exception as e:
            logger.error(f"Streaming error: {e}")
    
    async def handle_trade(self, trade):
        """Process real-time trades"""
        try:
            # Large trade detection
            if trade.size >= 5000:
                self.large_trades.append({
                    'symbol': trade.symbol,
                    'size': trade.size,
                    'price': trade.price,
                    'time': trade.timestamp,
                    'conditions': trade.conditions if hasattr(trade, 'conditions') else []
                })
                
                # Alert on sweep orders
                if hasattr(trade, 'conditions') and trade.conditions and 'I' in trade.conditions:
                    logger.info(f"SWEEP ORDER: {trade.symbol} {trade.size} @ {trade.price}")
            
            # Track cumulative delta
            self.cumulative_delta[trade.symbol] += trade.size if self._is_buy(trade) else -trade.size
        except Exception as e:
            logger.debug(f"Trade handler error: {e}")
    
    async def handle_quote(self, quote):
        """Process real-time quotes"""
        try:
            self.current_quotes[quote.symbol] = {
                'bid': quote.bid_price,
                'ask': quote.ask_price,
                'bid_size': quote.bid_size,
                'ask_size': quote.ask_size,
                'spread': quote.ask_price - quote.bid_price
            }
        except Exception as e:
            logger.debug(f"Quote handler error: {e}")
    
    async def handle_bar(self, bar):
        """Process real-time bars"""
        try:
            # Quick momentum detection
            if bar.volume > 1000000 and abs(bar.close - bar.open) / bar.open > 0.01:
                logger.info(f"High volume bar: {bar.symbol} Vol:{bar.volume} Move:{(bar.close/bar.open - 1)*100:.2f}%")
        except Exception as e:
            logger.debug(f"Bar handler error: {e}")
    
    def _is_buy(self, trade):
        """Determine if trade is buyer-initiated"""
        quote = self.current_quotes.get(trade.symbol, {})
        if not quote:
            return True
        mid = (quote.get('bid', trade.price) + quote.get('ask', trade.price)) / 2
        return trade.price >= mid