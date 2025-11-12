#!/usr/bin/env python3
"""
executor_main.py - ULTRA-FAST TRADING EXECUTOR
Trades the pre-researched stocks with minimal latency
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import sqlite3
import json
import pytz
import signal
import sys
import time

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderType
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestQuoteRequest, StockSnapshotRequest
from alpaca.data.live import StockDataStream

import config
from fast_scanner import FastScanner
from fast_executor import FastExecutor
from shared_communication import ExecutorBridge, MessageType

# ==================== LOGGING ====================
def setup_logging():
    logger = logging.getLogger('FastExecutor')
    logger.setLevel(logging.DEBUG)
    
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console_format = logging.Formatter('%(asctime)s | EXEC | %(message)s', datefmt='%H:%M:%S')
    console.setFormatter(console_format)
    
    file_handler = logging.FileHandler(f'logs/executor_{datetime.now().strftime("%Y%m%d")}.log')
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter('%(asctime)s | %(levelname)s | %(funcName)s | %(message)s')
    file_handler.setFormatter(file_format)
    
    logger.addHandler(console)
    logger.addHandler(file_handler)
    
    return logger

logger = setup_logging()

# ==================== DATA CLASSES ====================
@dataclass
class Position:
    symbol: str
    side: str
    quantity: int
    entry_price: float
    stop_loss: float
    take_profit: float
    entry_time: datetime
    last_update: datetime
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0

@dataclass
class TradingSignal:
    symbol: str
    action: str  # 'buy' or 'sell'
    score: float
    confidence: float
    size: float  # position size as fraction
    entry_price: float
    stop_loss: float
    take_profit: float
    reasons: List[str]
    timestamp: datetime

# ==================== MAIN EXECUTOR CLASS ====================
class UltraFastExecutor:
    """Ultra-fast autonomous trading executor"""
    
    def __init__(self):
        logger.info("=" * 80)
        logger.info("ULTRA-FAST TRADING EXECUTOR INITIALIZING")
        logger.info("Executes research-backed trades with <100ms latency")
        logger.info("=" * 80)
        # In __init__ method, add:
        self.pdt_trades = []  # Track day trades for PDT
        self.min_hold_hours = 24  # Minimum holding period
        
        # Initialize API clients
        self.trading_client = TradingClient(
            config.ALPACA_API_KEY,
            config.ALPACA_API_SECRET,
            paper=False
        )
        
        self.data_client = StockHistoricalDataClient(
            config.ALPACA_API_KEY,
            config.ALPACA_API_SECRET
        )
        
        # Components
        self.scanner = FastScanner(self.data_client)
        self.executor = FastExecutor(self.trading_client)
        
        # Portfolio state
        self.positions: Dict[str, Position] = {}
        self.pending_orders = {}
        
        # Research-backed watchlist
        self.watchlist = []
        self.stock_metadata = {}
        
        # Trading parameters
        self.max_positions = config.MAX_POSITIONS
        self.max_position_size = config.MAX_POSITION_SIZE
        self.min_position_size = config.MIN_POSITION_SIZE
        
        # Risk management
        self.max_daily_loss = config.MAX_DAILY_LOSS
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.max_daily_trades = config.MAX_DAILY_TRADES
        self.trading_enabled = False
        
        # Performance tracking
        self.stats = {
            'trades_executed': 0,
            'trades_won': 0,
            'trades_lost': 0,
            'total_pnl': 0.0,
            'best_trade': 0.0,
            'worst_trade': 0.0,
            'win_rate': 0.0,
            'avg_win': 0.0,
            'avg_loss': 0.0
        }

        self.day_trades = []  # Track day trades
        self.last_entry_times = {}  # Track entry times for each symbol
        self.min_hold_hours = 24  # Minimum holding period

        
        # Threading for parallel execution
        self.executor_pool = ThreadPoolExecutor(max_workers=20)
        
        # Communication bridge
        self.bridge = ExecutorBridge()
        
        # Load account info
        self.update_account_info()
        
        # Load research watchlist
        self.load_research_watchlist()
        
        # Setup shutdown handler
        signal.signal(signal.SIGINT, self.shutdown)
        signal.signal(signal.SIGTERM, self.shutdown)
        
        self.running = True
        logger.info(f"Executor ready - Capital: ${self.total_equity:,.2f}")

    
    def update_account_info(self):
        """Update account information"""
        try:
            account = self.trading_client.get_account()
            self.buying_power = float(account.buying_power)
            self.total_equity = float(account.equity)
            self.cash = float(account.cash)
            
            logger.info(f"Account updated: Cash=${self.cash:,.2f}, Equity=${self.total_equity:,.2f}")
            
        except Exception as e:
            logger.error(f"Failed to get account info: {e}")
            # Default to paper trading values
            self.buying_power = 2000
            self.total_equity = 2000
            self.cash = 2000
    
    def load_research_watchlist(self):
        """Load the watchlist from research analyzer"""
        try:
            conn = sqlite3.connect(config.DATABASE_PATH)
            cursor = conn.cursor()
            
            # Get properly researched stocks (not default scores)
            cursor.execute('''
                SELECT symbol, score, confidence, entry_price, stop_loss, 
                       take_profit, position_size, reasons, metadata
                FROM watchlist 
                WHERE score > ? AND score != 5.0
                ORDER BY score DESC
                LIMIT ?
            ''', (config.MIN_RESEARCH_SCORE, config.FINAL_WATCHLIST_SIZE))
            
            watchlist_data = cursor.fetchall()
            
            if not watchlist_data:
                logger.warning("=" * 60)
                logger.warning("NO PROPERLY RESEARCHED STOCKS FOUND!")
                logger.warning("The analyzer needs to complete a market scan first.")
                logger.warning("Run: python force_full_scan.py")
                logger.warning("=" * 60)
                conn.close()
                
                # Don't fall back to hardcoded stocks - wait for proper research
                self.watchlist = []
                self.stock_metadata = {}
                return
            
            self.watchlist = []
            self.stock_metadata = {}
            
            for row in watchlist_data:
                symbol = row[0]
                self.watchlist.append(symbol)
                
                # Parse metadata safely
                metadata = {}
                reasons = []
                
                try:
                    if row[7]:  # reasons
                        reasons = json.loads(row[7]) if isinstance(row[7], str) else row[7]
                    if row[8]:  # metadata
                        metadata = json.loads(row[8]) if isinstance(row[8], str) else row[8]
                except Exception as e:
                    logger.debug(f"Error parsing metadata for {symbol}: {e}")
                
                self.stock_metadata[symbol] = {
                    'score': row[1] if row[1] else 0.0,
                    'confidence': row[2] if row[2] else 0.5,
                    'entry_target': row[3] if row[3] else 0.0,
                    'stop_loss': row[4] if row[4] else 0.0,
                    'take_profit': row[5] if row[5] else 0.0,
                    'position_size': row[6] if row[6] else config.MIN_POSITION_SIZE,
                    'reasons': reasons,
                    'metadata': metadata
                }
            
            conn.close()
            
            # Update scanner with top research symbols
            self.scanner.universe = self.watchlist[:50]  # Focus on top 50 for speed
            
            logger.info(f"Loaded {len(self.watchlist)} researched stocks from database")
            
            # Show top 10
            if self.watchlist:
                logger.info("Top 10 stocks by score:")
                for i, symbol in enumerate(self.watchlist[:10], 1):
                    meta = self.stock_metadata[symbol]
                    logger.info(f"  {i}. {symbol}: Score={meta['score']:.2f}, "
                              f"Target=${meta['entry_target']:.2f}, "
                              f"Size={meta['position_size']*100:.1f}%")
            
        except Exception as e:
            logger.error(f"Failed to load watchlist: {e}")
            logger.error("Make sure analyzer has run first!")
            self.watchlist = []
            self.stock_metadata = {}

    # Add these INSIDE the UltraFastExecutor class (around line 400)
            
    async def get_current_price(self, symbol: str) -> float:
        """Get current price for emergency monitoring"""
        return await self.get_latest_price(symbol)

    def check_emergency_trigger(self, position, current_price, trigger, threshold):
        """Check if emergency exit trigger hit"""
        if trigger == 'price_crash':
            return (current_price - position.entry_price) / position.entry_price < threshold
        elif trigger == 'price_spike':
            return (current_price - position.entry_price) / position.entry_price > threshold
        # Add other triggers
        return False

    async def emergency_exit(self, symbol, position):
        """Emergency exit a position"""
        await self.close_position(symbol, "emergency_exit")
        
    async def check_breaking_news(self, symbol):
        """Check news sentiment (placeholder)"""
        return 0  # Return sentiment score

    def record_trade_to_db(self, symbol, shares, entry_price, score, confidence, reasons):
        """Record a new trade to database"""
        try:
            conn = sqlite3.connect('unified_trading.db')
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO trades (
                    symbol, side, quantity, entry_price, entry_time,
                    status, score_at_entry, confidence_at_entry
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                symbol, 'buy', shares, entry_price, datetime.now(),
                'open', score, confidence
            ))
            
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"DB error: {e}")

    def record_exit_to_db(self, symbol, shares, exit_price, pnl, exit_reason, hold_hours):
        """Record trade exit to database"""
        try:
            conn = sqlite3.connect('unified_trading.db')
            cursor = conn.cursor()
            
            cursor.execute("""
                UPDATE trades 
                SET exit_price = ?, exit_time = ?, pnl = ?, 
                    status = 'closed', exit_reason = ?,
                    hold_duration_hours = ?,
                    is_day_trade = ?
                WHERE symbol = ? AND status = 'open'
            """, (
                exit_price, datetime.now(), pnl, exit_reason,
                hold_hours, 1 if hold_hours < 24 else 0,
                symbol
            ))
            
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"DB exit error: {e}")

    def count_recent_day_trades(self):
        """Count day trades in last 5 trading days"""
        try:
            conn = sqlite3.connect('unified_trading.db')
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT COUNT(*) FROM trades
                WHERE is_day_trade = 1
                AND entry_time >= datetime('now', '-7 days')
            """)
            
            count = cursor.fetchone()[0]
            conn.close()
            return count
        except:
            return 0

    def log_pdt_violation(self, symbol, score, reason):
        """Log a PDT violation"""
        try:
            conn = sqlite3.connect('unified_trading.db')
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO pdt_tracking (
                    symbol, trade_date, is_violation,
                    override_reason, score_at_override
                ) VALUES (?, ?, 1, ?, ?)
            """, (symbol, datetime.now(), reason, score))
            
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"PDT log error: {e}")
    
    def check_market_hours(self):
        """Check if market is open for trading"""
        et = pytz.timezone('US/Eastern')
        now = datetime.now(et)
        
        # Skip weekends
        if now.weekday() >= 5:
            return False
        
        current_time = now.time()
        
        # Market hours with buffer
        market_open = datetime.strptime('09:30', '%H:%M').time()
        market_close = datetime.strptime('16:00', '%H:%M').time()
        
        # Start 30 minutes after open, stop 30 minutes before close
        buffer_open = datetime.strptime('10:00', '%H:%M').time()
        buffer_close = datetime.strptime('15:30', '%H:%M').time()
        
        return buffer_open <= current_time <= buffer_close
    
    async def get_latest_price(self, symbol: str) -> Optional[float]:
        """Get latest price for a symbol"""
        try:
            request = StockLatestQuoteRequest(symbol_or_symbols=symbol)
            quotes = self.data_client.get_stock_latest_quote(request)
            
            if symbol in quotes:
                quote = quotes[symbol]
                return float(quote.ask_price) if quote.ask_price else float(quote.bid_price)
                
        except Exception as e:
            logger.error(f"Error getting price for {symbol}: {e}")
        
        return None
    
    async def analyze_for_entry(self, symbol: str) -> Optional[TradingSignal]:
        """Quick analysis for entry signal"""
        if symbol not in self.stock_metadata:
            return None
        
        metadata = self.stock_metadata[symbol]
        
        # Skip if score too low
        if metadata['score'] < config.MIN_RESEARCH_SCORE:
            return None
        
        try:
            # Get current price
            current_price = await self.get_latest_price(symbol)
            if not current_price:
                return None
            
            # Check if price is near entry target
            target_price = metadata['entry_target']
            if target_price <= 0:
                target_price = current_price  # Use current if no target
            
            price_diff_pct = abs(current_price - target_price) / target_price
            
            # Only enter if price is within 2% of target
            if price_diff_pct > 0.02:
                return None
            
            # Get real-time momentum
            momentum_score = await self.scanner.get_momentum(symbol)
            
            # Combined score
            final_score = (
                metadata['score'] * 0.6 +
                momentum_score * 0.4
            )
            
            # Generate signal if score high enough
            if final_score >= config.MIN_SCORE_THRESHOLD:
                return TradingSignal(
                    symbol=symbol,
                    action='buy',
                    score=final_score,
                    confidence=metadata['confidence'],
                    size=metadata['position_size'],
                    entry_price=current_price,
                    stop_loss=metadata['stop_loss'] if metadata['stop_loss'] > 0 else current_price * 0.98,
                    take_profit=metadata['take_profit'] if metadata['take_profit'] > 0 else current_price * 1.05,
                    reasons=metadata['reasons'][:3],
                    timestamp=datetime.now()
                )
                
        except Exception as e:
            logger.error(f"Error analyzing {symbol}: {e}")
        
        return None

    def is_day_trade_restricted(self) -> bool:
        """Check if PDT restrictions apply"""
        if not config.PDT_PROTECTION:
            return False
        
        # Count day trades in last 5 trading days
        five_days_ago = datetime.now() - timedelta(days=7)  # Account for weekends
        recent_day_trades = [
            trade for trade in self.pdt_trades 
            if trade['date'] > five_days_ago
        ]
        
        return len(recent_day_trades) >= config.MAX_DAY_TRADES_PER_WEEK
    
    async def manage_position(self, symbol: str):
        """Manage an existing position"""
        if symbol not in self.positions:
            return
        
        position = self.positions[symbol]
        
        try:
            # Get current price
            current_price = await self.get_latest_price(symbol)
            if not current_price:
                return
            
            # Calculate P&L
            pnl = (current_price - position.entry_price) * position.quantity
            position.unrealized_pnl = pnl
            
            # Check stop loss
            if current_price <= position.stop_loss:
                await self.close_position(symbol, "Stop loss hit")
                return
            
            # Check take profit
            if current_price >= position.take_profit:
                await self.close_position(symbol, "Take profit hit")
                return
            
            # Trail stop loss if profitable
            if current_price > position.entry_price * 1.02:  # 2% profit
                new_stop = current_price * 0.985  # Trail at 1.5%
                if new_stop > position.stop_loss:
                    position.stop_loss = new_stop
                    logger.debug(f"Trailing stop for {symbol}: ${new_stop:.2f}")
            
            position.last_update = datetime.now()
            
        except Exception as e:
            logger.error(f"Position management error for {symbol}: {e}")
    
    async def close_position(self, symbol: str, reason: str):
        """Close a position"""
        if symbol not in self.positions:
            return
        
        position = self.positions[symbol]
        
        try:
            # Submit close order
            order = MarketOrderRequest(
                symbol=symbol,
                qty=position.quantity,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY
            )
            
            result = self.trading_client.submit_order(order)
            
            if result:
                # Calculate final P&L
                current_price = await self.get_latest_price(symbol)
                if current_price:
                    pnl = (current_price - position.entry_price) * position.quantity
                    self.daily_pnl += pnl
                    self.stats['total_pnl'] += pnl
                    
                    if pnl > 0:
                        self.stats['trades_won'] += 1
                    else:
                        self.stats['trades_lost'] += 1
                    
                    logger.info(f"💰 CLOSED {symbol}: {reason} - P&L: ${pnl:.2f}")
                
                del self.positions[symbol]
                
        except Exception as e:
            logger.error(f"Error closing position: {e}")

    async def continuous_position_monitor(self):
        """Aggressively monitor positions for opportunities/threats"""
        while self.running:
            try:
                for symbol, position in self.positions.items():
                    # Get real-time data
                    current_price = await self.get_current_price(symbol)
                    
                    # Check emergency exits
                    for trigger, threshold in config.EMERGENCY_EXIT_TRIGGERS.items():
                        if self.check_emergency_trigger(position, current_price, trigger, threshold):
                            logger.critical(f"🚨 EMERGENCY EXIT: {symbol} - {trigger}")
                            await self.emergency_exit(symbol, position)
                            break
                    
                    # Check news
                    if config.ENABLE_NEWS_MONITORING:
                        news_sentiment = await self.check_breaking_news(symbol)
                        if news_sentiment < config.MIN_SENTIMENT_SCORE:
                            logger.warning(f"📰 Negative news for {symbol}: {news_sentiment}")
                            if config.should_override_pdt(position.score, news_sentiment):
                                await self.emergency_exit(symbol, position)
                
                await asyncio.sleep(config.get_monitoring_interval())
                
            except Exception as e:
                logger.error(f"Monitor error: {e}")
                await asyncio.sleep(60)

    def check_pdt_violation(self, symbol: str, score: float) -> bool:
        """Check PDT with emergency override capability"""
        # Count day trades
        day_trades_this_week = self.count_day_trades()
        
        if day_trades_this_week >= config.MAX_DAY_TRADES_PER_WEEK:
            # Check if we should override
            if config.should_override_pdt(score):
                logger.warning(f"⚠️ PDT OVERRIDE for {symbol} (score: {score})")
                self.pdt_violations.append({
                    'symbol': symbol,
                    'date': datetime.now(),
                    'score': score,
                    'reason': 'emergency_override'
                })
                return False  # Allow trade
            return True  # Block trade
        return False  # No PDT issue
    
    async def scan_loop(self):
        """Main scanning loop"""
        cycle = 0
        
        while self.running:
            try:
                # Check if trading enabled
                self.trading_enabled = self.check_market_hours()
                
                if not self.trading_enabled:
                    await asyncio.sleep(60)
                    continue
                
                # Reload watchlist every 5 minutes
                if cycle % 300 == 0:
                    self.load_research_watchlist()
                
                # Scan for entries
                if self.watchlist:
                    tasks = []
                    for symbol in self.watchlist[:30]:  # Top 30 stocks
                        if symbol not in self.positions:
                            task = self.analyze_for_entry(symbol)
                            tasks.append(task)
                    
                    # Get signals
                    signals = await asyncio.gather(*tasks, return_exceptions=True)
                    
                    # Filter valid signals
                    valid_signals = [s for s in signals if s and not isinstance(s, Exception)]
                    
                    # Sort by score
                    valid_signals.sort(key=lambda x: x.score, reverse=True)
                    
                    # Execute top signals
                    for signal in valid_signals[:3]:
                        if len(self.positions) < self.max_positions:
                            await self.execute_trade(signal)
                
                # Manage existing positions
                if self.positions:
                    tasks = []
                    for symbol in list(self.positions.keys()):
                        task = self.manage_position(symbol)
                        tasks.append(task)
                    
                    await asyncio.gather(*tasks, return_exceptions=True)
                
                # Log status every minute
                if cycle % 60 == 0:
                    self.log_status()
                
                cycle += 1
                await asyncio.sleep(1)  # 1 second loop
                
            except Exception as e:
                logger.error(f"Scan loop error: {e}")
                await asyncio.sleep(5)
    
    def log_status(self):
        """Log current status"""
        logger.info(f"Status: Positions={len(self.positions)}/{self.max_positions}, "
                   f"Daily P&L=${self.daily_pnl:.2f}, "
                   f"Trades={self.daily_trades}/{self.max_daily_trades}")
        
        if self.positions:
            for symbol, position in self.positions.items():
                logger.info(f"  {symbol}: P&L=${position.unrealized_pnl:.2f}")

    async def check_emergency_conditions(self) -> bool:
        """
        Check for emergency market conditions
        Returns True if should stop trading
        """
        try:
            # Check market crash indicators
            spy_snapshot = self.data_client.get_stock_snapshot(
                StockSnapshotRequest(symbol_or_symbols='SPY')
            )
            
            if 'SPY' in spy_snapshot and spy_snapshot['SPY'].daily_bar:
                spy_change = (spy_snapshot['SPY'].latest_trade.price - 
                            spy_snapshot['SPY'].daily_bar.open) / spy_snapshot['SPY'].daily_bar.open
                
                if spy_change < -0.03:  # SPY down 3%+
                    logger.error(f"🚨 MARKET CRASH: SPY down {spy_change*100:.1f}%")
                    logger.error("STOPPING ALL TRADING")
                    
                    # Close all positions
                    for symbol in list(self.positions.keys()):
                        await self.close_position(symbol, "MARKET_CRASH")
                    
                    return True
            
            # Check portfolio circuit breaker
            if self.daily_losses > self.portfolio_value * 0.10:  # 10% loss
                logger.error(f"🚨 EMERGENCY STOP: Portfolio down {self.daily_losses:.0f}")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error checking emergency conditions: {e}")
            return False

    # Call this in your main loop:
    async def scan_loop(self):
        while self.running:
            # Check emergency conditions first
            if await self.check_emergency_conditions():
                logger.error("Emergency conditions met - stopping executor")
                self.shutdown()
                break
            
            # Continue normal trading...

    #!/usr/bin/env python3
    """
    Complete executor functions for aggressive $2000 swing trading
    Add these to your executor_main.py
    """

    async def execute_trade(self, signal: TradingSignal):
        """Execute a trade with fractional shares and PDT tracking"""
        try:
            # 1. CHECK ACCOUNT STATUS
            account = self.trading_client.get_account()
            available_cash = float(account.cash)
            portfolio_value = float(account.portfolio_value)
            
            logger.info(f"💰 Account: ${portfolio_value:.2f} cash: ${available_cash:.2f}")
            
            # Check if we have enough cash
            if available_cash < 100:  # Minimum $100 to trade
                logger.warning(f"Insufficient cash: ${available_cash:.2f}")
                return False
            
            # 2. CHECK PDT RESTRICTIONS
            # Count day trades in last 5 trading days
            day_trades = self.count_recent_day_trades()
            
            if day_trades >= 3:
                # Check if this is worth a PDT violation
                if signal.score < 8.0:  # Only violate for 8+ scores
                    logger.warning(f"PDT limit reached ({day_trades}/3), score {signal.score:.1f} too low")
                    return False
                else:
                    logger.critical(f"⚠️ PDT OVERRIDE: {signal.symbol} score={signal.score:.1f}")
                    # Log the violation
                    self.log_pdt_violation(signal.symbol, signal.score, "high_score_override")
            
            # 3. CHECK EXISTING POSITIONS
            current_positions = self.trading_client.list_positions()
            position_count = len(current_positions)
            
            if position_count >= 2:  # Max 2 positions for $2000
                # Find weakest position to potentially replace
                weakest = min(current_positions, key=lambda p: float(p.unrealized_plpc))
                weakest_pnl_pct = float(weakest.unrealized_plpc)
                
                if signal.score >= 9.0 and weakest_pnl_pct < -0.05:
                    # Replace losing position with 9+ score opportunity
                    logger.warning(f"Replacing {weakest.symbol} ({weakest_pnl_pct:.1%}) with {signal.symbol}")
                    await self.close_position(weakest.symbol, reason="replacement")
                else:
                    logger.info(f"Max positions reached, skipping {signal.symbol}")
                    return False
            
            # 4. CALCULATE POSITION SIZE WITH FRACTIONAL SHARES
            # Aggressive sizing based on score
            if signal.score >= 9.0:
                position_pct = 0.60  # 60% for ultra-high conviction
            elif signal.score >= 8.0:
                position_pct = 0.50  # 50% for high conviction
            elif signal.score >= 7.5:
                position_pct = 0.40  # 40% for good opportunities
            else:
                logger.info(f"Score {signal.score} too low for aggressive account")
                return False
            
            # Adjust for existing positions
            if position_count == 1:
                position_pct = min(position_pct, 0.50)  # Max 50% if already have position
            
            position_value = available_cash * position_pct
            
            # Calculate shares (fractional)
            shares = position_value / signal.entry_price
            shares = round(shares, 3)  # Alpaca supports 0.001 precision
            
            if shares < 0.001:
                logger.error(f"Position too small: {shares} shares")
                return False
            
            logger.info(f"📊 Position: {shares:.3f} shares @ ${signal.entry_price:.2f} = ${position_value:.2f}")
            
            # 5. PLACE THE ORDER
            try:
                # Try limit order first
                limit_price = signal.entry_price * 1.002  # 0.2% above current
                
                order = self.trading_client.submit_order(
                    order_data={
                        'symbol': signal.symbol,
                        'qty': shares,
                        'side': 'buy',
                        'type': 'limit',
                        'time_in_force': 'day',
                        'limit_price': round(limit_price, 2)
                    }
                )
                
                logger.info(f"✅ Limit order placed: {signal.symbol} {shares:.3f} @ ${limit_price:.2f}")
                
                # Wait for fill (max 30 seconds)
                filled = await self.wait_for_fill(order.id, timeout=30)
                
                if not filled:
                    # Cancel and use market order
                    self.trading_client.cancel_order(order.id)
                    
                    order = self.trading_client.submit_order(
                        order_data={
                            'symbol': signal.symbol,
                            'qty': shares,
                            'side': 'buy',
                            'type': 'market',
                            'time_in_force': 'day'
                        }
                    )
                    logger.info(f"✅ Market order placed: {signal.symbol}")
                
                # 6. RECORD THE TRADE
                fill_price = float(order.filled_avg_price) if order.filled_avg_price else signal.entry_price
                
                position = Position(
                    symbol=signal.symbol,
                    side='long',
                    quantity=shares,
                    entry_price=fill_price,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    entry_time=datetime.now(),
                    last_update=datetime.now()
                )
                
                self.positions[signal.symbol] = position
                
                # 7. SET STOP LOSS AND TAKE PROFIT
                # Stop loss order
                stop_price = fill_price * 0.92  # 8% stop loss
                self.trading_client.submit_order(
                    order_data={
                        'symbol': signal.symbol,
                        'qty': shares,
                        'side': 'sell',
                        'type': 'stop',
                        'time_in_force': 'gtc',  # Good till canceled
                        'stop_price': round(stop_price, 2)
                    }
                )
                
                # Take profit order
                target_price = fill_price * 1.15  # 15% profit target
                self.trading_client.submit_order(
                    order_data={
                        'symbol': signal.symbol,
                        'qty': shares,
                        'side': 'sell',
                        'type': 'limit',
                        'time_in_force': 'gtc',
                        'limit_price': round(target_price, 2)
                    }
                )
                
                # 8. UPDATE DATABASE
                self.record_trade_to_db(
                    symbol=signal.symbol,
                    shares=shares,
                    entry_price=fill_price,
                    score=signal.score,
                    confidence=signal.confidence,
                    reasons=signal.reasons
                )
                
                # 9. SEND ALERTS
                self.send_trade_alert(
                    f"🚀 ENTRY: {signal.symbol}",
                    f"Shares: {shares:.3f} @ ${fill_price:.2f}\n"
                    f"Value: ${position_value:.2f}\n"
                    f"Score: {signal.score:.1f}\n"
                    f"Target: ${target_price:.2f} (+15%)\n"
                    f"Stop: ${stop_price:.2f} (-8%)"
                )
                
                self.daily_trades += 1
                self.stats['trades_executed'] += 1
                
                return True
                
            except Exception as e:
                logger.error(f"Order failed: {e}")
                return False
                
        except Exception as e:
            logger.error(f"Execute trade error: {e}")
            return False

    
    def shutdown(self, signum=None, frame=None):
        """Graceful shutdown"""
        logger.info("Shutting down executor...")
        self.running = False
        
        # Close all positions
        for symbol in list(self.positions.keys()):
            asyncio.create_task(self.close_position(symbol, "Shutdown"))
        
        # Log final stats
        logger.info("=" * 60)
        logger.info("FINAL STATISTICS")
        logger.info(f"Total P&L: ${self.stats['total_pnl']:.2f}")
        logger.info(f"Trades: {self.stats['trades_executed']}")
        logger.info(f"Win Rate: {self.stats['trades_won']}/{self.stats['trades_won'] + self.stats['trades_lost']}")
        logger.info("=" * 60)
        
        sys.exit(0)
    
    async def run(self):
        """Main run method"""
        logger.info("🚀 Starting Ultra-Fast Trading Executor")
        
        if not self.watchlist:
            logger.error("No watchlist loaded! Run the analyzer first.")
            logger.error("Execute: python force_full_scan.py")
            return
        
        logger.info(f"Trading {len(self.watchlist)} researched stocks")
        logger.info("Press Ctrl+C to stop")
        
        await self.scan_loop()


# ==================== MAIN ====================
async def main():
    executor = UltraFastExecutor()
    await executor.run()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Executor stopped by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)