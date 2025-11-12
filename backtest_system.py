#!/usr/bin/env python3
"""
statistical_backtest.py - Backtest using STATISTICAL SELECTION
No fixed thresholds - selects stocks based on percentile ranking
"""

import asyncio
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import time

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest
from alpaca.trading.enums import AssetClass, AssetStatus

import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('StatisticalBacktest')

@dataclass
class BacktestTrade:
    symbol: str
    entry_date: datetime
    entry_price: float
    exit_date: Optional[datetime] = None
    exit_price: Optional[float] = None
    shares: int = 0
    position_size: float = 0.0
    pnl: float = 0.0
    pnl_pct: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    score: float = 0.0
    percentile_rank: float = 0.0
    exit_reason: str = ""
    vix_at_entry: float = 20.0

class StatisticalBacktest:
    """
    Backtest using statistical selection - NO FIXED THRESHOLDS
    Selects stocks based on their percentile rank in the distribution
    """
    
    def __init__(self, start_date: str, end_date: str, initial_capital: float = 100000):
        self.start_date = pd.to_datetime(start_date)
        self.end_date = pd.to_datetime(end_date)
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        
        logger.info("=" * 60)
        logger.info("STATISTICAL BACKTEST - PERCENTILE-BASED SELECTION")
        logger.info(f"Period: {start_date} to {end_date}")
        logger.info(f"Capital: ${initial_capital:,.0f}")
        logger.info("NO FIXED SCORE THRESHOLDS!")
        logger.info("=" * 60)
        
        # Initialize clients
        self.trading_client = TradingClient(
            config.ALPACA_API_KEY,
            config.ALPACA_API_SECRET,
            paper=True
        )
        
        self.data_client = StockHistoricalDataClient(
            config.ALPACA_API_KEY,
            config.ALPACA_API_SECRET
        )
        
        # Trading state
        self.positions = {}
        self.closed_trades = []
        
        # Track statistics
        self.daily_stats = []
        self.selection_stats = []
    
    def get_vix_level(self, date: datetime) -> float:
        """Get VIX level for a given date"""
        try:
            # Use VXX as VIX proxy
            bars = StockBarsRequest(
                symbol_or_symbols='VXX',
                timeframe=TimeFrame.Day,
                start=date - timedelta(days=1),
                end=date
            )
            vix_data = self.data_client.get_stock_bars(bars)
            
            if 'VXX' in vix_data and len(vix_data['VXX'].df) > 0:
                vxx_price = vix_data['VXX'].df['close'].iloc[-1]
                return vxx_price * 0.9  # Rough VIX approximation
            
        except:
            pass
        
        return 20.0  # Default VIX
    
    async def get_all_tradeable_stocks(self, date: datetime) -> List[str]:
        """Get ALL tradeable stocks - NO HARDCODING"""
        try:
            assets = self.trading_client.get_all_assets(
                GetAssetsRequest(
                    status=AssetStatus.ACTIVE,
                    asset_class=AssetClass.US_EQUITY
                )
            )
            
            tradeable = []
            for asset in assets:
                if (asset.tradable and 
                    asset.shortable and 
                    asset.marginable and
                    not asset.symbol.endswith('.W') and
                    not '-' in asset.symbol and
                    len(asset.symbol) <= 5):
                    tradeable.append(asset.symbol)
            
            # Return a random sample for speed (can increase for production)
            sample_size = min(500, len(tradeable))
            return np.random.choice(tradeable, sample_size, replace=False).tolist()
            
        except Exception as e:
            logger.error(f"Error getting tradeable stocks: {e}")
            return []
    
    def analyze_stock_simple(self, symbol: str, date: datetime) -> Optional[Dict]:
        """
        Simple stock analysis that returns a score
        The actual score doesn't matter - only its rank relative to others
        """
        try:
            bars_request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Day,
                start=date - timedelta(days=30),
                end=date
            )
            
            bars_data = self.data_client.get_stock_bars(bars_request)
            
            if symbol not in bars_data or len(bars_data[symbol].df) < 10:
                return None
            
            df = bars_data[symbol].df
            current_price = df['close'].iloc[-1]
            volume = df['volume'].iloc[-1]
            
            # Basic filters
            if current_price < 1.0 or current_price > 10000 or volume < config.MIN_VOLUME:
                return None
            
            # Calculate various metrics (simplified for speed)
            scores = {}
            
            # Momentum
            if len(df) >= 20:
                returns_5d = (df['close'].iloc[-1] / df['close'].iloc[-5] - 1) * 100
                returns_20d = (df['close'].iloc[-1] / df['close'].iloc[-20] - 1) * 100
                scores['momentum'] = returns_5d + returns_20d
            else:
                scores['momentum'] = 0
            
            # Volume surge
            avg_volume = df['volume'].rolling(20).mean().iloc[-1] if len(df) >= 20 else volume
            scores['volume'] = (volume / avg_volume) if avg_volume > 0 else 1
            
            # Volatility
            returns = df['close'].pct_change().dropna()
            scores['volatility'] = returns.std() * 100 if len(returns) > 5 else 1
            
            # RSI
            if len(df) >= 14:
                delta = df['close'].diff()
                gain = delta.where(delta > 0, 0).rolling(14).mean()
                loss = -delta.where(delta < 0, 0).rolling(14).mean()
                rs = gain / loss
                rsi = 100 - (100 / (1 + rs.iloc[-1]))
                scores['rsi'] = 100 - abs(rsi - 50)  # Best at 50
            else:
                scores['rsi'] = 50
            
            # Trend
            if len(df) >= 20:
                sma_20 = df['close'].rolling(20).mean().iloc[-1]
                scores['trend'] = ((current_price - sma_20) / sma_20) * 100
            else:
                scores['trend'] = 0
            
            # Composite score (doesn't need to be perfect, just consistent)
            composite = (
                scores['momentum'] * 0.3 +
                scores['volume'] * 20 +
                scores['volatility'] * 10 +
                scores['rsi'] * 0.1 +
                scores['trend'] * 0.2
            )
            
            # Calculate ATR for risk management
            if len(df) >= 14:
                high_low = df['high'] - df['low']
                high_close = np.abs(df['high'] - df['close'].shift())
                low_close = np.abs(df['low'] - df['close'].shift())
                ranges = pd.concat([high_low, high_close, low_close], axis=1)
                true_range = np.max(ranges, axis=1)
                atr = true_range.rolling(14).mean().iloc[-1]
            else:
                atr = current_price * 0.02
            
            return {
                'symbol': symbol,
                'score': composite,
                'price': current_price,
                'volume': volume,
                'atr': atr,
                'stop_loss': current_price - (config.STOP_LOSS_MULTIPLIER * atr),
                'take_profit': current_price + (config.TAKE_PROFIT_MULTIPLIER * atr)
            }
            
        except:
            return None
    
    async def simulate_trading_day(self, date: datetime):
        """Simulate a trading day using statistical selection"""
        
        # Get VIX level
        vix = self.get_vix_level(date)
        
        # Check and close existing positions
        for symbol in list(self.positions.keys()):
            position = self.positions[symbol]
            
            try:
                bars = self.data_client.get_stock_bars(
                    StockBarsRequest(
                        symbol_or_symbols=symbol,
                        timeframe=TimeFrame.Day,
                        start=date,
                        end=date
                    )
                )
                
                if symbol in bars and len(bars[symbol].df) > 0:
                    bar = bars[symbol].df.iloc[-1]
                    
                    # Check exits
                    if bar['low'] <= position.stop_loss:
                        self.close_position(position, position.stop_loss, date, "Stop Loss")
                    elif bar['high'] >= position.take_profit:
                        self.close_position(position, position.take_profit, date, "Take Profit")
                    elif (date - position.entry_date).days >= 5:
                        self.close_position(position, bar['close'], date, "Time Exit")
            except:
                pass
        
        # Get ALL tradeable stocks
        universe = await self.get_all_tradeable_stocks(date)
        
        if not universe:
            return
        
        # ANALYZE ALL STOCKS - collect scores
        all_opportunities = []
        
        for symbol in universe:
            analysis = self.analyze_stock_simple(symbol, date)
            if analysis:
                all_opportunities.append(analysis)
        
        if not all_opportunities:
            logger.info(f"{date.date()}: No valid opportunities found")
            return
        
        # STATISTICAL SELECTION - This is the key!
        scores = np.array([opp['score'] for opp in all_opportunities])
        
        # Calculate percentiles
        percentile_threshold = config.get_percentile_threshold(vix)
        score_threshold = np.percentile(scores, percentile_threshold)
        
        # Calculate percentile rank for each stock
        for opp in all_opportunities:
            opp['percentile_rank'] = (np.sum(scores <= opp['score']) / len(scores)) * 100
        
        # Select stocks above percentile threshold
        selected = [opp for opp in all_opportunities if opp['percentile_rank'] >= percentile_threshold]
        
        # Ensure minimum stocks
        min_stocks = config.get_min_stocks(vix)
        if len(selected) < min_stocks:
            # Gradually lower threshold
            for p in [80, 70, 60, 50]:
                if len(selected) < min_stocks:
                    selected = [opp for opp in all_opportunities if opp['percentile_rank'] >= p]
        
        # Cap at maximum
        if len(selected) > config.STATISTICAL_SELECTION['max_stocks']:
            selected = sorted(selected, key=lambda x: x['score'], reverse=True)[:config.STATISTICAL_SELECTION['max_stocks']]
        
        # Log selection statistics
        logger.info(f"{date.date()}: VIX={vix:.1f}, Analyzed={len(all_opportunities)}, "
                   f"Threshold=P{percentile_threshold} (score>{score_threshold:.2f}), "
                   f"Selected={len(selected)}")
        
        if selected:
            score_range = f"{min(s['score'] for s in selected):.2f}-{max(s['score'] for s in selected):.2f}"
            logger.info(f"  Selected score range: {score_range}")
        
        # Track selection stats
        self.selection_stats.append({
            'date': date,
            'vix': vix,
            'total_analyzed': len(all_opportunities),
            'percentile_threshold': percentile_threshold,
            'score_threshold': score_threshold,
            'selected_count': len(selected),
            'score_mean': np.mean(scores),
            'score_std': np.std(scores),
            'score_min': np.min(scores),
            'score_max': np.max(scores)
        })
        
        # ENTER POSITIONS based on percentile rank
        for opp in sorted(selected, key=lambda x: x['percentile_rank'], reverse=True):
            if len(self.positions) >= config.MAX_POSITIONS:
                break
            
            if opp['symbol'] not in self.positions:
                # Position size based on percentile rank
                position_size = config.get_position_size_for_percentile(opp['percentile_rank'])
                
                shares = int((self.current_capital * position_size) / opp['price'])
                
                if shares > 0:
                    position = BacktestTrade(
                        symbol=opp['symbol'],
                        entry_date=date,
                        entry_price=opp['price'],
                        shares=shares,
                        position_size=position_size,
                        stop_loss=opp['stop_loss'],
                        take_profit=opp['take_profit'],
                        score=opp['score'],
                        percentile_rank=opp['percentile_rank'],
                        vix_at_entry=vix
                    )
                    
                    self.positions[opp['symbol']] = position
        
        # Track daily stats
        self.daily_stats.append({
            'date': date,
            'vix': vix,
            'positions_opened': len([p for p in self.positions.values() if p.entry_date == date]),
            'positions_closed': len([t for t in self.closed_trades if t.exit_date == date]),
            'open_positions': len(self.positions),
            'equity': self.current_capital
        })
    
    def close_position(self, position: BacktestTrade, exit_price: float, 
                      exit_date: datetime, reason: str):
        """Close a position"""
        position.exit_price = exit_price
        position.exit_date = exit_date
        position.exit_reason = reason
        
        position.pnl = (exit_price - position.entry_price) * position.shares
        position.pnl_pct = ((exit_price - position.entry_price) / position.entry_price) * 100
        
        self.current_capital += position.pnl
        self.closed_trades.append(position)
        
        if position.symbol in self.positions:
            del self.positions[position.symbol]
    
    async def run_backtest(self):
        """Run the statistical backtest"""
        
        current_date = self.start_date
        days_processed = 0
        
        while current_date <= self.end_date:
            if current_date.weekday() >= 5:
                current_date += timedelta(days=1)
                continue
            
            await self.simulate_trading_day(current_date)
            
            days_processed += 1
            
            # Progress update
            if days_processed % 10 == 0:
                win_rate = (len([t for t in self.closed_trades if t.pnl > 0]) / 
                           len(self.closed_trades) * 100) if self.closed_trades else 0
                
                logger.info(f"Progress: Day {days_processed} | "
                          f"Trades: {len(self.closed_trades)} | "
                          f"Win Rate: {win_rate:.1f}% | "
                          f"Equity: ${self.current_capital:,.0f}")
            
            current_date += timedelta(days=1)
        
        # Close remaining positions
        for position in list(self.positions.values()):
            self.close_position(position, position.entry_price, self.end_date, "Backtest End")
        
        self.display_results()
    
    def display_results(self):
        """Display comprehensive results"""
        
        print("\n" + "=" * 60)
        print("STATISTICAL BACKTEST RESULTS")
        print("=" * 60)
        
        if not self.closed_trades:
            print("No trades executed")
            return
        
        winners = [t for t in self.closed_trades if t.pnl > 0]
        losers = [t for t in self.closed_trades if t.pnl <= 0]
        
        total_return = ((self.current_capital - self.initial_capital) / self.initial_capital) * 100
        win_rate = len(winners) / len(self.closed_trades) * 100
        
        print(f"\n📊 PERFORMANCE")
        print(f"Initial Capital:     ${self.initial_capital:,.0f}")
        print(f"Final Capital:       ${self.current_capital:,.0f}")
        print(f"Total Return:        {total_return:+.2f}%")
        print(f"Total Trades:        {len(self.closed_trades)}")
        print(f"Win Rate:            {win_rate:.1f}%")
        
        # Percentile Analysis
        print(f"\n📈 PERCENTILE ANALYSIS")
        
        # Group trades by percentile buckets
        percentile_buckets = {
            '95-100': [t for t in self.closed_trades if t.percentile_rank >= 95],
            '90-95': [t for t in self.closed_trades if 90 <= t.percentile_rank < 95],
            '80-90': [t for t in self.closed_trades if 80 <= t.percentile_rank < 90],
            '70-80': [t for t in self.closed_trades if 70 <= t.percentile_rank < 80],
            '<70': [t for t in self.closed_trades if t.percentile_rank < 70]
        }
        
        for bucket, trades in percentile_buckets.items():
            if trades:
                bucket_wins = [t for t in trades if t.pnl > 0]
                bucket_wr = len(bucket_wins) / len(trades) * 100 if trades else 0
                avg_return = np.mean([t.pnl_pct for t in trades])
                print(f"P{bucket}: {len(trades):3} trades, WR: {bucket_wr:.1f}%, Avg: {avg_return:+.2f}%")
        
        # VIX Analysis
        print(f"\n🌡️ VIX ANALYSIS")
        
        high_vix_trades = [t for t in self.closed_trades if t.vix_at_entry > 25]
        low_vix_trades = [t for t in self.closed_trades if t.vix_at_entry <= 20]
        
        if high_vix_trades:
            high_vix_wr = len([t for t in high_vix_trades if t.pnl > 0]) / len(high_vix_trades) * 100
            print(f"High VIX (>25): {len(high_vix_trades)} trades, WR: {high_vix_wr:.1f}%")
        
        if low_vix_trades:
            low_vix_wr = len([t for t in low_vix_trades if t.pnl > 0]) / len(low_vix_trades) * 100
            print(f"Low VIX (≤20): {len(low_vix_trades)} trades, WR: {low_vix_wr:.1f}%")
        
        # Selection Statistics
        print(f"\n📊 SELECTION STATISTICS")
        if self.selection_stats:
            df_stats = pd.DataFrame(self.selection_stats)
            print(f"Avg stocks analyzed per day: {df_stats['total_analyzed'].mean():.0f}")
            print(f"Avg stocks selected per day: {df_stats['selected_count'].mean():.1f}")
            print(f"Score distribution - Mean: {df_stats['score_mean'].mean():.2f}, "
                  f"Std: {df_stats['score_std'].mean():.2f}")
        
        print("\n" + "=" * 60)

def main():
    """Run the statistical backtest"""
    
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    backtest = StatisticalBacktest(
        start_date="2024-02-01",
        end_date="2024-12-31",
        initial_capital=100000
    )
    
    loop.run_until_complete(backtest.run_backtest())
    
    print("\n✅ Statistical Backtest Complete!")
    print("This used PERCENTILE-BASED selection, not fixed thresholds")
    print("Top X% of stocks were selected based on VIX conditions")

if __name__ == "__main__":
    main()