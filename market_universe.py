#!/usr/bin/env python3
"""
market_universe.py - Enhanced Market Scanner
Scans ALL stocks without limits, returns everything for statistical analysis
"""

import logging
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import asyncio
from concurrent.futures import ThreadPoolExecutor

from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockSnapshotRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.requests import GetAssetsRequest
from alpaca.trading.enums import AssetClass, AssetStatus

logger = logging.getLogger(__name__)

class MarketUniverse:
    def __init__(self, trading_client=None, data_client=None, market_data=None):
        """Initialize the market universe scanner with OPTIONAL parameters"""
        
        # Create data client if not provided
        if data_client is None:
            from alpaca.data.historical import StockHistoricalDataClient
            import config
            self.data_client = StockHistoricalDataClient(
                config.ALPACA_API_KEY,
                config.ALPACA_API_SECRET
            )
        else:
            self.data_client = data_client
        
        # Create trading client if not provided    
        if trading_client is None:
            from alpaca.trading.client import TradingClient
            import config
            self.trading_client = TradingClient(
                config.ALPACA_API_KEY,
                config.ALPACA_API_SECRET,
                paper=False  # LIVE trading
            )
        else:
            self.trading_client = trading_client
        
        # Store market data
        self.market_data = market_data
        
        # NO LIMITS - Scan everything
        self.max_scan_symbols = None  # No limit
        self.min_price = 1.0  # Minimum $1 to avoid penny stocks
        self.max_price = 10000.0  # Maximum price
        self.min_volume = 10000  # Minimum 10k daily volume (lowered for more stocks)
        self.min_market_cap = 50_000_000  # $50M minimum market cap
        
        # Cache for efficiency
        self.asset_cache = {}
        self.last_cache_update = None
        self.cache_duration = timedelta(hours=1)
        
        logger.info("Market Universe Scanner initialized - NO LIMITS")
    
    async def get_all_tradeable_stocks(self) -> List[str]:
        """Get ALL tradeable stock symbols"""
        try:
            # Check cache
            if self.asset_cache and self.last_cache_update:
                if datetime.now() - self.last_cache_update < self.cache_duration:
                    return list(self.asset_cache.keys())
            
            # Get all assets from Alpaca
            assets = self.trading_client.get_all_assets()
            
            # Filter for tradeable stocks
            tradeable = []
            for asset in assets:
                if (asset.tradable and 
                    asset.status == 'active' and
                    asset.marginable and
                    asset.shortable and  # Can be shorted
                    not asset.symbol.endswith('.A') and  # No preferred stocks
                    not asset.symbol.endswith('.B') and
                    '-' not in asset.symbol and  # No special securities
                    '.' not in asset.symbol and  # No foreign stocks
                    '/' not in asset.symbol and  # No currency pairs
                    len(asset.symbol) <= 5 and   # Reasonable symbol length
                    asset.exchange in ['NASDAQ', 'NYSE', 'ARCA', 'BATS']):  # Major exchanges only
                    
                    tradeable.append(asset.symbol)
                    self.asset_cache[asset.symbol] = {
                        'name': asset.name,
                        'exchange': asset.exchange,
                        'asset_class': asset.asset_class
                    }
            
            self.last_cache_update = datetime.now()
            logger.info(f"Found {len(tradeable)} tradeable stocks across all exchanges")
            
            return tradeable
            
        except Exception as e:
            logger.error(f"Error getting tradeable stocks: {e}")
            return []
    
    async def scan_for_opportunities(self, scan_type: str = 'all') -> List[Dict]:
        """Scan ALL stocks for opportunities - NO LIMITS"""
        logger.info(f"Starting market scan: {scan_type}")
        
        # Get all tradeable symbols
        all_symbols = await self.get_all_tradeable_stocks()
        
        if not all_symbols:
            logger.warning("No tradeable symbols found")
            return []
        
        logger.info(f"Scanning {len(all_symbols)} stocks...")
        
        # Process in batches to avoid API limits
        batch_size = 200  # Larger batches for efficiency
        all_opportunities = []
        
        for i in range(0, len(all_symbols), batch_size):
            batch = all_symbols[i:i+batch_size]
            opportunities = await self.scan_batch(batch)
            all_opportunities.extend(opportunities)
            
            # Log progress
            if i % 1000 == 0:
                logger.info(f"Scanned {i}/{len(all_symbols)} stocks...")
            
            # Brief pause to avoid rate limits
            await asyncio.sleep(0.1)
        
        logger.info(f"✅ Scan complete: {len(all_opportunities)} stocks with valid data")
        
        # Return ALL stocks with data - let analyzer do the filtering
        return all_opportunities
    
    async def scan_batch(self, symbols: List[str]) -> List[Dict]:
        """Scan a batch of symbols"""
        opportunities = []
        
        try:
            # Get snapshots for all symbols in batch
            request = StockSnapshotRequest(symbol_or_symbols=symbols)
            snapshots = self.data_client.get_stock_snapshot(request)
            
            for symbol in symbols:
                try:
                    if symbol not in snapshots:
                        continue
                    
                    snapshot = snapshots[symbol]
                    
                    # Basic data validation
                    if not snapshot.latest_trade or not snapshot.daily_bar:
                        continue
                    
                    price = snapshot.latest_trade.price
                    volume = snapshot.daily_bar.volume if snapshot.daily_bar else 0
                    
                    # Very basic filters - just to remove junk
                    if price < self.min_price or price > self.max_price:
                        continue
                    
                    # Removed volume filter to get more stocks
                    # if volume < self.min_volume:
                    #     continue
                    
                    # Calculate basic metrics
                    opportunity = self.calculate_opportunity_metrics(symbol, snapshot)
                    
                    if opportunity:
                        opportunities.append(opportunity)
                
                except Exception as e:
                    logger.debug(f"Error processing {symbol}: {e}")
                    continue
            
        except Exception as e:
            logger.error(f"Batch scan error: {e}")
        
        return opportunities
    
    def calculate_opportunity_metrics(self, symbol: str, snapshot) -> Optional[Dict]:
        """Calculate metrics for a stock"""
        try:
            latest_trade = snapshot.latest_trade
            daily_bar = snapshot.daily_bar
            prev_daily_bar = snapshot.prev_daily_bar if hasattr(snapshot, 'prev_daily_bar') else None
            
            if not latest_trade or not daily_bar:
                return None
            
            price = latest_trade.price
            volume = daily_bar.volume
            
            # Calculate basic metrics
            metrics = {
                'symbol': symbol,
                'price': price,
                'volume': volume,
                'timestamp': datetime.now()
            }
            
            # Price change
            if prev_daily_bar:
                prev_close = prev_daily_bar.close
                metrics['change'] = price - prev_close
                metrics['change_pct'] = ((price - prev_close) / prev_close) * 100
            else:
                metrics['change'] = 0
                metrics['change_pct'] = 0
            
            # Volume analysis
            if prev_daily_bar and hasattr(prev_daily_bar, 'volume') and prev_daily_bar.volume > 0:
                metrics['volume_ratio'] = volume / prev_daily_bar.volume
            else:
                metrics['volume_ratio'] = 1.0
            
            # Price metrics
            metrics['high'] = daily_bar.high
            metrics['low'] = daily_bar.low
            metrics['open'] = daily_bar.open
            metrics['close'] = daily_bar.close
            
            # Range and volatility
            metrics['range'] = daily_bar.high - daily_bar.low
            metrics['range_pct'] = (metrics['range'] / price) * 100 if price > 0 else 0
            
            # Simple momentum score
            momentum_score = 0
            
            # Volume surge
            if metrics['volume_ratio'] > 2:
                momentum_score += 2
            elif metrics['volume_ratio'] > 1.5:
                momentum_score += 1
            
            # Price movement
            if abs(metrics['change_pct']) > 5:
                momentum_score += 2
            elif abs(metrics['change_pct']) > 3:
                momentum_score += 1
            
            # Volatility
            if 1 < metrics['range_pct'] < 10:
                momentum_score += 1
            
            metrics['momentum_score'] = momentum_score
            
            # Market cap estimation (rough)
            metrics['market_cap_est'] = price * volume * 100  # Very rough estimate
            
            # Liquidity score
            liquidity_score = 0
            if volume > 10_000_000:
                liquidity_score = 5
            elif volume > 5_000_000:
                liquidity_score = 4
            elif volume > 1_000_000:
                liquidity_score = 3
            elif volume > 500_000:
                liquidity_score = 2
            elif volume > 100_000:
                liquidity_score = 1
            
            metrics['liquidity_score'] = liquidity_score
            
            # Add exchange info if available
            if symbol in self.asset_cache:
                metrics['exchange'] = self.asset_cache[symbol].get('exchange', 'UNKNOWN')
                metrics['name'] = self.asset_cache[symbol].get('name', '')
            
            # Volatility estimation
            if prev_daily_bar:
                daily_return = (price - prev_daily_bar.close) / prev_daily_bar.close
                metrics['volatility'] = abs(daily_return)
            else:
                metrics['volatility'] = metrics['range_pct'] / 100
            
            return metrics
            
        except Exception as e:
            logger.debug(f"Error calculating metrics for {symbol}: {e}")
            return None
    
    async def get_market_leaders(self) -> List[Dict]:
        """Get market leaders by various metrics"""
        opportunities = await self.scan_for_opportunities('all')
        
        if not opportunities:
            return []
        
        # Sort by volume
        volume_leaders = sorted(opportunities, key=lambda x: x.get('volume', 0), reverse=True)[:50]
        
        # Sort by price change
        gainers = sorted(opportunities, key=lambda x: x.get('change_pct', 0), reverse=True)[:50]
        losers = sorted(opportunities, key=lambda x: x.get('change_pct', 0))[:50]
        
        # Sort by momentum
        momentum_leaders = sorted(opportunities, key=lambda x: x.get('momentum_score', 0), reverse=True)[:50]
        
        return {
            'volume_leaders': volume_leaders,
            'gainers': gainers,
            'losers': losers,
            'momentum_leaders': momentum_leaders,
            'total_scanned': len(opportunities)
        }
    
    async def get_unusual_activity(self) -> List[Dict]:
        """Find stocks with unusual activity"""
        opportunities = await self.scan_for_opportunities('all')
        
        unusual = []
        for opp in opportunities:
            # Unusual volume
            if opp.get('volume_ratio', 1) > 3:
                opp['unusual_type'] = 'HIGH_VOLUME'
                unusual.append(opp)
            
            # Unusual price movement
            elif abs(opp.get('change_pct', 0)) > 10:
                opp['unusual_type'] = 'LARGE_MOVE'
                unusual.append(opp)
            
            # High volatility
            elif opp.get('range_pct', 0) > 10:
                opp['unusual_type'] = 'HIGH_VOLATILITY'
                unusual.append(opp)
        
        # Sort by momentum score
        unusual.sort(key=lambda x: x.get('momentum_score', 0), reverse=True)
        
        return unusual[:100]  # Return top 100 unusual activity stocks
    
    async def get_sector_movers(self) -> Dict:
        """Get sector-based movers"""
        # Define sector ETFs
        sectors = {
            'XLK': 'Technology',
            'XLF': 'Financials',
            'XLE': 'Energy',
            'XLV': 'Healthcare',
            'XLI': 'Industrials',
            'XLY': 'Consumer Discretionary',
            'XLP': 'Consumer Staples',
            'XLB': 'Materials',
            'XLRE': 'Real Estate',
            'XLU': 'Utilities',
            'XLC': 'Communications'
        }
        
        sector_data = {}
        
        for etf, sector_name in sectors.items():
            try:
                # Get snapshot for sector ETF
                request = StockSnapshotRequest(symbol_or_symbols=etf)
                snapshot = self.data_client.get_stock_snapshot(request)
                
                if etf in snapshot:
                    metrics = self.calculate_opportunity_metrics(etf, snapshot[etf])
                    if metrics:
                        sector_data[sector_name] = {
                            'etf': etf,
                            'change_pct': metrics.get('change_pct', 0),
                            'volume': metrics.get('volume', 0),
                            'momentum': metrics.get('momentum_score', 0)
                        }
            except Exception as e:
                logger.debug(f"Error getting sector data for {etf}: {e}")
        
        # Sort sectors by performance
        sorted_sectors = sorted(sector_data.items(), 
                               key=lambda x: x[1]['change_pct'], 
                               reverse=True)
        
        return {
            'sectors': dict(sorted_sectors),
            'hot_sectors': [s[0] for s in sorted_sectors[:3]],
            'cold_sectors': [s[0] for s in sorted_sectors[-3:]]
        }
    
    async def get_pre_market_movers(self) -> List[Dict]:
        """Get pre-market movers"""
        # This would need pre-market data access
        # For now, return stocks with high overnight gaps
        opportunities = await self.scan_for_opportunities('all')
        
        pre_market_movers = []
        for opp in opportunities:
            if opp.get('open', 0) > 0 and opp.get('close', 0) > 0:
                gap = ((opp['open'] - opp['close']) / opp['close']) * 100
                if abs(gap) > 2:  # 2% gap
                    opp['gap_pct'] = gap
                    pre_market_movers.append(opp)
        
        # Sort by gap size
        pre_market_movers.sort(key=lambda x: abs(x.get('gap_pct', 0)), reverse=True)
        
        return pre_market_movers[:50]
    
    def filter_by_criteria(self, opportunities: List[Dict], criteria: Dict) -> List[Dict]:
        """Filter opportunities by specific criteria"""
        filtered = opportunities
        
        # Price filter
        if 'min_price' in criteria:
            filtered = [o for o in filtered if o.get('price', 0) >= criteria['min_price']]
        if 'max_price' in criteria:
            filtered = [o for o in filtered if o.get('price', 0) <= criteria['max_price']]
        
        # Volume filter
        if 'min_volume' in criteria:
            filtered = [o for o in filtered if o.get('volume', 0) >= criteria['min_volume']]
        
        # Change filter
        if 'min_change_pct' in criteria:
            filtered = [o for o in filtered if o.get('change_pct', 0) >= criteria['min_change_pct']]
        if 'max_change_pct' in criteria:
            filtered = [o for o in filtered if o.get('change_pct', 0) <= criteria['max_change_pct']]
        
        # Momentum filter
        if 'min_momentum' in criteria:
            filtered = [o for o in filtered if o.get('momentum_score', 0) >= criteria['min_momentum']]
        
        return filtered