#!/usr/bin/env python3
"""
elite_strategies.py - Elite Trading Strategies Module
ADD this to your existing system - doesn't replace anything!
"""

import numpy as np
import pandas as pd
import asyncio
import aiohttp
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging
from datetime import datetime, timedelta
import json

logger = logging.getLogger('EliteStrategies')

# ==================== INSTITUTIONAL FLOW TRACKER ====================
class InstitutionalFlowTracker:
    """Track what big money is doing using your existing data"""
    
    def __init__(self, market_data_provider=None):
        self.market_data = market_data_provider
        self.dark_pool_indicators = {}
        self.smart_money_signals = {}
        
    async def detect_institutional_activity(self, symbol: str, data: pd.DataFrame = None) -> Dict:
        """Detect institutional buying/selling patterns"""
        try:
            # Get data if not provided
            if data is None and self.market_data:
                data = self.market_data.get_price_data(symbol, 'Day', 100)
            
            if data is None or data.empty:
                return {'institutional_buying': False, 'smart_money_confidence': 0}
            
            # Volume Profile Analysis
            volume_profile = self._analyze_volume_profile(data)
            
            # Large Trade Detection
            avg_trade_size = data['volume'].mean()
            large_trades = (data['volume'] > avg_trade_size * 3).sum()
            
            # Time-Based Flow
            institutional_hours = self._detect_institutional_timing(data)
            
            # Price Action Signatures
            accumulation = self._detect_accumulation_pattern(data)
            
            return {
                'institutional_buying': accumulation > 0.7,
                'dark_pool_probability': volume_profile['dark_pool_signal'],
                'smart_money_confidence': (accumulation + institutional_hours) / 2,
                'large_trades_detected': large_trades > 5,
                'signal_strength': self._calculate_flow_strength(data),
                'accumulation_zones': volume_profile['accumulation_zones']
            }
            
        except Exception as e:
            logger.error(f"Error detecting institutional activity: {e}")
            return {'institutional_buying': False, 'smart_money_confidence': 0}
    
    def _analyze_volume_profile(self, data: pd.DataFrame) -> Dict:
        """Detect hidden institutional orders"""
        try:
            # Price levels with unusual volume
            price_bins = pd.qcut(data['close'], q=20, duplicates='drop')
            volume_by_price = data.groupby(price_bins)['volume'].sum()
            
            # Find accumulation zones
            high_volume_zones = volume_by_price[volume_by_price > volume_by_price.mean() * 2]
            
            return {
                'accumulation_zones': [str(zone) for zone in high_volume_zones.index.tolist()],
                'dark_pool_signal': len(high_volume_zones) > 3
            }
        except:
            return {'accumulation_zones': [], 'dark_pool_signal': False}
    
    def _detect_accumulation_pattern(self, data: pd.DataFrame) -> float:
        """Wyckoff accumulation detection"""
        try:
            # Rising price with decreasing volume = accumulation
            price_trend = np.polyfit(range(len(data)), data['close'].values, 1)[0]
            volume_trend = np.polyfit(range(len(data)), data['volume'].values, 1)[0]
            
            if price_trend > 0 and volume_trend < 0:
                return 0.8  # Strong accumulation
            elif price_trend > 0:
                return 0.6  # Moderate accumulation
            return 0.3
        except:
            return 0.5
    
    def _detect_institutional_timing(self, data: pd.DataFrame) -> float:
        """Institutions trade at market open/close"""
        try:
            # Check for volume spikes (institutional footprint)
            volume_mean = data['volume'].mean()
            volume_std = data['volume'].std()
            
            # Count days with unusual volume
            unusual_volume_days = (data['volume'] > volume_mean + 2 * volume_std).sum()
            
            return min(unusual_volume_days / len(data) * 3, 1.0)
        except:
            return 0.5
    
    def _calculate_flow_strength(self, data: pd.DataFrame) -> float:
        """Calculate overall institutional flow strength"""
        try:
            # On-Balance Volume trend
            obv = (np.sign(data['close'].diff()) * data['volume']).cumsum()
            obv_trend = np.polyfit(range(len(obv)), obv.values, 1)[0]
            
            # Normalize to 0-1 scale
            return min(max(obv_trend / data['volume'].mean(), 0), 1)
        except:
            return 0.5

# ==================== RETAIL EXPLOITATION STRATEGY ====================
class RetailExploitStrategy:
    """Exploit common retail trader mistakes for profit"""
    
    def __init__(self, market_data_provider=None):
        self.market_data = market_data_provider
        self.retail_patterns = {
            'fomo_friday': 0,
            'monday_panic': 0,
            'round_number_magnet': 0,
            'meme_momentum': 0,
        }
    
    def detect_retail_trap(self, symbol: str, data: pd.DataFrame = None) -> Dict:
        """Find where retail traders are likely trapped"""
        try:
            if data is None and self.market_data:
                data = self.market_data.get_price_data(symbol, 'Day', 20)
            
            if data is None or data.empty:
                return {'retail_trapped': False, 'signals': []}
            
            signals = []
            
            # Stop Loss Hunting
            stop_zones = self._find_stop_loss_zones(data)
            if stop_zones['huntable']:
                signals.append({
                    'type': 'stop_hunt',
                    'direction': stop_zones['direction'],
                    'target': stop_zones['target_price'],
                    'confidence': stop_zones['confidence']
                })
            
            # FOMO Detection
            fomo_signal = self._detect_retail_fomo(data)
            if fomo_signal > 0.7:
                signals.append({
                    'type': 'fomo_fade',
                    'direction': 'short',
                    'confidence': fomo_signal
                })
            
            # Breakout Fakeout
            fakeout = self._detect_false_breakout(data)
            if fakeout['probable']:
                signals.append({
                    'type': 'fakeout',
                    'direction': fakeout['fade_direction'],
                    'confidence': fakeout['confidence']
                })
            
            return {
                'retail_trapped': len(signals) > 0,
                'signals': signals,
                'best_signal': max(signals, key=lambda x: x['confidence']) if signals else None
            }
            
        except Exception as e:
            logger.error(f"Error detecting retail trap: {e}")
            return {'retail_trapped': False, 'signals': []}
    
    def _find_stop_loss_zones(self, data: pd.DataFrame) -> Dict:
        """Find where retail stops are clustered"""
        try:
            current_price = data['close'].iloc[-1]
            
            # Common stop levels
            stop_levels = [
                current_price * 0.98,  # 2% stop
                current_price * 0.95,  # 5% stop
                round(current_price, 0),  # Round dollar
                round(current_price, -1)  # Round $10
            ]
            
            # Check if price is approaching stop zones
            for level in stop_levels:
                if abs(current_price - level) / current_price < 0.005:  # Within 0.5%
                    return {
                        'huntable': True,
                        'target_price': level,
                        'direction': 'short' if current_price > level else 'long',
                        'confidence': 0.75
                    }
            
            return {'huntable': False}
        except:
            return {'huntable': False}
    
    def _detect_retail_fomo(self, data: pd.DataFrame) -> float:
        """Detect when retail is FOMOing"""
        try:
            # Rapid price increase + volume spike + RSI > 70
            if len(data) < 20:
                return 0.3
                
            price_change = (data['close'].iloc[-1] - data['close'].iloc[-5]) / data['close'].iloc[-5]
            volume_spike = data['volume'].iloc[-1] / data['volume'].rolling(20).mean().iloc[-1]
            
            # Simple RSI
            delta = data['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs)).iloc[-1]
            
            if price_change > 0.05 and volume_spike > 2 and rsi > 70:
                return 0.9  # High FOMO
            elif price_change > 0.03 and volume_spike > 1.5 and rsi > 65:
                return 0.7  # Moderate FOMO
            return 0.3
        except:
            return 0.3
    
    def _detect_false_breakout(self, data: pd.DataFrame) -> Dict:
        """Detect false breakouts that trap retail"""
        try:
            if len(data) < 20:
                return {'probable': False}
                
            # Check if recent breakout above resistance
            resistance = data['high'].rolling(20).max().iloc[-5]
            current = data['close'].iloc[-1]
            prev = data['close'].iloc[-2]
            
            # Breakout followed by reversal
            if prev > resistance and current < resistance:
                return {
                    'probable': True,
                    'fade_direction': 'short',
                    'confidence': 0.8
                }
            
            # Breakdown followed by reversal
            support = data['low'].rolling(20).min().iloc[-5]
            if prev < support and current > support:
                return {
                    'probable': True,
                    'fade_direction': 'long',
                    'confidence': 0.8
                }
            
            return {'probable': False}
        except:
            return {'probable': False}

# ==================== OPTIONS FLOW ANALYZER ====================
class OptionsFlowAnalyzer:
    """Detect smart money in options using your Polygon subscription"""
    
    def __init__(self, polygon_api_key: str = None, market_data_provider=None):
        self.api_key = polygon_api_key
        self.market_data = market_data_provider
        self.session = None
        
    async def analyze_options_flow(self, symbol: str) -> Dict:
        """Analyze options flow for smart money signals"""
        try:
            # Use your existing market_data provider's options chain method
            if self.market_data:
                options_data = self.market_data.get_options_chain(symbol)
            else:
                options_data = None
            
            if not options_data:
                # Try direct API call if you have the key
                if self.api_key:
                    options_data = await self._fetch_options_data(symbol)
                else:
                    return {'smart_money_detected': False, 'flow_ratio': 1.0}
            
            # Analyze the flow
            bullish_flow = 0
            bearish_flow = 0
            unusual_activity = []
            
            # Process calls
            if isinstance(options_data, dict) and 'calls' in options_data:
                calls = options_data['calls']
                if isinstance(calls, pd.DataFrame) and not calls.empty:
                    for _, contract in calls.iterrows():
                        if 'volume' in contract and 'open_interest' in contract:
                            # Look for unusual volume
                            if contract['open_interest'] > 0 and contract['volume'] > contract['open_interest'] * 2:
                                unusual_activity.append({
                                    'strike': contract.get('strike', 0),
                                    'type': 'call',
                                    'volume_oi_ratio': contract['volume'] / max(contract['open_interest'], 1)
                                })
                            
                            bullish_flow += contract.get('volume', 0) * contract.get('ask', 1)
            
            # Process puts
            if isinstance(options_data, dict) and 'puts' in options_data:
                puts = options_data['puts']
                if isinstance(puts, pd.DataFrame) and not puts.empty:
                    for _, contract in puts.iterrows():
                        if 'volume' in contract and 'open_interest' in contract:
                            if contract['open_interest'] > 0 and contract['volume'] > contract['open_interest'] * 2:
                                unusual_activity.append({
                                    'strike': contract.get('strike', 0),
                                    'type': 'put',
                                    'volume_oi_ratio': contract['volume'] / max(contract['open_interest'], 1)
                                })
                            
                            bearish_flow += contract.get('volume', 0) * contract.get('ask', 1)
            
            return {
                'bullish_flow': bullish_flow,
                'bearish_flow': bearish_flow,
                'flow_ratio': bullish_flow / max(bearish_flow, 1),
                'unusual_strikes': unusual_activity[:5],
                'smart_money_detected': len(unusual_activity) > 3
            }
            
        except Exception as e:
            logger.error(f"Error analyzing options flow: {e}")
            return {'smart_money_detected': False, 'flow_ratio': 1.0}
    
    async def _fetch_options_data(self, symbol: str) -> Optional[Dict]:
        """Fetch options data directly from Polygon"""
        if not self.api_key:
            return None
            
        try:
            if not self.session:
                self.session = aiohttp.ClientSession()
            
            url = f"https://api.polygon.io/v3/snapshot/options/{symbol}"
            params = {'apiKey': self.api_key}
            
            async with self.session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    return self._parse_polygon_data(data)
            
            return None
        except:
            return None
    
    def _parse_polygon_data(self, data: Dict) -> Dict:
        """Parse Polygon options data into standard format"""
        calls = []
        puts = []
        
        for contract in data.get('results', []):
            row = {
                'strike': contract.get('details', {}).get('strike_price', 0),
                'volume': contract.get('day', {}).get('volume', 0),
                'open_interest': contract.get('open_interest', 0),
                'ask': contract.get('day', {}).get('close', 0),
                'bid': contract.get('day', {}).get('open', 0)
            }
            
            if contract.get('details', {}).get('contract_type') == 'call':
                calls.append(row)
            else:
                puts.append(row)
        
        return {
            'calls': pd.DataFrame(calls),
            'puts': pd.DataFrame(puts)
        }

# ==================== MICROSTRUCTURE EXPLOIT ====================
class MicrostructureExploit:
    """Exploit market microstructure for edge"""
    
    def __init__(self, market_data_provider=None):
        self.market_data = market_data_provider
        self.spread_tracker = {}
        self.liquidity_map = {}
        
    def find_liquidity_gaps(self, symbol: str) -> List[Dict]:
        """Find exploitable liquidity gaps"""
        try:
            if not self.market_data:
                return []
                
            # Get snapshot for current bid/ask
            snapshot = self.market_data.get_snapshot(symbol)
            
            if not snapshot:
                return []
            
            opportunities = []
            
            # Extract bid/ask from snapshot
            bid = snapshot.get('latest_quote', {}).get('bid_price', 0)
            ask = snapshot.get('latest_quote', {}).get('ask_price', 0)
            
            if bid and ask:
                spread = ask - bid
                
                # Wide spread opportunity
                if spread > bid * 0.002:  # > 0.2% spread
                    opportunities.append({
                        'type': 'wide_spread',
                        'symbol': symbol,
                        'spread': spread,
                        'mid': (ask + bid) / 2,
                        'strategy': 'market_make'
                    })
                
                # Check volume imbalance
                bid_size = snapshot.get('latest_quote', {}).get('bid_size', 0)
                ask_size = snapshot.get('latest_quote', {}).get('ask_size', 0)
                
                if bid_size > ask_size * 2:
                    opportunities.append({
                        'type': 'imbalance',
                        'direction': 'long',
                        'strength': bid_size / max(ask_size, 1),
                        'strategy': 'momentum'
                    })
            
            return opportunities
            
        except Exception as e:
            logger.error(f"Error finding liquidity gaps: {e}")
            return []

# ==================== SENTIMENT ARBITRAGE ====================
class SentimentArbitrage:
    """Exploit sentiment disparities"""
    
    def __init__(self, eod_api_key: str = None):
        self.eod_api_key = eod_api_key
        
    async def get_market_sentiment(self, symbol: str) -> Dict:
        """Get sentiment from various sources"""
        try:
            # This is a simplified version
            # You could integrate with your EOD HD news sentiment here
            return {
                'overall_sentiment': 0.65,  # Placeholder
                'news_sentiment': 0.6,
                'social_sentiment': 0.7,
                'momentum': 'increasing'
            }
            
        except Exception as e:
            logger.error(f"Error getting sentiment: {e}")
            return {'overall_sentiment': 0.5}
    
    async def find_sentiment_divergence(self, symbol: str, market_data_provider) -> Dict:
        """Find when sentiment disagrees with price"""
        try:
            sentiment = await self.get_market_sentiment(symbol)
            
                            return {'type': 'none'}
                
            price_data = market_data_provider.get_price_data(symbol, 'Day', 5)
            
            if price_data.empty:
                return {'type': 'none'}
            
            # Calculate price momentum
            price_momentum = (price_data['close'].iloc[-1] - price_data['close'].iloc[0]) / price_data['close'].iloc[0]
            
            # Detect divergence
            if sentiment['overall_sentiment'] > 0.7 and price_momentum < -0.02:
                return {
                    'type': 'bullish_divergence',
                    'strength': sentiment['overall_sentiment'],
                    'action': 'buy',
                    'reason': 'Sentiment bullish but price falling'
                }
            elif sentiment['overall_sentiment'] < 0.3 and price_momentum > 0.02:
                return {
                    'type': 'bearish_divergence',
                    'strength': 1 - sentiment['overall_sentiment'],
                    'action': 'sell',
                    'reason': 'Sentiment bearish but price rising'
                }
            
            return {'type': 'none'}
            
        except Exception as e:
            logger.error(f"Error finding sentiment divergence: {e}")
            return {'type': 'none'}

# ==================== STATISTICAL ARBITRAGE ====================
class StatisticalArbitrage:
    """Find stat arb opportunities"""
    
    def __init__(self, market_data_provider=None):
        self.market_data = market_data_provider
        self.pairs = []
        self.cointegration_tests = {}
        
    def find_pairs(self, universe: List[str]) -> List[Dict]:
        """Find cointegrated pairs for pair trading"""
        try:
            if not self.market_data:
                return []
                
            pairs = []
            
            # Get price data for all symbols
            price_data = {}
            for symbol in universe[:20]:  # Limit to prevent too many API calls
                data = self.market_data.get_price_data(symbol, 'Day', 60)
                if not data.empty:
                    price_data[symbol] = data
            
            # Check each pair
            symbols = list(price_data.keys())
            for i in range(len(symbols)):
                for j in range(i+1, len(symbols)):
                    symbol1, symbol2 = symbols[i], symbols[j]
                    
                    # Calculate correlation
                    prices1 = price_data[symbol1]['close']
                    prices2 = price_data[symbol2]['close']
                    
                    # Align the data
                    aligned = pd.DataFrame({
                        'p1': prices1,
                        'p2': prices2
                    }).dropna()
                    
                    if len(aligned) < 30:
                        continue
                    
                    corr = aligned['p1'].corr(aligned['p2'])
                    
                    if corr > 0.8:  # High correlation
                        # Check for mean reversion
                        spread = aligned['p1'] / aligned['p2']
                        zscore = (spread.iloc[-1] - spread.mean()) / spread.std()
                        
                        if abs(zscore) > 2:  # Significant deviation
                            pairs.append({
                                'pair': (symbol1, symbol2),
                                'correlation': corr,
                                'zscore': zscore,
                                'action': 'short_first' if zscore > 0 else 'long_first',
                                'expected_profit': abs(zscore) * 0.01
                            })
            
            return sorted(pairs, key=lambda x: abs(x['zscore']), reverse=True)[:5]
            
        except Exception as e:
            logger.error(f"Error finding pairs: {e}")
            return []

# ==================== INTEGRATED ELITE ANALYSIS ====================
class EliteAnalyzer:
    """Wrapper to add elite analysis to your existing system"""
    
    def __init__(self, market_data_provider, config):
        self.market_data = market_data_provider
        self.config = config
        
        # Initialize all elite components
        self.inst_tracker = InstitutionalFlowTracker(market_data_provider)
        self.retail_exploit = RetailExploitStrategy(market_data_provider)
        self.options_flow = OptionsFlowAnalyzer(
            getattr(config, 'POLYGON_API_KEY', None),
            market_data_provider
        )
        self.microstructure = MicrostructureExploit(market_data_provider)
        self.sentiment_arb = SentimentArbitrage(
        )
        self.stat_arb = StatisticalArbitrage(market_data_provider)
        
        logger.info("Elite Analyzer initialized with 6 strategies")
    
    async def enhance_analysis(self, symbol: str, base_score: float = 5.0) -> Dict:
        """Add elite analysis to existing research"""
        elite_signals = []
        score_boosts = []
        
        try:
            # 1. Check institutional activity
            inst_activity = await self.inst_tracker.detect_institutional_activity(symbol)
            if inst_activity['institutional_buying']:
                elite_signals.append({
                    'type': 'institutional',
                    'confidence': inst_activity['smart_money_confidence'],
                    'action': 'buy'
                })
                score_boosts.append(2.0 * inst_activity['smart_money_confidence'])
            
            # 2. Check retail traps
            retail_trap = self.retail_exploit.detect_retail_trap(symbol)
            if retail_trap['retail_trapped'] and retail_trap['best_signal']:
                elite_signals.append({
                    'type': 'retail_fade',
                    'confidence': retail_trap['best_signal']['confidence'],
                    'action': retail_trap['best_signal']['direction']
                })
                score_boosts.append(1.5 * retail_trap['best_signal']['confidence'])
            
            # 3. Check options flow
            options = await self.options_flow.analyze_options_flow(symbol)
            if options['smart_money_detected']:
                elite_signals.append({
                    'type': 'options_flow',
                    'confidence': min(options['flow_ratio'] / 3, 1.0),
                    'action': 'buy' if options['flow_ratio'] > 2 else 'sell'
                })
                score_boosts.append(1.8 * min(options['flow_ratio'] / 3, 1.0))
            
            # 4. Check microstructure
            gaps = self.microstructure.find_liquidity_gaps(symbol)
            if gaps and gaps[0].get('type') == 'wide_spread':
                elite_signals.append({
                    'type': 'microstructure',
                    'confidence': 0.7,
                    'action': 'market_make'
                })
                score_boosts.append(1.0)
            
            # Calculate elite boost
            elite_boost = sum(score_boosts)
            enhanced_score = min(base_score + elite_boost, 10.0)
            
            return {
                'elite_signals': elite_signals,
                'elite_boost': elite_boost,
                'enhanced_score': enhanced_score,
                'institutional_detected': inst_activity.get('institutional_buying', False),
                'retail_trap_detected': retail_trap.get('retail_trapped', False),
                'smart_money_options': options.get('smart_money_detected', False)
            }
            
        except Exception as e:
            logger.error(f"Elite analysis error for {symbol}: {e}")
            return {
                'elite_signals': [],
                'elite_boost': 0,
                'enhanced_score': base_score
            }
    
    async def find_pair_trades(self, universe: List[str]) -> List[Dict]:
        """Find statistical arbitrage opportunities"""
        return self.stat_arb.find_pairs(universe)