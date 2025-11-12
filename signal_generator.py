# signal_generator.py - NEW FILE
"""
Enhanced Signal Generation System
Converts opportunities into actionable trading signals
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

@dataclass
class SignalConfig:
    min_score_threshold: float = 6.0
    min_confidence: float = 0.3
    max_risk_per_trade: float = 0.02
    default_stop_loss: float = 0.03
    default_take_profit: float = 0.08
    position_size_multiplier: float = 1.0

class SignalGenerator:
    """Robust signal generation from market opportunities"""
    
    def __init__(self, trading_client, market_data_provider):
        self.trading_client = trading_client
        self.market_data = market_data_provider
        self.config = SignalConfig()
        
    def generate_signal_from_opportunity(self, opportunity: Dict) -> Optional[Dict]:
        """Convert opportunity to actionable signal"""
        try:
            symbol = opportunity['symbol']
            score = opportunity['score']
            opp_type = opportunity['type']
            
            # Get current market data
            snapshot = self.market_data.get_snapshot(symbol)
            if not snapshot or not snapshot.get('latest_trade'):
                return None
            
            current_price = snapshot['latest_trade']['price']
            
            # Calculate position sizing
            account = self.trading_client.get_account()
            portfolio_value = float(account.portfolio_value)
            
            # Dynamic position sizing based on score
            base_position = portfolio_value * 0.02  # 2% base
            score_multiplier = (score - 5) / 5  # 0 to 1 range
            position_value = base_position * (1 + score_multiplier)
            
            # Risk management
            stop_loss, take_profit = self._calculate_risk_levels(
                current_price, opp_type, opportunity
            )
            
            # Calculate shares
            shares = int(position_value / current_price)
            if shares < 1:
                return None
            
            # Generate confidence score
            confidence = self._calculate_confidence(opportunity, snapshot)
            
            # Build signal
            signal = {
                'symbol': symbol,
                'action': 'buy',
                'score': score,
                'confidence': confidence,
                'size': shares,
                'entry_price': current_price,
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'strategy': opp_type,
                'timestamp': datetime.now(),
                'metadata': {
                    'opportunity': opportunity,
                    'position_value': position_value,
                    'risk_reward': (take_profit - current_price) / (current_price - stop_loss)
                },
                'reasons': self._generate_reasons(opportunity)
            }
            
            return signal
            
        except Exception as e:
            logger.error(f"Signal generation error for {opportunity}: {e}")
            return None
    
    def _calculate_risk_levels(self, price: float, opp_type: str, 
                              opportunity: Dict) -> tuple:
        """Calculate dynamic stop loss and take profit"""
        
        # Type-specific risk levels
        risk_profiles = {
            'momentum': (0.03, 0.10),  # 3% stop, 10% target
            'breakout': (0.02, 0.08),  # Tighter stop for breakouts
            'reversal': (0.04, 0.12),  # Wider stop for reversals
            'volume_surge': (0.025, 0.07),
            'gap': (0.035, 0.09),
            'high_volatility': (0.05, 0.15),
            'oversold': (0.03, 0.10),
            'scalp': (0.005, 0.015)  # Very tight for scalping
        }
        
        stop_pct, target_pct = risk_profiles.get(opp_type, (0.03, 0.08))
        
        # Adjust based on metadata
        if 'volatility' in opportunity.get('metadata', {}):
            vol = opportunity['metadata']['volatility']
            if vol > 0.03:  # High volatility
                stop_pct *= 1.5
                target_pct *= 1.5
        
        stop_loss = price * (1 - stop_pct)
        take_profit = price * (1 + target_pct)
        
        return stop_loss, take_profit
    
    def _calculate_confidence(self, opportunity: Dict, snapshot: Dict) -> float:
        """Calculate signal confidence"""
        confidence = 0.5  # Base confidence
        
        # Score-based confidence
        score = opportunity['score']
        if score > 8:
            confidence += 0.3
        elif score > 7:
            confidence += 0.2
        elif score > 6:
            confidence += 0.1
        
        # Volume confirmation
        if snapshot and snapshot.get('latest_quote'):
            bid = snapshot['latest_quote'].get('bid', 0)
            ask = snapshot['latest_quote'].get('ask', 0)
            if bid > 0 and ask > 0:
                spread = (ask - bid) / ask
                if spread < 0.001:  # Tight spread
                    confidence += 0.1
        
        # Multiple signal confirmation
        metadata = opportunity.get('metadata', {})
        signal_count = len(metadata.get('confirming_indicators', []))
        confidence += min(0.2, signal_count * 0.05)
        
        return min(1.0, max(0.1, confidence))
    
    def _generate_reasons(self, opportunity: Dict) -> List[str]:
        """Generate trading reasons from opportunity"""
        reasons = []
        
        # Primary reason
        reasons.append(opportunity.get('reason', 'Market opportunity detected'))
        
        # Additional reasons from metadata
        metadata = opportunity.get('metadata', {})
        
        if metadata.get('momentum', 0) > 0.1:
            reasons.append(f"Strong momentum: {metadata['momentum']:.1%}")
        
        if metadata.get('volume_ratio', 0) > 2:
            reasons.append(f"Volume surge: {metadata['volume_ratio']:.1f}x average")
        
        if metadata.get('breakout_level'):
            reasons.append(f"Breakout above ${metadata['breakout_level']:.2f}")
        
        return reasons[:5]  # Limit to 5 reasons

class MultiStrategySignalAggregator:
    """Aggregate signals from multiple strategies"""
    
    def __init__(self):
        self.strategy_weights = {
            'momentum': 0.25,
            'breakout': 0.20,
            'reversal': 0.15,
            'volume_surge': 0.15,
            'technical': 0.15,
            'sentiment': 0.10
        }
    
    def aggregate_signals(self, signals: List[Dict]) -> List[Dict]:
        """Combine and rank signals from multiple strategies"""
        
        # Group signals by symbol
        symbol_signals = {}
        for signal in signals:
            symbol = signal['symbol']
            if symbol not in symbol_signals:
                symbol_signals[symbol] = []
            symbol_signals[symbol].append(signal)
        
        # Aggregate signals for each symbol
        aggregated = []
        for symbol, sig_list in symbol_signals.items():
            if len(sig_list) == 1:
                aggregated.append(sig_list[0])
            else:
                # Combine multiple signals
                combined = self._combine_signals(sig_list)
                aggregated.append(combined)
        
        # Sort by score
        aggregated.sort(key=lambda x: x['score'], reverse=True)
        
        return aggregated
    
    def _combine_signals(self, signals: List[Dict]) -> Dict:
        """Combine multiple signals for the same symbol"""
        
        # Weight scores by strategy
        weighted_score = 0
        total_weight = 0
        
        for signal in signals:
            strategy = signal.get('strategy', 'unknown')
            weight = self.strategy_weights.get(strategy, 0.1)
            weighted_score += signal['score'] * weight
            total_weight += weight
        
        final_score = weighted_score / total_weight if total_weight > 0 else 5.0
        
        # Average other metrics
        avg_confidence = np.mean([s['confidence'] for s in signals])
        avg_size = int(np.mean([s['size'] for s in signals]))
        
        # Use most conservative risk levels
        min_stop = min(s['stop_loss'] for s in signals)
        max_target = max(s['take_profit'] for s in signals)
        
        # Combine reasons
        all_reasons = []
        for s in signals:
            all_reasons.extend(s.get('reasons', []))
        
        return {
            'symbol': signals[0]['symbol'],
            'action': 'buy',
            'score': final_score,
            'confidence': avg_confidence,
            'size': avg_size,
            'entry_price': signals[0]['entry_price'],
            'stop_loss': min_stop,
            'take_profit': max_target,
            'strategy': 'multi_strategy',
            'timestamp': datetime.now(),
            'metadata': {
                'strategies': [s['strategy'] for s in signals],
                'signal_count': len(signals)
            },
            'reasons': list(set(all_reasons))[:5]
        }