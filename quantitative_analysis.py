#!/usr/bin/env python3
"""
quantitative_analysis.py - Quantitative Stock Analysis (NO OPTIONS)
Statistical and mathematical analysis for stocks only
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

class QuantitativeAnalyzer:
    """Quantitative analysis for stocks"""
    
    def __init__(self, market_data_provider=None):
        self.market_data = market_data_provider
        
    def analyze(self, symbol: str, df: pd.DataFrame = None) -> Dict:
        """Fixed to accept both symbol and dataframe"""
        try:
            # If no dataframe provided, get it
            if df is None or df.empty:
                if self.market_data:
                    df = self.market_data.get_price_data(symbol, 'Day', 100)
                else:
                    return {'score': 5.0, 'signals': []}
            
            if df is None or df.empty or len(df) < 20:
                return {'score': 5.0, 'signals': []}
            
            score = 5.0
            signals = []
            
            # Price momentum
            returns = df['close'].pct_change()
            momentum = returns.rolling(20).mean()
            if momentum.iloc[-1] > 0.01:
                score += 1.0
                signals.append(("Positive momentum", 0.5))
            
            # Volatility analysis
            volatility = returns.std()
            if 0.01 < volatility < 0.05:
                score += 0.5
                signals.append(("Good volatility", 0.3))
            
            # Volume analysis
            volume_ma = df['volume'].rolling(20).mean()
            current_volume = df['volume'].iloc[-1]
            if current_volume > volume_ma.iloc[-1] * 1.5:
                score += 1.0
                signals.append(("Volume surge", 0.5))
            
            # Price efficiency
            efficiency = self.calculate_efficiency_ratio(df['close'])
            if efficiency > 0.3:
                score += 0.5
                signals.append(("Trending efficiently", 0.3))
            
            # Support/Resistance
            support, resistance = self.find_support_resistance(df)
            current_price = df['close'].iloc[-1]
            
            if current_price > resistance * 0.98:
                score += 1.0
                signals.append(("Near breakout", 0.5))
            
            return {
                'score': min(10, max(0, score)),
                'signals': signals,
                'volatility': volatility,
                'momentum': momentum.iloc[-1] if not pd.isna(momentum.iloc[-1]) else 0,
                'efficiency': efficiency
            }
            
        except Exception as e:
            logger.debug(f"Quantitative analysis error for {symbol}: {e}")
            return {'score': 5.0, 'signals': []}
    
    def calculate_efficiency_ratio(self, prices: pd.Series) -> float:
        """Calculate price efficiency ratio"""
        try:
            if len(prices) < 20:
                return 0.0
            
            # Direction over period
            change = abs(prices.iloc[-1] - prices.iloc[-20])
            
            # Sum of absolute moves
            volatility = prices.diff().abs().sum()
            
            if volatility == 0:
                return 0.0
            
            return change / volatility
            
        except:
            return 0.0
    
    def find_support_resistance(self, df: pd.DataFrame) -> tuple:
        """Find support and resistance levels"""
        try:
            highs = df['high'].rolling(20).max()
            lows = df['low'].rolling(20).min()
            
            resistance = highs.iloc[-1] if not pd.isna(highs.iloc[-1]) else df['high'].iloc[-1]
            support = lows.iloc[-1] if not pd.isna(lows.iloc[-1]) else df['low'].iloc[-1]
            
            return support, resistance
            
        except:
            return df['low'].iloc[-1], df['high'].iloc[-1]
