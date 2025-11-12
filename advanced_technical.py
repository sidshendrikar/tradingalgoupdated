#!/usr/bin/env python3
"""
advanced_technical.py - Complete Technical Analysis Module
Works with your analyzer that calls analyze(symbol, data)
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

class AdvancedTechnicalAnalyzer:
    """Complete technical analysis for stocks"""
    
    def __init__(self, market_data_provider=None):
        """Initialize with optional market data provider"""
        self.market_data = market_data_provider
        
    def analyze(self, symbol_or_data, data=None):
        """
        Analyze technical indicators
        Can be called as analyze(symbol, data) OR analyze(data)
        """
        # Handle both calling patterns
        if isinstance(symbol_or_data, pd.DataFrame):
            # Called as analyze(data)
            df = symbol_or_data
            symbol = "UNKNOWN"
        elif data is not None and isinstance(data, pd.DataFrame):
            # Called as analyze(symbol, data)
            df = data
            symbol = symbol_or_data
        else:
            # Invalid call
            return {'score': 5.0, 'error': 'Invalid arguments'}
        
        # Validate data
        if df.empty or len(df) < 20:
            return {
                'score': 5.0,
                'rsi': 50,
                'macd_signal': 'neutral',
                'bb_signal': 'neutral',
                'trend': 'neutral',
                'error': 'Insufficient data'
            }
        
        try:
            # Initialize score and signals
            score = 5.0
            signals = []
            
            # 1. RSI (Relative Strength Index)
            rsi = self.calculate_rsi(df['close'])
            current_rsi = rsi.iloc[-1]
            
            if current_rsi < 30:
                score += 2.0
                signals.append("RSI oversold (bullish)")
            elif current_rsi > 70:
                score -= 2.0
                signals.append("RSI overbought (bearish)")
            elif 40 < current_rsi < 60:
                score += 0.5
                signals.append("RSI neutral")
            
            # 2. Moving Averages
            ma20 = df['close'].rolling(20).mean()
            current_price = df['close'].iloc[-1]
            
            # Price vs MA20
            if current_price > ma20.iloc[-1]:
                score += 0.5
                signals.append("Price above MA20")
            else:
                score -= 0.5
                signals.append("Price below MA20")
            
            # MA crossovers (if enough data)
            if len(df) >= 50:
                ma50 = df['close'].rolling(50).mean()
                
                # Current position
                if ma20.iloc[-1] > ma50.iloc[-1]:
                    score += 1.0
                    signals.append("MA20 > MA50 (bullish)")
                else:
                    score -= 0.5
                    signals.append("MA20 < MA50 (bearish)")
                
                # Check for recent crossover
                if ma20.iloc[-1] > ma50.iloc[-1] and ma20.iloc[-5] <= ma50.iloc[-5]:
                    score += 1.0
                    signals.append("Golden cross detected!")
                elif ma20.iloc[-1] < ma50.iloc[-1] and ma20.iloc[-5] >= ma50.iloc[-5]:
                    score -= 1.0
                    signals.append("Death cross detected!")
            
            # 3. MACD
            macd_result = self.calculate_macd(df['close'])
            if macd_result:
                if macd_result['histogram'] > 0:
                    score += 0.5
                    macd_signal = "bullish"
                    signals.append("MACD bullish")
                else:
                    score -= 0.5
                    macd_signal = "bearish"
                    signals.append("MACD bearish")
            else:
                macd_signal = "neutral"
            
            # 4. Bollinger Bands
            bb = self.calculate_bollinger_bands(df['close'])
            bb_position = (current_price - bb['lower'].iloc[-1]) / (bb['upper'].iloc[-1] - bb['lower'].iloc[-1])
            
            if bb_position < 0.2:
                score += 1.0
                bb_signal = "near_lower"
                signals.append("Near lower Bollinger Band (oversold)")
            elif bb_position > 0.8:
                score -= 1.0
                bb_signal = "near_upper"
                signals.append("Near upper Bollinger Band (overbought)")
            else:
                bb_signal = "within_bands"
            
            # 5. Volume Analysis
            avg_volume = df['volume'].rolling(20).mean().iloc[-1]
            current_volume = df['volume'].iloc[-1]
            volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1
            
            if volume_ratio > 1.5:
                price_change = df['close'].iloc[-1] - df['close'].iloc[-2]
                if price_change > 0:
                    score += 0.5
                    signals.append("High volume on up day")
                else:
                    score -= 0.5
                    signals.append("High volume on down day")
            
            volume_trend = "high" if volume_ratio > 1.2 else "normal" if volume_ratio > 0.8 else "low"
            
            # 6. Support/Resistance
            support, resistance = self.find_support_resistance(df)
            
            if current_price > resistance * 0.98:
                score += 0.5
                signals.append(f"Near resistance at ${resistance:.2f}")
            elif current_price < support * 1.02:
                score += 0.5
                signals.append(f"Near support at ${support:.2f}")
            
            # 7. Trend Analysis
            trend = self.determine_trend(df)
            if trend == "bullish":
                score += 0.5
            elif trend == "bearish":
                score -= 0.5
            
            # Ensure score is within bounds
            score = max(0, min(10, score))
            
            return {
                'score': round(score, 1),
                'rsi': round(float(current_rsi), 1),
                'macd_signal': macd_signal,
                'bb_signal': bb_signal,
                'bb_position': round(bb_position, 2),
                'volume_trend': volume_trend,
                'volume_ratio': round(volume_ratio, 2),
                'support': round(support, 2),
                'resistance': round(resistance, 2),
                'trend': trend,
                'signals': signals,
                'ma20': round(ma20.iloc[-1], 2),
                'current_price': round(current_price, 2)
            }
            
        except Exception as e:
            logger.error(f"Technical analysis error: {e}")
            return {
                'score': 5.0,
                'error': str(e),
                'rsi': 50,
                'macd_signal': 'neutral',
                'bb_signal': 'neutral',
                'trend': 'neutral'
            }
    
    def calculate_rsi(self, prices, period=14):
        """Calculate RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        # Avoid division by zero
        rs = gain / loss.replace(0, 0.0001)
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def calculate_macd(self, prices):
        """Calculate MACD"""
        try:
            if len(prices) < 26:
                return None
            
            ema12 = prices.ewm(span=12, adjust=False).mean()
            ema26 = prices.ewm(span=26, adjust=False).mean()
            macd = ema12 - ema26
            signal = macd.ewm(span=9, adjust=False).mean()
            histogram = macd - signal
            
            return {
                'macd': macd.iloc[-1],
                'signal': signal.iloc[-1],
                'histogram': histogram.iloc[-1]
            }
        except:
            return None
    
    def calculate_bollinger_bands(self, prices, period=20, std_dev=2):
        """Calculate Bollinger Bands"""
        sma = prices.rolling(period).mean()
        std = prices.rolling(period).std()
        upper = sma + (std * std_dev)
        lower = sma - (std * std_dev)
        
        return {
            'upper': upper,
            'middle': sma,
            'lower': lower
        }
    
    def find_support_resistance(self, df, window=20):
        """Find support and resistance levels"""
        try:
            # Simple method: use recent highs and lows
            recent_high = df['high'].rolling(window).max().iloc[-1]
            recent_low = df['low'].rolling(window).min().iloc[-1]
            
            return recent_low, recent_high
        except:
            return df['low'].min(), df['high'].max()
    
    def determine_trend(self, df):
        """Determine overall trend"""
        try:
            # Simple trend: compare current price to 20 days ago
            if len(df) < 20:
                return "neutral"
            
            current = df['close'].iloc[-1]
            past = df['close'].iloc[-20]
            change = (current - past) / past
            
            if change > 0.05:
                return "bullish"
            elif change < -0.05:
                return "bearish"
            else:
                return "neutral"
        except:
            return "neutral"