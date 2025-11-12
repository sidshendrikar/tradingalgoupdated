# sentiment_analyzer.py
"""
Sentiment Analyzer using multiple free sources
Works with news APIs and social media
"""

import logging
import asyncio
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import requests
import json
import re
from dataclasses import dataclass
import yfinance as yf

# Try to import optional packages
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    print("VADER not available. Install with: pip install vaderSentiment")

logger = logging.getLogger(__name__)

@dataclass
class SentimentResult:
    """Container for sentiment analysis results"""
    symbol: str
    overall_score: float  # 0-100
    news_sentiment: float
    social_sentiment: float
    analyst_sentiment: float
    confidence: float
    timestamp: datetime

class SentimentAnalyzer:
    """
    Multi-source sentiment analyzer
    Uses free APIs and web scraping
    """
    
    def __init__(self):
        """Initialize sentiment analyzer"""
        self.vader = SentimentIntensityAnalyzer() if VADER_AVAILABLE else None
        logger.info("Sentiment analyzer initialized")
        
    async def analyze(self, symbol: str) -> Dict:
        """
        Analyze sentiment for a stock symbol
        Returns score from 0-100 (50 = neutral)
        """
        try:
            # Get news sentiment
            news_score = await self._analyze_news_sentiment(symbol)
            
            # Get Yahoo Finance sentiment indicators
            yahoo_score = self._analyze_yahoo_sentiment(symbol)
            
            # Get social/retail sentiment (simulated for now)
            social_score = self._analyze_social_sentiment(symbol)
            
            # Combine scores with weights
            weights = {
                'news': 0.40,
                'yahoo': 0.35,
                'social': 0.25
            }
            
            overall_score = (
                news_score * weights['news'] +
                yahoo_score * weights['yahoo'] +
                social_score * weights['social']
            )
            
            # Calculate confidence based on data availability
            confidence = 70  # Base confidence
            if news_score != 50:
                confidence += 10
            if yahoo_score != 50:
                confidence += 10
            if social_score != 50:
                confidence += 10
            
            result = {
                'symbol': symbol,
                'score': overall_score,
                'news_sentiment': news_score,
                'yahoo_sentiment': yahoo_score,
                'social_sentiment': social_score,
                'confidence': min(confidence, 100),
                'timestamp': datetime.now()
            }
            
            logger.debug(f"Sentiment for {symbol}: {overall_score:.1f}")
            return result
            
        except Exception as e:
            logger.error(f"Sentiment analysis error for {symbol}: {str(e)}")
            return {
                'symbol': symbol,
                'score': 50,  # Neutral on error
                'confidence': 0,
                'timestamp': datetime.now()
            }
    
    async def _analyze_news_sentiment(self, symbol: str) -> float:
        """
        Analyze news sentiment using free sources
        """
        try:
            # Use Yahoo Finance news
            ticker = yf.Ticker(symbol)
            news = ticker.news
            
            if not news:
                return 50  # Neutral if no news
            
            # Analyze headlines with VADER or simple keywords
            sentiments = []
            
            for article in news[:10]:  # Last 10 articles
                title = article.get('title', '')
                
                if self.vader:
                    scores = self.vader.polarity_scores(title)
                    # Convert VADER scores to 0-100 scale
                    sentiment = 50 + (scores['compound'] * 50)
                else:
                    # Simple keyword analysis
                    sentiment = self._simple_sentiment(title)
                
                sentiments.append(sentiment)
            
            # Average sentiment
            if sentiments:
                avg_sentiment = sum(sentiments) / len(sentiments)
                return min(max(avg_sentiment, 0), 100)
            
            return 50
            
        except Exception as e:
            logger.debug(f"News sentiment error for {symbol}: {str(e)}")
            return 50
    
    def _analyze_yahoo_sentiment(self, symbol: str) -> float:
        """
        Analyze sentiment from Yahoo Finance data
        """
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            sentiment_indicators = []
            
            # Analyst recommendations
            recommendations = ticker.recommendations
            if recommendations is not None and not recommendations.empty:
                recent_recs = recommendations.tail(10)
                
                # Convert recommendations to scores
                rec_scores = {
                    'Strong Buy': 90,
                    'Buy': 70,
                    'Hold': 50,
                    'Sell': 30,
                    'Strong Sell': 10
                }
                
                rec_values = []
                for _, row in recent_recs.iterrows():
                    rec = row.get('To Grade', '')
                    if rec in rec_scores:
                        rec_values.append(rec_scores[rec])
                
                if rec_values:
                    sentiment_indicators.append(sum(rec_values) / len(rec_values))
            
            # Price momentum (52-week position)
            current_price = info.get('currentPrice', 0)
            fifty_two_high = info.get('fiftyTwoWeekHigh', 0)
            fifty_two_low = info.get('fiftyTwoWeekLow', 0)
            
            if fifty_two_high > fifty_two_low > 0:
                price_position = (current_price - fifty_two_low) / (fifty_two_high - fifty_two_low)
                sentiment_indicators.append(price_position * 100)
            
            # Volume trend
            avg_volume = info.get('averageVolume', 0)
            current_volume = info.get('volume', 0)
            
            if avg_volume > 0:
                volume_ratio = current_volume / avg_volume
                if volume_ratio > 1.5:
                    sentiment_indicators.append(70)  # Positive volume
                elif volume_ratio < 0.5:
                    sentiment_indicators.append(30)  # Negative volume
                else:
                    sentiment_indicators.append(50)
            
            # Average all indicators
            if sentiment_indicators:
                return sum(sentiment_indicators) / len(sentiment_indicators)
            
            return 50
            
        except Exception as e:
            logger.debug(f"Yahoo sentiment error for {symbol}: {str(e)}")
            return 50
    
    def _analyze_social_sentiment(self, symbol: str) -> float:
        """
        Analyze social media sentiment
        For now, returns estimated sentiment based on volatility
        """
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period="1mo")
            
            if hist.empty:
                return 50
            
            # High volatility often correlates with social media activity
            volatility = hist['Close'].pct_change().std()
            
            # Recent price trend
            recent_return = (hist['Close'][-1] / hist['Close'][-5] - 1) * 100
            
            # Combine factors
            if recent_return > 5:
                base_sentiment = 70
            elif recent_return < -5:
                base_sentiment = 30
            else:
                base_sentiment = 50
            
            # Adjust for volatility (high volatility = more extreme sentiment)
            if volatility > 0.05:
                if base_sentiment > 50:
                    base_sentiment = min(base_sentiment + 10, 90)
                else:
                    base_sentiment = max(base_sentiment - 10, 10)
            
            return base_sentiment
            
        except Exception as e:
            logger.debug(f"Social sentiment error for {symbol}: {str(e)}")
            return 50
    
    def _simple_sentiment(self, text: str) -> float:
        """
        Simple keyword-based sentiment analysis
        """
        text_lower = text.lower()
        
        # Positive keywords
        positive_words = [
            'surge', 'soar', 'rally', 'gain', 'rise', 'jump', 'boost',
            'profit', 'beat', 'exceed', 'strong', 'upgrade', 'buy',
            'bullish', 'growth', 'expand', 'record', 'high', 'breakthrough'
        ]
        
        # Negative keywords
        negative_words = [
            'fall', 'drop', 'plunge', 'crash', 'decline', 'sink', 'lose',
            'loss', 'miss', 'weak', 'downgrade', 'sell', 'bearish',
            'cut', 'slash', 'warning', 'concern', 'risk', 'low'
        ]
        
        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)
        
        if positive_count > negative_count:
            return min(50 + (positive_count * 10), 90)
        elif negative_count > positive_count:
            return max(50 - (negative_count * 10), 10)
        else:
            return 50

    async def analyze_batch(self, symbols: List[str]) -> List[Dict]:
        """Analyze sentiment for multiple symbols"""
        tasks = [self.analyze(symbol) for symbol in symbols]
        results = await asyncio.gather(*tasks)
        return results

# For backward compatibility
def get_sentiment_analyzer() -> SentimentAnalyzer:
    """Get or create sentiment analyzer instance"""
    return SentimentAnalyzer()
