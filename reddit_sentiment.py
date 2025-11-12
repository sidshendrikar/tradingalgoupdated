#!/usr/bin/env python3
"""
reddit_sentiment.py - Reddit Sentiment Analysis using PRAW
Analyzes sentiment from multiple investing subreddits
"""

import praw
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import logging
import re
from collections import defaultdict
import time

# Sentiment analysis libraries
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    print("Installing VADER sentiment...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'vaderSentiment'])
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False

logger = logging.getLogger(__name__)

class RedditSentimentAnalyzer:
    """
    Analyzes stock sentiment from Reddit using PRAW API
    """
    
    def __init__(self, client_id=None, client_secret=None, user_agent=None):
        """Initialize Reddit API connection"""
        import config
        
        # Use config values if not provided
        self.client_id = client_id or getattr(config, 'REDDIT_CLIENT_ID', None)
        self.client_secret = client_secret or getattr(config, 'REDDIT_CLIENT_SECRET', None) 
        self.user_agent = user_agent or getattr(config, 'REDDIT_USER_AGENT', 'TradingBot 1.0')
        
        # Initialize Reddit API
        try:
            self.reddit = praw.Reddit(
                client_id=self.client_id,
                client_secret=self.client_secret,
                user_agent=self.user_agent
            )
            logger.info("Reddit API initialized successfully")
        except Exception as e:
            logger.warning(f"Reddit API initialization failed: {e}")
            self.reddit = None
        
        # Initialize sentiment analyzer
        self.vader = SentimentIntensityAnalyzer() if VADER_AVAILABLE else None
        
        # Subreddits to monitor
        self.subreddits = [
            'wallstreetbets',
            'stocks', 
            'StockMarket',
            'investing',
            'options',
            'Daytrading',
            'pennystocks',
            'RobinHood',
            'thetagang',
            'SecurityAnalysis'
        ]
        
        # Stock ticker pattern
        self.ticker_pattern = re.compile(r'\$?([A-Z]{1,5})\b')
        
        # Common words to exclude (not tickers)
        # Update this list - add more common words
        self.exclude_words = {
            'I', 'A', 'IT', 'AT', 'TO', 'GO', 'IS', 'BE', 'BY', 'ON', 'OR', 
            'AN', 'AS', 'DO', 'IF', 'IN', 'OF', 'SO', 'UP', 'NO', 'WE', 'HE',
            'DD', 'WSB', 'YOLO', 'FOMO', 'ATH', 'CEO', 'CFO', 'FDA', 'EV',
            'IPO', 'ETF', 'PDT', 'RH', 'TD', 'IV', 'ER', 'PR', 'EU', 'UK',
            'THE', 'AND', 'FOR', 'ARE', 'WAS', 'HAS', 'BUT', 'NOT', 'ALL',
            'CAN', 'HER', 'WAS', 'ONE', 'OUR', 'OUT', 'DAY', 'GET', 'NOW',
            'NEW', 'WAY', 'WHO', 'OIL', 'ITS', 'MAY', 'SAY', 'SHE', 'USE',
            'HIM', 'HOW', 'INC', 'LLC', 'USD', 'CEO', 'IPO', 'LLC', 'GDP',
            'API', 'USA', 'NYC', 'TIME', 'BEST', 'CASH', 'RATE', 'RISK'
        }
        
        # Sentiment keywords
        self.bullish_keywords = [
            'moon', 'squeeze', 'gamma', 'bull', 'calls', 'long', 'buy',
            'rocket', 'tendies', 'diamond', 'hands', 'hodl', 'hold',
            'breakout', 'rally', 'surge', 'pump', 'rip', 'print',
            'green', 'gains', 'winner', 'undervalued', 'oversold'
        ]
        
        self.bearish_keywords = [
            'puts', 'short', 'sell', 'dump', 'crash', 'bear', 'red',
            'loss', 'bag', 'holder', 'overvalued', 'overbought',
            'dead', 'rip', 'guh', 'drill', 'tank', 'fade', 'trap'
        ]
        
        # Cache for API calls
        self.cache = {}
        self.cache_expiry = 3600  # 1 hour
        
    def analyze_stock(self, symbol: str, limit: int = 100) -> Dict:
        """
        Analyze sentiment for a specific stock symbol
        
        Returns:
            Dict with sentiment score (0-100), confidence, and details
        """
        if not self.reddit:
            logger.warning("Reddit API not available, returning neutral sentiment")
            return self._neutral_result(symbol)
        
        # Check cache
        cache_key = f"{symbol}_{limit}"
        if cache_key in self.cache:
            cached_time, cached_result = self.cache[cache_key]
            if time.time() - cached_time < self.cache_expiry:
                return cached_result
        
        try:
            mentions = self._get_stock_mentions(symbol, limit)
            
            if not mentions:
                logger.info(f"No Reddit mentions found for {symbol}")
                return self._neutral_result(symbol)
            
            # Analyze sentiment
            sentiment_scores = []
            mention_count = 0
            total_score = 0
            upvote_weighted_score = 0
            
            for mention in mentions:
                sentiment = self._analyze_text_sentiment(mention['text'])
                
                # Weight by upvotes (logarithmic to prevent single post domination)
                weight = np.log1p(mention['score'])  # log(1 + upvotes)
                
                sentiment_scores.append(sentiment)
                total_score += sentiment
                upvote_weighted_score += sentiment * weight
                mention_count += 1
            
            # Calculate metrics
            avg_sentiment = total_score / mention_count if mention_count > 0 else 0
            weighted_sentiment = upvote_weighted_score / sum(np.log1p(m['score']) for m in mentions)
            
            # Convert to 0-100 scale
            final_score = self._normalize_sentiment(weighted_sentiment)
            
            # Calculate confidence based on mention count and agreement
            confidence = self._calculate_confidence(mention_count, sentiment_scores)
            
            # Determine trend
            recent_sentiment = np.mean(sentiment_scores[:20]) if len(sentiment_scores) >= 20 else avg_sentiment
            older_sentiment = np.mean(sentiment_scores[20:]) if len(sentiment_scores) > 20 else avg_sentiment
            trend = 'increasing' if recent_sentiment > older_sentiment else 'decreasing' if recent_sentiment < older_sentiment else 'stable'
            
            result = {
                'symbol': symbol,
                'score': round(final_score, 1),
                'confidence': round(confidence, 2),
                'mentions': mention_count,
                'average_sentiment': round(avg_sentiment, 3),
                'weighted_sentiment': round(weighted_sentiment, 3),
                'trend': trend,
                'subreddits_analyzed': len(set(m['subreddit'] for m in mentions)),
                'top_post': mentions[0]['title'] if mentions else None,
                'timestamp': datetime.now()
            }
            
            # Cache result
            self.cache[cache_key] = (time.time(), result)
            
            logger.info(f"Reddit sentiment for {symbol}: {final_score:.1f} (confidence: {confidence:.1%})")
            return result
            
        except Exception as e:
            logger.error(f"Error analyzing Reddit sentiment for {symbol}: {e}")
            return self._neutral_result(symbol)
    
    def _get_stock_mentions(self, symbol: str, limit: int) -> List[Dict]:
        """Get mentions of a stock across subreddits"""
        mentions = []
        
        for subreddit_name in self.subreddits:
            try:
                subreddit = self.reddit.subreddit(subreddit_name)
                
                # Search for symbol in hot posts
                for submission in subreddit.hot(limit=25):
                    if self._contains_ticker(submission.title + ' ' + submission.selftext, symbol):
                        mentions.append({
                            'title': submission.title,
                            'text': submission.title + ' ' + submission.selftext[:500],
                            'score': submission.score,
                            'num_comments': submission.num_comments,
                            'subreddit': subreddit_name,
                            'created': datetime.fromtimestamp(submission.created_utc)
                        })
                
                # Search in comments of top posts
                for submission in subreddit.hot(limit=10):
                    submission.comments.replace_more(limit=0)
                    for comment in submission.comments.list()[:20]:
                        if self._contains_ticker(comment.body, symbol):
                            mentions.append({
                                'title': f"Comment in: {submission.title}",
                                'text': comment.body[:500],
                                'score': comment.score,
                                'num_comments': 0,
                                'subreddit': subreddit_name,
                                'created': datetime.fromtimestamp(comment.created_utc)
                            })
                
                # Limit mentions per subreddit to avoid bias
                if len(mentions) >= limit:
                    break
                    
            except Exception as e:
                logger.debug(f"Error searching r/{subreddit_name}: {e}")
                continue
        
        # Sort by score (popularity)
        mentions.sort(key=lambda x: x['score'], reverse=True)
        
        return mentions[:limit]
    
    def _contains_ticker(self, text: str, symbol: str) -> bool:
        """Check if text contains the stock ticker"""
        # Look for $SYMBOL or just SYMBOL
        patterns = [
            f'${symbol}\\b',
            f'\\b{symbol}\\b',
            f'{symbol.lower()}\\b'  # Sometimes lowercase
        ]
        
        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                # Verify it's not a common word
                if symbol not in self.exclude_words:
                    return True
        
        return False
    
    def _analyze_text_sentiment(self, text: str) -> float:
        """
        Analyze sentiment of text using multiple methods
        Returns sentiment score from -1 to 1
        """
        scores = []
        
        # VADER sentiment
        if self.vader:
            vader_scores = self.vader.polarity_scores(text)
            scores.append(vader_scores['compound'])
        
        # TextBlob sentiment
        if TEXTBLOB_AVAILABLE:
            try:
                blob = TextBlob(text)
                scores.append(blob.sentiment.polarity)
            except:
                pass
        
        # Keyword-based sentiment
        keyword_score = self._keyword_sentiment(text)
        scores.append(keyword_score)
        
        # Average all available scores
        if scores:
            return np.mean(scores)
        
        return 0  # Neutral if no analysis available
    
    def _keyword_sentiment(self, text: str) -> float:
        """Calculate sentiment based on financial keywords"""
        text_lower = text.lower()
        
        bullish_count = sum(1 for word in self.bullish_keywords if word in text_lower)
        bearish_count = sum(1 for word in self.bearish_keywords if word in text_lower)
        
        total = bullish_count + bearish_count
        if total == 0:
            return 0
        
        # Return score from -1 to 1
        return (bullish_count - bearish_count) / total
    
    def _normalize_sentiment(self, sentiment: float) -> float:
        """Convert sentiment from -1 to 1 scale to 0-100"""
        # Apply sigmoid for smoother distribution
        # This prevents extreme values
        sigmoid_sentiment = 1 / (1 + np.exp(-sentiment * 3))
        return sigmoid_sentiment * 100
    
    def _calculate_confidence(self, mention_count: int, sentiment_scores: List[float]) -> float:
        """Calculate confidence based on mention count and sentiment agreement"""
        # Base confidence from mention count
        if mention_count < 5:
            base_confidence = 0.3
        elif mention_count < 20:
            base_confidence = 0.5
        elif mention_count < 50:
            base_confidence = 0.7
        else:
            base_confidence = 0.85
        
        # Adjust based on sentiment agreement (lower std = higher agreement)
        if len(sentiment_scores) > 1:
            std_dev = np.std(sentiment_scores)
            agreement_factor = 1 - min(std_dev, 0.5)  # Cap at 0.5
            confidence = base_confidence * (0.5 + 0.5 * agreement_factor)
        else:
            confidence = base_confidence * 0.7
        
        return min(confidence, 0.95)  # Cap at 95%
    
    def _neutral_result(self, symbol: str) -> Dict:
        """Return neutral sentiment result"""
        return {
            'symbol': symbol,
            'score': 50.0,
            'confidence': 0.0,
            'mentions': 0,
            'average_sentiment': 0,
            'weighted_sentiment': 0,
            'trend': 'unknown',
            'subreddits_analyzed': 0,
            'top_post': None,
            'timestamp': datetime.now()
        }
    
    def get_trending_stocks(self, limit: int = 20) -> List[Dict]:
        """Get currently trending stocks on Reddit"""
        if not self.reddit:
            return []
        
        ticker_mentions = defaultdict(int)
        ticker_sentiment = defaultdict(list)
        
        try:
            for subreddit_name in self.subreddits[:5]:  # Top 5 subreddits
                try:
                    subreddit = self.reddit.subreddit(subreddit_name)
                    
                    for submission in subreddit.hot(limit=50):
                        text = submission.title + ' ' + submission.selftext
                        
                        # Find all tickers
                        tickers = self.ticker_pattern.findall(text.upper())
                        
                        for ticker in tickers:
                            if ticker not in self.exclude_words and len(ticker) >= 2:
                                ticker_mentions[ticker] += submission.score
                                
                                # Get sentiment
                                sentiment = self._analyze_text_sentiment(text)
                                ticker_sentiment[ticker].append(sentiment)
                
                except Exception as e:
                    logger.debug(f"Error scanning r/{subreddit_name}: {e}")
                    continue
            
            # Sort by mention score
            trending = []
            for ticker, score in sorted(ticker_mentions.items(), key=lambda x: x[1], reverse=True)[:limit]:
                avg_sentiment = np.mean(ticker_sentiment[ticker]) if ticker_sentiment[ticker] else 0
                
                trending.append({
                    'symbol': ticker,
                    'mention_score': score,
                    'sentiment': self._normalize_sentiment(avg_sentiment),
                    'mention_count': len(ticker_sentiment[ticker])
                })
            
            logger.info(f"Found {len(trending)} trending stocks on Reddit")
            return trending
            
        except Exception as e:
            logger.error(f"Error getting trending stocks: {e}")
            return []
    
    def analyze_market_sentiment(self) -> Dict:
        """Get overall market sentiment from Reddit"""
        if not self.reddit:
            return {'score': 50, 'confidence': 0}
        
        try:
            sentiments = []
            
            for subreddit_name in self.subreddits[:3]:  # Top 3 subreddits
                try:
                    subreddit = self.reddit.subreddit(subreddit_name)
                    
                    for submission in subreddit.hot(limit=25):
                        text = submission.title + ' ' + submission.selftext[:500]
                        sentiment = self._analyze_text_sentiment(text)
                        
                        # Weight by score
                        weight = np.log1p(submission.score)
                        sentiments.append((sentiment, weight))
                
                except Exception as e:
                    logger.debug(f"Error reading r/{subreddit_name}: {e}")
                    continue
            
            if sentiments:
                # Weighted average
                total_weight = sum(w for _, w in sentiments)
                weighted_sentiment = sum(s * w for s, w in sentiments) / total_weight
                
                return {
                    'score': self._normalize_sentiment(weighted_sentiment),
                    'confidence': min(0.8, len(sentiments) / 100),
                    'posts_analyzed': len(sentiments)
                }
            
        except Exception as e:
            logger.error(f"Error analyzing market sentiment: {e}")
        
        return {'score': 50, 'confidence': 0}


# ==================== USAGE EXAMPLE ====================
if __name__ == "__main__":
    # Simple test without hardcoded stocks
    analyzer = RedditSentimentAnalyzer()
    
    print("=" * 60)
    print("REDDIT SENTIMENT ANALYSIS TEST")
    print("=" * 60)
    
    # Get trending stocks dynamically
    print("\nFetching trending stocks from Reddit...")
    trending = analyzer.get_trending_stocks(limit=5)
    
    if trending:
        for stock in trending[:3]:  # Test first 3 trending
            print(f"\n📊 Analyzing {stock['symbol']}...")
            result = analyzer.analyze_stock(stock['symbol'], limit=20)
            print(f"   Score: {result['score']:.1f}/100")
            print(f"   Confidence: {result['confidence']:.1%}")
    else:
        print("No trending stocks found")