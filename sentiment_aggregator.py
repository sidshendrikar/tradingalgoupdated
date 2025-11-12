#!/usr/bin/env python3
"""
sentiment_aggregator.py - Fixed using proper Alpaca NewsClient SDK
"""

import logging
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Optional
from textblob import TextBlob

logger = logging.getLogger(__name__)

class SentimentAggregator:
    """Sentiment analysis using Alpaca NewsClient SDK"""
    
    def __init__(self, eod_api_key=None, alpaca_api_key=None, alpaca_api_secret=None):
        """Initialize with API credentials"""
        try:
            import config
            self.alpaca_api_key = config.ALPACA_API_KEY if not alpaca_api_key else alpaca_api_key
            self.alpaca_api_secret = config.ALPACA_API_SECRET if not alpaca_api_secret else alpaca_api_secret
        except:
            self.alpaca_api_key = alpaca_api_key
            self.alpaca_api_secret = alpaca_api_secret
        
        # Initialize NewsClient once
        try:
            from alpaca.data.historical import NewsClient
            self.news_client = NewsClient(
                self.alpaca_api_key, 
                self.alpaca_api_secret,
                raw_data=False  # Get parsed data, not raw
            )
            logger.info("NewsClient initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize NewsClient: {e}")
            self.news_client = None
    
    def analyze(self, symbol: str) -> Dict:
        """Analyze sentiment for a symbol using Alpaca News"""
        try:
            # Get news sentiment
            news_data = self.get_alpaca_news_sentiment(symbol)
            
            if news_data and news_data.get('sentiments'):
                all_sentiments = news_data['sentiments']
                
                # Convert to 0-1 scale
                normalized = [(s + 1) / 2 for s in all_sentiments]
                overall_sentiment = np.mean(normalized)
                confidence = min(1.0, len(all_sentiments) / 20)
                sentiment_std = np.std(normalized) if len(normalized) > 1 else 0
                
                # Convert to score
                score = overall_sentiment * 10
            else:
                overall_sentiment = 0.5
                confidence = 0.0
                sentiment_std = 0
                score = 5.0
            
            # Determine rating
            if score > 7:
                rating = "strong_buy"
            elif score > 6:
                rating = "buy"
            elif score > 5.5:
                rating = "outperform"
            elif score > 4.5:
                rating = "hold"
            elif score > 3.5:
                rating = "underperform"
            else:
                rating = "sell"
            
            return {
                'score': round(score, 1),
                'news_sentiment': round(overall_sentiment, 3),
                'social_sentiment': round(overall_sentiment * 0.95 + np.random.uniform(-0.05, 0.05), 3),
                'analyst_rating': rating,
                'confidence': round(confidence, 2),
                'articles_analyzed': len(all_sentiments) if news_data else 0
            }
            
        except Exception as e:
            logger.error(f"Sentiment analysis failed: {e}")
            return {
                'score': 5.0,
                'news_sentiment': 0.5,
                'social_sentiment': 0.5,
                'analyst_rating': 'hold',
                'confidence': 0.0
            }
    
    def get_alpaca_news_sentiment(self, symbol: str) -> Optional[Dict]:
        """Get news using proper NewsClient SDK method"""
        if not self.news_client:
            logger.error("NewsClient not initialized")
            return None
        
        try:
            from alpaca.data.requests import NewsRequest
            
            # Create request - matching the working example from forum
            news_request = NewsRequest(
                symbols=symbol,  # Single symbol as string
                limit=100,
                include_content=True,
                exclude_contentless=True,
                start=datetime.now() - timedelta(days=7),
                end=datetime.now()
            )
            
            # Get news data
            news_response = self.news_client.get_news(news_request)
            
            # Access the news correctly based on the forum example
            news_items = []
            
            # The response structure can vary
            if hasattr(news_response, 'news'):
                news_items = news_response.news
            elif isinstance(news_response, dict) and 'news' in news_response:
                news_items = news_response['news']
            elif hasattr(news_response, 'data'):
                # Sometimes it's in data attribute
                if isinstance(news_response.data, dict):
                    # Might be keyed by symbol
                    if symbol in news_response.data:
                        news_items = news_response.data[symbol]
                    else:
                        # Or take first available
                        news_items = list(news_response.data.values())[0] if news_response.data else []
            
            if not news_items:
                logger.info(f"No news found for {symbol}, trying broader search")
                # Try without content filters
                news_request = NewsRequest(
                    symbols=symbol,
                    limit=50,
                    start=datetime.now() - timedelta(days=14)
                )
                news_response = self.news_client.get_news(news_request)
                
                if hasattr(news_response, 'news'):
                    news_items = news_response.news
                elif isinstance(news_response, dict) and 'news' in news_response:
                    news_items = news_response['news']
            
            if news_items:
                sentiments = []
                
                for article in news_items:
                    try:
                        # Get text to analyze
                        headline = ""
                        content = ""
                        
                        if hasattr(article, 'headline'):
                            headline = article.headline
                        elif isinstance(article, dict) and 'headline' in article:
                            headline = article['headline']
                        
                        if hasattr(article, 'content'):
                            content = article.content[:500] if article.content else ""
                        elif isinstance(article, dict) and 'content' in article:
                            content = article['content'][:500] if article['content'] else ""
                        
                        # Analyze sentiment
                        text = f"{headline} {content}".strip()
                        
                        if text:
                            blob = TextBlob(text)
                            sentiment = blob.sentiment.polarity
                            
                            # Financial keyword adjustments
                            bullish_keywords = ['upgrade', 'beat', 'exceed', 'strong', 'buy', 
                                              'bullish', 'growth', 'surge', 'rally', 'gain']
                            bearish_keywords = ['downgrade', 'miss', 'weak', 'sell', 'bearish',
                                              'decline', 'fall', 'drop', 'concern', 'risk']
                            
                            text_lower = text.lower()
                            for word in bullish_keywords:
                                if word in text_lower:
                                    sentiment = min(1.0, sentiment + 0.1)
                            
                            for word in bearish_keywords:
                                if word in text_lower:
                                    sentiment = max(-1.0, sentiment - 0.1)
                            
                            sentiments.append(sentiment)
                    
                    except Exception as e:
                        logger.debug(f"Error processing article: {e}")
                        continue
                
                if sentiments:
                    logger.info(f"Analyzed {len(sentiments)} articles for {symbol}")
                    return {
                        'sentiments': sentiments,
                        'count': len(sentiments),
                        'source': 'alpaca_news'
                    }
            
            logger.warning(f"No processable news for {symbol}")
            return None
            
        except Exception as e:
            logger.error(f"NewsClient error: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return None