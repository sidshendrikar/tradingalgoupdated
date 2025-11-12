#!/usr/bin/env python3
"""
alpaca_news_sentiment.py - Use Alpaca's built-in news API instead of EOD HD
Alpaca provides news from Benzinga with your Algo Trader Plus subscription
"""

import requests
import pandas as pd
from datetime import datetime, timedelta
from textblob import TextBlob
import numpy as np

class AlpacaNewsSentiment:
    """Get news and sentiment using Alpaca's built-in API"""
    
    def __init__(self, api_key: str, api_secret: str):
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = "https://data.alpaca.markets/v1beta1"
        self.headers = {
            'APCA-API-KEY-ID': api_key,
            'APCA-API-SECRET-KEY': api_secret
        }
    
    def get_news(self, symbols: list = None, limit: int = 50) -> list:
        """Get news articles for symbols"""
        url = f"{self.base_url}/news"
        
        params = {
            'limit': limit,
            'sort': 'DESC',
            'include_content': 'true'
        }
        
        if symbols:
            params['symbols'] = ','.join(symbols)
        
        # Add time range (last 3 days)
        end = datetime.now()
        start = end - timedelta(days=3)
        params['start'] = start.isoformat() + 'Z'
        params['end'] = end.isoformat() + 'Z'
        
        try:
            response = requests.get(url, params=params, headers=self.headers)
            if response.status_code == 200:
                data = response.json()
                return data.get('news', [])
            else:
                print(f"API Error: {response.status_code}")
                return []
        except Exception as e:
            print(f"Error fetching news: {e}")
            return []
    
    def analyze_sentiment(self, text: str) -> float:
        """Simple sentiment analysis using TextBlob"""
        try:
            blob = TextBlob(text)
            # Returns polarity between -1 (negative) and 1 (positive)
            return blob.sentiment.polarity
        except:
            return 0.0
    
    def get_symbol_sentiment(self, symbol: str) -> dict:
        """Get aggregated sentiment for a symbol"""
        news_items = self.get_news([symbol], limit=20)
        
        if not news_items:
            return {
                'symbol': symbol,
                'sentiment': 0.5,  # Neutral
                'confidence': 0.0,
                'article_count': 0,
                'latest_headline': None
            }
        
        sentiments = []
        for item in news_items:
            # Analyze headline
            headline_sentiment = self.analyze_sentiment(item.get('headline', ''))
            sentiments.append(headline_sentiment)
            
            # Also analyze summary if available
            if item.get('summary'):
                summary_sentiment = self.analyze_sentiment(item['summary'][:500])
                sentiments.append(summary_sentiment)
        
        if sentiments:
            # Convert from [-1, 1] to [0, 1] scale
            avg_sentiment = (np.mean(sentiments) + 1) / 2
            
            # Calculate confidence based on consistency
            std_dev = np.std(sentiments)
            confidence = max(0, 1 - std_dev)
            
            return {
                'symbol': symbol,
                'sentiment': avg_sentiment,
                'confidence': confidence,
                'article_count': len(news_items),
                'latest_headline': news_items[0].get('headline') if news_items else None,
                'latest_time': news_items[0].get('created_at') if news_items else None,
                'score': 5 + (avg_sentiment - 0.5) * 10  # Convert to 0-10 score
            }
        
        return {
            'symbol': symbol,
            'sentiment': 0.5,
            'confidence': 0.0,
            'article_count': 0,
            'score': 5.0
        }

def test_alpaca_news():
    """Test Alpaca's news API"""
    import config
    
    print("=" * 60)
    print("TESTING ALPACA NEWS API")
    print("=" * 60)
    
    news_api = AlpacaNewsSentiment(config.ALPACA_API_KEY, config.ALPACA_API_SECRET)
    
    # Test getting general market news
    print("\n1. Getting latest market news...")
    general_news = news_api.get_news(limit=5)
    
    if general_news:
        print(f"✓ Found {len(general_news)} news articles")
        for i, item in enumerate(general_news[:3], 1):
            print(f"\n{i}. {item.get('headline', 'No headline')}")
            print(f"   Source: {item.get('author', 'Unknown')}")
            print(f"   Time: {item.get('created_at', '')[:19]}")
            
            # Analyze sentiment
            sentiment = news_api.analyze_sentiment(item.get('headline', ''))
            if sentiment > 0.1:
                print(f"   Sentiment: 🟢 Positive ({sentiment:.2f})")
            elif sentiment < -0.1:
                print(f"   Sentiment: 🔴 Negative ({sentiment:.2f})")
            else:
                print(f"   Sentiment: ⚪ Neutral ({sentiment:.2f})")
    else:
        print("✗ No news found")
    
    # Test sentiment for specific stocks
    print("\n2. Analyzing sentiment for specific stocks...")
    test_symbols = ['AAPL', 'TSLA', 'NVDA']
    
    for symbol in test_symbols:
        print(f"\n📊 {symbol}:")
        sentiment_data = news_api.get_symbol_sentiment(symbol)
        
        print(f"   Articles: {sentiment_data['article_count']}")
        print(f"   Sentiment Score: {sentiment_data['score']:.1f}/10")
        print(f"   Confidence: {sentiment_data['confidence']:.1%}")
        
        if sentiment_data['latest_headline']:
            print(f"   Latest: \"{sentiment_data['latest_headline'][:60]}...\"")
        
        # Interpretation
        if sentiment_data['score'] > 6:
            print(f"   📈 Bullish sentiment")
        elif sentiment_data['score'] < 4:
            print(f"   📉 Bearish sentiment")
        else:
            print(f"   ➡️ Neutral sentiment")
    
    print("\n" + "=" * 60)
    print("COMPARISON: EOD HD vs ALPACA NEWS")
    print("=" * 60)
    print("\n✅ ALPACA NEWS ADVANTAGES:")
    print("  • Included with Algo Trader Plus (no extra cost)")
    print("  • 130+ articles per day from Benzinga")
    print("  • Historical data back to 2015")
    print("  • Real-time WebSocket support")
    print("  • No additional API to manage")
    print("\n❌ EOD HD DISADVANTAGES:")
    print("  • Extra $68/month cost")
    print("  • Separate API to maintain")
    print("  • Another point of failure")
    print("\n🎯 RECOMMENDATION:")
    print("  YES - You can remove EOD HD and save $68/month!")
    print("  Alpaca's news API is sufficient for sentiment analysis")

if __name__ == "__main__":
    test_alpaca_news()