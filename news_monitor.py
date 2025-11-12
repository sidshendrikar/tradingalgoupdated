#!/usr/bin/env python3
"""
news_monitor.py - REAL-TIME NEWS & MARKET RISK MONITOR
Monitors news sentiment and triggers emergency actions for market downturns
"""

import asyncio
import logging
import sqlite3
import json
from datetime import datetime, timedelta
from typing import Dict, List
import requests
import numpy as np

from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockSnapshotRequest

import config
from shared_communication import AnalyzerBridge, MessageType

# Setup logging
logger = logging.getLogger('NewsMonitor')
logger.setLevel(logging.INFO)
handler = logging.FileHandler(f'logs/news_monitor_{datetime.now():%Y%m%d}.log')
handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
logger.addHandler(handler)

console = logging.StreamHandler()
console.setFormatter(logging.Formatter('%(asctime)s | NEWS | %(message)s'))
logger.addHandler(console)

class NewsMonitor:
    """Real-time news and market risk monitor"""
    
    def __init__(self):
        """Initialize news monitor"""
        self.trading_client = TradingClient(
            config.ALPACA_API_KEY,
            config.ALPACA_API_SECRET,
            paper=True
        )
        
        self.data_client = StockHistoricalDataClient(
            config.ALPACA_API_KEY,
            config.ALPACA_API_SECRET
        )
        
        # Communication bridge
        self.bridge = AnalyzerBridge()
        
        # Risk levels
        self.risk_levels = {
            'NORMAL': 0,
            'ELEVATED': 1,
            'HIGH': 2,
            'CRITICAL': 3,
            'EMERGENCY': 4
        }
        
        self.current_risk_level = 'NORMAL'
        self.market_sentiment = 0.0  # -1 to 1 scale
        
        # Monitoring intervals (seconds)
        self.check_intervals = {
            'NORMAL': 300,      # 5 minutes
            'ELEVATED': 120,    # 2 minutes
            'HIGH': 60,         # 1 minute
            'CRITICAL': 30,     # 30 seconds
            'EMERGENCY': 10     # 10 seconds
        }
        
        # VIX thresholds
        self.vix_thresholds = {
            'low': 15,
            'normal': 20,
            'elevated': 25,
            'high': 30,
            'critical': 40
        }
        
        # Initialize database
        self.setup_database()
        
        logger.info("News Monitor initialized - Protecting against market downturns")
    
    def setup_database(self):
        """Setup news monitoring database"""
        conn = sqlite3.connect(config.DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS news_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP,
                risk_level TEXT,
                sentiment REAL,
                vix REAL,
                spy_change REAL,
                headline TEXT,
                action_taken TEXT,
                details TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS market_conditions (
                timestamp TIMESTAMP PRIMARY KEY,
                vix REAL,
                spy_price REAL,
                spy_change_1h REAL,
                spy_change_1d REAL,
                market_sentiment REAL,
                risk_level TEXT,
                breadth_positive INTEGER,
                breadth_negative INTEGER
            )
        ''')
        
        conn.commit()
        conn.close()
    
    async def get_market_indicators(self) -> Dict:
        """Get key market indicators"""
        indicators = {}
        
        try:
            # Get SPY (market proxy)
            spy_snapshot = self.data_client.get_stock_snapshot(
                StockSnapshotRequest(symbol_or_symbols='SPY')
            )
            
            if 'SPY' in spy_snapshot:
                spy = spy_snapshot['SPY']
                current_price = spy.latest_trade.price
                prev_close = spy.prev_daily_bar.close if spy.prev_daily_bar else current_price
                
                indicators['spy_price'] = current_price
                indicators['spy_change'] = (current_price - prev_close) / prev_close * 100
            
            # Get VIX (fear index)
            vix_snapshot = self.data_client.get_stock_snapshot(
                StockSnapshotRequest(symbol_or_symbols='UVXY')  # VIX proxy
            )
            
            if 'UVXY' in vix_snapshot:
                vix = vix_snapshot['UVXY']
                indicators['vix_proxy'] = vix.latest_trade.price
            
            # Get major indices
            indices = ['QQQ', 'DIA', 'IWM']
            changes = []
            
            for index in indices:
                try:
                    snapshot = self.data_client.get_stock_snapshot(
                        StockSnapshotRequest(symbol_or_symbols=index)
                    )
                    if index in snapshot:
                        current = snapshot[index].latest_trade.price
                        prev = snapshot[index].prev_daily_bar.close
                        change = (current - prev) / prev * 100
                        changes.append(change)
                except:
                    pass
            
            if changes:
                indicators['avg_index_change'] = np.mean(changes)
                indicators['index_divergence'] = np.std(changes)
            
        except Exception as e:
            logger.error(f"Error getting market indicators: {e}")
        
        return indicators
    
    async def check_news_sentiment(self) -> float:
        """Check news sentiment from various sources"""
        sentiment_scores = []
        
        try:
            # EOD Historical News
                params = {
                    's': 'SPY',
                    'limit': 20,
                    'offset': 0
                }
                
                response = requests.get(url, params=params, timeout=5)
                if response.status_code == 200:
                    news = response.json()
                    
                    # Analyze headlines for negative keywords
                    negative_keywords = [
                        'crash', 'plunge', 'collapse', 'crisis', 'recession',
                        'bear', 'selloff', 'tumble', 'fear', 'panic', 'war',
                        'default', 'bankruptcy', 'emergency', 'disaster'
                    ]
                    
                    positive_keywords = [
                        'rally', 'surge', 'gain', 'bull', 'recovery', 'growth',
                        'breakout', 'record', 'optimism', 'strong'
                    ]
                    
                    for article in news[:10]:
                        title = article.get('title', '').lower()
                        
                        neg_count = sum(1 for word in negative_keywords if word in title)
                        pos_count = sum(1 for word in positive_keywords if word in title)
                        
                        if neg_count > 0 or pos_count > 0:
                            score = (pos_count - neg_count) / (pos_count + neg_count)
                            sentiment_scores.append(score)
                            
                            # Log critical news
                            if neg_count >= 2:
                                logger.warning(f"Negative news: {article.get('title')}")
            
            # Calculate overall sentiment
            if sentiment_scores:
                return np.mean(sentiment_scores)
            
        except Exception as e:
            logger.error(f"News sentiment error: {e}")
        
        return 0.0  # Neutral if no data
    
    async def analyze_market_breadth(self) -> Dict:
        """Analyze market breadth (advances vs declines)"""
        try:
            # Sample major stocks
            symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'NVDA', 
                      'JPM', 'V', 'JNJ', 'WMT', 'PG', 'UNH', 'HD', 'DIS']
            
            advances = 0
            declines = 0
            
            snapshots = self.data_client.get_stock_snapshot(
                StockSnapshotRequest(symbol_or_symbols=symbols)
            )
            
            for symbol in symbols:
                if symbol in snapshots:
                    current = snapshots[symbol].latest_trade.price
                    prev = snapshots[symbol].prev_daily_bar.close
                    
                    if current > prev:
                        advances += 1
                    else:
                        declines += 1
            
            return {
                'advances': advances,
                'declines': declines,
                'ratio': advances / (advances + declines) if (advances + declines) > 0 else 0.5
            }
            
        except Exception as e:
            logger.error(f"Breadth analysis error: {e}")
            return {'advances': 0, 'declines': 0, 'ratio': 0.5}
    
    def calculate_risk_level(self, indicators: Dict, sentiment: float, breadth: Dict) -> str:
        """Calculate overall market risk level"""
        risk_score = 0
        
        # SPY change
        spy_change = indicators.get('spy_change', 0)
        if spy_change < -3:
            risk_score += 3
        elif spy_change < -2:
            risk_score += 2
        elif spy_change < -1:
            risk_score += 1
        
        # VIX level (using proxy)
        vix = indicators.get('vix_proxy', 0)
        if vix > 30:
            risk_score += 3
        elif vix > 25:
            risk_score += 2
        elif vix > 20:
            risk_score += 1
        
        # News sentiment
        if sentiment < -0.5:
            risk_score += 3
        elif sentiment < -0.25:
            risk_score += 2
        elif sentiment < 0:
            risk_score += 1
        
        # Market breadth
        if breadth['ratio'] < 0.2:
            risk_score += 2
        elif breadth['ratio'] < 0.4:
            risk_score += 1
        
        # Determine risk level
        if risk_score >= 8:
            return 'EMERGENCY'
        elif risk_score >= 6:
            return 'CRITICAL'
        elif risk_score >= 4:
            return 'HIGH'
        elif risk_score >= 2:
            return 'ELEVATED'
        else:
            return 'NORMAL'
    
    async def take_protective_action(self, risk_level: str):
        """Take protective action based on risk level"""
        actions_taken = []
        
        if risk_level == 'EMERGENCY':
            # EMERGENCY: Close all positions immediately
            logger.critical("🚨 EMERGENCY: Closing all positions!")
            
            # Send emergency stop to all components
            self.bridge.send_message(
                MessageType.EMERGENCY_STOP,
                {'action': 'CLOSE_ALL', 'reason': 'Market crash detected'},
                receiver='executor',
                priority=10
            )
            
            actions_taken.append('CLOSE_ALL_POSITIONS')
            
        elif risk_level == 'CRITICAL':
            # CRITICAL: Stop new trades, tighten stops
            logger.error("⚠️ CRITICAL: Stopping new trades, tightening stops")
            
            self.bridge.send_message(
                MessageType.RISK_ALERT,
                {'action': 'STOP_NEW_TRADES', 'tighten_stops': True},
                receiver='executor',
                priority=9
            )
            
            actions_taken.append('STOP_NEW_TRADES')
            
        elif risk_level == 'HIGH':
            # HIGH: Reduce position sizes
            logger.warning("⚠️ HIGH RISK: Reducing position sizes")
            
            self.bridge.send_message(
                MessageType.RISK_ALERT,
                {'action': 'REDUCE_POSITIONS', 'reduction': 0.5},
                receiver='executor',
                priority=8
            )
            
            actions_taken.append('REDUCE_POSITIONS')
            
        elif risk_level == 'ELEVATED':
            # ELEVATED: Increase monitoring
            logger.info("📊 ELEVATED: Increased monitoring")
            actions_taken.append('INCREASED_MONITORING')
        
        return actions_taken
    
    async def run(self):
        """Main monitoring loop"""
        logger.info("Starting News & Risk Monitor...")
        
        while True:
            try:
                # Get market indicators
                indicators = await self.get_market_indicators()
                
                # Check news sentiment
                sentiment = await self.check_news_sentiment()
                self.market_sentiment = sentiment
                
                # Analyze market breadth
                breadth = await self.analyze_market_breadth()
                
                # Calculate risk level
                new_risk_level = self.calculate_risk_level(indicators, sentiment, breadth)
                
                # Log if risk level changed
                if new_risk_level != self.current_risk_level:
                    logger.warning(f"Risk level changed: {self.current_risk_level} → {new_risk_level}")
                    
                    # Take protective action
                    actions = await self.take_protective_action(new_risk_level)
                    
                    # Save to database
                    conn = sqlite3.connect(config.DATABASE_PATH)
                    cursor = conn.cursor()
                    
                    cursor.execute('''
                        INSERT INTO news_alerts
                        (timestamp, risk_level, sentiment, vix, spy_change, action_taken)
                        VALUES (?, ?, ?, ?, ?, ?)
                    ''', (
                        datetime.now(),
                        new_risk_level,
                        sentiment,
                        indicators.get('vix_proxy', 0),
                        indicators.get('spy_change', 0),
                        json.dumps(actions)
                    ))
                    
                    conn.commit()
                    conn.close()
                
                self.current_risk_level = new_risk_level
                
                # Log status
                logger.info(f"Risk: {new_risk_level} | "
                          f"SPY: {indicators.get('spy_change', 0):.2f}% | "
                          f"Sentiment: {sentiment:.2f} | "
                          f"Breadth: {breadth['advances']}/{breadth['declines']}")
                
                # Wait based on risk level
                wait_time = self.check_intervals[new_risk_level]
                await asyncio.sleep(wait_time)
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"Monitor error: {e}")
                await asyncio.sleep(60)

async def main():
    """Main entry point"""
    monitor = NewsMonitor()
    await monitor.run()

if __name__ == "__main__":
    asyncio.run(main())