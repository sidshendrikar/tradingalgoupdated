#!/usr/bin/env python3
"""
config.py - AGGRESSIVE SWING TRADING CONFIGURATION FOR $2000
Super aggressive settings optimized for small capital with fractional shares
Continuous monitoring with PDT tracking (but allows violations for emergencies)
"""

import os
from datetime import datetime
from typing import Dict, List

# ==================== API CREDENTIALS ====================
# Trading Platform
ALPACA_API_KEY = os.getenv('ALPACA_API_KEY', 'AKW5W58AWKBBV76WY68T')
ALPACA_API_SECRET = os.getenv('ALPACA_API_SECRET', 'wDYOXrBkNXlfwec1lARifMIcdB0kgoaEQ4vmckVZ')
ALPACA_BASE_URL = 'https://api.alpaca.markets'  # Change to live when ready

# Data Providers
FRED_API_KEY = os.getenv('FRED_API_KEY', 'b8f65b22688e8c7e857cddeabd7f95fc')
SEC_USER_AGENT = os.getenv('SEC_USER_AGENT', 'Personal Use sidshendrikar@yahoo.com')

# Yahoo for alerts
YAHOO_APP_PASSWORD = os.getenv('YAHOO_APP_PASSWORD', 'myrceqofrvriqhdt')
EMAIL_ALERTS_TO = 'sidshendrikar@yahoo.com'

# ==================== AGGRESSIVE SMALL ACCOUNT SETTINGS ====================
# Account Configuration
INITIAL_CAPITAL = 1000
USE_FRACTIONAL_SHARES = True  # CRITICAL: Enable partial shares
MIN_SHARE_SIZE = 0.001  # Alpaca supports 0.001 minimum

# PDT Management (Track but allow emergency violations)
PDT_PROTECTION_MODE = 'flexible'  # 'strict', 'flexible', or 'disabled'
MAX_DAY_TRADES_PER_WEEK = 3  # Standard PDT limit
PDT_EMERGENCY_OVERRIDE = True  # Allow PDT violation for major events
PDT_VIOLATION_THRESHOLD = 8.0  # Min score to justify PDT violation
TRACK_PDT_VIOLATIONS = True  # Log all PDT violations

MIN_VOLUME = 5000000
MIN_STOCK_PRICE = 1
MAX_STOCK_PRICE = 10000

# ==================== ULTRA-AGGRESSIVE POSITION SIZING ====================
# Position Management for $2000

MIN_HOLDING_PERIOD_HOURS = 24  # Minimum 24 hours (avoid PDT)
TARGET_HOLDING_DAYS = 3  # Target 3-day swings
MAX_HOLDING_DAYS = 7  # Exit by 7 days
FORCE_OVERNIGHT_HOLD = True  # Always hold overnight

MAX_POSITIONS = 10  # Maximum 2 positions (concentrate risk)
MIN_POSITIONS = 1  # Always have at least 1 position
IDEAL_POSITIONS = 2  # Target 2 positions

# Aggressive allocation with fractional shares
MIN_POSITION_SIZE = 0.30  # 30% minimum ($300)
MAX_POSITION_SIZE = 0.45  # 45% maximum ($450)
DEFAULT_POSITION_SIZE = 0.40  # 40% default ($400)
CASH_RESERVE = 0.10  # Keep 10% cash ($100)

# Dynamic sizing based on score
DYNAMIC_POSITION_SIZING = {
    9.0: 0.45,  # Score 9.0+: 45% ($450)
    8.5: 0.40,  # Score 8.5+: 40% ($400)
    8.0: 0.35,  # Score 8.0+: 35% ($350)
    7.5: 0.30,  # Score 7.5+: 30% ($300)
    7.0: 0.00,  # Below 7.0: Skip (be selective)
}

# ==================== ANALYSIS-FIRST CONFIGURATION ====================
# Research Settings
MIN_RESEARCH_SCORE = 7.0  # Higher minimum for swing trades
MIN_CONFIDENCE = 0.65  # Require 65% confidence
ANALYSIS_DEPTH = 'comprehensive'  # Deep analysis mode

# Sentiment Requirements - STRICT
MIN_SENTIMENT_SCORE = 5.5  # Must be bullish (>5.0)
REQUIRE_REDDIT_MENTIONS = True  # Must have Reddit activity
MIN_REDDIT_MENTIONS = 3  # At least 3 mentions
REJECT_NEUTRAL_SENTIMENT = True  # Reject 5.0 sentiment scores

# Score Weights (Analysis-Heavy)
SCORE_WEIGHTS = {
    'technical': 0.20,
    'ml': 0.15,
    'lstm': 0.15,
    'sentiment': 0.15,  # Increased weight
    'reddit': 0.15,  # Increased weight
    'fundamental': 0.10,
    'momentum': 0.10
}

# ==================== SCANNING CONFIGURATION ====================
# Market Universe
MIN_VOLUME = 2000000  # Higher volume requirement
MIN_PRICE = 5.0  # Avoid penny stocks
MAX_PRICE = 500  # Avoid expensive stocks
MIN_MARKET_CAP = 500000000  # $500M minimum

# Scanning Schedule (Less Frequent)
OVERNIGHT_SCAN_HOUR = 20  # 8 PM deep analysis
MORNING_SCAN_HOUR = 8  # 8 AM pre-market check
INTRADAY_SCAN_INTERVAL = 3600  # Scan every hour (not every 5 min)
MONITOR_INTERVAL_SECONDS = 300  # Monitor positions every 5 min

# Scan Configurations
SCAN_CONFIGS = {
    'overnight': {
        'max_stocks': 5000,  # Scan more stocks
        'analyze_top': 200,  # Deep analyze top 200
        'select_top': 40,  # Select best 40
        'min_score': 7.0
    },
    'intraday': {
        'max_stocks': 100,  # Quick scan of watchlist
        'select_top': 20,
        'min_score': 7.5
    }
}

# ==================== RISK MANAGEMENT ====================
# Stop Losses (Wider for swings)
DEFAULT_STOP_LOSS = 0.05  # 5% stop loss
TRAILING_STOP_PERCENT = 0.07  # 7% trailing
MAX_LOSS_PER_TRADE = 50  # Max $50 loss per trade

# Profit Targets
DEFAULT_TAKE_PROFIT = 0.15  # 15% profit target
MIN_PROFIT_TARGET = 0.08  # 8% minimum
STRETCH_TARGET = 0.20  # 20% stretch goal

# Daily/Weekly Limits
MAX_DAILY_LOSS = 100  # Stop at $100 daily loss
MAX_WEEKLY_LOSS = 200  # Stop at $200 weekly loss
MAX_DAILY_TRADES = 1  # Only 1 new position per day
MAX_WEEKLY_TRADES = 3  # Max 3 per week

# ==================== ML/LSTM CONFIGURATION ====================
# ML Settings
ML_CONFIDENCE_THRESHOLD = 0.70
LSTM_MIN_CONFIDENCE = 0.65
RETRAIN_MODELS = False  # Don't retrain during trading
USE_PRETRAINED_MODELS = True  # Use existing models

# Feature Settings
LSTM_SEQUENCE_LENGTH = 60
LSTM_PREDICTION_HORIZON = 3  # Predict 3 days ahead
ML_FEATURES = {
    'price_momentum': 0.20,
    'volume_pattern': 0.20,
    'technical_indicators': 0.20,
    'sentiment_score': 0.20,
    'market_regime': 0.20
}

# ==================== EXECUTION SETTINGS ====================
# Order Types
USE_LIMIT_ORDERS = True
LIMIT_ORDER_OFFSET = 0.001  # 0.1% offset
ORDER_TIME_IN_FORCE = 'GTC'  # Good till cancelled

# Execution Timing
AVOID_FIRST_MINUTES = 30  # Avoid first 30 min
AVOID_LAST_MINUTES = 30  # Avoid last 30 min
PREFERRED_ENTRY_TIMES = ['10:00', '14:00']  # Best entry times

# ==================== MONITORING SETTINGS ====================
# Performance Tracking
TRACK_METRICS = [
    'win_rate', 'avg_holding_time', 'sharpe_ratio',
    'total_pnl', 'pdt_violations', 'sentiment_accuracy'
]

# Alert Settings
ENABLE_EMAIL_ALERTS = True
SEND_TRADE_CONFIRMATIONS = True
SEND_PDT_WARNINGS = True
ALERT_ON_STOP_LOSS = True

# ==================== DATABASE SETTINGS ====================
DATABASE_PATH = 'unified_trading.db'
BACKUP_DATABASE = True
CLEANUP_OLD_DATA = True
DATA_RETENTION_DAYS = 30

# ==================== SENTIMENT FILTER FUNCTIONS ====================
def filter_by_sentiment(stocks: List[Dict]) -> List[Dict]:
    """Filter stocks based on sentiment requirements"""
    filtered = []
    for stock in stocks:
        # Check sentiment score
        sentiment = stock.get('sentiment_score', 5.0)
        reddit_mentions = stock.get('reddit_mentions', 0)
        reddit_score = stock.get('reddit_sentiment', 5.0)
        
        # Skip neutral sentiment (5.0)
        if sentiment == 5.0 and reddit_score == 5.0:
            continue
            
        # Require Reddit activity
        if REQUIRE_REDDIT_MENTIONS and reddit_mentions < MIN_REDDIT_MENTIONS:
            continue
            
        # Must be bullish
        if sentiment < MIN_SENTIMENT_SCORE:
            continue
            
        filtered.append(stock)
    
    return filtered

def calculate_position_size(score: float, account_value: float = INITIAL_CAPITAL) -> float:
    """Calculate position size based on score"""
    for min_score, size_pct in sorted(DYNAMIC_POSITION_SIZING.items(), reverse=True):
        if score >= min_score:
            return min(size_pct * account_value, MAX_POSITION_SIZE * account_value)
    return 0

def should_enter_position(analysis: Dict) -> bool:
    """Determine if we should enter a position"""
    # Check minimum score
    if analysis['score'] < MIN_RESEARCH_SCORE:
        return False
    
    # Check sentiment
    if analysis.get('sentiment_score', 5.0) <= 5.0:
        return False
    
    # Check Reddit activity
    if REQUIRE_REDDIT_MENTIONS:
        if analysis.get('reddit_mentions', 0) < MIN_REDDIT_MENTIONS:
            return False
    
    # Check confidence
    if analysis.get('confidence', 0) < MIN_CONFIDENCE:
        return False
    
    return True

# ==================== LOGGING ====================
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s | %(name)s | %(levelname)s | %(message)s'
LOG_TO_FILE = True

print(f"Configuration loaded: {datetime.now()}")
print(f"Mode: SWING TRADING")
print(f"Capital: ${INITIAL_CAPITAL}")
print(f"Max Positions: {MAX_POSITIONS}")
print(f"Min Holding: {MIN_HOLDING_PERIOD_HOURS} hours")
print(f"Sentiment Filter: ACTIVE")