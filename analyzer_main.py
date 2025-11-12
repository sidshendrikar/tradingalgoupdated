#!/usr/bin/env python3
"""
analyzer_main.py - Enhanced Research System
COMPLETE VERSION: Scores ALL stocks first, then selects top performers statistically
Includes all analysis methods, monitoring, and market condition tracking
"""

# Core imports
import asyncio
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import logging
import json
import sqlite3
import time
import random
import aiohttp
import pytz
import warnings
from concurrent.futures import ThreadPoolExecutor
from scipy import stats
warnings.filterwarnings('ignore')

from reddit_sentiment import RedditSentimentAnalyzer
from advanced_lstm import AdvancedLSTMPredictor
from fred_analyzer import FREDAnalyzer
from sec_analyzer import SECAnalyzer
from sentiment_aggregator import SentimentAggregator
from alpaca.data.live import StockDataStream


# Alpaca imports
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import (
    StockSnapshotRequest,
    StockBarsRequest,
    StockLatestTradeRequest,
    StockTradesRequest,
    StockQuotesRequest,
    StockLatestQuoteRequest
)
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest
from alpaca.trading.enums import AssetClass, AssetStatus
from alpaca.data.requests import NewsRequest

# Local imports
import config
from market_universe import MarketUniverse
from ml_ensemble import MLEnsemblePredictor

# Optional component imports
try:
    from advanced_analytics import AdvancedAnalytics
except ImportError:
    AdvancedAnalytics = None

try:
    from sentiment_aggregator import SentimentAggregator as SentimentAnalyzer
except ImportError:
    SentimentAnalyzer = None

try:
    from sec_edgar_client import SECEdgarClient as SECAnalyzer
except ImportError:
    SECAnalyzer = None

try:
    from fred_client import FREDClient as FederalReserveAnalyzer
except ImportError:
    FederalReserveAnalyzer = None

try:
    from advanced_technical import AdvancedTechnicalAnalyzer as TechnicalAnalyzer
except ImportError:
    TechnicalAnalyzer = None

try:
    from quantitative_analysis import QuantitativeAnalyzer
except ImportError:
    QuantitativeAnalyzer = None

try:
    from lstm_predictor import LSTMPredictor
except ImportError:
    LSTMPredictor = None

try:
    from alternative_data import AlternativeDataCollector as AlternativeDataAnalyzer
except ImportError:
    AlternativeDataAnalyzer = None

try:
    from shared_communication import AnalyzerBridge, MessageType
except ImportError:
    AnalyzerBridge = None
    MessageType = None

try:
    from sentiment_analyzer import SentimentAnalyzer
    SENTIMENT_AVAILABLE = True
except ImportError:
    SENTIMENT_AVAILABLE = False
    print("Sentiment analyzer not available")

try:
    from sec_analyzer import SECAnalyzer
    SEC_AVAILABLE = True
except ImportError:
    SEC_AVAILABLE = False
    print("SEC analyzer not available")

try:
    from fred_analyzer import FREDAnalyzer
    FRED_AVAILABLE = True
except ImportError:
    FRED_AVAILABLE = False
    print("FRED analyzer not available")

    


# Tape Reader is part of AdvancedAnalytics
TapeReader = AdvancedAnalytics

# Constants
MAX_RETRIES = 3
BACKOFF_FACTOR = 2
REQUEST_DELAY = 0.2
BATCH_SIZE = 25

# Setup logging
def setup_logging():
    """Setup logging configuration"""
    logger = logging.getLogger('RESEARCH')
    logger.setLevel(logging.DEBUG)
    
    # Console handler - INFO and above
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console_format = logging.Formatter('%(asctime)s | %(name)s | %(message)s', datefmt='%H:%M:%S')
    console.setFormatter(console_format)
    
    # File handler - Everything
    file_handler = logging.FileHandler(f'logs/research_{datetime.now().strftime("%Y%m%d")}.log')
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter('%(asctime)s | %(levelname)s | %(funcName)s | %(message)s')
    file_handler.setFormatter(file_format)
    
    logger.addHandler(console)
    logger.addHandler(file_handler)
    
    return logger

logger = setup_logging()

# ==================== DATA CLASSES ====================
@dataclass
class StockAnalysis:
    """Complete stock analysis result"""
    symbol: str
    score: float
    confidence: float
    entry_price: float
    stop_loss: float
    take_profit: float
    position_size: float
    reasons: List[str]
    technical_score: float = 5.0
    ml_score: float = 5.0
    sentiment_score: float = 5.0
    lstm_score: float = 5.0
    quant_score: float = 5.0
    alt_score: float = 5.0
    volume_profile: str = ""
    market_cap: float = 0
    sector: str = ""
    timestamp: datetime = None
    
    def to_dict(self):
        """Convert to dictionary"""
        return asdict(self)

@dataclass
class MarketConditions:
    """Market conditions data"""
    vix: float
    spy_trend: str
    market_breadth: float
    market_sentiment: float
    fear_greed_index: float
    sector_rotation: Dict
    risk_level: str
    timestamp: datetime

# ==================== RATE LIMITER CLASS ====================
class RateLimiter:
    """Rate limiter to prevent API throttling"""
    
    def __init__(self, requests_per_minute: int = 180):
        self.requests_per_minute = requests_per_minute
        self.min_interval = 60.0 / requests_per_minute
        self.last_request_time = 0
        self.request_times = []
        
    async def acquire(self):
        """Wait if necessary to respect rate limit"""
        current_time = time.time()
        
        # Clean old request times (older than 1 minute)
        self.request_times = [t for t in self.request_times if current_time - t < 60]
        
        # If we've made too many requests in the last minute, wait
        if len(self.request_times) >= self.requests_per_minute:
            sleep_time = 60 - (current_time - self.request_times[0]) + 1
            if sleep_time > 0:
                logger.debug(f"Rate limit reached, sleeping {sleep_time:.2f}s")
                await asyncio.sleep(sleep_time)
                return await self.acquire()  # Recursive call after sleep
        
        # Ensure minimum interval between requests
        elapsed = current_time - self.last_request_time
        if elapsed < self.min_interval:
            await asyncio.sleep(self.min_interval - elapsed)
        
        self.last_request_time = time.time()
        self.request_times.append(self.last_request_time)

# ==================== MARKET DATA PROVIDER ====================
class MarketDataProvider:
    """Provides market data with caching and rate limiting"""
    
    def __init__(self, data_client):
        self.data_client = data_client
        self.cache = {}
        self.cache_ttl = 300  # 5 minutes
    
    async def get_stock_data_async(self, symbol: str, days: int = 30) -> Optional[pd.DataFrame]:
        """Get historical stock data asynchronously"""
        return await asyncio.get_event_loop().run_in_executor(
            None, self.get_stock_data, symbol, days
        )
    

    def get_stock_data(self, symbol: str) -> Optional[pd.DataFrame]:
        """Fixed method to properly get historical data"""
        try:
            request = StockBarsRequest(
                symbol_or_symbols=[symbol],  # Pass as list
                timeframe=TimeFrame.Day,
                start=datetime.now() - timedelta(days=100),
                feed=DataFeed.IEX  # Try IEX first, then SIP
            )
            
            bars_response = self.data_client.get_stock_bars(request)
            
            # Access the data correctly
            bars_data = bars_response.data if hasattr(bars_response, 'data') else bars_response
            
            if symbol in bars_data and bars_data[symbol]:
                bars = bars_data[symbol]
                df = pd.DataFrame([{
                    'timestamp': bar.timestamp,
                    'open': bar.open,
                    'high': bar.high,
                    'low': bar.low,
                    'close': bar.close,
                    'volume': bar.volume
                } for bar in bars])
                return df
                
        except Exception as e:
            # Try with IEX feed if SIP fails
            try:
                request = StockBarsRequest(
                    symbol_or_symbols=[symbol],
                    timeframe=TimeFrame.Day,
                    start=datetime.now() - timedelta(days=100),
                    feed=DataFeed.IEX  # Free feed
                )
                bars_response = self.data_client.get_stock_bars(request)
                # ... same processing
            except:
                pass
        
        return None
    

# ==================== MAIN RESEARCH SYSTEM ====================
class EnhancedResearchSystem:
    """Enhanced autonomous research system with comprehensive analysis"""
    
    def __init__(self):
        logger.info("=" * 80)
        logger.info("ENHANCED RESEARCH SYSTEM INITIALIZING")
        logger.info("Full functionality with dynamic market scanning")
        logger.info("=" * 80)
        
        # Database path
        self.db_path = config.DATABASE_PATH
        logger.info(f"Database path: {self.db_path}")
        
        # Initialize API clients
        logger.info("Initializing API clients...")
        self.trading_client = TradingClient(
            config.ALPACA_API_KEY,
            config.ALPACA_API_SECRET,
            paper=False
        )
        
        self.data_client = StockHistoricalDataClient(
            config.ALPACA_API_KEY,
            config.ALPACA_API_SECRET
        )
        logger.info("API clients initialized")
        
        # Initialize all components
        self.initialize_all_components()
        
        # Setup database
        self.setup_database()
        self.update_database_schema()

        self.cache = {}
        
        # Initialize rate limiting
        self.rate_limiter = RateLimiter(requests_per_minute=150)
        self.semaphore = asyncio.Semaphore(5)  # 5 concurrent requests max
        
        # Configuration
        self.batch_size = BATCH_SIZE
        self.api_delay = REQUEST_DELAY
        self.min_volume = config.MIN_VOLUME
        self.min_price = config.MIN_STOCK_PRICE
        self.max_price = config.MAX_STOCK_PRICE

        # Initialize new analyzers (add after existing component initialization)

        # Reddit Sentiment
        try:
            self.reddit_analyzer = RedditSentimentAnalyzer()
            logger.info("✅ Reddit sentiment initialized")
        except Exception as e:
            self.reddit_analyzer = None
            logger.warning(f"Reddit not available: {e}")

        # Advanced LSTM
        try:
            self.lstm_predictor = AdvancedLSTMPredictor(sequence_length=60)
            logger.info("✅ Advanced LSTM initialized")
        except Exception as e:
            self.lstm_predictor = None
            logger.warning(f"LSTM not available: {e}")

        # FRED Analyzer
        try:
            self.fred_analyzer = FREDAnalyzer()
            logger.info("✅ FRED analyzer initialized")
        except Exception as e:
            self.fred_analyzer = None
            logger.warning(f"FRED not available: {e}")

        # SEC Analyzer  
        try:
            self.sec_analyzer = SECAnalyzer()
            logger.info("✅ SEC analyzer initialized")
        except Exception as e:
            self.sec_analyzer = None
            logger.warning(f"SEC not available: {e}")

        self.reddit_analyzer = RedditSentimentAnalyzer()

        if SENTIMENT_AVAILABLE:
            self.sentiment_analyzer = SentimentAnalyzer()
        else:
            self.sentiment_analyzer = None

        if SEC_AVAILABLE:
            self.sec_analyzer = SECAnalyzer()
        else:
            self.sec_analyzer = None

        if FRED_AVAILABLE:
            self.fred_analyzer = FREDAnalyzer()
        else:
            self.fred_analyzer = None

        self.sentiment = SentimentAggregator()

        
        # Scan configurations
        self.scan_configs = {
            'overnight': {
                'max_stocks': config.OVERNIGHT_MAX_STOCKS if hasattr(config, 'OVERNIGHT_MAX_STOCKS') else 10000,
                'select_top': config.FINAL_WATCHLIST_SIZE if hasattr(config, 'FINAL_WATCHLIST_SIZE') else 50,
                'min_score': config.MIN_RESEARCH_SCORE if hasattr(config, 'MIN_RESEARCH_SCORE') else 0
            },
            'midday': {
                'max_stocks': 500,
                'select_top': 30,
                'min_score': 0
            },
            'eod': {
                'max_stocks': 300,
                'select_top': 20,
                'min_score': 0
            }
        }
        
        # State tracking
        self.current_universe = []
        self.selected_stocks = []
        self.all_stock_scores = []
        self.market_conditions = {}
        self.running = True
        
        # Performance tracking
        self.stats = {
            'scans_completed': 0,
            'stocks_analyzed': 0,
            'stocks_selected': 0,
            'opportunities_found': 0,
            'errors': 0,
            'last_scan': None,
            'win_rate': 0.0,
            'avg_score': 0.0
        }
        
        # Threading
        self.executor_pool = ThreadPoolExecutor(max_workers=10)
        self.process_pool = ThreadPoolExecutor(max_workers=20)
        self.et_tz = pytz.timezone('US/Eastern')
        
        # Communication bridge
        try:
            self.bridge = AnalyzerBridge()
        except:
            self.bridge = None
            logger.warning("Communication bridge not available")
        
        # Scan timing
        self.last_overnight_scan = None
        self.last_midday_scan = None
        self.last_after_hours_scan = None
        self.last_before_open_scan = None
        
        logger.info("Enhanced research system ready")
    
    def initialize_all_components(self):
        """Initialize all analysis components"""
        logger.info("Initializing all analysis components...")
        
        # Market data provider - Pass all required arguments
        try:
            from market_data import MarketDataProvider
            self.market_data = MarketDataProvider(
                trading_client=self.trading_client,
                alpaca_api_key=config.ALPACA_API_KEY,
                alpaca_api_secret=config.ALPACA_API_SECRET,
            )
            logger.info("✓ Market data provider initialized")
        except Exception as e:
            logger.error(f"Failed to initialize market data provider: {e}")
            self.market_data = None
        
        # MarketUniverse - Pass required clients
        try:
            from market_universe import MarketUniverse
            self.universe = MarketUniverse(
                trading_client=self.trading_client,
                data_client=self.data_client,
                market_data=self.market_data
            )
            logger.info("✓ Market universe initialized")
        except Exception as e:
            logger.error(f"Failed to initialize market universe: {e}")
            self.universe = None
        
        # Technical Analyzer - Use AdvancedTechnicalAnalyzer
        try:
            from advanced_technical import AdvancedTechnicalAnalyzer
            self.technical = AdvancedTechnicalAnalyzer(self.market_data)
            logger.info("✓ Technical analyzer initialized")
        except:
            self.technical = None
            logger.warning("Technical analyzer not available")
        
        # Quantitative Analyzer - You have quantitative_analysis.py
        try:
            from quantitative_analysis import QuantitativeAnalyzer
            self.quant = QuantitativeAnalyzer(self.market_data)
            logger.info("✓ Quantitative analyzer initialized")
        except:
            self.quant = None
            logger.warning("Quantitative analyzer not available")
        
        # ML Ensemble
        try:
            from ml_ensemble import MLEnsemblePredictor
            self.ml_predictor = MLEnsemblePredictor()
            logger.info("✓ ML predictor initialized")
        except:
            self.ml_predictor = None
            logger.warning("ML predictor not available")
        
        # LSTM - Use your AttentionLSTM/LSTMPredictor
        try:
            from lstm_predictor import LSTMPredictor
            self.lstm_predictor = LSTMPredictor()
            logger.info("✓ LSTM predictor initialized")
        except:
            self.lstm_predictor = None
            logger.warning("LSTM predictor not available")
        
        # Advanced Analytics (includes tape reading)
        try:
            from advanced_analytics import AdvancedAnalytics
            self.analytics = AdvancedAnalytics(
                data_client=self.data_client,
                trading_client=self.trading_client
            )
            # This includes tape reading functionality
            self.tape_reader = self.analytics  # Alias for compatibility
            logger.info("✓ Advanced analytics initialized (includes tape reader)")
        except Exception as e:
            self.analytics = None
            self.tape_reader = None
            logger.warning(f"Advanced analytics not available: {e}")
        
        # Sentiment Aggregator
        try:
            from sentiment_aggregator import SentimentAggregator
            self.sentiment = SentimentAggregator(
                alpaca_api_key=config.ALPACA_API_KEY,
                alpaca_api_secret=config.ALPACA_API_SECRET
            )
            logger.info("✓ Sentiment analyzer initialized")
        except:
            self.sentiment = None
            logger.warning("Sentiment analyzer not available")
        
        # SEC EDGAR Client
        try:
            from sec_edgar_client import SECEdgarClient
            self.sec_analyzer = SECEdgarClient()
            logger.info("✓ SEC analyzer initialized")
        except:
            self.sec_analyzer = None
            logger.warning("SEC analyzer not available")
                
        # FRED Client for Federal Reserve data
        try:
            from fred_client import FREDClient
            self.fed_analyzer = FREDClient(
                api_key=config.FRED_API_KEY
            )
            logger.info("✓ Federal Reserve analyzer initialized")
        except:
            self.fed_analyzer = None
            logger.warning("Federal Reserve analyzer not available")
        
        # Alternative Data
        try:
            from alternative_data import AlternativeDataCollector
            self.alt_data = AlternativeDataCollector(
                fred_api_key=config.FRED_API_KEY,
                sec_user_agent=config.SEC_USER_AGENT
            )
            logger.info("✓ Alternative data analyzer initialized")
        except:
            self.alt_data = None
            logger.warning("Alternative data analyzer not available")
        
        
        # Initialize Sentiment Analyzer
        try:
            from sentiment_analyzer import SentimentAnalyzer
            self.sentiment_analyzer = SentimentAnalyzer()
            logger.info("✓ Sentiment analyzer initialized")
        except Exception as e:
            self.sentiment_analyzer = None
            logger.info(f"Sentiment analyzer not available: {str(e)}")
        
        # Initialize SEC Analyzer
        try:
            from sec_analyzer import SECAnalyzer
            self.sec_analyzer = SECAnalyzer()
            logger.info("✓ SEC analyzer initialized")
        except Exception as e:
            self.sec_analyzer = None
            logger.info(f"SEC analyzer not available: {str(e)}")
        
        # Initialize FRED Analyzer
        try:
            from fred_analyzer import FREDAnalyzer
            self.fred_analyzer = FREDAnalyzer()
            logger.info("✓ FRED analyzer initialized")
        except Exception as e:
            self.fred_analyzer = None
            logger.info(f"FRED analyzer not available: {str(e)}")

        logger.info("Component initialization complete")
    
    def setup_database(self):
        """Setup database tables"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Watchlist table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS watchlist (
                    symbol TEXT PRIMARY KEY,
                    score REAL,
                    confidence REAL,
                    entry_price REAL,
                    stop_loss REAL,
                    take_profit REAL,
                    position_size REAL,
                    reasons TEXT,
                    technical_score REAL,
                    ml_score REAL,
                    sentiment_score REAL,
                    lstm_score REAL,
                    quant_score REAL,
                    alt_score REAL,
                    volume INTEGER,
                    momentum REAL,
                    volatility REAL,
                    rsi REAL,
                    macd REAL,
                    bb_position REAL,
                    volume_profile TEXT,
                    support_levels TEXT,
                    resistance_levels TEXT,
                    market_cap REAL,
                    sector TEXT,
                    metadata TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Research results table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS research_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    symbol TEXT,
                    analysis_type TEXT,
                    score REAL,
                    signals TEXT,
                    metadata TEXT
                )
            ''')
            
            # Market conditions table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS market_conditions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    vix REAL,
                    spy_trend TEXT,
                    market_breadth REAL,
                    market_sentiment REAL,
                    fear_greed_index REAL,
                    sector_rotation TEXT,
                    risk_level TEXT,
                    major_news TEXT,
                    economic_events TEXT,
                    sector_performance TEXT
                )
            ''')
            
            # Intraday monitoring table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS intraday_monitoring (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    price REAL,
                    volume INTEGER,
                    rsi REAL,
                    signal_strength REAL,
                    momentum REAL,
                    action_taken TEXT,
                    alert_type TEXT
                )
            ''')
            
            # Scan history table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS scan_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    scan_type TEXT,
                    stocks_scanned INTEGER,
                    stocks_selected INTEGER,
                    duration_minutes REAL,
                    avg_score REAL,
                    max_score REAL,
                    market_conditions TEXT
                )
            ''')
            
            # Performance metrics table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS performance_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date DATE,
                    total_scans INTEGER,
                    stocks_analyzed INTEGER,
                    stocks_selected INTEGER,
                    avg_score REAL,
                    success_rate REAL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            conn.commit()
            conn.close()
            logger.info("Database tables created/verified")
            
        except Exception as e:
            logger.error(f"Database setup error: {e}")
    
    async def get_dynamic_universe(self) -> List[str]:
        """Get all tradeable stocks"""
        if self.universe:
            # FIX: Use the correct method name
            universe = await self.universe.get_all_tradeable_stocks()
        else:
            universe = []
        
        if not universe:
            logger.warning("No stocks from MarketUniverse, using fallback")
            universe = self.get_fallback_universe()
        
        return universe
    
    async def analyze_stocks_parallel(self, stock_data: Dict[str, pd.DataFrame]) -> List[StockAnalysis]:
        """Analyze multiple stocks in parallel using all CPU cores"""
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        
        # Use all performance cores on M1 Max
        num_processes = min(8, multiprocessing.cpu_count())
        
        analyses = []
        symbols = list(stock_data.keys())
        
        # Split work across processes
        with ProcessPoolExecutor(max_workers=num_processes) as executor:
            # Create futures for parallel processing
            futures = []
            for symbol, df in stock_data.items():
                future = executor.submit(self.analyze_stock_simple, symbol, df)
                futures.append((symbol, future))
            
            # Collect results as they complete
            for symbol, future in futures:
                try:
                    result = future.result(timeout=5)
                    if result:
                        analyses.append(result)
                except Exception as e:
                    logger.debug(f"Analysis failed for {symbol}: {e}")
        
        return analyses
    
    async def quick_score_stock(self, symbol: str) -> float:
        """Quick scoring without deep analysis"""
        try:
            # Get basic data
            data = self.market_data.get_price_data(symbol, 'Day', 20)
            if data is None or data.empty:
                return 0
            
            score = 0
            
            # Price momentum (last 5 days)
            momentum = (data['close'].iloc[-1] - data['close'].iloc[-5]) / data['close'].iloc[-5]
            if momentum > 0.05:  # 5% gain
                score += 3
            elif momentum > 0.02:  # 2% gain
                score += 2
            
            # Volume surge
            avg_volume = data['volume'].iloc[-20:-1].mean()
            recent_volume = data['volume'].iloc[-1]
            if recent_volume > avg_volume * 2:
                score += 2
            
            # Volatility (ATR)
            high_low = data['high'] - data['low']
            atr = high_low.rolling(window=14).mean().iloc[-1]
            atr_pct = atr / data['close'].iloc[-1]
            if 0.02 < atr_pct < 0.05:  # 2-5% ATR
                score += 2
            
            # Price range ($1-$50 ideal for $2000 account)
            price = data['close'].iloc[-1]
            if 1 < price < 50:
                score += 1
            
            return score
            
        except Exception as e:
            return 0


    async def deep_analyze_stock(self, symbol: str) -> Dict:
        """Comprehensive analysis for final selection"""
        try:
            analysis = {
                'symbol': symbol,
                'timestamp': datetime.now(),
                'score': 0,
                'confidence': 0,
                'reasons': []
            }
            
            # 1. Technical Analysis
            tech_score = self.technical_analyzer.analyze(symbol)
            analysis['score'] += tech_score * 0.3
            if tech_score > 7:
                analysis['reasons'].append(f"Strong technicals ({tech_score:.1f})")
            
            # 2. ML Prediction
            ml_score = self.ml_ensemble.predict(symbol)
            analysis['score'] += ml_score * 0.3
            analysis['confidence'] = ml_score / 10
            if ml_score > 7:
                analysis['reasons'].append(f"ML bullish ({ml_score:.1f})")
            
            # 3. Sentiment Analysis
            sentiment = self.sentiment_aggregator.analyze(symbol)
            analysis['score'] += sentiment * 0.2
            if sentiment > 7:
                analysis['reasons'].append(f"Positive sentiment ({sentiment:.1f})")
            
            # 4. Volume Analysis
            volume_score = self.volume_analyzer.analyze(symbol)
            analysis['score'] += volume_score * 0.2
            if volume_score > 7:
                analysis['reasons'].append(f"Volume surge ({volume_score:.1f})")
            
            # 5. Calculate entry/exit points
            current_price = self.market_data.get_current_price(symbol)
            atr = self.technical_analyzer.calculate_atr(symbol)
            
            analysis['entry_price'] = current_price
            analysis['stop_loss'] = current_price - (atr * 2)  # 2 ATR stop
            analysis['take_profit'] = current_price + (atr * 4)  # 4 ATR target
            analysis['position_size'] = self.calculate_position_size(analysis['score'])
            
            return analysis
            
        except Exception as e:
            logger.error(f"Deep analysis failed for {symbol}: {e}")
            return {'symbol': symbol, 'score': 0, 'confidence': 0}
    
    def get_stock_data(self, symbol: str) -> Optional[pd.DataFrame]:
        """Get stock data with caching"""
        cache_key = f"{symbol}_daily"
        
        # Check cache first
        if hasattr(self, 'cache'):
            if cache_key in self.cache:
                cached_data, cache_time = self.cache[cache_key]
                if time.time() - cache_time < 3600:  # 1 hour cache
                    return cached_data
        else:
            self.cache = {}
        
        try:
            request = StockBarsRequest(
                symbol_or_symbols=[symbol],  # Pass as list
                timeframe=TimeFrame.Day,
                start=datetime.now() - timedelta(days=100),
                feed=DataFeed.IEX  # Use IEX feed
            )
            
            bars_response = self.data_client.get_stock_bars(request)
            
            # Access the data correctly
            if hasattr(bars_response, 'data'):
                bars_data = bars_response.data
            else:
                bars_data = bars_response
                
            if symbol in bars_data and bars_data[symbol]:
                bars = bars_data[symbol]
                df = pd.DataFrame([{
                    'timestamp': bar.timestamp,
                    'open': bar.open,
                    'high': bar.high,
                    'low': bar.low,
                    'close': bar.close,
                    'volume': bar.volume
                } for bar in bars])
                
                # Cache the data
                self.cache[cache_key] = (df, time.time())
                return df
                
        except Exception as e:
            logger.debug(f"Error getting data for {symbol}: {e}")
            
        return None

    async def analyze_stock(self, symbol: str) -> Optional[StockAnalysis]:
        """Comprehensive stock analysis with all components"""
        try:
            logger.info(f"Analyzing {symbol}...")
            
            # Get current market data
            snapshot = self.data_client.get_stock_snapshot(
                StockSnapshotRequest(symbol_or_symbols=symbol)
            )
            
            if symbol not in snapshot:
                return None
            
            current_price = snapshot[symbol].latest_trade.price
            volume = snapshot[symbol].daily_bar.volume if snapshot[symbol].daily_bar else 0
            
            # Basic filters
            if current_price < self.min_price or current_price > self.max_price:
                return None
            
            if volume < self.min_volume:
                return None
            
            # Initialize scores dictionary
            scores = {
                'technical': 5.0,
                'ml': 5.0,
                'lstm': 5.0,
                'sentiment': 5.0,
                'reddit': 5.0,
                'fundamental': 5.0,
                'volume': 5.0,
                'momentum': 5.0
            }
            
            reasons = []
            
            # 1. Technical Analysis
            if self.technical:
                try:
                    tech_result = await self.technical.analyze(symbol)
                    scores['technical'] = tech_result.get('score', 5.0)
                    if scores['technical'] > 7:
                        reasons.append("Strong technicals")
                except Exception as e:
                    logger.debug(f"Technical error for {symbol}: {e}")
                    scores['technical'] = 5.0
            
            # 2. ML Ensemble Prediction
            if self.ml_ensemble:
                try:
                    ml_result = self.ml_ensemble.predict(symbol)
                    scores['ml'] = ml_result['prediction'] * 10
                    if scores['ml'] > 7:
                        reasons.append("ML bullish")
                except Exception as e:
                    logger.debug(f"ML error for {symbol}: {e}")
                    scores['ml'] = 5.0
            
            # 3. Advanced LSTM Prediction
            if self.lstm_predictor:
                try:
                    # Use FAST prediction with pre-trained model
                    # NO training during market hours!
                    lstm_result = self.lstm_predictor.predict_fast(symbol)
                    scores['lstm'] = lstm_result['score']
                    
                    if scores['lstm'] > 7:
                        reasons.append(f"LSTM: {lstm_result['signal']} ({lstm_result['expected_return']:.1f}%)")
                        
                    logger.debug(f"LSTM for {symbol}: {scores['lstm']:.1f}")
                    
                except Exception as e:
                    logger.debug(f"LSTM error for {symbol}: {e}")
                    scores['lstm'] = 5.0  # Neutral
            
            # 4. News Sentiment Analysis (if you have sentiment analyzer)
            if hasattr(self, 'sentiment') and self.sentiment:
                try:
                    sent_result = await self.sentiment.analyze(symbol)
                    scores['sentiment'] = sent_result.get('score', 50) / 10
                    if scores['sentiment'] > 7:
                        reasons.append("Positive sentiment")
                except Exception as e:
                    logger.debug(f"Sentiment error for {symbol}: {e}")
                    scores['sentiment'] = 5.0
            
            # 5. Reddit Sentiment Analysis
            if self.reddit_analyzer:
                try:
                    reddit_result = self.reddit_analyzer.analyze_stock(symbol, limit=50)
                    scores['reddit'] = reddit_result['score'] / 10
                    if scores['reddit'] > 7:
                        reasons.append(f"Reddit bullish ({reddit_result['mentions']} mentions)")
                    elif scores['reddit'] < 3:
                        reasons.append("Reddit bearish")
                except Exception as e:
                    logger.debug(f"Reddit error for {symbol}: {e}")
                    scores['reddit'] = 5.0
            
            # 6. Fundamental Analysis (SEC)
            if self.sec_analyzer:
                try:
                    sec_result = self.sec_analyzer.analyze(symbol)
                    scores['fundamental'] = sec_result['score'] / 10
                    if scores['fundamental'] > 7:
                        reasons.append("Strong fundamentals")
                    elif scores['fundamental'] < 3:
                        reasons.append("Weak fundamentals")
                except Exception as e:
                    logger.debug(f"SEC error for {symbol}: {e}")
                    scores['fundamental'] = 5.0
            
            # 7. Volume Analysis
            avg_volume = snapshot[symbol].prev_daily_bar.volume if hasattr(snapshot[symbol], 'prev_daily_bar') and snapshot[symbol].prev_daily_bar else volume
            volume_ratio = volume / avg_volume if avg_volume > 0 else 1
            
            if volume_ratio > 2:
                scores['volume'] = 8.0
                reasons.append(f"Volume surge ({volume_ratio:.1f}x)")
            elif volume_ratio > 1.5:
                scores['volume'] = 7.0
                reasons.append("High volume")
            elif volume_ratio > 1:
                scores['volume'] = 6.0
            else:
                scores['volume'] = 4.0
            
            # 8. Momentum Analysis
            try:
                bars_request = StockBarsRequest(
                    symbol_or_symbols=symbol,
                    timeframe=TimeFrame.Day,
                    start=datetime.now() - timedelta(days=20)
                )
                bars = self.data_client.get_stock_bars(bars_request)
                
                if symbol in bars and bars[symbol]:
                    prices = [bar.close for bar in bars[symbol]]
                    if len(prices) >= 5:
                        momentum_5d = (prices[-1] - prices[-5]) / prices[-5]
                        
                        if momentum_5d > 0.05:
                            scores['momentum'] = 8.0
                            reasons.append(f"Strong momentum ({momentum_5d*100:.1f}%)")
                        elif momentum_5d > 0.02:
                            scores['momentum'] = 7.0
                            reasons.append("Positive momentum")
                        elif momentum_5d > 0:
                            scores['momentum'] = 6.0
                        else:
                            scores['momentum'] = 4.0
            except Exception as e:
                logger.debug(f"Momentum error for {symbol}: {e}")
                scores['momentum'] = 5.0
            
            # Calculate overall score with weights
            weights = config.SCORE_WEIGHTS if hasattr(config, 'SCORE_WEIGHTS') else {
                'technical': 0.20,
                'ml': 0.15,
                'lstm': 0.15,
                'sentiment': 0.15,
                'reddit': 0.15,
                'fundamental': 0.10,
                'momentum': 0.10
            }
            
            weighted_scores = []
            total_weight = 0
            
            for component, weight in weights.items():
                if component in scores:
                    weighted_scores.append(scores[component] * weight)
                    total_weight += weight
            
            overall_score = sum(weighted_scores) / total_weight if total_weight > 0 else 5.0
            
            # FRED Market Conditions (apply adjustment)
            if self.fred_analyzer:
                try:
                    if not hasattr(self, '_market_conditions'):
                        self._market_conditions = self.fred_analyzer.analyze_market_conditions()
                    
                    market_score = self._market_conditions['score'] / 10
                    
                    if market_score < 4:
                        overall_score *= 0.9
                        if 'bearish market' not in [r.lower() for r in reasons]:
                            reasons.append("Bearish market")
                    elif market_score > 6:
                        overall_score *= 1.05
                except Exception as e:
                    logger.debug(f"FRED adjustment error: {e}")
            
            # Calculate confidence
            confidence = self.calculate_confidence(scores)
            
            # Calculate position size
            position_size = self.calculate_position_size(overall_score, confidence)
            
            # Set targets
            stop_loss = current_price * (1 - config.DEFAULT_STOP_LOSS)
            take_profit = current_price * (1 + config.DEFAULT_TAKE_PROFIT)
            
            # THIS IS THE LOGGING LINE - Shows all component scores
            logger.info(f"  {symbol} Score: {overall_score:.2f} "
                    f"(Tech: {scores.get('technical', 5.0):.1f}, "
                    f"ML: {scores.get('ml', 5.0):.1f}, "
                    f"LSTM: {scores.get('lstm', 5.0):.1f}, "
                    f"Reddit: {scores.get('reddit', 5.0):.1f}, "
                    f"Fund: {scores.get('fundamental', 5.0):.1f}, "
                    f"Sent: {scores.get('sentiment', 5.0):.1f}, "
                    f"Vol: {scores.get('volume', 5.0):.1f}, "
                    f"Mom: {scores.get('momentum', 5.0):.1f})")
            
            # Create analysis result
            analysis = StockAnalysis(
                symbol=symbol,
                score=round(overall_score, 2),
                confidence=round(confidence, 2),
                entry_price=round(current_price, 2),
                stop_loss=round(stop_loss, 2),
                take_profit=round(take_profit, 2),
                position_size=round(position_size, 3),
                reasons=reasons,
                technical_score=round(scores.get('technical', 5.0), 2),
                ml_score=round(scores.get('ml', 5.0), 2),
                lstm_score=round(scores.get('lstm', 5.0), 2),
                sentiment_score=round(scores.get('sentiment', 5.0), 2),
                reddit_score=round(scores.get('reddit', 5.0), 2),
                fundamental_score=round(scores.get('fundamental', 5.0), 2),
                volume_score=round(scores.get('volume', 5.0), 2),
                momentum_score=round(scores.get('momentum', 5.0), 2),
                market_cap=0,
                sector="",
                timestamp=datetime.now(pytz.UTC)
            )
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error analyzing {symbol}: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return None

    async def store_scan_results(self, selected: List[StockAnalysis], scan_type: str):
        """Store scan results in database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Clear old watchlist
            cursor.execute("DELETE FROM watchlist")
            
            # Insert new stocks
            for stock in selected:
                cursor.execute('''
                    INSERT OR REPLACE INTO watchlist 
                    (symbol, score, confidence, entry_price, stop_loss, 
                    take_profit, position_size, reasons, 
                    technical_score, ml_score, sentiment_score, lstm_score, quant_score,
                    timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    stock.symbol,
                    stock.score,
                    stock.confidence,
                    stock.entry_price,
                    stock.stop_loss,
                    stock.take_profit,
                    stock.position_size,
                    ', '.join(stock.reasons) if isinstance(stock.reasons, list) else stock.reasons,
                    stock.technical_score,
                    stock.ml_score,
                    stock.sentiment_score,
                    stock.lstm_score,
                    stock.quant_score,
                    stock.timestamp.isoformat() if stock.timestamp else datetime.now().isoformat()
                ))
            
            conn.commit()
            conn.close()
            
            logger.info(f"Stored {len(selected)} stocks in watchlist")
            
        except Exception as e:
            logger.error(f"Failed to store scan results: {e}")

    def analyze_stock_simple(self, symbol: str, df: pd.DataFrame) -> Optional[StockAnalysis]:
        """Simplified analysis for parallel processing"""
        try:
            # Quick scoring without external API calls
            score = 5.0
            reasons = []
            
            # Technical analysis (local computation)
            if self.technical and df is not None:
                tech_result = self.technical.analyze(symbol, df)
                score = tech_result.get('score', 5.0)
                reasons.extend(tech_result.get('signals', []))
            
            # ML prediction (local)
            if self.ml_predictor:
                ml_result = self.ml_predictor.predict(symbol, df)
                ml_score = ml_result.get('prediction', 0.5) * 10
                score = (score + ml_score) / 2
            
            return StockAnalysis(
                symbol=symbol,
                score=score,
                confidence=0.7,
                entry_price=df['close'].iloc[-1] if df is not None else 0,
                stop_loss=df['close'].iloc[-1] * 0.95 if df is not None else 0,
                take_profit=df['close'].iloc[-1] * 1.05 if df is not None else 0,
                position_size=1000,
                reasons=reasons,
                timestamp=datetime.now()
            )
        except:
            return None
        
    def update_database_schema(self):
        """Update database schema to add missing columns"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Check existing columns in market_conditions table
            cursor.execute("PRAGMA table_info(market_conditions)")
            columns = [column[1] for column in cursor.fetchall()]
            
            # Add missing columns if they don't exist
            if 'market_breadth' not in columns:
                cursor.execute("ALTER TABLE market_conditions ADD COLUMN market_breadth REAL DEFAULT 0.5")
                logger.info("Added market_breadth column to market_conditions table")
            
            if 'spy_trend' not in columns:
                cursor.execute("ALTER TABLE market_conditions ADD COLUMN spy_trend TEXT DEFAULT 'neutral'")
                logger.info("Added spy_trend column to market_conditions table")
                
            if 'market_sentiment' not in columns:
                cursor.execute("ALTER TABLE market_conditions ADD COLUMN market_sentiment REAL DEFAULT 5.0")
                logger.info("Added market_sentiment column to market_conditions table")
                
            if 'fear_greed_index' not in columns:
                cursor.execute("ALTER TABLE market_conditions ADD COLUMN fear_greed_index REAL DEFAULT 50.0")
                logger.info("Added fear_greed_index column to market_conditions table")
                
            if 'sector_rotation' not in columns:
                cursor.execute("ALTER TABLE market_conditions ADD COLUMN sector_rotation TEXT DEFAULT '{}'")
                logger.info("Added sector_rotation column to market_conditions table")
                
            if 'risk_level' not in columns:
                cursor.execute("ALTER TABLE market_conditions ADD COLUMN risk_level TEXT DEFAULT 'medium'")
                logger.info("Added risk_level column to market_conditions table")
                
            conn.commit()
            conn.close()
            logger.info("Database schema updated successfully")
            
        except Exception as e:
            logger.error(f"Failed to update database schema: {e}")
    
    def get_fallback_universe(self) -> List[str]:
        """Fallback universe if primary fails"""
        universe = []
        
        try:
            # Get S&P 500
            sp500_url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
            tables = pd.read_html(sp500_url)
            sp500_df = tables[0]
            symbols = sp500_df['Symbol'].str.replace('.', '-', regex=False).tolist()
            universe.extend(symbols)
            logger.info(f"Added {len(symbols)} S&P 500 stocks")
        except:
            pass
        
        try:
            # Get NASDAQ list
            nasdaq_url = 'http://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt'
            nasdaq_df = pd.read_csv(nasdaq_url, sep='|')
            nasdaq_df = nasdaq_df[nasdaq_df['Test Issue'] == 'N']
            nasdaq_df = nasdaq_df[nasdaq_df['ETF'] == 'N']
            nasdaq_symbols = nasdaq_df['Symbol'].tolist()
            
            for symbol in nasdaq_symbols:
                if isinstance(symbol, str) and len(symbol) <= 5 and symbol.isalpha():
                    universe.append(symbol)
            
            logger.info(f"Added NASDAQ stocks, total now: {len(universe)}")
        except:
            pass
        
        # Remove duplicates
        universe = list(set(universe))
        
        # IMPORTANT: Limit for testing (this was missing!)
        max_stocks = self.scan_configs['overnight']['max_stocks']
        if len(universe) > max_stocks:
            logger.info(f"Limiting universe from {len(universe)} to {max_stocks} stocks for testing")
            random.shuffle(universe)
            universe = universe[:max_stocks]
        
        self.current_universe = universe
        logger.info(f"Fallback universe: {len(universe)} stocks")
        return universe
    
    async def collect_all_stock_data(self, universe: List[str], max_stocks: int = 10000) -> List[Dict]:
        """
        Collect data for ALL stocks (no filtering, just data collection)
        """
        logger.info(f"Collecting data for {len(universe)} stocks (no filtering)...")
        
        scan_start_time = datetime.now()
        
        # If SCAN_ALL_STOCKS is True, don't limit
        if getattr(config, 'SCAN_ALL_STOCKS', True):
            logger.info("SCAN_ALL_STOCKS enabled - processing ALL stocks")
            max_stocks = len(universe)
        
        # Limit universe size if needed
        if len(universe) > max_stocks:
            logger.info(f"Limiting to {max_stocks} stocks for scan")
            random.shuffle(universe)
            universe = universe[:max_stocks]
        
        all_stock_data = []
        failed_stocks = []
        
        # Process in smaller batches to avoid overwhelming the API
        batch_size = 25
        total_batches = (len(universe) + batch_size - 1) // batch_size
        
        for batch_num, i in enumerate(range(0, len(universe), batch_size)):
            batch = universe[i:i+batch_size]
            batch_start_time = time.time()
            
            # Log progress more frequently with accurate ETA
            if batch_num % 2 == 0 or batch_num == total_batches - 1:
                elapsed = (datetime.now() - scan_start_time).seconds / 60
                stocks_done = i
                if stocks_done > 0 and elapsed > 0:
                    rate = stocks_done / elapsed  # stocks per minute
                    remaining = len(universe) - stocks_done
                    eta = remaining / rate if rate > 0 else 999
                    logger.info(f"  Data collection progress: {i}/{len(universe)} "
                              f"({len(all_stock_data)} collected, "
                              f"Time: {elapsed:.1f}m, ETA: {int(eta)}m)")
                else:
                    logger.info(f"  Data collection progress: {i}/{len(universe)}")
            
            # Collect data for batch (no filtering!)
            batch_results = await self.collect_batch_data(batch)
            all_stock_data.extend(batch_results['data'])
            failed_stocks.extend(batch_results['failed'])
            
            # Pause between batches to avoid rate limits
            batch_duration = time.time() - batch_start_time
            min_batch_time = 3
            if batch_duration < min_batch_time:
                await asyncio.sleep(min_batch_time - batch_duration)
            
            # Every 5 batches, take a longer break
            if (batch_num + 1) % 5 == 0:
                logger.info(f"Taking a 15-second break after {batch_num + 1} batches...")
                await asyncio.sleep(15)
            
            # Every 20 batches, take an even longer break
            if (batch_num + 1) % 20 == 0:
                logger.info(f"Taking a 30-second break after {batch_num + 1} batches...")
                await asyncio.sleep(30)
        
        # Retry failed stocks once with longer delays
        if failed_stocks and len(failed_stocks) < 100:
            logger.info(f"Retrying {len(failed_stocks)} failed stocks...")
            await asyncio.sleep(10)
            
            retry_results = await self.collect_batch_data(failed_stocks, extra_delay=2.0)
            all_stock_data.extend(retry_results['data'])
        
        total_time = (datetime.now() - scan_start_time).seconds / 60
        logger.info(f"Collected data for {len(all_stock_data)} stocks "
                   f"(took {total_time:.1f} minutes)")
        
        return all_stock_data
    
    async def collect_batch_data(self, batch: List[str], extra_delay: float = 0) -> Dict:
        """Collect data for a batch of stocks (no filtering)"""
        collected_data = []
        failed = []
        
        for symbol in batch:
            stock_data = await self.get_stock_data_no_filter(symbol, extra_delay)
            if stock_data:
                collected_data.append(stock_data)
            else:
                failed.append(symbol)
        
        return {'data': collected_data, 'failed': failed}
        
    async def get_stock_data_no_filter(self, symbol: str, extra_delay: float = 0) -> Optional[Dict]:
        """
        Get stock data WITHOUT filtering
        Returns data for ALL stocks that have any data available
        """
        for attempt in range(MAX_RETRIES):
            try:
                # Rate limit
                await self.rate_limiter.acquire()
                
                # Add extra delay if specified
                if extra_delay > 0:
                    await asyncio.sleep(extra_delay)
                
                # Try to get snapshot
                request = StockSnapshotRequest(symbol_or_symbols=symbol)
                snapshot = self.data_client.get_stock_snapshot(request)
                
                if symbol in snapshot:
                    snap = snapshot[symbol]
                    
                    # Collect whatever data is available (no filtering!)
                    data = {'symbol': symbol}
                    
                    # Safely check for daily_bar
                    if snap and hasattr(snap, 'daily_bar') and snap.daily_bar:
                        data['volume'] = snap.daily_bar.volume
                        data['open'] = snap.daily_bar.open
                        data['high'] = snap.daily_bar.high
                        data['low'] = snap.daily_bar.low
                        data['close'] = snap.daily_bar.close
                    else:
                        data['volume'] = 0
                    
                    # Safely check for latest_trade
                    if snap and hasattr(snap, 'latest_trade') and snap.latest_trade:
                        data['price'] = snap.latest_trade.price
                        data['trade_size'] = snap.latest_trade.size
                    else:
                        data['price'] = 0
                    
                    # Safely check for prev_daily_bar (this was causing the error!)
                    if snap and hasattr(snap, 'prev_daily_bar') and snap.prev_daily_bar:
                        data['prev_close'] = snap.prev_daily_bar.close
                        data['prev_volume'] = snap.prev_daily_bar.volume
                    else:
                        # Use current values as fallback
                        data['prev_close'] = data.get('close', data.get('price', 0))
                        data['prev_volume'] = data.get('volume', 0)
                    
                    # Return data even if incomplete
                    return data
                
                return None
                
            except Exception as e:
                error_str = str(e)
                
                # Check for rate limit errors
                if 'rate limit' in error_str.lower() or 'too many requests' in error_str.lower():
                    wait_time = (BACKOFF_FACTOR ** attempt) * 10
                    logger.warning(f"Rate limit hit for {symbol}, waiting {wait_time}s...")
                    await asyncio.sleep(wait_time)
                    
                # Check for connection errors
                elif 'connection aborted' in error_str.lower() or 'remote end closed' in error_str.lower():
                    wait_time = (BACKOFF_FACTOR ** attempt) * 5
                    logger.debug(f"Connection error for {symbol}, retrying in {wait_time}s...")
                    await asyncio.sleep(wait_time)
                    
                # Other errors - don't retry
                else:
                    # Don't log every single error, it's too verbose
                    if attempt == MAX_RETRIES - 1:
                        logger.debug(f"Failed to get data for {symbol}: {error_str[:100]}")
                    return None
        
        return None
    
    def calculate_optimal_allocation(self, analyses: List[StockAnalysis]) -> Dict:
        """
        Calculate optimal portfolio allocation using Modern Portfolio Theory
        and Kelly Criterion for aggressive growth
        """
        if not analyses:
            return {}
        
        allocations = {}
        total_allocated = 0.0
        available_capital = 1000  # Your capital
        
        # Check market conditions first
        market_status = self.check_market_conditions()
        if market_status == 'crash':
            logger.warning("🚨 MARKET CRASH DETECTED - NO ALLOCATIONS")
            return {}
        
        # Sort by score (highest first)
        sorted_stocks = sorted(analyses, key=lambda x: x.score, reverse=True)
        
        # Calculate correlation matrix if multiple stocks
        correlation_penalty = 1.0
        if len(sorted_stocks) > 1:
            # Penalize highly correlated positions
            correlation_penalty = 0.9  # Simplified, could calculate actual correlations
        
        for stock in sorted_stocks:
            # Base allocation from score
            base_allocation = 0.0
            for score_threshold, allocation in config.DYNAMIC_POSITION_SIZING.items():
                if stock.score >= score_threshold:
                    base_allocation = allocation
                    break
            
            if base_allocation == 0:
                continue
            
            # Apply Kelly Criterion
            if config.USE_KELLY_CRITERION:
                # Estimate win probability and payoff ratio
                win_prob = stock.confidence
                avg_win = config.DEFAULT_TAKE_PROFIT  # 15%
                avg_loss = config.DEFAULT_STOP_LOSS   # 5%
                
                # Kelly formula: f = (p*b - q) / b
                # where p = win prob, q = loss prob, b = payoff ratio
                payoff_ratio = avg_win / avg_loss
                kelly_fraction = (win_prob * payoff_ratio - (1 - win_prob)) / payoff_ratio
                kelly_fraction = max(0, min(kelly_fraction, 1))  # Bound between 0 and 1
                
                # Apply Kelly with safety factor
                base_allocation *= (kelly_fraction * config.KELLY_FRACTION)
            
            # Apply market regime multiplier
            regime_mult = config.MARKET_REGIME_MULTIPLIERS.get(market_status, 1.0)
            base_allocation *= regime_mult
            
            # Apply correlation penalty
            base_allocation *= correlation_penalty
            
            # Check if we have room for this allocation
            if total_allocated + base_allocation > config.TARGET_PORTFOLIO_ALLOCATION:
                # Take remaining allocation
                base_allocation = config.TARGET_PORTFOLIO_ALLOCATION - total_allocated
            
            if base_allocation > 0.01:  # Minimum 1% to be worth it
                allocations[stock.symbol] = {
                    'percent': base_allocation,
                    'dollars': base_allocation * available_capital,
                    'score': stock.score,
                    'confidence': stock.confidence,
                    'reasons': stock.reasons
                }
                total_allocated += base_allocation
            
            # Stop if fully allocated
            if total_allocated >= config.TARGET_PORTFOLIO_ALLOCATION:
                break
        
        # Log allocation
        logger.info(f"Optimal allocation for {len(allocations)} stocks:")
        for symbol, alloc in allocations.items():
            logger.info(f"  {symbol}: {alloc['percent']*100:.1f}% (${alloc['dollars']:.0f})")
        
        return allocations

    def check_market_conditions(self) -> str:
        """
        Check for market crash conditions
        Returns: 'bull_market', 'neutral', 'bear_market', or 'crash'
        """
        try:
            # Get SPY data for market proxy
            spy_snapshot = self.data_client.get_stock_snapshot(
                StockSnapshotRequest(symbol_or_symbols='SPY')
            )
            
            if 'SPY' in spy_snapshot:
                current_spy = spy_snapshot['SPY'].latest_trade.price
                
                # Check 1-day drop
                if hasattr(spy_snapshot['SPY'], 'daily_bar') and spy_snapshot['SPY'].daily_bar:
                    prev_close = spy_snapshot['SPY'].daily_bar.open
                    day_change = (current_spy - prev_close) / prev_close
                    
                    if day_change < config.MARKET_CRASH_INDICATORS['spy_drop_1d']:
                        logger.warning(f"🚨 SPY down {day_change*100:.1f}% today")
                        return 'crash'
            
            # Check VIX if available
            if self.fred_analyzer:
                market_data = self.fred_analyzer.analyze_market_conditions()
                
                # Check market score
                if market_data['score'] < config.MARKET_CRASH_INDICATORS['market_score']:
                    logger.warning(f"🚨 Market score too low: {market_data['score']}")
                    return 'crash'
                
                # Determine regime
                if market_data['score'] > 70:
                    return 'bull_market'
                elif market_data['score'] > 50:
                    return 'neutral'
                elif market_data['score'] > 30:
                    return 'bear_market'
                else:
                    return 'crash'
            
            # Check portfolio circuit breakers
            if hasattr(self, 'portfolio_value'):
                daily_pnl_pct = self.daily_pnl / self.portfolio_value
                
                for level, threshold in config.CIRCUIT_BREAKER_LEVELS.items():
                    if daily_pnl_pct < threshold:
                        logger.warning(f"🚨 Circuit breaker {level}: {daily_pnl_pct*100:.1f}%")
                        if level == 'emergency':
                            return 'crash'
                        elif level == 'caution':
                            return 'bear_market'
            
            return 'neutral'
            
        except Exception as e:
            logger.error(f"Error checking market conditions: {e}")
            return 'neutral'
    
    async def analyze_batch(self, batch: List[Dict]) -> List[Dict]:
        """Analyze a batch of stocks with comprehensive scoring"""
        results = []
        
        # Process with limited concurrency
        async def analyze_single(stock_data):
            async with self.semaphore:
                try:
                    result = await self.comprehensive_analysis(stock_data['symbol'], stock_data)
                    if result and result.get('score', 0) > 0:
                        return result
                except Exception as e:
                    logger.debug(f"Error analyzing {stock_data['symbol']}: {str(e)[:100]}")
                return None
        
        # Process all stocks in batch concurrently (but limited by semaphore)
        tasks = [analyze_single(stock_data) for stock_data in batch]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter out None and exceptions
        for result in batch_results:
            if result and not isinstance(result, Exception):
                results.append(result)
        
        return results
    
    async def comprehensive_analysis(self, symbol: str, basic_data: Dict) -> Optional[Dict]:
        """Perform comprehensive analysis on a stock"""
        try:
            # Initialize scores dictionary
            scores = {}
            
            # 1. Basic metrics from collected data
            price = basic_data.get('price', 0)
            volume = basic_data.get('volume', 0)
            
            # Price score
            if price > 0:
                if 10 <= price <= 100:
                    scores['price'] = 8
                elif 5 <= price <= 200:
                    scores['price'] = 6
                elif 2 <= price <= 500:
                    scores['price'] = 4
                else:
                    scores['price'] = 2
            else:
                scores['price'] = 0
            
            # Volume score
            if volume > 10_000_000:
                scores['volume'] = 10
            elif volume > 5_000_000:
                scores['volume'] = 8
            elif volume > 1_000_000:
                scores['volume'] = 6
            elif volume > 500_000:
                scores['volume'] = 4
            elif volume > 100_000:
                scores['volume'] = 2
            else:
                scores['volume'] = 1
            
            # 2. Technical Analysis (if we have historical data)
            df = None
            if self.market_data:
                df = await self.market_data.get_stock_data_async(symbol, days=30)
            
            if df is not None and len(df) > 0:
                # Momentum
                scores['momentum'] = self.calculate_momentum_score(df)
                
                # Volatility
                scores['volatility'] = self.calculate_volatility_score(df)
                
                # Trend
                scores['trend'] = self.calculate_trend_score(df)
                
                # RSI
                scores['rsi'] = self.calculate_rsi_score(df)
                
                # Volume analysis
                scores['volume_trend'] = self.calculate_volume_trend(df)
            else:
                # Default scores if no historical data
                scores['momentum'] = 3
                scores['volatility'] = 3
                scores['trend'] = 3
                scores['rsi'] = 5
                scores['volume_trend'] = 3
            
            # 3. ML Prediction
            try:
                if self.ml_predictor:
                    ml_result = self.ml_predictor.predict(symbol, df)
                    scores['ml'] = ml_result['prediction'] * 10
                    ml_confidence = ml_result['confidence']
                else:
                    scores['ml'] = 5
                    ml_confidence = 0.5
            except:
                scores['ml'] = 5
                ml_confidence = 0.5
            
            # 4. Technical Analysis (if available)
            try:
                if self.technical:
                    tech_result = self.technical.analyze(symbol)
                    scores['technical'] = tech_result.get('score', 5) if tech_result else 5
                else:
                    scores['technical'] = 5
            except:
                scores['technical'] = 5
            
            # 5. Options Flow (simplified)
            try:
                if self.options_flow:
                    options_signal = await self.options_flow.get_options_signal(symbol)
                    scores['options'] = options_signal.get('score', 5) if options_signal else 5
                else:
                    scores['options'] = 5
            except:
                scores['options'] = 5
            
            # 6. Sentiment (simplified)
            try:
                if self.sentiment:
                    sentiment_score = await self.sentiment.get_sentiment(symbol)
                    scores['sentiment'] = sentiment_score if sentiment_score else 5
                else:
                    scores['sentiment'] = 5
            except:
                scores['sentiment'] = 5
            
            # Calculate weighted final score
            weights = {
                'price': 0.05,
                'volume': 0.15,
                'momentum': 0.20,
                'volatility': 0.10,
                'trend': 0.15,
                'rsi': 0.10,
                'volume_trend': 0.05,
                'ml': 0.10,
                'technical': 0.05,
                'options': 0.025,
                'sentiment': 0.025
            }
            
            final_score = sum(scores.get(k, 0) * weights.get(k, 0) for k in weights)
            
            # Calculate confidence
            confidence = self.calculate_confidence(scores, volume)
            
            # Calculate stop loss and take profit
            atr = self.calculate_atr(df) if df is not None else price * 0.02
            stop_loss = price - (atr * 2) if price > 0 else 0
            take_profit = price + (atr * 3) if price > 0 else 0
            
            # Position size
            position_size = self.calculate_position_size(confidence, scores)
            
            # Generate reasons
            reasons = self.generate_reasons(scores)
            
            # Support/Resistance
            support, resistance = self.calculate_support_resistance(df) if df is not None else ([], [])
            
            return {
                'symbol': symbol,
                'score': final_score,
                'confidence': confidence,
                'price': price,
                'volume': volume,
                'scores': scores,
                'entry_price': price,
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'position_size': position_size,
                'reasons': reasons,
                'support_levels': json.dumps(support),
                'resistance_levels': json.dumps(resistance),
                'metadata': json.dumps({
                    **basic_data,
                    'ml_confidence': ml_confidence,
                    'atr': atr if df is not None else 0
                }),
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.debug(f"Comprehensive analysis error for {symbol}: {e}")
            return None
    
    def calculate_momentum_score(self, df: pd.DataFrame) -> float:
        """Calculate momentum score"""
        if len(df) < 5:
            return 5
        
        # 5-day momentum
        current_price = df.iloc[-1]['close']
        price_5d_ago = df.iloc[-5]['close'] if len(df) >= 5 else current_price
        
        momentum = (current_price - price_5d_ago) / price_5d_ago if price_5d_ago > 0 else 0
        
        if abs(momentum) > 0.10:  # 10% move
            return 10
        elif abs(momentum) > 0.05:  # 5% move
            return 8
        elif abs(momentum) > 0.03:  # 3% move
            return 6
        elif abs(momentum) > 0.01:  # 1% move
            return 4
        else:
            return 2
    
    def calculate_volatility_score(self, df: pd.DataFrame) -> float:
        """Calculate volatility score"""
        if len(df) < 2:
            return 5
        
        # Daily returns
        returns = df['close'].pct_change().dropna()
        
        if len(returns) == 0:
            return 5
        
        volatility = returns.std()
        
        if volatility > 0.04:  # High volatility
            return 8
        elif volatility > 0.02:  # Medium volatility
            return 6
        elif volatility > 0.01:  # Low volatility
            return 4
        else:  # Very low volatility
            return 2
    
    def calculate_trend_score(self, df: pd.DataFrame) -> float:
        """Calculate trend score"""
        if len(df) < 20:
            return 5
        
        # Simple moving averages
        sma_20 = df['close'].rolling(20).mean().iloc[-1]
        sma_5 = df['close'].rolling(5).mean().iloc[-1]
        current_price = df.iloc[-1]['close']
        
        # Bullish trend
        if current_price > sma_5 > sma_20:
            return 8
        elif current_price > sma_20:
            return 6
        # Bearish trend
        elif current_price < sma_5 < sma_20:
            return 2
        elif current_price < sma_20:
            return 4
        else:
            return 5
    
    def calculate_rsi_score(self, df: pd.DataFrame) -> float:
        """Calculate RSI score"""
        if len(df) < 14:
            return 5
        
        # Calculate RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        
        rs = gain / loss if loss.iloc[-1] != 0 else 0
        rsi = 100 - (100 / (1 + rs.iloc[-1]))
        
        # Score based on RSI
        if 30 < rsi < 70:  # Normal range
            return 7
        elif 20 < rsi < 80:  # Slightly extended
            return 5
        else:  # Oversold or overbought
            return 3
    
    def calculate_volume_trend(self, df: pd.DataFrame) -> float:
        """Calculate volume trend score"""
        if len(df) < 5:
            return 5
        
        recent_volume = df['volume'].iloc[-5:].mean()
        older_volume = df['volume'].iloc[-10:-5].mean() if len(df) >= 10 else recent_volume
        
        if older_volume == 0:
            return 5
        
        volume_ratio = recent_volume / older_volume
        
        if volume_ratio > 2.0:  # Volume surge
            return 9
        elif volume_ratio > 1.5:
            return 7
        elif volume_ratio > 1.2:
            return 6
        elif volume_ratio > 0.8:
            return 5
        else:  # Volume declining
            return 3
    
    
    def calculate_support_resistance(self, df: pd.DataFrame) -> Tuple[List[float], List[float]]:
        """Calculate support and resistance levels"""
        try:
            if df is None or len(df) < 3:
                return [], []
            
            # Simple pivot points
            high = df['high'].iloc[-1] if 'high' in df.columns else df['close'].iloc[-1]
            low = df['low'].iloc[-1] if 'low' in df.columns else df['close'].iloc[-1]
            close = df['close'].iloc[-1]
            
            pivot = (high + low + close) / 3
            
            support1 = pivot * 2 - high
            support2 = pivot - (high - low)
            
            resistance1 = pivot * 2 - low
            resistance2 = pivot + (high - low)
            
            return [support2, support1], [resistance1, resistance2]
        except:
            return [], []
    
    def calculate_confidence(self, scores: Dict, volume: int) -> float:
        """Calculate confidence level based on multiple factors"""
        score_values = [s for s in scores.values() if isinstance(s, (int, float))]
        if not score_values:
            return 0.5
        
        avg_score = np.mean(score_values)
        std_score = np.std(score_values)
        
        # Lower confidence if scores are inconsistent
        consistency = max(0, 1 - (std_score / 5))
        
        # Volume factor
        volume_factor = min(1, volume / (self.min_volume * 10)) if self.min_volume > 0 else 0.5
        
        # Score factor
        score_factor = min(1, avg_score / 8)
        
        confidence = (consistency * 0.4 + volume_factor * 0.3 + score_factor * 0.3)
        
        return max(0.3, min(0.9, confidence))
    
    def calculate_position_size(self, confidence: float, scores: Dict) -> float:
        """Calculate position size based on confidence and scores"""
        avg_score = np.mean([s for s in scores.values() if isinstance(s, (int, float))])
        
        # Base position size
        if avg_score >= 7:
            base_size = config.MAX_POSITION_SIZE
        elif avg_score >= 6:
            base_size = (config.MIN_POSITION_SIZE + config.MAX_POSITION_SIZE) / 2
        else:
            base_size = config.MIN_POSITION_SIZE
        
        # Adjust by confidence
        position_size = base_size * confidence
        
        # Apply Kelly criterion if configured
        if hasattr(config, 'KELLY_FRACTION'):
            position_size *= config.KELLY_FRACTION
        
        # Ensure within limits
        return max(config.MIN_POSITION_SIZE, min(config.MAX_POSITION_SIZE, position_size))
    
    def generate_reasons(self, scores: Dict) -> str:
        """Generate trading reasons based on scores"""
        reasons = []
        
        if scores.get('volume', 0) >= 8:
            reasons.append("High volume")
        if scores.get('momentum', 0) >= 6:
            reasons.append("Strong momentum")
        if scores.get('volatility', 0) >= 6:
            reasons.append("Good volatility")
        if scores.get('trend', 0) >= 7:
            reasons.append("Bullish trend")
        if scores.get('volume_trend', 0) >= 7:
            reasons.append("Volume surge")
        if scores.get('ml', 0) >= 7:
            reasons.append("ML bullish")
        if scores.get('technical', 0) >= 7:
            reasons.append("Technical breakout")
        if scores.get('options', 0) >= 7:
            reasons.append("Options flow bullish")
        
        return ", ".join(reasons) if reasons else "Technical setup"
    
    def statistical_selection(self, stocks: List[Dict]) -> List[Dict]:
        """
        Statistical selection of best stocks
        Uses percentile/standard deviation to find top performers
        """
        if not stocks:
            return []
        
        # Extract scores
        scores = np.array([s.get('score', 0) for s in stocks])
        
        # Calculate statistics
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        
        logger.info(f"Score statistics - Mean: {mean_score:.2f}, Std: {std_score:.2f}")
        logger.info(f"Score range: {np.min(scores):.2f} to {np.max(scores):.2f}")
        
        # Calculate z-scores
        z_scores = (scores - mean_score) / std_score if std_score > 0 else scores
        
        # Different selection criteria based on market conditions and number of stocks
        
        # Method 1: Top percentile (dynamic based on number of stocks)
        if len(stocks) > 1000:
            percentile_threshold = 95  # Top 5%
        elif len(stocks) > 500:
            percentile_threshold = 90  # Top 10%
        elif len(stocks) > 100:
            percentile_threshold = 85  # Top 15%
        else:
            percentile_threshold = 80  # Top 20%
        
        threshold_score = np.percentile(scores, percentile_threshold)
        
        # Method 2: Standard deviation threshold
        # Stocks with scores above mean + 1.5 * std
        std_threshold = mean_score + 1.5 * std_score
        
        # Method 3: Absolute score threshold (backup)
        absolute_threshold = 6.0  # Minimum score of 6
        
        # Combine methods - use the one that gives reasonable results
        selected = []
        
        # Try percentile method first
        selected = [s for s in stocks if s.get('score', 0) >= threshold_score]
        
        logger.info(f"Percentile method (P{percentile_threshold}): {len(selected)} stocks above {threshold_score:.2f}")
        
        # If too few, try standard deviation method
        if len(selected) < 10:
            selected = [s for s in stocks if s.get('score', 0) >= std_threshold]
            logger.info(f"Std deviation method (1.5σ): {len(selected)} stocks above {std_threshold:.2f}")
        
        # If still too few, use absolute threshold
        if len(selected) < 10:
            selected = [s for s in stocks if s.get('score', 0) >= absolute_threshold]
            logger.info(f"Absolute threshold method: {len(selected)} stocks above {absolute_threshold:.2f}")
        
        # If still too few, just take top N
        if len(selected) < 10 and len(stocks) >= 10:
            stocks_sorted = sorted(stocks, key=lambda x: x.get('score', 0), reverse=True)
            selected = stocks_sorted[:50]  # Take top 50
            logger.info(f"Fallback: Taking top 50 stocks")
        
        # Additional filters on selected stocks
        selected = [s for s in selected if s.get('confidence', 0) >= 0.4]
        
        # Sort by score
        selected.sort(key=lambda x: x.get('score', 0), reverse=True)
        
        # Log distribution of selected stocks
        if selected:
            selected_scores = [s.get('score', 0) for s in selected]
            logger.info(f"Selected {len(selected)} stocks")
            logger.info(f"Selected score range: {min(selected_scores):.2f} to {max(selected_scores):.2f}")
            
            # Show score distribution
            score_dist = {}
            for score in selected_scores:
                bucket = int(score)
                score_dist[bucket] = score_dist.get(bucket, 0) + 1
            logger.info(f"Score distribution: {score_dist}")
        
        return selected
    
    # ADD these new methods to your EnhancedResearchSystem class

    async def collect_stock_data_batch(self, symbols: List[str]) -> Dict:
        """NEW METHOD - Collect data for multiple symbols in parallel"""
        import asyncio
        
        # Process in batches to respect rate limits
        batch_size = 10
        all_data = {}
        
        for i in range(0, len(symbols), batch_size):
            batch = symbols[i:i+batch_size]
            
            # Create tasks for parallel execution
            tasks = []
            for symbol in batch:
                task = asyncio.create_task(self.collect_stock_data_async(symbol))
                tasks.append(task)
            
            # Wait for batch to complete
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Store results
            for symbol, result in zip(batch, batch_results):
                if not isinstance(result, Exception) and result is not None:
                    all_data[symbol] = result
            
            # Rate limit delay
            await asyncio.sleep(0.1)
            
            # Progress update
            logger.info(f"  Data collection progress: {min(i+batch_size, len(symbols))}/{len(symbols)}")
        
        return all_data

    async def collect_stock_data_async(self, symbol: str) -> Optional[pd.DataFrame]:
        """NEW METHOD - Async wrapper for data collection"""
        try:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, self.get_stock_data, symbol)
        except Exception as e:
            logger.debug(f"Failed to get data for {symbol}: {e}")
            return None
    
    def get_percentile_threshold(self, values: List[float], percentile: float) -> float:
        """Get percentile threshold from values"""
        if not values:
            return 0
        return np.percentile(values, percentile)
    
    # In analyzer_main.py, replace your run_scheduled_scan method:

    async def run_scheduled_scan(self, scan_type: str = "overnight"):
        """Two-phase scan: Technical first, sentiment only for top candidates"""
        try:
            start_time = time.time()
            logger.info(f"Starting {scan_type} scan - Two-phase approach")
            
            # PHASE 1: Technical Analysis Only (No Sentiment)
            logger.info("="*60)
            logger.info("PHASE 1: TECHNICAL ANALYSIS (all stocks)")
            logger.info("="*60)
            
            # Get universe
            universe = await self.get_dynamic_universe()
            logger.info(f"Universe contains {len(universe)} stocks")
            
            # Analyze market conditions
            await self.analyze_market_conditions()
            
            # Collect data for all stocks
            logger.info("Collecting market data...")
            data_start = time.time()
            stocks_with_data = await self.collect_stock_data_batch(universe)
            data_time = time.time() - data_start
            logger.info(f"Data collection complete: {len(stocks_with_data)} stocks in {data_time:.1f}s")
            
            # Quick analysis WITHOUT sentiment
            logger.info("Running technical analysis (no sentiment)...")
            analysis_start = time.time()
            
            all_analyses = []
            for i, (symbol, df) in enumerate(stocks_with_data.items()):
                if df is None or df.empty:
                    continue
                    
                # Quick analysis - NO SENTIMENT
                analysis = await self.analyze_stock_without_sentiment(symbol, df)
                if analysis:
                    all_analyses.append(analysis)
                
                # Progress update
                if (i + 1) % 500 == 0:
                    logger.info(f"  Analyzed {i + 1}/{len(stocks_with_data)} stocks")
            
            phase1_time = time.time() - analysis_start
            logger.info(f"Phase 1 complete: {len(all_analyses)} stocks analyzed in {phase1_time:.1f}s")
            
            # Select top 100 by technical scores
            top_100 = sorted(all_analyses, key=lambda x: x.score, reverse=True)[:100]
            logger.info(f"Selected top 100 stocks by technical scores")
            
            # PHASE 2: Add Sentiment Analysis to Top 100
            logger.info("="*60)
            logger.info("PHASE 2: SENTIMENT ANALYSIS (top 100 only)")
            logger.info("="*60)
            
            sentiment_start = time.time()
            final_candidates = []
            
            for i, stock in enumerate(top_100):
                # Get sentiment for this stock
                if self.sentiment:
                    try:
                        sentiment_result = self.sentiment.analyze(stock.symbol)
                        stock.sentiment_score = sentiment_result.get('score', 5.0)
                        articles = sentiment_result.get('articles_analyzed', 0)
                        
                        # Recalculate final score with sentiment
                        stock.score = self.calculate_final_score_with_sentiment(stock)
                        
                        logger.info(f"  {i+1}/100: {stock.symbol} - Sentiment: {stock.sentiment_score:.1f} ({articles} articles), Final: {stock.score:.2f}")
                    except Exception as e:
                        logger.debug(f"Sentiment failed for {stock.symbol}: {e}")
                        stock.sentiment_score = 5.0
                
                final_candidates.append(stock)
            
            sentiment_time = time.time() - sentiment_start
            logger.info(f"Sentiment analysis complete in {sentiment_time:.1f}s")
            
            # PHASE 3: Final Selection
            logger.info("="*60)
            logger.info("PHASE 3: FINAL SELECTION")
            logger.info("="*60)
            
            # Sort by final score and select top 40-50
            final_selected = sorted(final_candidates, key=lambda x: x.score, reverse=True)[:40]
            
            # Store results
            await self.store_scan_results(final_selected, scan_type)
            
            # Summary
            total_time = time.time() - start_time
            logger.info("="*60)
            logger.info("SCAN COMPLETE")
            logger.info(f"  Phase 1 (Technical): {phase1_time:.1f}s")
            logger.info(f"  Phase 2 (Sentiment): {sentiment_time:.1f}s")
            logger.info(f"  Total Time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
            logger.info(f"  Stocks Scanned: {len(universe)}")
            logger.info(f"  Stocks Analyzed: {len(all_analyses)}")
            logger.info(f"  Top 100 Selected: {len(top_100)}")
            logger.info(f"  Final Selection: {len(final_selected)}")
            logger.info("="*60)
            
            # Display top 10
            logger.info("\nTOP 10 STOCKS:")
            for i, stock in enumerate(final_selected[:10], 1):
                logger.info(f"{i:2}. {stock.symbol:5} Score: {stock.score:.2f} "
                        f"(Tech: {stock.technical_score:.1f}, "
                        f"ML: {stock.ml_score:.1f}, "
                        f"Sent: {stock.sentiment_score:.1f})")
            
            return final_selected
            
        except Exception as e:
            logger.error(f"Scan error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return []

    async def analyze_stock_without_sentiment(self, symbol: str, df: pd.DataFrame) -> Optional[StockAnalysis]:
        """Fast analysis without sentiment API calls"""
        try:
            scores_dict = {}
            reasons = []
            
            # Technical analysis
            if self.technical and df is not None:
                tech_result = self.technical.analyze(symbol, df)
                scores_dict['technical'] = tech_result.get('score', 5.0)
                if 'signals' in tech_result:
                    reasons.extend([s[0] for s in tech_result.get('signals', [])][:2])
            
            # Quantitative analysis
            if self.quant and df is not None:
                quant_result = self.quant.analyze(symbol, df)
                scores_dict['quant'] = quant_result.get('score', 5.0)
            
            # ML prediction
            if self.ml_predictor and df is not None:
                ml_result = self.ml_predictor.predict(symbol, df)
                scores_dict['ml'] = ml_result.get('prediction', 0.5) * 10
            
            # LSTM prediction
            if self.lstm_predictor and df is not None:
                lstm_result = self.lstm_predictor.predict(symbol, df)
                scores_dict['lstm'] = lstm_result.get('score', 5.0)
            
            # Calculate score WITHOUT sentiment
            weights = {
                'technical': 0.30,
                'quant': 0.25,
                'ml': 0.25,
                'lstm': 0.20
            }
            
            score = sum(scores_dict.get(k, 5.0) * weights[k] for k in weights)
            
            # Get current price info
            current_price = df['close'].iloc[-1] if len(df) > 0 else 0
            atr = self.calculate_atr(df) if len(df) > 20 else current_price * 0.02
            
            return StockAnalysis(
                symbol=symbol,
                score=score,
                confidence=0.7,
                entry_price=current_price,
                stop_loss=current_price - (atr * 2),
                take_profit=current_price + (atr * 3),
                position_size=1000,
                reasons=reasons[:3] if reasons else ["Technical setup"],
                technical_score=scores_dict.get('technical', 5.0),
                ml_score=scores_dict.get('ml', 5.0),
                sentiment_score=5.0,  # Default, will update in phase 2
                lstm_score=scores_dict.get('lstm', 5.0),
                quant_score=scores_dict.get('quant', 5.0),
                timestamp=datetime.now()
            )
            
        except Exception as e:
            logger.debug(f"Error analyzing {symbol}: {e}")
            return None
        
    async def research_overnight(self):
        """Complete overnight research with all analysis phases"""
        logger.info("=" * 80)
        logger.info("STARTING COMPREHENSIVE OVERNIGHT RESEARCH")
        
        # Phase 1: Technical scan of ALL stocks
        all_stocks = await self.scan_market_wide()
        
        # Phase 2: Deep analysis of TOP 200 (not 100)
        TOP_STOCKS_FOR_SENTIMENT = 200  # Increased from 100
        
        top_stocks = sorted(all_stocks, key=lambda x: x['technical_score'], reverse=True)[:TOP_STOCKS_FOR_SENTIMENT]
        
        for i, stock in enumerate(top_stocks, 1):
            symbol = stock['symbol']
            
            # 1. News Sentiment (sentiment_aggregator)
            if self.sentiment:  # This is sentiment_aggregator
                try:
                    news_result = await self.sentiment.analyze(symbol)
                    stock['news_sentiment'] = news_result.get('score', 50) / 10
                    stock['news_articles'] = news_result.get('articles_analyzed', 0)
                except:
                    stock['news_sentiment'] = 5.0
                    stock['news_articles'] = 0
            
            # 2. Reddit Sentiment (reddit_sentiment) - MAKE SURE THIS RUNS
            if self.reddit_analyzer:
                try:
                    logger.info(f"  Getting Reddit sentiment for {symbol}...")
                    reddit_result = self.reddit_analyzer.analyze_stock(symbol, limit=30)
                    stock['reddit_sentiment'] = reddit_result['score'] / 10
                    stock['reddit_mentions'] = reddit_result['mentions']
                    
                    # Log if found mentions
                    if reddit_result['mentions'] > 0:
                        logger.info(f"  ✅ {symbol}: Reddit score {stock['reddit_sentiment']:.1f} ({reddit_result['mentions']} mentions)")
                except Exception as e:
                    logger.error(f"  ❌ Reddit failed for {symbol}: {e}")
                    stock['reddit_sentiment'] = 5.0
                    stock['reddit_mentions'] = 0
            
            # 3. Combined sentiment score
            # Weight: 60% news, 40% reddit
            if stock.get('news_articles', 0) > 0 and stock.get('reddit_mentions', 0) > 0:
                # Both sources available
                stock['combined_sentiment'] = (
                    stock['news_sentiment'] * 0.6 + 
                    stock['reddit_sentiment'] * 0.4
                )
            elif stock.get('news_articles', 0) > 0:
                # Only news
                stock['combined_sentiment'] = stock['news_sentiment']
            elif stock.get('reddit_mentions', 0) > 0:
                # Only reddit
                stock['combined_sentiment'] = stock['reddit_sentiment']
            else:
                # No sentiment data
                stock['combined_sentiment'] = 5.0
            
            # Update overall score
            stock['final_score'] = self.calculate_final_score(stock)
            
            # Log progress every 10 stocks
            if i % 10 == 0:
                logger.info(f"  Completed {i}/{TOP_STOCKS_FOR_SENTIMENT} sentiment analysis")
        
        # Sort by final score
        final_rankings = sorted(top_stocks, key=lambda x: x['final_score'], reverse=True)
        
        # Save to database
        await self.save_research_results(final_rankings)
        
        return final_rankings

    def calculate_final_score_with_sentiment(self, stock: StockAnalysis) -> float:
        """Recalculate score including sentiment"""
        # New weights with sentiment included
        weights = {
            'technical': 0.25,
            'quant': 0.20,
            'ml': 0.20,
            'lstm': 0.15,
            'sentiment': 0.20
        }
        
        scores = {
            'technical': stock.technical_score,
            'quant': stock.quant_score,
            'ml': stock.ml_score,
            'lstm': stock.lstm_score,
            'sentiment': stock.sentiment_score
        }
        
        return sum(scores.get(k, 5.0) * weights[k] for k in weights)

    def calculate_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate Average True Range"""
        if df is None or len(df) < period:
            return 0
        
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean().iloc[-1]
        
        return atr if not pd.isna(atr) else close.iloc[-1] * 0.02
    
    def send_pdt_alert(self, symbol: str, action: str, reason: str):
        """Alert when PDT rules are violated"""
        if not config.SEND_PDT_WARNINGS:
            return
        
        subject = f"⚠️ PDT VIOLATION: {symbol}"
        body = f"""
        PDT Rule Violation Detected:
        
        Symbol: {symbol}
        Action: {action}
        Reason: {reason}
        Day Trades This Week: {self.day_trades_count}
        Account Value: ${self.total_equity:.2f}
        
        This trade may result in PDT restrictions.
        """
        
        self.send_email(subject, body)
    
    async def select_trades(self, candidates: List[Dict]) -> List[Dict]:
        """Select only the absolute best trades for small account"""
        # Sort by score
        sorted_candidates = sorted(
            candidates,
            key=lambda x: x['score'] * x['confidence'],
            reverse=True
        )
        
        selected = []
        for candidate in sorted_candidates:
            # Only take 7.5+ scores
            if candidate['score'] < config.MIN_RESEARCH_SCORE:
                break
            
            # Check if it's worth PDT violation
            if len(selected) >= config.MAX_POSITIONS:
                if config.should_override_pdt(candidate['score']):
                    # Replace weakest position
                    selected[-1] = candidate
            else:
                selected.append(candidate)
        
        return selected[:config.MAX_POSITIONS]
    
    def save_to_watchlist(self, stocks: List[Dict]):
        """Save selected stocks to database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Clear old watchlist
            cursor.execute("DELETE FROM watchlist")
            
            # Insert new stocks
            for stock in stocks:
                cursor.execute('''
                    INSERT OR REPLACE INTO watchlist 
                    (symbol, score, confidence, entry_price, stop_loss, 
                     take_profit, position_size, reasons, metadata, 
                     volume, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    stock['symbol'],
                    stock['score'],
                    stock['confidence'],
                    stock['entry_price'],
                    stock['stop_loss'],
                    stock['take_profit'],
                    stock['position_size'],
                    stock['reasons'],
                    stock.get('metadata', '{}'),
                    stock.get('volume', 0),
                    stock['timestamp']
                ))
            
            conn.commit()
            conn.close()
            
            logger.info(f"Saved {len(stocks)} stocks to watchlist")
            
        except Exception as e:
            logger.error(f"Failed to save to database: {e}")
    
    def save_scan_history(self, scan_type: str, stocks_scanned: int, stocks_selected: int, 
                         duration: float, results: List[Dict]):
        """Save scan history to database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            avg_score = np.mean([r.get('score', 0) for r in results]) if results else 0
            max_score = max([r.get('score', 0) for r in results]) if results else 0
            
            cursor.execute('''
                INSERT INTO scan_history 
                (scan_type, stocks_scanned, stocks_selected, duration_minutes, 
                 avg_score, max_score, market_conditions)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                scan_type,
                stocks_scanned,
                stocks_selected,
                duration,
                avg_score,
                max_score,
                json.dumps(self.market_conditions)
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Failed to save scan history: {e}")
    
    async def monitor_intraday(self):
        """Monitor stocks during market hours"""
        try:
            # Get current watchlist
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT symbol, entry_price, stop_loss, take_profit FROM watchlist")
            watchlist = cursor.fetchall()
            conn.close()
            
            if not watchlist:
                return
            
            logger.info(f"Monitoring {len(watchlist)} stocks intraday")
            
            for symbol, entry_price, stop_loss, take_profit in watchlist:
                try:
                    # Get current price
                    request = StockLatestTradeRequest(symbol_or_symbols=symbol)
                    trade = self.data_client.get_stock_latest_trade(request)
                    
                    if symbol in trade:
                        current_price = trade[symbol].price
                        
                        # Check for alerts
                        alert_type = None
                        if current_price <= stop_loss:
                            alert_type = 'stop_loss'
                        elif current_price >= take_profit:
                            alert_type = 'take_profit'
                        elif abs(current_price - entry_price) / entry_price > 0.02:
                            alert_type = 'price_move'
                        
                        if alert_type:
                            # Quick technical check
                            df = await self.market_data.get_stock_data_async(symbol, days=5)
                            rsi = self.calculate_rsi(df) if df is not None else 50
                            momentum = (current_price - entry_price) / entry_price
                            
                            # Save monitoring data
                            self.save_monitoring_alert(
                                symbol, current_price, 0, rsi, 
                                abs(momentum), momentum, alert_type
                            )
                            
                            logger.info(f"Alert: {symbol} {alert_type} @ ${current_price:.2f}")
                
                except Exception as e:
                    logger.debug(f"Monitoring error for {symbol}: {e}")
                
                await asyncio.sleep(0.1)  # Small delay between symbols
            
        except Exception as e:
            logger.error(f"Intraday monitoring error: {e}")
    
    def calculate_rsi(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate RSI for monitoring"""
        if df is None or len(df) < period:
            return 50.0
        
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        if loss.iloc[-1] == 0:
            return 100.0
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi.iloc[-1] if not pd.isna(rsi.iloc[-1]) else 50.0
    
    def save_monitoring_alert(self, symbol: str, price: float, volume: int, 
                             rsi: float, signal_strength: float, momentum: float, 
                             alert_type: str):
        """Save monitoring alert to database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO intraday_monitoring 
                (symbol, price, volume, rsi, signal_strength, momentum, alert_type, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                symbol, price, volume, rsi, signal_strength, momentum,
                alert_type, datetime.now().isoformat()
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.debug(f"Failed to save monitoring alert: {e}")

    async def get_market_sentiment(self) -> float:
        """Get overall market sentiment without hardcoding symbols"""
        try:
            if not self.sentiment:
                return 5.0
            
            # Use recently analyzed stocks if available
            if hasattr(self, 'all_stock_scores') and self.all_stock_scores:
                # Sample from recently analyzed stocks
                sample_size = min(10, len(self.all_stock_scores))
                sample_stocks = random.sample(self.all_stock_scores, sample_size)
                sentiments = []
                for symbol, _ in sample_stocks:
                    try:
                        result = self.sentiment.analyze(symbol)
                        sentiments.append(result.get('score', 5.0))
                    except:
                        pass
                return np.mean(sentiments) if sentiments else 5.0
            
            # Use current universe if available
            elif hasattr(self, 'current_universe') and self.current_universe:
                sample_size = min(5, len(self.current_universe))
                sample_symbols = random.sample(self.current_universe, sample_size)
                sentiments = []
                for symbol in sample_symbols:
                    try:
                        result = self.sentiment.analyze(symbol)
                        sentiments.append(result.get('score', 5.0))
                    except:
                        pass
                return np.mean(sentiments) if sentiments else 5.0
            
            return 5.0
            
        except Exception as e:
            logger.debug(f"Market sentiment error: {e}")
            return 5.0

    async def get_market_trend_from_universe(self) -> str:
        """Get market trend by sampling universe stocks"""
        try:
            # Sample stocks from universe
            sample_stocks = []
            if hasattr(self, 'current_universe') and self.current_universe:
                sample_size = min(20, len(self.current_universe))
                sample_stocks = random.sample(self.current_universe, sample_size)
            elif hasattr(self, 'selected_stocks') and self.selected_stocks:
                sample_stocks = self.selected_stocks[:20]
            else:
                # Get a fresh sample from market universe
                universe = await self.get_dynamic_universe()
                sample_stocks = universe[:20] if universe else []
            
            if not sample_stocks:
                return 'neutral'
            
            bullish_count = 0
            bearish_count = 0
            
            for symbol in sample_stocks:
                try:
                    if self.market_data:
                        df = await self.market_data.get_stock_data_async(symbol, days=20)
                        if df is not None and len(df) >= 20:
                            sma_20 = df['close'].rolling(20).mean().iloc[-1]
                            current = df['close'].iloc[-1]
                            
                            if current > sma_20 * 1.01:
                                bullish_count += 1
                            elif current < sma_20 * 0.99:
                                bearish_count += 1
                except:
                    continue
            
            # Determine trend based on counts
            total = bullish_count + bearish_count
            if total > 0:
                bullish_ratio = bullish_count / total
                if bullish_ratio > 0.7:
                    return 'strong_bullish'
                elif bullish_ratio > 0.55:
                    return 'bullish'
                elif bullish_ratio < 0.3:
                    return 'strong_bearish'
                elif bullish_ratio < 0.45:
                    return 'bearish'
            
            return 'neutral'
            
        except Exception as e:
            logger.debug(f"Market trend error: {e}")
            return 'neutral'

    async def calculate_market_breadth(self) -> float:
        """Calculate market breadth from universe stocks"""
        try:
            # Use existing analyzed stocks or sample from universe
            sample_stocks = []
            if hasattr(self, 'all_stock_scores') and self.all_stock_scores:
                # Use recently analyzed stocks
                sample_stocks = [s[0] for s in self.all_stock_scores[:50]]
            elif hasattr(self, 'current_universe') and self.current_universe:
                sample_size = min(30, len(self.current_universe))
                sample_stocks = random.sample(self.current_universe, sample_size)
            else:
                return 0.5
            
            above_ma = 0
            total = 0
            
            for symbol in sample_stocks:
                try:
                    await self.rate_limiter.acquire()
                    if self.market_data:
                        df = await self.market_data.get_stock_data_async(symbol, days=20)
                        
                        if df is not None and len(df) >= 20:
                            sma_20 = df['close'].rolling(20).mean().iloc[-1]
                            current = df['close'].iloc[-1]
                            if current > sma_20:
                                above_ma += 1
                            total += 1
                except:
                    continue
            
            if total > 0:
                return above_ma / total
            
            return 0.5  # Neutral if no data
            
        except Exception as e:
            logger.debug(f"Market breadth error: {e}")
            return 0.5

    async def get_market_volatility(self) -> float:
        """Calculate market volatility from universe stocks"""
        try:
            # Sample from universe
            sample_stocks = []
            if hasattr(self, 'current_universe') and self.current_universe:
                sample_size = min(20, len(self.current_universe))
                sample_stocks = random.sample(self.current_universe, sample_size)
            elif hasattr(self, 'selected_stocks') and self.selected_stocks:
                sample_stocks = self.selected_stocks[:20]
            
            if not sample_stocks:
                return 20.0  # Default volatility
            
            volatilities = []
            
            for symbol in sample_stocks:
                try:
                    if self.market_data:
                        df = await self.market_data.get_stock_data_async(symbol, days=20)
                        if df is not None and len(df) > 2:
                            returns = df['close'].pct_change().dropna()
                            if len(returns) > 0:
                                volatility = returns.std() * np.sqrt(252) * 100  # Annualized
                                volatilities.append(volatility)
                except:
                    continue
            
            if volatilities:
                # Average volatility as proxy for VIX
                avg_vol = np.mean(volatilities)
                # Scale to VIX-like range (typically 10-40)
                return min(40, max(10, avg_vol))
            
            return 20.0  # Default VIX-like value
            
        except Exception as e:
            logger.debug(f"Volatility calculation error: {e}")
            return 20.0

    async def analyze_market_conditions(self):
        """Analyze overall market conditions dynamically"""
        logger.info("Analyzing market conditions...")
        
        try:
            conditions = {}
            
            # Get market volatility (VIX proxy)
            conditions['vix'] = await self.get_market_volatility()
            
            # Get overall market trend
            conditions['market_trend'] = await self.get_market_trend_from_universe()
            
            # Get market breadth
            conditions['market_breadth'] = await self.calculate_market_breadth()
            
            # Market sentiment from news
            conditions['market_sentiment'] = await self.get_market_sentiment()
            
            # Calculate Fear & Greed index
            conditions['fear_greed_index'] = self.calculate_fear_greed(conditions)
            
            # Determine risk level based on volatility
            if conditions['vix'] > 30:
                conditions['risk_level'] = 'high'
            elif conditions['vix'] > 20:
                conditions['risk_level'] = 'medium'
            else:
                conditions['risk_level'] = 'low'
            
            # Sector rotation analysis
            conditions['sector_rotation'] = await self.analyze_sector_rotation_dynamic()
            
            # Store conditions
            self.market_conditions = conditions
            self.save_market_conditions(conditions)
            
            logger.info(f"Market conditions: VIX={conditions['vix']:.2f}, "
                    f"Risk={conditions['risk_level']}, "
                    f"Trend={conditions['market_trend']}, "
                    f"Breadth={conditions['market_breadth']:.2%}")
            
            return conditions
            
        except Exception as e:
            logger.error(f"Market conditions error: {e}")
            # Return neutral conditions on error
            return {
                'vix': 20.0,
                'market_trend': 'neutral',
                'market_breadth': 0.5,
                'market_sentiment': 5.0,
                'fear_greed_index': 50.0,
                'risk_level': 'medium',
                'sector_rotation': {}
            }

    async def analyze_sector_rotation_dynamic(self) -> Dict:
        """Analyze sector rotation by grouping stocks dynamically"""
        try:
            sector_performance = {}
            
            # If we have analyzed stocks with sectors
            if hasattr(self, 'all_stock_scores') and self.all_stock_scores:
                # Group by first letter as proxy for sector diversity
                # Or use actual sector data if available in your data
                letter_groups = {}
                
                for symbol, score in self.all_stock_scores[:100]:  # Sample top 100
                    first_letter = symbol[0] if symbol else 'Z'
                    if first_letter not in letter_groups:
                        letter_groups[first_letter] = []
                    letter_groups[first_letter].append(score)
                
                # Calculate average performance per group
                for letter, scores in letter_groups.items():
                    if scores:
                        avg_score = np.mean(scores)
                        # Convert to performance percentage
                        performance = (avg_score - 5.0) * 2  # Convert 0-10 score to percentage
                        sector_performance[f"Group_{letter}"] = performance
            
            return sector_performance
            
        except Exception as e:
            logger.debug(f"Sector rotation error: {e}")
            return {}

    def calculate_fear_greed(self, conditions: Dict) -> float:
        """Calculate Fear & Greed index from market conditions"""
        score = 50  # Start neutral
        
        # VIX/Volatility component (0-100 scale)
        vix = conditions.get('vix', 20)
        if vix < 15:
            score += 20  # Low volatility = greed
        elif vix < 20:
            score += 10
        elif vix > 30:
            score -= 20  # High volatility = fear
        elif vix > 25:
            score -= 10
        
        # Market trend component
        trend = conditions.get('market_trend', 'neutral')
        if 'strong_bullish' in trend:
            score += 20
        elif 'bullish' in trend:
            score += 10
        elif 'strong_bearish' in trend:
            score -= 20
        elif 'bearish' in trend:
            score -= 10
        
        # Market breadth component
        breadth = conditions.get('market_breadth', 0.5)
        breadth_adjustment = (breadth - 0.5) * 40  # -20 to +20
        score += breadth_adjustment
        
        # Sentiment component
        sentiment = conditions.get('market_sentiment', 5.0)
        sentiment_adjustment = (sentiment - 5.0) * 4  # -20 to +20
        score += sentiment_adjustment
        
        # Ensure score is within 0-100 range
        return max(0, min(100, score))
    
    
    async def get_vix(self) -> float:
        """Get VIX value"""
        try:
            await self.rate_limiter.acquire()
            
            # Try to get VIX directly or use UVXY as proxy
            for symbol in ['VIX', 'UVXY', 'VIXY']:
                try:
                    request = StockLatestQuoteRequest(symbol_or_symbols=symbol)
                    quotes = self.data_client.get_stock_latest_quote(request)
                    
                    if symbol in quotes:
                        price = float(quotes[symbol].ask_price)
                        # Adjust for UVXY/VIXY
                        if symbol != 'VIX':
                            price = price * 0.5  # Approximate adjustment
                        return price
                except:
                    continue
            
        except Exception as e:
            logger.debug(f"VIX error: {e}")
        
        return 20.0  # Default VIX
    
    async def get_spy_trend(self) -> str:
        """Get SPY trend"""
        try:
            if self.market_data:
                df = await self.market_data.get_stock_data_async('SPY', days=20)
                
                if df is not None and not df.empty and len(df) >= 20:
                    sma_20 = df['close'].rolling(20).mean().iloc[-1]
                    sma_50 = df['close'].rolling(min(50, len(df))).mean().iloc[-1]
                    current = df['close'].iloc[-1]
                    
                    if current > sma_20 * 1.02 and sma_20 > sma_50:
                        return 'strong_bullish'
                    elif current > sma_20:
                        return 'bullish'
                    elif current < sma_20 * 0.98 and sma_20 < sma_50:
                        return 'strong_bearish'
                    elif current < sma_20:
                        return 'bearish'
                    
        except Exception as e:
            logger.debug(f"SPY trend error: {e}")
        
        return 'neutral'
    
    async def get_market_breadth(self) -> float:
        """Get market breadth indicator"""
        try:
            # Sample a few stocks to estimate breadth
            sample_symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA']
            above_ma = 0
            total = 0
            
            for symbol in sample_symbols:
                try:
                    await self.rate_limiter.acquire()
                    if self.market_data:
                        df = await self.market_data.get_stock_data_async(symbol, days=20)
                        
                        if df is not None and len(df) >= 20:
                            sma_20 = df['close'].rolling(20).mean().iloc[-1]
                            current = df['close'].iloc[-1]
                            if current > sma_20:
                                above_ma += 1
                            total += 1
                except:
                    continue
            
            if total > 0:
                return above_ma / total
                
        except Exception as e:
            logger.debug(f"Market breadth error: {e}")
        
        return 0.5  # Neutral breadth
    
    
    def save_market_conditions(self, conditions: Dict):
        """Save market conditions to database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO market_conditions 
                (vix, spy_trend, market_breadth, market_sentiment, fear_greed_index,
                 sector_rotation, risk_level, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                conditions.get('vix', 20),
                conditions.get('spy_trend', 'neutral'),
                conditions.get('market_breadth', 0.5),
                conditions.get('market_sentiment', 5.0),
                conditions.get('fear_greed_index', 50),
                json.dumps(conditions.get('sector_rotation', {})),
                conditions.get('risk_level', 'medium'),
                datetime.now().isoformat()
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Failed to save market conditions: {e}")
    
    def log_daily_performance(self):
        """Log daily performance metrics"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO performance_metrics 
                (date, total_scans, stocks_analyzed, stocks_selected, 
                 avg_score, success_rate, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                datetime.now().date(),
                self.stats['scans_completed'],
                self.stats['stocks_analyzed'],
                self.stats['stocks_selected'],
                self.stats['avg_score'],
                self.stats['win_rate'],
                datetime.now().isoformat()
            ))
            
            conn.commit()
            conn.close()
            
            # Reset daily counters
            self.stats['scans_completed'] = 0
            self.stats['stocks_analyzed'] = 0
            self.stats['stocks_selected'] = 0
            
            logger.info("Daily performance logged and counters reset")
            
        except Exception as e:
            logger.error(f"Failed to log daily performance: {e}")

    async def run_market_analysis(self):
        """
        Main market analysis loop for $2000 swing trading
        Runs comprehensive scans at specific times, continuous monitoring in between
        """
        logger.info("=" * 80)
        logger.info("MARKET ANALYSIS STARTED - $2000 AGGRESSIVE MODE")
        logger.info("=" * 80)
        
        last_full_scan = None
        last_quick_scan = None
        
        while self.running:
            try:
                current_time = datetime.now(self.et_tz)
                hour = current_time.hour
                minute = current_time.minute
                weekday = current_time.weekday()  # 0=Monday, 4=Friday
                
                # Skip weekends
                if weekday > 4:
                    logger.info("Weekend - sleeping...")
                    await asyncio.sleep(3600)  # Sleep 1 hour
                    continue
                
                # ========== OVERNIGHT COMPREHENSIVE SCAN (4 AM) ==========
                if hour == 4 and minute < 5:
                    if not last_full_scan or (current_time - last_full_scan).seconds > 3600:
                        logger.info("🌙 STARTING OVERNIGHT COMPREHENSIVE SCAN...")
                        
                        # 1. Clear old watchlist
                        self.clear_old_watchlist()
                        
                        # 2. Get universe of stocks
                        universe = await self.get_stock_universe()
                        logger.info(f"Universe: {len(universe)} stocks")
                        
                        # 3. Quick filter for best candidates
                        candidates = []
                        for symbol in universe[:500]:  # Limit to 500 for speed
                            try:
                                # Quick pre-filter
                                quick_score = await self.quick_score_stock(symbol)
                                if quick_score > 6.0:
                                    candidates.append(symbol)
                            except:
                                continue
                        
                        logger.info(f"Candidates after quick filter: {len(candidates)}")
                        
                        # 4. Deep analysis on top candidates
                        analyzed_stocks = []
                        for symbol in candidates[:50]:  # Deep analysis on top 50
                            try:
                                analysis = await self.deep_analyze_stock(symbol)
                                if analysis['score'] >= 7.5:  # Only 7.5+ for $2000
                                    analyzed_stocks.append(analysis)
                                    logger.info(f"✅ {symbol}: Score={analysis['score']:.1f}")
                            except Exception as e:
                                logger.error(f"Analysis failed for {symbol}: {e}")
                        
                        # 5. Rank and select final watchlist
                        analyzed_stocks.sort(key=lambda x: x['score'] * x['confidence'], reverse=True)
                        
                        # 6. Save to database
                        for stock in analyzed_stocks[:10]:  # Top 10 only
                            self.save_to_watchlist(stock)
                        
                        logger.info(f"📊 Watchlist updated: {len(analyzed_stocks[:10])} stocks")
                        last_full_scan = current_time
                
                # ========== PRE-MARKET SCAN (8:30 AM) ==========
                elif hour == 8 and minute >= 25 and minute < 35:
                    if not last_quick_scan or (current_time - last_quick_scan).seconds > 3600:
                        logger.info("📈 PRE-MARKET MOMENTUM SCAN...")
                        
                        # Check pre-market movers
                        watchlist = self.load_watchlist()
                        
                        for stock in watchlist:
                            try:
                                # Get pre-market data
                                premarket_data = await self.get_premarket_data(stock['symbol'])
                                
                                if premarket_data['volume_surge'] > 2.0:  # 2x normal volume
                                    stock['premarket_signal'] = True
                                    stock['urgency'] = 'high'
                                    self.update_watchlist_item(stock)
                                    
                                    logger.info(f"🔥 Pre-market surge: {stock['symbol']} "
                                            f"Vol={premarket_data['volume_surge']:.1f}x")
                            except:
                                continue
                        
                        last_quick_scan = current_time
                
                # ========== MARKET OPEN SCAN (9:45 AM) ==========
                elif hour == 9 and minute >= 40 and minute < 50:
                    if not last_quick_scan or (current_time - last_quick_scan).seconds > 1800:
                        logger.info("🔔 MARKET OPEN SCAN...")
                        
                        # Look for opening range breakouts
                        watchlist = self.load_watchlist()
                        signals = []
                        
                        for stock in watchlist[:5]:  # Check top 5
                            try:
                                signal = await self.check_opening_range_breakout(stock['symbol'])
                                if signal and signal['strength'] > 0.7:
                                    signals.append({
                                        'symbol': stock['symbol'],
                                        'action': 'buy',
                                        'score': stock['score'] * signal['strength'],
                                        'confidence': stock['confidence'],
                                        'entry_price': signal['entry_price'],
                                        'stop_loss': signal['stop_loss'],
                                        'take_profit': signal['take_profit']
                                    })
                            except:
                                continue
                        
                        # Send signals to executor
                        if signals:
                            self.send_signals_to_executor(signals)
                        
                        last_quick_scan = current_time
                
                # ========== CONTINUOUS MONITORING (Market Hours) ==========
                elif hour >= 9 and hour < 16:
                    # Monitor existing watchlist every 5 minutes
                    if current_time.minute % 5 == 0:
                        await self.monitor_watchlist()
                    
                    # Quick news check every 10 minutes
                    if current_time.minute % 10 == 0:
                        await self.check_breaking_news()
                    
                    # Look for sudden opportunities every 15 minutes
                    if current_time.minute % 15 == 0:
                        await self.scan_for_opportunities()
                
                # ========== POWER HOUR SCAN (3 PM) ==========
                elif hour == 15 and minute < 10:
                    if not last_quick_scan or (current_time - last_quick_scan).seconds > 3600:
                        logger.info("⚡ POWER HOUR SCAN...")
                        
                        watchlist = self.load_watchlist()
                        
                        for stock in watchlist:
                            try:
                                # Check for end-of-day momentum
                                momentum = await self.check_eod_momentum(stock['symbol'])
                                
                                if momentum > 0.02:  # 2% move
                                    logger.info(f"💪 Power hour momentum: {stock['symbol']} {momentum:.1%}")
                                    
                                    # Consider for next day gap play
                                    stock['gap_play_candidate'] = True
                                    self.update_watchlist_item(stock)
                            except:
                                continue
                        
                        last_quick_scan = current_time
                
                # ========== END OF DAY ANALYSIS (3:45 PM) ==========
                elif hour == 15 and minute >= 45:
                    if not last_quick_scan or (current_time - last_quick_scan).seconds > 3600:
                        logger.info("🌅 END OF DAY ANALYSIS...")
                        
                        # Prepare for next day
                        await self.prepare_overnight_positions()
                        
                        # Generate daily report
                        self.generate_daily_report()
                        
                        last_quick_scan = current_time
                
                # ========== AFTER HOURS SCAN (4:30 PM) ==========
                elif hour == 16 and minute >= 25 and minute < 35:
                    if not last_quick_scan or (current_time - last_quick_scan).seconds > 3600:
                        logger.info("🌃 AFTER HOURS SCAN...")
                        
                        # Check for after-hours movers
                        await self.scan_after_hours_activity()
                        
                        last_quick_scan = current_time
                
                # Sleep interval based on market hours
                if hour >= 9 and hour < 16:
                    await asyncio.sleep(60)  # 1 minute during market
                else:
                    await asyncio.sleep(300)  # 5 minutes outside market
                    
            except Exception as e:
                logger.error(f"Market analysis error: {e}")
                await asyncio.sleep(60)



    def calculate_position_size(self, score: float) -> float:
        """Calculate position size based on score"""
        account_value = config.INITIAL_CAPITAL
        if score >= 9.0:
            return 0.45 * account_value  # 45% for top scores
        elif score >= 8.0:
            return 0.40 * account_value  # 40% for good scores
        elif score >= 7.0:
            return 0.35 * account_value  # 35% for minimum scores
        else:
            return 0  # Don't trade below 7.0


    async def monitor_watchlist(self):
        """Monitor watchlist stocks for signals"""
        try:
            watchlist = self.load_watchlist()
            
            for stock in watchlist[:5]:  # Monitor top 5
                symbol = stock['symbol']
                
                # Get current price
                current_price = self.market_data.get_current_price(symbol)
                
                # Check if price hit entry zone
                if abs(current_price - stock['entry_price']) / stock['entry_price'] < 0.02:
                    # Within 2% of entry
                    signal = {
                        'symbol': symbol,
                        'action': 'buy',
                        'score': stock['score'],
                        'confidence': stock['confidence'],
                        'entry_price': current_price,
                        'stop_loss': stock['stop_loss'],
                        'take_profit': stock['take_profit']
                    }
                    
                    self.send_signal_to_executor(signal)
                    logger.info(f"🎯 Entry signal: {symbol} @ ${current_price:.2f}")
                    
        except Exception as e:
            logger.error(f"Monitor error: {e}")

    
    async def run_forever(self):
        """Main loop for continuous operation"""
        logger.info("Starting continuous research operation")
        
        while self.running:
            try:
                now = datetime.now(pytz.timezone('US/Eastern'))
                current_time = now.time()
                weekday = now.weekday()
                
                # Skip weekends
                if weekday >= 5:
                    await asyncio.sleep(3600)  # Sleep 1 hour on weekends
                    continue
                
                # Check for scheduled scans
                if current_time.hour == 3 and not self.last_overnight_scan:
                    logger.info("Starting overnight comprehensive scan...")
                    await self.run_scheduled_scan('overnight')
                    self.last_overnight_scan = now.date()
                    
                elif current_time.hour == 12 and not self.last_midday_scan:
                    logger.info("Starting midday refresh scan...")
                    await self.run_scheduled_scan('midday')
                    self.last_midday_scan = now.date()
                    
                elif current_time.hour == 16 and current_time.minute >= 30 and not self.last_after_hours_scan:
                    logger.info("Starting after-hours analysis...")
                    await self.run_scheduled_scan('eod')
                    self.last_after_hours_scan = now.date()
                    
                # Before market open scan
                elif current_time.hour == 9 and current_time.minute < 30 and not self.last_before_open_scan:
                    logger.info("Pre-market analysis...")
                    await self.analyze_market_conditions()
                    self.last_before_open_scan = now.date()
                
                # Intraday monitoring during market hours
                if 9 <= current_time.hour < 16 and weekday < 5:
                    await self.monitor_intraday()
                    await asyncio.sleep(300)  # Every 5 minutes
                else:
                    await asyncio.sleep(600)  # Every 10 minutes off-hours
                
                # Reset daily flags at midnight
                if current_time.hour == 0 and current_time.minute < 5:
                    self.last_overnight_scan = None
                    self.last_midday_scan = None
                    self.last_after_hours_scan = None
                    self.last_before_open_scan = None
                    
                    # Log daily performance
                    self.log_daily_performance()
                
            except Exception as e:
                logger.error(f"Main loop error: {e}")
                await asyncio.sleep(60)

# ==================== MAIN ENTRY POINT ====================
async def main():
    """Main entry point for the research system"""
    logger.info("Starting Enhanced Research System")
    
    analyzer = EnhancedResearchSystem()
    
    # Run initial scan
    logger.info("Running initial market scan...")
    results = await analyzer.run_scheduled_scan('overnight')
    
    if results:
        logger.info(f"Initial scan complete: {len(results)} opportunities found")
    else:
        logger.info("No opportunities found in initial scan")
    
    # Start continuous operation
    logger.info("Starting continuous monitoring...")
    await analyzer.run_forever()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("System shutdown requested")
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)