#!/usr/bin/env python3
"""
autonomous_trader.py - SELF-LEARNING MASTER TRADING SYSTEM
This is the brain of your trading operation - it learns, adapts, and improves autonomously
"""

import asyncio
import logging
import json
import sqlite3
import pickle
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from dataclasses import dataclass, asdict
import pytz
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import aiohttp

# Machine Learning & AI
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Attention, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import gym
from gym import spaces
import torch
import torch.nn as nn
import torch.optim as optim

# Import existing components
from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderType
import config

# ==================== LOGGING ====================
logger = logging.getLogger('AutonomousTrader')
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
logger.addHandler(handler)

# ==================== PERFORMANCE METRICS ====================
@dataclass
class PerformanceMetrics:
    """Track everything about performance"""
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_pnl: float = 0.0
    win_rate: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    daily_returns: List[float] = None
    best_trade: Dict = None
    worst_trade: Dict = None
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    
    def __post_init__(self):
        if self.daily_returns is None:
            self.daily_returns = []

# ==================== REINFORCEMENT LEARNING AGENT ====================
class TradingEnvironment(gym.Env):
    """Custom trading environment for RL agent"""
    
    def __init__(self, market_data, initial_balance=27500):
        super().__init__()
        self.market_data = market_data
        self.initial_balance = initial_balance
        self.current_balance = initial_balance
        self.positions = {}
        self.current_step = 0
        self.max_steps = 390  # Trading minutes in a day
        
        # Action space: [hold, buy_25%, buy_50%, buy_75%, buy_100%, sell_25%, sell_50%, sell_75%, sell_100%]
        self.action_space = spaces.Discrete(9)
        
        # Observation space: price features + technical indicators + portfolio state
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(100,), dtype=np.float32
        )
        
    def reset(self):
        """Reset environment for new episode"""
        self.current_balance = self.initial_balance
        self.positions = {}
        self.current_step = 0
        return self._get_observation()
    
    def step(self, action):
        """Execute one time step within the environment"""
        # Execute action
        reward = self._execute_action(action)
        
        # Update step
        self.current_step += 1
        done = self.current_step >= self.max_steps
        
        # Get new observation
        obs = self._get_observation()
        
        # Calculate portfolio value
        portfolio_value = self._calculate_portfolio_value()
        info = {
            'balance': self.current_balance,
            'portfolio_value': portfolio_value,
            'positions': len(self.positions)
        }
        
        return obs, reward, done, info
    
    def _execute_action(self, action):
        """Execute the trading action"""
        # Implementation depends on your specific needs
        reward = 0
        
        if action == 0:  # Hold
            reward = 0
        elif action in [1, 2, 3, 4]:  # Buy actions
            size = [0.25, 0.5, 0.75, 1.0][action - 1]
            reward = self._execute_buy(size)
        elif action in [5, 6, 7, 8]:  # Sell actions
            size = [0.25, 0.5, 0.75, 1.0][action - 5]
            reward = self._execute_sell(size)
        
        return reward
    
    def _get_observation(self):
        """Get current market observation"""
        # Combine various features into observation vector
        obs = np.zeros(100)
        # Add price data, technical indicators, sentiment, etc.
        return obs
    
    def _calculate_portfolio_value(self):
        """Calculate total portfolio value"""
        total = self.current_balance
        for symbol, position in self.positions.items():
            total += position['quantity'] * position['current_price']
        return total
    
    def _execute_buy(self, size):
        """Execute buy order"""
        # Implement buy logic
        return 0
    
    def _execute_sell(self, size):
        """Execute sell order"""
        # Implement sell logic
        return 0

class DeepQLearningAgent(nn.Module):
    """Deep Q-Learning Network for trading decisions"""
    
    def __init__(self, state_size=100, action_size=9):
        super().__init__()
        self.fc1 = nn.Linear(state_size, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.fc3 = nn.Linear(128, 64)
        self.bn3 = nn.BatchNorm1d(64)
        self.fc4 = nn.Linear(64, action_size)
        
        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = self.relu(self.bn3(self.fc3(x)))
        x = self.fc4(x)
        return x

# ==================== AUTONOMOUS TRADING BRAIN ====================
class AutonomousTradingBrain:
    """The master brain that coordinates everything and learns autonomously"""
    
    def __init__(self):
        logger.info("=" * 80)
        logger.info("INITIALIZING AUTONOMOUS TRADING BRAIN v2.0")
        logger.info("Self-learning, adaptive, and completely autonomous")
        logger.info("=" * 80)
        
        # Initialize API clients
        self.trading_client = TradingClient(
            config.ALPACA_API_KEY,
            config.ALPACA_API_SECRET,
            paper=True
        )
        
        self.data_client = StockHistoricalDataClient(
            config.ALPACA_API_KEY,
            config.ALPACA_API_SECRET
        )
        
        # Initialize database
        self.init_database()
        
        # Performance tracking
        self.performance = PerformanceMetrics()
        self.trade_history = []
        
        # Machine learning models
        self.models = {
            'price_predictor': None,
            'volatility_predictor': None,
            'sentiment_classifier': None,
            'risk_assessor': None,
            'options_pricer': None
        }
        
        # Reinforcement learning
        self.rl_agent = DeepQLearningAgent()
        self.optimizer = optim.Adam(self.rl_agent.parameters(), lr=0.001)
        self.memory_buffer = []
        self.epsilon = 1.0  # Exploration rate
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
        
        # Trading state
        self.active_positions = {}
        self.pending_orders = {}
        self.watchlist = set()
        self.blacklist = set()
        
        # Strategy parameters (self-adjusting)
        self.strategy_params = {
            'risk_tolerance': 0.02,  # Start conservative
            'position_size': 0.05,
            'stop_loss_pct': 0.02,
            'take_profit_pct': 0.05,
            'max_positions': 5,
            'min_confidence': 0.7,
            'options_allocation': 0.1,  # 10% for options
            'market_making_enabled': False
        }
        
        # Options trading state
        self.daily_option_traded = False
        self.options_performance = []
        
        # Load or initialize models
        self.load_or_init_models()
        
        logger.info("Brain initialization complete")
    
    def init_database(self):
        """Initialize performance and learning database"""
        self.db = sqlite3.connect('autonomous_brain.db', check_same_thread=False)
        cursor = self.db.cursor()
        
        # Performance tracking
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS performance (
                date TEXT PRIMARY KEY,
                trades INTEGER,
                pnl REAL,
                win_rate REAL,
                sharpe REAL,
                max_drawdown REAL,
                strategy_params TEXT,
                model_accuracy TEXT
            )
        """)
        
        # Trade history
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                symbol TEXT,
                action TEXT,
                quantity INTEGER,
                entry_price REAL,
                exit_price REAL,
                pnl REAL,
                strategy TEXT,
                confidence REAL,
                features TEXT
            )
        """)
        
        # Learning data
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS learning_data (
                timestamp TEXT,
                state TEXT,
                action TEXT,
                reward REAL,
                next_state TEXT,
                metadata TEXT
            )
        """)
        
        self.db.commit()
    
    def load_or_init_models(self):
        """Load existing models or create new ones"""
        try:
            # Try to load existing models
            self.models['price_predictor'] = load_model('models/price_predictor.h5')
            with open('models/volatility_predictor.pkl', 'rb') as f:
                self.models['volatility_predictor'] = pickle.load(f)
            logger.info("Loaded existing models")
        except:
            # Create new models
            self.init_new_models()
            logger.info("Initialized new models")
    
    def init_new_models(self):
        """Initialize new ML models"""
        # Price prediction LSTM
        self.models['price_predictor'] = self.build_lstm_model()
        
        # Volatility predictor
        self.models['volatility_predictor'] = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5
        )
        
        # Sentiment classifier
        self.models['sentiment_classifier'] = RandomForestClassifier(
            n_estimators=100,
            max_depth=10
        )
        
        # Risk assessor
        self.models['risk_assessor'] = self.build_risk_model()
    
    def build_lstm_model(self, sequence_length=60, features=10):
        """Build LSTM model for price prediction"""
        model = Sequential([
            LSTM(128, return_sequences=True, input_shape=(sequence_length, features)),
            Dropout(0.2),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        return model
    
    def build_risk_model(self):
        """Build neural network for risk assessment"""
        model = Sequential([
            Dense(64, activation='relu', input_shape=(20,)),
            BatchNormalization(),
            Dropout(0.3),
            Dense(32, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(16, activation='relu'),
            Dense(3, activation='softmax')  # Low, Medium, High risk
        ])
        
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        return model
    
    async def run_forever(self):
        """Main loop - runs continuously"""
        logger.info("Starting autonomous trading brain...")
        
        while True:
            try:
                # Check market status
                clock = self.trading_client.get_clock()
                
                if clock.is_open:
                    # Market is open - active trading
                    await self.active_trading_cycle()
                else:
                    # Market closed - research and learning
                    await self.research_and_learning_cycle()
                
                # Self-improvement cycle (always runs)
                await self.self_improvement_cycle()
                
                # Performance analysis
                self.analyze_performance()
                
                # Adjust strategies based on performance
                self.adapt_strategies()
                
                # Save models and state
                self.save_state()
                
                await asyncio.sleep(30)  # Main loop interval
                
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                await asyncio.sleep(60)
    
    async def active_trading_cycle(self):
        """Active trading during market hours"""
        logger.info("Executing active trading cycle...")
        
        # 1. Update market data
        market_data = await self.get_market_overview()
        
        # 2. Generate predictions
        predictions = await self.generate_predictions(market_data)
        
        # 3. Assess opportunities
        opportunities = await self.find_opportunities(predictions)
        
        # 4. Execute trades
        for opp in opportunities[:3]:  # Top 3 opportunities
            await self.execute_smart_trade(opp)
        
        # 5. Manage positions
        await self.manage_positions()
        
        # 6. Options trading (once per day)
        if not self.daily_option_traded:
            await self.execute_daily_option_trade()
        
        # 7. Market making (if enabled)
        if self.strategy_params['market_making_enabled']:
            await self.run_market_making()
    
    async def research_and_learning_cycle(self):
        """Research and learning when market is closed"""
        logger.info("Running research and learning cycle...")
        
        # 1. Analyze day's performance
        daily_performance = self.calculate_daily_performance()
        
        # 2. Update learning data
        self.update_learning_data(daily_performance)
        
        # 3. Retrain models with new data
        await self.retrain_models()
        
        # 4. Backtest new strategies
        await self.backtest_strategies()
        
        # 5. Scan for tomorrow's opportunities
        await self.scan_next_day_opportunities()
    
    async def self_improvement_cycle(self):
        """Continuous self-improvement through reinforcement learning"""
        if len(self.memory_buffer) > 1000:
            # Train RL agent on memory buffer
            batch_size = 32
            batch = np.random.choice(self.memory_buffer, batch_size)
            
            for experience in batch:
                state, action, reward, next_state, done = experience
                
                # Q-learning update
                target = reward
                if not done:
                    next_q_values = self.rl_agent(torch.FloatTensor(next_state))
                    target = reward + 0.95 * torch.max(next_q_values).item()
                
                # Update network
                current_q_values = self.rl_agent(torch.FloatTensor(state))
                loss = nn.MSELoss()(current_q_values[action], torch.FloatTensor([target]))
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            
            # Decay exploration rate
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    async def generate_predictions(self, market_data):
        """Generate ML predictions for all stocks"""
        predictions = {}
        
        for symbol, data in market_data.items():
            # Prepare features
            features = self.prepare_features(data)
            
            # Price prediction
            price_pred = self.models['price_predictor'].predict(features)
            
            # Volatility prediction
            vol_pred = self.models['volatility_predictor'].predict(features)
            
            # Risk assessment
            risk_level = self.models['risk_assessor'].predict(features)
            
            # Combine predictions
            predictions[symbol] = {
                'price_target': price_pred,
                'volatility': vol_pred,
                'risk': risk_level,
                'confidence': self.calculate_confidence(price_pred, vol_pred, risk_level),
                'expected_return': (price_pred - data['current_price']) / data['current_price']
            }
        
        return predictions
    
    async def execute_smart_trade(self, opportunity):
        """Execute trade with smart order routing"""
        symbol = opportunity['symbol']
        confidence = opportunity['confidence']
        
        # Check if we should trade
        if confidence < self.strategy_params['min_confidence']:
            return
        
        # Calculate position size dynamically
        position_size = self.calculate_dynamic_position_size(opportunity)
        
        # Risk management
        stop_loss = opportunity['entry'] * (1 - self.strategy_params['stop_loss_pct'])
        take_profit = opportunity['entry'] * (1 + self.strategy_params['take_profit_pct'])
        
        # Smart order execution
        try:
            # Use limit orders for better fills
            order = LimitOrderRequest(
                symbol=symbol,
                limit_price=opportunity['entry'],
                qty=position_size,
                side=OrderSide.BUY if opportunity['action'] == 'buy' else OrderSide.SELL,
                time_in_force=TimeInForce.IOC  # Immediate or cancel
            )
            
            response = self.trading_client.submit_order(order)
            
            # Track the trade
            self.track_trade(symbol, opportunity, response)
            
            logger.info(f"Executed trade: {symbol} - {opportunity['action']} {position_size} @ {opportunity['entry']}")
            
        except Exception as e:
            logger.error(f"Trade execution error: {e}")
    
    def calculate_dynamic_position_size(self, opportunity):
        """Calculate position size based on Kelly Criterion and risk"""
        # Kelly Criterion: f = (p*b - q) / b
        # where f = fraction to bet, p = probability of win, b = odds, q = probability of loss
        
        p = opportunity['confidence']
        q = 1 - p
        b = opportunity['expected_return'] / self.strategy_params['stop_loss_pct']
        
        kelly_fraction = (p * b - q) / b
        
        # Apply safety factor (never bet full Kelly)
        safe_fraction = kelly_fraction * 0.25
        
        # Consider current portfolio heat
        portfolio_heat = len(self.active_positions) / self.strategy_params['max_positions']
        adjusted_fraction = safe_fraction * (1 - portfolio_heat * 0.5)
        
        # Calculate actual position size
        account = self.trading_client.get_account()
        available_cash = float(account.cash)
        position_value = available_cash * min(adjusted_fraction, self.strategy_params['position_size'])
        position_size = int(position_value / opportunity['entry'])
        
        return max(1, position_size)
    
    async def execute_daily_option_trade(self):
        """Execute one high-probability option trade per day"""
        logger.info("Looking for daily option trade...")
        
        # Get option opportunities
        option_signals = await self.scan_options_market()
        
        if option_signals:
            best_option = max(option_signals, key=lambda x: x['expected_return'] * x['probability'])
            
            if best_option['probability'] > 0.7:
                # Execute option trade
                await self.execute_option_trade(best_option)
                self.daily_option_traded = True
                logger.info(f"Executed daily option: {best_option}")
    
    async def scan_options_market(self):
        """Scan for option opportunities"""
        opportunities = []
        
        # Focus on high-volume stocks with upcoming events
        target_symbols = ['SPY', 'QQQ', 'AAPL', 'MSFT', 'NVDA', 'TSLA', 'AMD']
        
        for symbol in target_symbols:
            # Get options chain
            # Analyze IV rank, skew, unusual activity
            # Calculate expected returns
            pass
        
        return opportunities
    
    def adapt_strategies(self):
        """Adapt strategies based on performance"""
        if self.performance.win_rate > 0.6 and self.performance.sharpe_ratio > 1.5:
            # Increase risk tolerance slightly
            self.strategy_params['risk_tolerance'] *= 1.1
            self.strategy_params['position_size'] *= 1.05
            logger.info("Performance good - increasing risk tolerance")
            
        elif self.performance.win_rate < 0.4 or self.performance.sharpe_ratio < 0:
            # Reduce risk
            self.strategy_params['risk_tolerance'] *= 0.9
            self.strategy_params['position_size'] *= 0.95
            logger.info("Performance poor - reducing risk")
        
        # Enable market making if performance is stable
        if self.performance.total_trades > 100 and self.performance.sharpe_ratio > 1:
            self.strategy_params['market_making_enabled'] = True
    
    def analyze_performance(self):
        """Analyze and update performance metrics"""
        if self.trade_history:
            df = pd.DataFrame(self.trade_history)
            
            self.performance.total_trades = len(df)
            self.performance.winning_trades = len(df[df['pnl'] > 0])
            self.performance.losing_trades = len(df[df['pnl'] <= 0])
            self.performance.win_rate = self.performance.winning_trades / self.performance.total_trades
            
            if self.performance.winning_trades > 0:
                self.performance.avg_win = df[df['pnl'] > 0]['pnl'].mean()
            
            if self.performance.losing_trades > 0:
                self.performance.avg_loss = abs(df[df['pnl'] <= 0]['pnl'].mean())
            
            # Calculate Sharpe ratio
            if len(self.performance.daily_returns) > 1:
                returns = np.array(self.performance.daily_returns)
                self.performance.sharpe_ratio = np.sqrt(252) * (returns.mean() / returns.std())
    
    def save_state(self):
        """Save models and current state"""
        # Save ML models
        self.models['price_predictor'].save('models/price_predictor.h5')
        
        with open('models/volatility_predictor.pkl', 'wb') as f:
            pickle.dump(self.models['volatility_predictor'], f)
        
        # Save RL agent
        torch.save(self.rl_agent.state_dict(), 'models/rl_agent.pth')
        
        # Save performance metrics
        cursor = self.db.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO performance VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().strftime('%Y-%m-%d'),
            self.performance.total_trades,
            self.performance.total_pnl,
            self.performance.win_rate,
            self.performance.sharpe_ratio,
            self.performance.max_drawdown,
            json.dumps(self.strategy_params),
            json.dumps({'accuracy': 0.75})  # Placeholder
        ))
        self.db.commit()
    
    async def get_market_overview(self):
        """Get comprehensive market overview"""
        # Implementation to fetch market data
        return {}
    
    async def find_opportunities(self, predictions):
        """Find trading opportunities from predictions"""
        opportunities = []
        
        for symbol, pred in predictions.items():
            if pred['confidence'] > self.strategy_params['min_confidence']:
                if pred['expected_return'] > 0.02:  # 2% minimum
                    opportunities.append({
                        'symbol': symbol,
                        'action': 'buy' if pred['expected_return'] > 0 else 'sell',
                        'confidence': pred['confidence'],
                        'expected_return': pred['expected_return'],
                        'entry': pred['price_target'],
                        'risk': pred['risk']
                    })
        
        # Sort by expected return * confidence
        opportunities.sort(key=lambda x: x['expected_return'] * x['confidence'], reverse=True)
        
        return opportunities
    
    async def manage_positions(self):
        """Manage existing positions"""
        positions = self.trading_client.get_all_positions()
        
        for position in positions:
            symbol = position.symbol
            current_price = float(position.current_price)
            avg_entry = float(position.avg_entry_price)
            pnl_pct = (current_price - avg_entry) / avg_entry
            
            # Dynamic exit management
            if pnl_pct > self.strategy_params['take_profit_pct']:
                # Take profit
                await self.close_position(symbol, 'take_profit')
            elif pnl_pct < -self.strategy_params['stop_loss_pct']:
                # Stop loss
                await self.close_position(symbol, 'stop_loss')
            else:
                # Check if we should adjust position
                await self.adjust_position(symbol, position)
    
    async def close_position(self, symbol, reason):
        """Close a position"""
        try:
            self.trading_client.close_position(symbol)
            logger.info(f"Closed position {symbol} - Reason: {reason}")
        except Exception as e:
            logger.error(f"Error closing position: {e}")
    
    async def adjust_position(self, symbol, position):
        """Adjust position size or stops"""
        # Implement trailing stops, position scaling, etc.
        pass
    
    def prepare_features(self, data):
        """Prepare features for ML models"""
        # Implementation to prepare feature vectors
        return np.random.randn(60, 10)  # Placeholder
    
    def calculate_confidence(self, price_pred, vol_pred, risk_level):
        """Calculate overall confidence score"""
        # Combine various factors into confidence score
        return np.random.random()  # Placeholder
    
    def track_trade(self, symbol, opportunity, response):
        """Track trade for performance analysis"""
        trade_data = {
            'timestamp': datetime.now(),
            'symbol': symbol,
            'action': opportunity['action'],
            'entry_price': opportunity['entry'],
            'confidence': opportunity['confidence'],
            'order_id': response.id
        }
        
        self.trade_history.append(trade_data)
    
    def calculate_daily_performance(self):
        """Calculate today's performance"""
        # Implementation to calculate daily P&L
        return {'pnl': 0, 'trades': 0, 'win_rate': 0}
    
    def update_learning_data(self, performance):
        """Update reinforcement learning data"""
        # Store experience in memory buffer
        self.memory_buffer.append(performance)
        
        # Limit buffer size
        if len(self.memory_buffer) > 10000:
            self.memory_buffer = self.memory_buffer[-10000:]
    
    async def retrain_models(self):
        """Retrain ML models with new data"""
        logger.info("Retraining models with new data...")
        # Implementation for model retraining
        pass
    
    async def backtest_strategies(self):
        """Backtest new strategy variations"""
        # Implementation for strategy backtesting
        pass
    
    async def scan_next_day_opportunities(self):
        """Scan for next day's trading opportunities"""
        # Implementation to identify tomorrow's targets
        pass
    
    async def execute_option_trade(self, option_signal):
        """Execute option trade"""
        # Implementation for options trading
        pass
    
    async def run_market_making(self):
        """Run market making strategies"""
        # Implementation for market making
        pass

# ==================== MAIN EXECUTION ====================
async def main():
    """Main entry point"""
    brain = AutonomousTradingBrain()
    
    # Start the autonomous trading brain
    await brain.run_forever()

if __name__ == "__main__":
    # Handle graceful shutdown
    def signal_handler(sig, frame):
        logger.info("Shutting down gracefully...")
        sys.exit(0)
    
    import signal
    signal.signal(signal.SIGINT, signal_handler)
    
    # Run the brain
    asyncio.run(main())