# lstm_predictor.py
import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Tuple
import logging
from datetime import datetime, timedelta
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Fix the import issue - add these imports
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Attention, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import backend as K
import tensorflow as tf

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AttentionLSTM:
    """
    LSTM model with attention mechanism for stock price prediction
    Optimized for swing trading with limited capital
    """
    
    def __init__(self, sequence_length: int = 60, feature_dim: int = 10):
        """
        Initialize LSTM model for swing trading predictions
        
        Args:
            sequence_length: Number of days to look back (60 for swing trading)
            feature_dim: Number of features per time step
        """
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.model = None
        self.scaler = MinMaxScaler()
        self.is_trained = False
        
    def build_model(self) -> Optional[Sequential]:
        """
        Build LSTM model with attention for swing trading predictions
        """
        try:
            model = Sequential([
                # First LSTM layer with return sequences
                LSTM(128, return_sequences=True, 
                     input_shape=(self.sequence_length, self.feature_dim)),
                Dropout(0.2),
                BatchNormalization(),
                
                # Second LSTM layer with return sequences for attention
                LSTM(64, return_sequences=True),
                Dropout(0.2),
                BatchNormalization(),
                
                # Third LSTM layer
                LSTM(32, return_sequences=False),
                Dropout(0.2),
                
                # Dense layers for output
                Dense(16, activation='relu'),
                Dropout(0.1),
                Dense(1)  # Single output for price prediction
            ])
            
            # Compile with Adam optimizer
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='mse',
                metrics=['mae', 'mape']
            )
            
            self.model = model
            logger.info("LSTM model built successfully")
            return model
            
        except Exception as e:
            logger.error(f"Error building model: {str(e)}")
            return None
    
    def prepare_features(self, ticker: str, period: str = "1y") -> Optional[pd.DataFrame]:
        """
        Prepare features for LSTM training/prediction
        Optimized for swing trading timeframes
        """
        try:
            # Download stock data
            stock = yf.Ticker(ticker)
            df = stock.history(period=period)
            
            if df.empty or len(df) < self.sequence_length + 30:
                logger.warning(f"Insufficient data for {ticker}")
                return None
            
            # Calculate technical indicators for swing trading
            # Moving averages
            df['MA_20'] = df['Close'].rolling(window=20).mean()
            df['MA_50'] = df['Close'].rolling(window=50).mean()
            df['MA_200'] = df['Close'].rolling(window=200).mean()
            
            # RSI
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['RSI'] = 100 - (100 / (1 + rs))
            
            # MACD
            exp1 = df['Close'].ewm(span=12, adjust=False).mean()
            exp2 = df['Close'].ewm(span=26, adjust=False).mean()
            df['MACD'] = exp1 - exp2
            df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
            
            # Bollinger Bands
            df['BB_middle'] = df['Close'].rolling(window=20).mean()
            bb_std = df['Close'].rolling(window=20).std()
            df['BB_upper'] = df['BB_middle'] + (bb_std * 2)
            df['BB_lower'] = df['BB_middle'] - (bb_std * 2)
            
            # Volume indicators
            df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
            df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
            
            # Price ratios
            df['High_Low_Ratio'] = df['High'] / df['Low']
            df['Close_Open_Ratio'] = df['Close'] / df['Open']
            
            # Drop NaN values
            df = df.dropna()
            
            # Select features
            feature_columns = [
                'Open', 'High', 'Low', 'Close', 'Volume',
                'MA_20', 'MA_50', 'RSI', 'MACD', 'Volume_Ratio'
            ]
            
            features = df[feature_columns].values
            
            # Scale features
            features_scaled = self.scaler.fit_transform(features)
            
            return pd.DataFrame(features_scaled, columns=feature_columns, index=df.index)
            
        except Exception as e:
            logger.error(f"Error preparing features for {ticker}: {str(e)}")
            return None
    
    def create_sequences(self, data: np.ndarray, target_col: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training
        
        Args:
            data: Scaled feature data
            target_col: Column index for target (Close price)
        """
        X, y = [], []
        
        for i in range(self.sequence_length, len(data)):
            X.append(data[i-self.sequence_length:i])
            y.append(data[i, target_col])  # Predict next close price
            
        return np.array(X), np.array(y)
    
    def train(self, tickers: List[str], epochs: int = 50, batch_size: int = 32):
        """
        Train LSTM model on multiple stocks
        """
        if not self.model:
            self.build_model()
            
        all_X, all_y = [], []
        
        for ticker in tickers:
            logger.info(f"Preparing data for {ticker}")
            features = self.prepare_features(ticker)
            
            if features is not None:
                X, y = self.create_sequences(features.values)
                all_X.append(X)
                all_y.append(y)
        
        if not all_X:
            logger.error("No valid training data")
            return False
        
        # Combine all data
        X = np.vstack(all_X)
        y = np.hstack(all_y)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Callbacks
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.00001
        )
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
        self.is_trained = True
        logger.info("Model training completed")
        return history
    
    def predict_swing_opportunity(self, ticker: str, days_ahead: int = 5) -> Dict:
        """
        Predict swing trading opportunity for a stock
        
        Args:
            ticker: Stock symbol
            days_ahead: Number of days to predict ahead (5 for weekly swing)
        """
        if not self.is_trained:
            logger.error("Model not trained")
            return None
            
        try:
            # Get features
            features = self.prepare_features(ticker, period="6mo")
            if features is None:
                return None
                
            # Get last sequence
            last_sequence = features.values[-self.sequence_length:]
            last_sequence = last_sequence.reshape(1, self.sequence_length, self.feature_dim)
            
            # Predict next price
            predicted_scaled = self.model.predict(last_sequence, verbose=0)
            
            # Inverse transform to get actual price
            # Create dummy array with same shape as original features
            dummy = np.zeros((1, self.feature_dim))
            dummy[0, 3] = predicted_scaled[0, 0]  # Put prediction in Close column
            predicted_price = self.scaler.inverse_transform(dummy)[0, 3]
            
            # Get current price
            current_data = yf.Ticker(ticker).history(period="1d")
            current_price = current_data['Close'].iloc[-1]
            
            # Calculate expected return
            expected_return = ((predicted_price - current_price) / current_price) * 100
            
            # Determine swing trading signal
            signal = self._generate_swing_signal(expected_return, ticker)
            
            return {
                'ticker': ticker,
                'current_price': current_price,
                'predicted_price': predicted_price,
                'expected_return': expected_return,
                'signal': signal,
                'confidence': self._calculate_confidence(ticker, expected_return),
                'hold_days': days_ahead,
                'timestamp': datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error predicting for {ticker}: {str(e)}")
            return None
    
    def _generate_swing_signal(self, expected_return: float, ticker: str) -> str:
        """
        Generate swing trading signal based on expected return
        """
        # For swing trading with small capital, be selective
        if expected_return > 5:  # 5% gain threshold for swing trade
            return "STRONG_BUY"
        elif expected_return > 2:
            return "BUY"
        elif expected_return < -5:
            return "SELL"
        elif expected_return < -2:
            return "WEAK_SELL"
        else:
            return "HOLD"
    
    def _calculate_confidence(self, ticker: str, expected_return: float) -> float:
        """
        Calculate confidence score for prediction
        """
        # Simple confidence based on expected return magnitude and model performance
        base_confidence = min(abs(expected_return) / 10 * 100, 95)
        
        # Adjust based on volatility
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="1mo")
            volatility = hist['Close'].pct_change().std()
            
            # Lower confidence for high volatility stocks
            if volatility > 0.05:  # 5% daily volatility
                base_confidence *= 0.8
            elif volatility > 0.03:
                base_confidence *= 0.9
                
        except:
            pass
            
        return min(base_confidence, 95)
    
    def save_model(self, path: str = "models/lstm_swing_model.h5"):
        """Save trained model"""
        if self.model:
            self.model.save(path)
            logger.info(f"Model saved to {path}")
            
    def load_model(self, path: str = "models/lstm_swing_model.h5"):
        """Load trained model"""
        try:
            from tensorflow.keras.models import load_model
            self.model = load_model(path)
            self.is_trained = True
            logger.info(f"Model loaded from {path}")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")