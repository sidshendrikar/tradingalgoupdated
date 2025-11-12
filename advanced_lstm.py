#!/usr/bin/env python3
"""
advanced_lstm.py - Advanced LSTM Predictor for Swing Trading
Multi-layer LSTM with attention mechanism and ensemble methods
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# TensorFlow imports
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, callbacks
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.regularizers import l1_l2
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow not available. Install with: pip install tensorflow")

logger = logging.getLogger(__name__)

class AdvancedLSTMPredictor:
    """
    Advanced LSTM with:
    - Multi-layer bidirectional LSTM
    - Attention mechanism
    - Ensemble of models
    - Advanced feature engineering
    """
    
    def __init__(self, sequence_length: int = 60):
        """Initialize advanced LSTM predictor"""
        self.sequence_length = sequence_length
        self.models = {}
        self.scalers = {}
        self.feature_columns = None
        self.is_trained = False
        
        # Model configurations
        self.model_configs = {
            'main_lstm': {
                'type': 'lstm_attention',
                'layers': [128, 64, 32],
                'dropout': 0.2
            },
            'bidirectional': {
                'type': 'bilstm',
                'layers': [64, 32],
                'dropout': 0.15
            },
            'gru': {
                'type': 'gru',
                'layers': [96, 48, 24],
                'dropout': 0.2
            },
            'cnn_lstm': {
                'type': 'cnn_lstm',
                'filters': [64, 32],
                'lstm_units': [64, 32],
                'dropout': 0.2
            }
        }
        
        logger.info("Advanced LSTM Predictor initialized")
    
    def create_attention_mechanism(self, inputs, units):
        """Create attention layer for LSTM"""
        # Self-attention mechanism
        attention = layers.Dense(units, activation='tanh')(inputs)
        attention = layers.Dense(1, activation='softmax')(attention)
        attention = layers.Flatten()(attention)
        attention = layers.RepeatVector(units)(attention)
        attention = layers.Permute([2, 1])(attention)
        
        # Apply attention to inputs
        attended_inputs = layers.multiply([inputs, attention])
        
        return attended_inputs
    
    def build_lstm_attention_model(self, input_shape: Tuple, config: Dict) -> keras.Model:
        """Build LSTM model with attention mechanism"""
        inputs = layers.Input(shape=input_shape)
        x = inputs
        
        # First LSTM layer
        x = layers.LSTM(
            config['layers'][0],
            return_sequences=True,
            kernel_regularizer=l1_l2(l1=0.01, l2=0.01)
        )(x)
        x = layers.Dropout(config['dropout'])(x)
        x = layers.BatchNormalization()(x)
        
        # Apply attention
        x = self.create_attention_mechanism(x, config['layers'][0])
        
        # Second LSTM layer
        x = layers.LSTM(
            config['layers'][1],
            return_sequences=True,
            kernel_regularizer=l1_l2(l1=0.01, l2=0.01)
        )(x)
        x = layers.Dropout(config['dropout'])(x)
        x = layers.BatchNormalization()(x)
        
        # Third LSTM layer
        x = layers.LSTM(
            config['layers'][2],
            return_sequences=False,
            kernel_regularizer=l1_l2(l1=0.01, l2=0.01)
        )(x)
        x = layers.Dropout(config['dropout'])(x)
        
        # Dense layers
        x = layers.Dense(32, activation='relu')(x)
        x = layers.Dropout(config['dropout']/2)(x)
        x = layers.Dense(16, activation='relu')(x)
        
        # Output layer (3 outputs: next day return, 5-day return, volatility)
        outputs = layers.Dense(3, activation='linear')(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        return model
    
    def build_bilstm_model(self, input_shape: Tuple, config: Dict) -> keras.Model:
        """Build Bidirectional LSTM model"""
        inputs = layers.Input(shape=input_shape)
        x = inputs
        
        # Bidirectional LSTM layers
        for i, units in enumerate(config['layers']):
            x = layers.Bidirectional(
                layers.LSTM(
                    units,
                    return_sequences=(i < len(config['layers']) - 1),
                    kernel_regularizer=l1_l2(l1=0.01, l2=0.01)
                )
            )(x)
            x = layers.Dropout(config['dropout'])(x)
            x = layers.BatchNormalization()(x)
        
        # Dense layers
        x = layers.Dense(32, activation='relu')(x)
        x = layers.Dropout(config['dropout']/2)(x)
        
        # Output
        outputs = layers.Dense(3, activation='linear')(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        return model
    
    def build_gru_model(self, input_shape: Tuple, config: Dict) -> keras.Model:
        """Build GRU model"""
        inputs = layers.Input(shape=input_shape)
        x = inputs
        
        # GRU layers
        for i, units in enumerate(config['layers']):
            x = layers.GRU(
                units,
                return_sequences=(i < len(config['layers']) - 1),
                kernel_regularizer=l1_l2(l1=0.01, l2=0.01)
            )(x)
            x = layers.Dropout(config['dropout'])(x)
            x = layers.BatchNormalization()(x)
        
        # Dense layers
        x = layers.Dense(32, activation='relu')(x)
        x = layers.Dropout(config['dropout']/2)(x)
        
        # Output
        outputs = layers.Dense(3, activation='linear')(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        return model
    
    def build_cnn_lstm_model(self, input_shape: Tuple, config: Dict) -> keras.Model:
        """Build CNN-LSTM hybrid model"""
        inputs = layers.Input(shape=input_shape)
        x = inputs
        
        # CNN layers for feature extraction
        x = layers.Conv1D(
            filters=config['filters'][0],
            kernel_size=3,
            activation='relu',
            padding='same'
        )(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
        x = layers.Dropout(config['dropout'])(x)
        
        x = layers.Conv1D(
            filters=config['filters'][1],
            kernel_size=3,
            activation='relu',
            padding='same'
        )(x)
        x = layers.BatchNormalization()(x)
        
        # LSTM layers
        for i, units in enumerate(config['lstm_units']):
            x = layers.LSTM(
                units,
                return_sequences=(i < len(config['lstm_units']) - 1)
            )(x)
            x = layers.Dropout(config['dropout'])(x)
        
        # Dense layers
        x = layers.Dense(32, activation='relu')(x)
        x = layers.Dropout(config['dropout']/2)(x)
        
        # Output
        outputs = layers.Dense(3, activation='linear')(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        return model
    
    def prepare_features(self, symbol: str, period: str = "2y") -> Optional[pd.DataFrame]:
        """
        Prepare advanced features for LSTM
        Includes technical indicators, market data, and derived features
        """
        try:
            # Download stock data
            stock = yf.Ticker(symbol)
            df = stock.history(period=period)
            
            if df.empty or len(df) < self.sequence_length + 100:
                logger.warning(f"Insufficient data for {symbol}")
                return None
            
            # Price features
            df['Returns'] = df['Close'].pct_change()
            df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
            df['High_Low_Ratio'] = df['High'] / df['Low']
            df['Close_Open_Ratio'] = df['Close'] / df['Open']
            
            # Volume features
            df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
            df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
            df['Dollar_Volume'] = df['Close'] * df['Volume']
            df['Volume_Volatility'] = df['Volume'].rolling(window=20).std()
            
            # Moving averages (multiple timeframes)
            for period in [10, 20, 50, 100, 200]:
                df[f'SMA_{period}'] = df['Close'].rolling(window=period).mean()
                df[f'SMA_{period}_Ratio'] = df['Close'] / df[f'SMA_{period}']
            
            # Exponential moving averages
            for period in [12, 26, 50]:
                df[f'EMA_{period}'] = df['Close'].ewm(span=period, adjust=False).mean()
                df[f'EMA_{period}_Ratio'] = df['Close'] / df[f'EMA_{period}']
            
            # Bollinger Bands
            bb_period = 20
            df['BB_Middle'] = df['Close'].rolling(window=bb_period).mean()
            bb_std = df['Close'].rolling(window=bb_period).std()
            df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
            df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
            df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
            df['BB_Position'] = (df['Close'] - df['BB_Lower']) / df['BB_Width']
            
            # RSI (multiple periods)
            for period in [9, 14, 21]:
                df[f'RSI_{period}'] = self.calculate_rsi(df['Close'], period)
            
            # MACD
            exp1 = df['Close'].ewm(span=12, adjust=False).mean()
            exp2 = df['Close'].ewm(span=26, adjust=False).mean()
            df['MACD'] = exp1 - exp2
            df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
            df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
            
            # Stochastic Oscillator
            low_14 = df['Low'].rolling(window=14).min()
            high_14 = df['High'].rolling(window=14).max()
            df['Stoch_K'] = 100 * ((df['Close'] - low_14) / (high_14 - low_14))
            df['Stoch_D'] = df['Stoch_K'].rolling(window=3).mean()
            
            # ATR (Average True Range)
            high_low = df['High'] - df['Low']
            high_close = np.abs(df['High'] - df['Close'].shift())
            low_close = np.abs(df['Low'] - df['Close'].shift())
            ranges = pd.concat([high_low, high_close, low_close], axis=1)
            true_range = ranges.max(axis=1)
            df['ATR'] = true_range.rolling(window=14).mean()
            df['ATR_Ratio'] = df['ATR'] / df['Close']
            
            # Support and Resistance levels
            df['Resistance'] = df['High'].rolling(window=20).max()
            df['Support'] = df['Low'].rolling(window=20).min()
            df['SR_Position'] = (df['Close'] - df['Support']) / (df['Resistance'] - df['Support'])
            
            # Volatility features
            df['Volatility_20'] = df['Returns'].rolling(window=20).std()
            df['Volatility_60'] = df['Returns'].rolling(window=60).std()
            df['Volatility_Ratio'] = df['Volatility_20'] / df['Volatility_60']
            
            # Market microstructure
            df['Spread'] = df['High'] - df['Low']
            df['Spread_Ratio'] = df['Spread'] / df['Close']
            df['Gap'] = df['Open'] - df['Close'].shift(1)
            df['Gap_Ratio'] = df['Gap'] / df['Close'].shift(1)
            
            # Momentum indicators
            df['Momentum_10'] = df['Close'] - df['Close'].shift(10)
            df['Momentum_20'] = df['Close'] - df['Close'].shift(20)
            df['ROC_10'] = ((df['Close'] - df['Close'].shift(10)) / df['Close'].shift(10)) * 100
            df['ROC_20'] = ((df['Close'] - df['Close'].shift(20)) / df['Close'].shift(20)) * 100
            
            # Volume indicators
            df['OBV'] = (np.sign(df['Returns']) * df['Volume']).cumsum()
            df['AD'] = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low']) * df['Volume']
            df['AD_Line'] = df['AD'].cumsum()
            
            # Fibonacci retracement levels
            period_high = df['High'].rolling(window=60).max()
            period_low = df['Low'].rolling(window=60).min()
            diff = period_high - period_low
            df['Fib_0.236'] = period_high - 0.236 * diff
            df['Fib_0.382'] = period_high - 0.382 * diff
            df['Fib_0.500'] = period_high - 0.500 * diff
            df['Fib_0.618'] = period_high - 0.618 * diff
            df['Fib_Position'] = (df['Close'] - period_low) / diff
            
            # Target variables for multi-task learning
            df['Target_1d'] = df['Close'].shift(-1) / df['Close'] - 1  # Next day return
            df['Target_5d'] = df['Close'].shift(-5) / df['Close'] - 1  # 5-day return
            df['Target_Vol'] = df['Returns'].shift(-5).rolling(window=5).std()  # Future volatility
            
            # Drop NaN values
            df = df.dropna()
            
            # Select feature columns (exclude targets)
            self.feature_columns = [col for col in df.columns if not col.startswith('Target_')]
            
            return df
            
        except Exception as e:
            logger.error(f"Error preparing features for {symbol}: {e}")
            return None
    
    def calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def create_sequences(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM training"""
        features = df[self.feature_columns].values
        targets = df[['Target_1d', 'Target_5d', 'Target_Vol']].values
        
        # Scale features
        scaler = MinMaxScaler()
        features_scaled = scaler.fit_transform(features)
        
        X, y = [], []
        for i in range(self.sequence_length, len(features_scaled)):
            X.append(features_scaled[i-self.sequence_length:i])
            y.append(targets[i])
        
        return np.array(X), np.array(y)
    
    def train(self, symbol: str, epochs: int = 50, batch_size: int = 32) -> bool:
        """Train all models in the ensemble"""
        if not TF_AVAILABLE:
            logger.error("TensorFlow not available")
            return False
        
        try:
            # Prepare data
            df = self.prepare_features(symbol)
            if df is None:
                return False
            
            X, y = self.create_sequences(df)
            
            # Split data
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            input_shape = (X.shape[1], X.shape[2])
            
            # Train each model in ensemble
            for model_name, config in self.model_configs.items():
                logger.info(f"Training {model_name} model...")
                
                # Build model based on type
                if config['type'] == 'lstm_attention':
                    model = self.build_lstm_attention_model(input_shape, config)
                elif config['type'] == 'bilstm':
                    model = self.build_bilstm_model(input_shape, config)
                elif config['type'] == 'gru':
                    model = self.build_gru_model(input_shape, config)
                elif config['type'] == 'cnn_lstm':
                    model = self.build_cnn_lstm_model(input_shape, config)
                else:
                    continue
                
                # Compile model
                model.compile(
                    optimizer=Adam(learning_rate=0.001),
                    loss='mse',
                    metrics=['mae', 'mape']
                )
                
                # Callbacks
                early_stop = callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                )
                
                reduce_lr = callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=0.00001
                )
                
                # Train
                history = model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=epochs,
                    batch_size=batch_size,
                    callbacks=[early_stop, reduce_lr],
                    verbose=0
                )
                
                self.models[model_name] = model
                
                # Log performance
                val_loss = min(history.history['val_loss'])
                logger.info(f"{model_name} trained - Val Loss: {val_loss:.6f}")
            
            self.is_trained = True
            logger.info("All models trained successfully")
            return True
            
        except Exception as e:
            logger.error(f"Training error: {e}")
            return False
    
    def predict(self, symbol: str, use_ensemble: bool = True) -> Dict:
        """
        Make prediction using trained models
        
        Returns:
            Dict with prediction scores and signals
        """
        if not self.is_trained:
            logger.warning("Models not trained, returning neutral prediction")
            return {
                'score': 5.0,
                'confidence': 0.0,
                'signal': 'neutral',
                'predictions': {}
            }
        
        try:
            # Prepare current data
            df = self.prepare_features(symbol, period="6mo")
            if df is None:
                return self._neutral_prediction()
            
            # Get latest sequence
            features = df[self.feature_columns].values[-self.sequence_length:]
            
            # Scale features
            scaler = MinMaxScaler()
            features_scaled = scaler.fit_transform(features)
            features_scaled = features_scaled.reshape(1, self.sequence_length, len(self.feature_columns))
            
            predictions = {}
            
            # Get predictions from each model
            for model_name, model in self.models.items():
                pred = model.predict(features_scaled, verbose=0)[0]
                predictions[model_name] = {
                    '1d_return': pred[0],
                    '5d_return': pred[1],
                    'volatility': pred[2]
                }
            
            if use_ensemble:
                # Ensemble predictions (weighted average)
                weights = {
                    'main_lstm': 0.35,
                    'bidirectional': 0.25,
                    'gru': 0.20,
                    'cnn_lstm': 0.20
                }
                
                ensemble_1d = sum(
                    predictions[name]['1d_return'] * weights.get(name, 0.25)
                    for name in predictions
                )
                ensemble_5d = sum(
                    predictions[name]['5d_return'] * weights.get(name, 0.25)
                    for name in predictions
                )
                
                # Calculate score (0-10 scale)
                # Combine 1-day and 5-day predictions
                combined_return = (ensemble_1d * 0.3 + ensemble_5d * 0.7)
                
                # Convert to score (sigmoid transformation)
                score = 5 + (10 * (1 / (1 + np.exp(-combined_return * 20))))
                score = np.clip(score, 0, 10)
                
                # Calculate confidence based on model agreement
                returns = [p['5d_return'] for p in predictions.values()]
                std_dev = np.std(returns)
                confidence = max(0.3, 1 - min(std_dev * 10, 0.7))
                
                # Determine signal
                if ensemble_5d > 0.03:  # >3% expected return
                    signal = 'strong_buy'
                elif ensemble_5d > 0.01:  # >1% expected return
                    signal = 'buy'
                elif ensemble_5d < -0.03:  # <-3% expected return
                    signal = 'strong_sell'
                elif ensemble_5d < -0.01:  # <-1% expected return
                    signal = 'sell'
                else:
                    signal = 'neutral'
                
                return {
                    'symbol': symbol,
                    'score': round(score, 2),
                    'confidence': round(confidence, 2),
                    'signal': signal,
                    'predictions': {
                        '1d_return': round(ensemble_1d * 100, 2),  # Percentage
                        '5d_return': round(ensemble_5d * 100, 2),  # Percentage
                        'models': predictions
                    }
                }
            
        except Exception as e:
            logger.error(f"Prediction error for {symbol}: {e}")
            return self._neutral_prediction()
    
    def _neutral_prediction(self) -> Dict:
        """Return neutral prediction"""
        return {
            'score': 5.0,
            'confidence': 0.0,
            'signal': 'neutral',
            'predictions': {}
        }
    
    def backtest(self, symbol: str, test_period: int = 60) -> Dict:
        """Backtest model performance"""
        # Implement backtesting logic
        pass


# ==================== USAGE EXAMPLE ====================
if __name__ == "__main__":
    # Initialize predictor
    lstm = AdvancedLSTMPredictor(sequence_length=60)
    
    # Test with a stock
    symbol = 'AAPL'
    
    print("=" * 60)
    print(f"ADVANCED LSTM PREDICTOR - {symbol}")
    print("=" * 60)
    
    # Train models
    print("\n📚 Training ensemble models...")
    if lstm.train(symbol, epochs=10, batch_size=32):  # Reduced epochs for testing
        print("✅ Training complete")
        
        # Make prediction
        print("\n🔮 Making prediction...")
        result = lstm.predict(symbol)
        
        print(f"\n📊 RESULTS FOR {symbol}:")
        print(f"   Score: {result['score']}/10")
        print(f"   Confidence: {result['confidence']:.1%}")
        print(f"   Signal: {result['signal'].upper()}")
        print(f"   1-Day Return: {result['predictions']['1d_return']}%")
        print(f"   5-Day Return: {result['predictions']['5d_return']}%")
        
        # Interpretation
        if result['score'] > 7:
            print("\n   🚀 STRONG BUY SIGNAL")
        elif result['score'] > 6:
            print("\n   📈 BUY SIGNAL")
        elif result['score'] < 4:
            print("\n   📉 SELL SIGNAL")
        else:
            print("\n   ➡️ NEUTRAL/HOLD")
    else:
        print("❌ Training failed")

        