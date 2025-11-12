# advanced_lstm.py - ADD THIS CLASS TO YOUR EXISTING FILE

class UniversalLSTMPredictor(AdvancedLSTMPredictor):
    """Universal LSTM that trains on multiple stocks"""
    
    def __init__(self):
        super().__init__()
        self.universal_model = None
        self.model_path = 'models/universal_lstm_model.h5'
        self.training_data_path = 'models/lstm_training_data.pkl'
    
    async def train_on_top_stocks(self, num_stocks=50, epochs=30):
        """
        Train universal model on top performing stocks
        Run this on WEEKENDS only
        """
        import sqlite3
        import config
        from market_universe import MarketUniverse
        import random
        
        print("=" * 60)
        print("UNIVERSAL LSTM WEEKEND TRAINING")
        print(f"Time: {datetime.now()}")
        print("=" * 60)
        
        # Get top stocks from database
        conn = sqlite3.connect(config.DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT DISTINCT symbol, score 
            FROM watchlist 
            WHERE score >= 6.5
            ORDER BY score DESC 
            LIMIT 100
        """)
        
        db_stocks = [row[0] for row in cursor.fetchall()]
        conn.close()
        
        # If not enough in database, get market leaders
        if len(db_stocks) < 30:
            universe = MarketUniverse()
            all_stocks = await universe.get_all_tradeable_stocks()
            # Get liquid stocks
            db_stocks.extend(random.sample(all_stocks, 50))
        
        # Limit to num_stocks
        training_stocks = list(set(db_stocks[:num_stocks]))
        
        print(f"Training on {len(training_stocks)} stocks")
        print(f"Estimated time: {len(training_stocks) * 30} seconds")
        
        # Collect all training data
        all_X = []
        all_y = []
        successful = 0
        
        for i, symbol in enumerate(training_stocks, 1):
            try:
                print(f"[{i}/{len(training_stocks)}] Processing {symbol}...")
                
                # Get 2 years of data for better patterns
                df = self.prepare_features(symbol, period="2y")
                if df is None:
                    continue
                
                X, y = self.create_sequences(df)
                if len(X) > 0:
                    all_X.append(X)
                    all_y.append(y)
                    successful += 1
                    
            except Exception as e:
                print(f"  ⚠️ Skipped {symbol}: {str(e)[:50]}")
                continue
        
        if successful == 0:
            print("❌ No valid training data collected")
            return False
        
        # Combine all data
        X_combined = np.vstack(all_X)
        y_combined = np.vstack(all_y)
        
        print(f"\n📊 Training data shape: {X_combined.shape}")
        print(f"Samples: {len(X_combined)}, Features: {X_combined.shape[-1]}")
        
        # Build and train model
        input_shape = (X_combined.shape[1], X_combined.shape[2])
        
        # Use the existing build methods from parent class
        model = self.build_lstm_attention_model(input_shape, {
            'layers': [256, 128, 64],  # Bigger model for universal
            'dropout': 0.2
        })
        
        # Compile
        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        # Train with callbacks
        from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
        
        callbacks = [
            EarlyStopping(patience=5, restore_best_weights=True),
            ModelCheckpoint(self.model_path, save_best_only=True),
            ReduceLROnPlateau(factor=0.5, patience=3)
        ]
        
        print("\n🚀 Starting training...")
        start_time = time.time()
        
        history = model.fit(
            X_combined, y_combined,
            epochs=epochs,
            batch_size=64,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=1
        )
        
        training_time = time.time() - start_time
        
        # Save model and metadata
        model.save(self.model_path)
        
        metadata = {
            'trained_on': training_stocks,
            'num_stocks': len(training_stocks),
            'samples': len(X_combined),
            'training_date': datetime.now().isoformat(),
            'training_time': training_time,
            'final_loss': float(history.history['loss'][-1]),
            'final_val_loss': float(history.history['val_loss'][-1])
        }
        
        with open('models/lstm_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print("\n" + "=" * 60)
        print("✅ TRAINING COMPLETE!")
        print(f"Time taken: {training_time/60:.1f} minutes")
        print(f"Model saved to: {self.model_path}")
        print(f"Final loss: {metadata['final_loss']:.6f}")
        print("=" * 60)
        
        self.is_trained = True
        return True
    
    def load_pretrained_model(self):
        """Load the weekend-trained model for weekday use"""
        try:
            from tensorflow.keras.models import load_model
            
            if os.path.exists(self.model_path):
                self.universal_model = load_model(self.model_path)
                self.is_trained = True
                
                # Load metadata
                if os.path.exists('models/lstm_metadata.json'):
                    with open('models/lstm_metadata.json', 'r') as f:
                        metadata = json.load(f)
                    
                    trained_date = datetime.fromisoformat(metadata['training_date'])
                    days_old = (datetime.now() - trained_date).days
                    
                    print(f"✅ Loaded LSTM model trained {days_old} days ago")
                    print(f"   Trained on {metadata['num_stocks']} stocks")
                    print(f"   Training samples: {metadata['samples']}")
                    
                    if days_old > 7:
                        print("⚠️ Model is over a week old - consider retraining")
                
                return True
            else:
                print("❌ No pre-trained model found")
                return False
                
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def predict_fast(self, symbol: str) -> Dict:
        """
        Fast prediction using pre-trained model
        Use this during market hours
        """
        if not self.is_trained:
            # Try to load pre-trained model
            if not self.load_pretrained_model():
                return {'score': 5.0, 'confidence': 0, 'signal': 'no_model'}
        
        try:
            # Get recent data (fast - only 3 months)
            df = self.prepare_features(symbol, period="3mo")
            if df is None:
                return {'score': 5.0, 'confidence': 0, 'signal': 'no_data'}
            
            # Get last sequence
            X, _ = self.create_sequences(df)
            if len(X) == 0:
                return {'score': 5.0, 'confidence': 0, 'signal': 'insufficient_data'}
            
            # Take last sequence
            last_sequence = X[-1:] 
            
            # Predict
            prediction = self.universal_model.predict(last_sequence, verbose=0)
            
            # Convert to score
            # prediction[0] = [next_day_return, 5_day_return, volatility]
            expected_return = prediction[0][1]  # 5-day return
            
            # Convert return to score (0-10)
            if expected_return > 0.10:  # >10% expected
                score = 9.0
            elif expected_return > 0.05:  # >5%
                score = 8.0
            elif expected_return > 0.02:  # >2%
                score = 7.0
            elif expected_return > 0:
                score = 6.0
            elif expected_return > -0.02:
                score = 5.0
            else:
                score = 4.0
            
            # Determine signal
            if score >= 7:
                signal = 'strong_buy'
            elif score >= 6:
                signal = 'buy'
            elif score <= 4:
                signal = 'sell'
            else:
                signal = 'neutral'
            
            return {
                'score': score,
                'confidence': 0.7,  # Fixed confidence for universal model
                'signal': signal,
                'expected_return': float(expected_return * 100),  # As percentage
                'model_type': 'universal'
            }
            
        except Exception as e:
            logger.error(f"Prediction error for {symbol}: {e}")
            return {'score': 5.0, 'confidence': 0, 'signal': 'error'}