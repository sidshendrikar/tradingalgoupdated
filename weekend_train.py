#!/usr/bin/env python3
"""
weekend_train.py - Weekly LSTM training script
Run on weekends to train models for the upcoming week
"""

import asyncio
import argparse
import sqlite3
import json
import os
import time
from datetime import datetime, timedelta
import numpy as np
import logging
from typing import List, Dict
import random

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)

# Import your modules
import config
from universal_lstm import UniversalLSTMPredictor
from market_universe import MarketUniverse

async def get_training_stocks(num_stocks: int = 200) -> List[str]:
    """
    Get stocks for training based on multiple criteria
    """
    stocks_to_train = set()
    
    # 1. Get high-scoring stocks from watchlist
    try:
        conn = sqlite3.connect(config.DATABASE_PATH)
        cursor = conn.cursor()
        
        # Recent high scorers
        cursor.execute("""
            SELECT DISTINCT symbol, score 
            FROM watchlist 
            WHERE score >= 6.0
            AND timestamp > datetime('now', '-14 days')
            ORDER BY score DESC 
            LIMIT 100
        """)
        
        db_stocks = [row[0] for row in cursor.fetchall()]
        stocks_to_train.update(db_stocks[:50])  # Top 50 from DB
        logger.info(f"Added {len(db_stocks[:50])} stocks from watchlist")
        
        conn.close()
    except Exception as e:
        logger.warning(f"Database error: {e}")
    
    # 2. Get market leaders (high volume stocks)
    try:
        universe = MarketUniverse()
        all_tradeable = await universe.get_all_tradeable_stocks()
        
        # Sample popular stocks that are likely to have good data
        popular_stocks = [
            s for s in all_tradeable 
            if s in ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'TSLA', 'META', 
                    'AMD', 'JPM', 'V', 'JNJ', 'WMT', 'MA', 'PG', 'UNH', 'HD',
                    'BAC', 'NFLX', 'ADBE', 'CRM', 'XOM', 'CVX', 'KO', 'PEP',
                    'TMO', 'AVGO', 'COST', 'MRK', 'VZ', 'ORCL', 'ACN', 'NKE']
        ]
        stocks_to_train.update(popular_stocks)
        
        # Add random selection for diversity
        remaining_needed = num_stocks - len(stocks_to_train)
        if remaining_needed > 0 and len(all_tradeable) > remaining_needed:
            random_stocks = random.sample(all_tradeable, min(remaining_needed, 100))
            stocks_to_train.update(random_stocks)
        
        logger.info(f"Total stocks for training: {len(stocks_to_train)}")
        
    except Exception as e:
        logger.error(f"Error getting market universe: {e}")
    
    # Convert to list and limit to requested number
    final_stocks = list(stocks_to_train)[:num_stocks]
    
    # Shuffle for variety in case training is interrupted
    random.shuffle(final_stocks)
    
    return final_stocks

async def validate_stock_data(predictor: UniversalLSTMPredictor, symbol: str) -> bool:
    """
    Validate that a stock has enough data for training
    """
    try:
        df = predictor.prepare_features(symbol, period="2y")
        
        if df is None:
            return False
        
        # Need at least 252 trading days (1 year) of data
        if len(df) < 252:
            logger.debug(f"{symbol}: Only {len(df)} days of data (need 252)")
            return False
        
        # Check for too many NaN values
        nan_ratio = df.isnull().sum().sum() / (len(df) * len(df.columns))
        if nan_ratio > 0.2:  # More than 20% missing data
            logger.debug(f"{symbol}: Too many missing values ({nan_ratio:.1%})")
            return False
        
        return True
        
    except Exception as e:
        logger.debug(f"{symbol}: Validation error: {e}")
        return False

async def train_universal_lstm(num_stocks: int = 200, epochs: int = 30):
    """
    Main training function
    """
    print("\n" + "="*70)
    print("UNIVERSAL LSTM WEEKEND TRAINING")
    print("="*70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Target Stocks: {num_stocks}")
    print(f"Epochs: {epochs}")
    print("="*70 + "\n")
    
    # Initialize predictor
    predictor = UniversalLSTMPredictor()
    
    # Get stocks for training
    print("📊 Selecting stocks for training...")
    training_stocks = await get_training_stocks(num_stocks)
    print(f"Found {len(training_stocks)} candidate stocks\n")
    
    # Collect training data
    print("📥 Collecting training data...")
    all_X = []
    all_y = []
    successful_stocks = []
    failed_stocks = []
    
    start_time = time.time()
    
    for i, symbol in enumerate(training_stocks, 1):
        # Progress indicator
        if i % 10 == 0:
            elapsed = time.time() - start_time
            rate = i / elapsed
            remaining = (len(training_stocks) - i) / rate
            print(f"\n⏳ Progress: {i}/{len(training_stocks)} stocks "
                  f"({i/len(training_stocks)*100:.1f}%) "
                  f"- ETA: {remaining/60:.1f} minutes")
        
        try:
            # Validate data first
            if not await validate_stock_data(predictor, symbol):
                failed_stocks.append((symbol, "Invalid data"))
                continue
            
            # Prepare features
            df = predictor.prepare_features(symbol, period="2y")
            if df is None:
                failed_stocks.append((symbol, "No data"))
                continue
            
            # Create sequences
            X, y = predictor.create_sequences(df)
            
            # Need at least 50 sequences for meaningful training
            if len(X) < 50:
                failed_stocks.append((symbol, f"Only {len(X)} sequences"))
                continue
            
            # Add to training data
            all_X.append(X)
            all_y.append(y)
            successful_stocks.append(symbol)
            
            # Quick status
            print(f"✓ {symbol}", end=" ")
            if len(successful_stocks) % 10 == 0:
                print()  # New line every 10 stocks
            
        except Exception as e:
            failed_stocks.append((symbol, str(e)[:50]))
            print(f"✗ {symbol}", end=" ")
    
    print(f"\n\n📊 Data Collection Summary:")
    print(f"  Successful: {len(successful_stocks)} stocks")
    print(f"  Failed: {len(failed_stocks)} stocks")
    
    # Check if we have enough data
    if len(successful_stocks) < 20:
        print(f"\n❌ Insufficient data: Only {len(successful_stocks)} stocks processed successfully")
        print("Need at least 20 stocks for training. Aborting.")
        return False
    
    # Combine all data
    print(f"\n🔄 Combining training data...")
    X_combined = np.vstack(all_X)
    y_combined = np.vstack(all_y)
    
    print(f"  Total samples: {len(X_combined):,}")
    print(f"  Feature dimensions: {X_combined.shape}")
    print(f"  Target dimensions: {y_combined.shape}")
    
    # Train the model
    print(f"\n🚀 Starting model training...")
    print(f"  This may take {len(X_combined)/1000:.1f} minutes...")
    
    training_start = time.time()
    
    # Use predictor's training method
    success = await predictor.train_on_combined_data(
        X_combined, 
        y_combined,
        epochs=epochs,
        validation_split=0.2
    )
    
    training_time = time.time() - training_start
    
    if success:
        # Save metadata
        metadata = {
            'training_date': datetime.now().isoformat(),
            'stocks_attempted': len(training_stocks),
            'stocks_successful': len(successful_stocks),
            'stocks_list': successful_stocks[:50],  # Save first 50 for reference
            'total_samples': len(X_combined),
            'training_time_seconds': training_time,
            'epochs': epochs,
            'model_path': predictor.model_path
        }
        
        metadata_path = 'models/training_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print("\n" + "="*70)
        print("✅ TRAINING COMPLETE!")
        print("="*70)
        print(f"  Training time: {training_time/60:.1f} minutes")
        print(f"  Model saved to: {predictor.model_path}")
        print(f"  Metadata saved to: {metadata_path}")
        print(f"  Trained on {len(successful_stocks)} stocks")
        print(f"  Total samples: {len(X_combined):,}")
        print("="*70)
        
        # Test predictions on a few stocks
        print("\n📈 Testing predictions on sample stocks...")
        test_symbols = ['AAPL', 'NVDA', 'TSLA', 'SPY']
        for symbol in test_symbols:
            if symbol in successful_stocks:
                result = predictor.predict_fast(symbol)
                print(f"  {symbol}: Score={result['score']:.1f}, "
                      f"Signal={result['signal']}, "
                      f"Expected={result.get('expected_return', 0):.1f}%")
        
        return True
        
    else:
        print(f"\n❌ Training failed after {training_time/60:.1f} minutes")
        return False

async def main():
    """Main entry point with argument parsing"""
    parser = argparse.ArgumentParser(description='Train LSTM models for stock prediction')
    parser.add_argument('--num-stocks', type=int, default=200,
                       help='Number of stocks to train on (default: 200)')
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of training epochs (default: 30)')
    parser.add_argument('--test-only', action='store_true',
                       help='Only test existing model, no training')
    
    args = parser.parse_args()
    
    if args.test_only:
        # Just test existing model
        print("Testing existing model...")
        predictor = UniversalLSTMPredictor()
        if predictor.load_pretrained_model():
            test_symbols = ['AAPL', 'NVDA', 'TSLA', 'GOOGL', 'AMZN']
            for symbol in test_symbols:
                result = predictor.predict_fast(symbol)
                print(f"{symbol}: Score={result['score']:.1f}, Signal={result['signal']}")
        else:
            print("No model found to test")
    else:
        # Run training
        success = await train_universal_lstm(
            num_stocks=args.num_stocks,
            epochs=args.epochs
        )
        
        if success:
            print("\n✅ Training successful! Model ready for the week.")
        else:
            print("\n❌ Training failed. Check logs for details.")

if __name__ == "__main__":
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Run the training
    asyncio.run(main())