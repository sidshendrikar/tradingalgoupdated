#!/usr/bin/env python3
"""train_lstm_models.py - DYNAMIC LSTM training based on current market leaders"""

import asyncio
from advanced_lstm import AdvancedLSTMPredictor
from analyzer_main import EnhancedResearchSystem
import pickle
import os
from datetime import datetime

async def train_dynamic_lstm():
    """Train LSTM on dynamically selected top-performing stocks"""
    
    print("=" * 60)
    print("DYNAMIC LSTM TRAINING")
    print("=" * 60)
    
    # Initialize research system to find best stocks
    system = EnhancedResearchSystem()
    
    # Get current market leaders dynamically
    print("Finding top stocks for training...")
    
    # Option 1: Get from your watchlist database
    import sqlite3
    import config
    conn = sqlite3.connect(config.DATABASE_PATH)
    cursor = conn.cursor()
    
    # Get top scoring stocks from recent analysis
    cursor.execute("""
        SELECT DISTINCT symbol 
        FROM watchlist 
        WHERE score >= 7.0 
        AND timestamp > datetime('now', '-7 days')
        ORDER BY score DESC 
        LIMIT 30
    """)
    
    top_stocks = [row[0] for row in cursor.fetchall()]
    conn.close()
    
    if not top_stocks:
        # Fallback: Get most liquid stocks from market
        print("No recent high-scoring stocks, using market leaders...")
        from market_universe import MarketUniverse
        universe = MarketUniverse()
        opportunities = await universe.scan_for_opportunities()
        
        # Sort by liquidity and momentum
        sorted_stocks = sorted(
            opportunities, 
            key=lambda x: x.get('volume', 0) * x.get('momentum_score', 0),
            reverse=True
        )
        top_stocks = [s['symbol'] for s in sorted_stocks[:30]]
    
    print(f"Training on {len(top_stocks)} dynamically selected stocks")
    
    # Train LSTM on these stocks
    predictor = AdvancedLSTMPredictor()
    trained_models = {}
    
    for symbol in top_stocks:
        print(f"Training {symbol}...")
        try:
            success = predictor.train(symbol, epochs=10, batch_size=32)
            if success:
                # Save model for this stock
                trained_models[symbol] = predictor.models
                print(f"✅ Trained {symbol}")
        except Exception as e:
            print(f"⚠️ Skipped {symbol}: {str(e)[:50]}")
    
    # Save all trained models
    if trained_models:
        timestamp = datetime.now().strftime("%Y%m%d")
        model_path = f'models/lstm_models_{timestamp}.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(trained_models, f)
        print(f"\n✅ Saved {len(trained_models)} models to {model_path}")
    
    return trained_models

if __name__ == "__main__":
    asyncio.run(train_dynamic_lstm())