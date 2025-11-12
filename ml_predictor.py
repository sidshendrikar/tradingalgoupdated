"""
ml_predictor.py - Simple ML prediction module
"""

import numpy as np
import json
import os

class MLPredictor:
    """Simple ML predictor for testing"""
    
    def __init__(self):
        self.models_loaded = False
        self.load_models()
    
    def load_models(self):
        """Load model configurations"""
        self.models = {}
        model_files = ['lstm_config.json', 'random_forest_config.json', 'xgboost_config.json']
        
        for model_file in model_files:
            filepath = os.path.join('models', model_file)
            if os.path.exists(filepath):
                with open(filepath, 'r') as f:
                    self.models[model_file] = json.load(f)
        
        self.models_loaded = len(self.models) > 0
    
    def predict(self, symbol, data):
        """Make a prediction (returns random for now)"""
        # Placeholder - returns slightly bullish bias
        base_prediction = 0.5 + np.random.random() * 0.2
        
        # Add some logic based on symbol
        if symbol in ['AAPL', 'MSFT', 'GOOGL', 'NVDA']:
            base_prediction += 0.1
        
        return min(base_prediction, 1.0)
    
    def get_confidence(self):
        """Get model confidence"""
        return 0.65 if self.models_loaded else 0.0

# Global instance
predictor = MLPredictor()
