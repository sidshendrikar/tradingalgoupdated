#!/usr/bin/env python3
"""
alternative_data.py - Alternative Data Collection
Cleaned version without Polygon dependencies
"""

import asyncio
import aiohttp
import logging
from datetime import datetime, timedelta
from typing import Dict, Optional
import json

logger = logging.getLogger(__name__)

class AlternativeDataCollector:
    """Collects alternative data from FRED and SEC (no options)"""
    
    def __init__(self, fred_api_key: str = None, sec_user_agent: str = None):
        self.fred_key = fred_api_key
        self.sec_agent = sec_user_agent
        self.cache = {}
        
    async def get_macro_score(self) -> float:
        """Get macroeconomic score from FRED data"""
        try:
            if not self.fred_key:
                return 0.5
            
            # Get VIX from FRED (VIXCLS series)
            url = "https://api.stlouisfed.org/fred/series/observations"
            params = {
                'series_id': 'VIXCLS',
                'api_key': self.fred_key,
                'file_type': 'json',
                'limit': 5,
                'sort_order': 'desc'
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        if 'observations' in data and data['observations']:
                            vix = float(data['observations'][0]['value'])
                            # Convert VIX to score (inverse relationship)
                            if vix < 15:
                                return 0.3  # Low volatility = lower opportunity
                            elif vix < 20:
                                return 0.5
                            elif vix < 30:
                                return 0.7
                            else:
                                return 0.9  # High volatility = high opportunity
            
            return 0.5  # Default neutral
            
        except Exception as e:
            logger.debug(f"Macro data error: {e}")
            return 0.5
    
    async def get_sec_sentiment(self, symbol: str) -> Optional[float]:
        """Get sentiment from recent SEC filings"""
        try:
            # Simplified - just return neutral for now
            # Could implement actual SEC EDGAR API calls here
            return 0.0
            
        except Exception as e:
            logger.debug(f"SEC data error for {symbol}: {e}")
            return None
