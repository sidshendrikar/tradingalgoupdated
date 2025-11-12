"""
FRED (Federal Reserve Economic Data) API Client
Free API with registration at https://fred.stlouisfed.org/docs/api/api_key.html
"""

import requests
import pandas as pd
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional
import numpy as np

logger = logging.getLogger(__name__)

class FREDClient:
    """Client for FRED economic data"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or 'YOUR_FREE_FRED_API_KEY'  # Get free at fred.stlouisfed.org
        self.base_url = "https://api.stlouisfed.org/fred"
        
        # Important economic indicators
        self.key_series = {
            'GDP': 'GDP',                          # Gross Domestic Product
            'UNEMPLOYMENT': 'UNRATE',              # Unemployment Rate
            'INFLATION': 'CPIAUCSL',               # Consumer Price Index
            'FED_FUNDS': 'DFF',                    # Federal Funds Rate
            'TREASURY_10Y': 'DGS10',               # 10-Year Treasury Rate
            'TREASURY_2Y': 'DGS2',                 # 2-Year Treasury Rate
            'VIX': 'VIXCLS',                       # VIX
            'DOLLAR_INDEX': 'DTWEXBGS',            # Trade Weighted Dollar Index
            'CONSUMER_SENTIMENT': 'UMCSENT',       # U Michigan Consumer Sentiment
            'RETAIL_SALES': 'RSAFS',               # Retail Sales
            'HOUSING_STARTS': 'HOUST',             # Housing Starts
            'INDUSTRIAL_PRODUCTION': 'INDPRO',     # Industrial Production Index
            'PMI': 'MANEMP',                       # Manufacturing Employment
            'M2': 'M2SL',                          # M2 Money Supply
            'CORPORATE_PROFITS': 'CP',             # Corporate Profits
        }
    
    def get_series_data(self, series_id: str, start_date: str = None, 
                       end_date: str = None) -> pd.DataFrame:
        """Get data for a specific FRED series"""
        try:
            params = {
                'series_id': series_id,
                'api_key': self.api_key,
                'file_type': 'json'
            }
            
            if start_date:
                params['observation_start'] = start_date
            if end_date:
                params['observation_end'] = end_date
            
            url = f"{self.base_url}/series/observations"
            response = requests.get(url, params=params)
            
            if response.status_code == 200:
                data = response.json()
                observations = data.get('observations', [])
                
                df = pd.DataFrame(observations)
                if not df.empty:
                    df['date'] = pd.to_datetime(df['date'])
                    df['value'] = pd.to_numeric(df['value'], errors='coerce')
                    df.set_index('date', inplace=True)
                    return df[['value']]
                
            return pd.DataFrame()
            
        except Exception as e:
            logger.error(f"Error fetching FRED series {series_id}: {e}")
            return pd.DataFrame()
    
    def get_economic_indicators(self) -> Dict:
        """Get current values of key economic indicators"""
        indicators = {}
        
        for name, series_id in self.key_series.items():
            try:
                # Get last 30 days of data
                end_date = datetime.now().strftime('%Y-%m-%d')
                start_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
                
                df = self.get_series_data(series_id, start_date, end_date)
                
                if not df.empty:
                    current_value = df['value'].iloc[-1]
                    prev_value = df['value'].iloc[0] if len(df) > 1 else current_value
                    
                    change = ((current_value - prev_value) / prev_value * 100) if prev_value != 0 else 0
                    
                    indicators[name] = {
                        'current': current_value,
                        'previous': prev_value,
                        'change_pct': change,
                        'last_updated': df.index[-1].strftime('%Y-%m-%d')
                    }
                    
            except Exception as e:
                logger.error(f"Error getting indicator {name}: {e}")
                
        return indicators
    
    def calculate_yield_curve(self) -> Dict:
        """Calculate yield curve metrics"""
        try:
            # Get treasury yields
            yields = {}
            maturities = {
                '3M': 'DGS3MO',
                '2Y': 'DGS2',
                '5Y': 'DGS5',
                '10Y': 'DGS10',
                '30Y': 'DGS30'
            }
            
            for maturity, series_id in maturities.items():
                df = self.get_series_data(series_id)
                if not df.empty:
                    yields[maturity] = df['value'].iloc[-1]
            
            # Calculate spreads
            spreads = {}
            if '10Y' in yields and '2Y' in yields:
                spreads['10Y-2Y'] = yields['10Y'] - yields['2Y']
                spreads['inverted'] = spreads['10Y-2Y'] < 0
            
            if '10Y' in yields and '3M' in yields:
                spreads['10Y-3M'] = yields['10Y'] - yields['3M']
            
            return {
                'yields': yields,
                'spreads': spreads,
                'shape': 'inverted' if spreads.get('inverted', False) else 'normal'
            }
            
        except Exception as e:
            logger.error(f"Error calculating yield curve: {e}")
            return {}
    
    def get_recession_indicators(self) -> Dict:
        """Get recession probability indicators"""
        try:
            indicators = {}
            
            # Sahm Rule (unemployment rate indicator)
            unemployment = self.get_series_data('UNRATE')
            if not unemployment.empty:
                # 3-month moving average
                ma3 = unemployment['value'].rolling(3).mean()
                # 12-month low
                min12 = unemployment['value'].rolling(12).min()
                
                sahm_indicator = ma3.iloc[-1] - min12.iloc[-1]
                indicators['sahm_rule'] = {
                    'value': sahm_indicator,
                    'triggered': sahm_indicator >= 0.5,
                    'description': 'Recession likely if >= 0.5'
                }
            
            # Yield curve
            yield_curve = self.calculate_yield_curve()
            if yield_curve:
                indicators['yield_curve_inverted'] = yield_curve['spreads'].get('inverted', False)
            
            # Leading Economic Index (approximation)
            # Would need more series for full LEI
            
            return indicators
            
        except Exception as e:
            logger.error(f"Error getting recession indicators: {e}")
            return {}
    
    def analyze_market_regime(self) -> str:
        """Determine current market regime based on economic data"""
        try:
            indicators = self.get_economic_indicators()
            recession_ind = self.get_recession_indicators()
            
            score = 0
            
            # GDP growth
            if 'GDP' in indicators:
                gdp_change = indicators['GDP']['change_pct']
                if gdp_change > 2:
                    score += 2
                elif gdp_change > 0:
                    score += 1
                else:
                    score -= 2
            
            # Unemployment
            if 'UNEMPLOYMENT' in indicators:
                unemployment = indicators['UNEMPLOYMENT']['current']
                if unemployment < 4:
                    score += 1
                elif unemployment > 5:
                    score -= 1
            
            # Yield curve
            if recession_ind.get('yield_curve_inverted'):
                score -= 2
            
            # Determine regime
            if score >= 3:
                return 'expansion'
            elif score >= 0:
                return 'normal'
            elif score >= -2:
                return 'slowdown'
            else:
                return 'recession'
                
        except Exception as e:
            logger.error(f"Error analyzing market regime: {e}")
            return 'unknown'
        
        # Add these methods to FREDClient class:

    def get_yield_curve_detailed(self) -> Dict:
        """Get detailed yield curve with more maturities"""
        try:
            maturities = {
                '1M': 'DGS1MO',
                '3M': 'DGS3MO', 
                '6M': 'DGS6MO',
                '1Y': 'DGS1',
                '2Y': 'DGS2',
                '3Y': 'DGS3',
                '5Y': 'DGS5',
                '7Y': 'DGS7',
                '10Y': 'DGS10',
                '20Y': 'DGS20',
                '30Y': 'DGS30'
            }
            
            curve_data = {}
            for maturity, series_id in maturities.items():
                df = self.get_series_data(series_id)
                if not df.empty:
                    curve_data[maturity] = df['value'].iloc[-1]
            
            # Calculate key spreads
            spreads = {}
            if '10Y' in curve_data and '2Y' in curve_data:
                spreads['10Y-2Y'] = curve_data['10Y'] - curve_data['2Y']
            if '10Y' in curve_data and '3M' in curve_data:
                spreads['10Y-3M'] = curve_data['10Y'] - curve_data['3M']
            if '30Y' in curve_data and '5Y' in curve_data:
                spreads['30Y-5Y'] = curve_data['30Y'] - curve_data['5Y']
            
            # Calculate curve metrics
            curve_slope = self._calculate_curve_slope(curve_data)
            curve_curvature = self._calculate_curve_curvature(curve_data)
            
            return {
                'yields': curve_data,
                'spreads': spreads,
                'slope': curve_slope,
                'curvature': curve_curvature,
                'inverted': spreads.get('10Y-2Y', 0) < 0,
                'steep': spreads.get('10Y-2Y', 0) > 2.0
            }
            
        except Exception as e:
            logger.error(f"Error getting detailed yield curve: {e}")
            return {}

    def get_credit_spreads(self) -> Dict:
        """Get credit spreads data"""
        try:
            spreads = {}
            
            # Investment Grade Spreads
            ig_spread = self.get_series_data('BAMLC0A0CM')  # IG Corporate
            if not ig_spread.empty:
                spreads['investment_grade'] = ig_spread['value'].iloc[-1]
            
            # High Yield Spreads  
            hy_spread = self.get_series_data('BAMLH0A0HYM2')  # HY Corporate
            if not hy_spread.empty:
                spreads['high_yield'] = hy_spread['value'].iloc[-1]
            
            # TED Spread (3M LIBOR - 3M Treasury)
            ted_spread = self.get_series_data('TEDRATE')
            if not ted_spread.empty:
                spreads['ted_spread'] = ted_spread['value'].iloc[-1]
            
            # Calculate risk indicators
            risk_level = 'normal'
            if spreads.get('high_yield', 0) > 5.0:
                risk_level = 'elevated'
            elif spreads.get('high_yield', 0) > 8.0:
                risk_level = 'stressed'
            
            return {
                'spreads': spreads,
                'risk_level': risk_level,
                'widening': self._check_spread_widening(spreads)
            }
            
        except Exception as e:
            logger.error(f"Error getting credit spreads: {e}")
            return {}

    def _calculate_curve_slope(self, yields: Dict) -> float:
        """Calculate yield curve slope"""
        if '10Y' in yields and '2Y' in yields:
            return yields['10Y'] - yields['2Y']
        return 0

    def _calculate_curve_curvature(self, yields: Dict) -> float:
        """Calculate yield curve curvature (butterfly)"""
        if all(k in yields for k in ['2Y', '10Y', '30Y']):
            return 2 * yields['10Y'] - yields['2Y'] - yields['30Y']
        return 0

    def _check_spread_widening(self, current_spreads: Dict) -> bool:
        """Check if credit spreads are widening"""
        # Would compare with historical data
        # For now, check if spreads are elevated
        return current_spreads.get('high_yield', 0) > 4.0