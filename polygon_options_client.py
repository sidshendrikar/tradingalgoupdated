# polygon_options_client.py - NEW FILE
"""
Polygon.io Options Data Client
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import logging
import config

logger = logging.getLogger(__name__)

class PolygonOptionsClient:
    """Client for Polygon.io options data"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.POLYGON_API_KEY
        self.base_url = config.POLYGON_BASE_URL
        self.session = requests.Session()
        self.session.params = {'apiKey': self.api_key}

    def get_technical_indicators(self, symbol: str, indicator: str = 'sma', 
                            window: int = 20, series_type: str = 'close') -> Dict:
        """Get technical indicators from Polygon"""
        try:
            url = f"{self.base_url}/v1/indicators/{indicator}/{symbol}"
            
            params = {
                'timestamp.gte': (datetime.now() - timedelta(days=120)).strftime('%Y-%m-%d'),
                'timespan': 'day',
                'window': window,
                'series_type': series_type,
                'limit': 100
            }
            
            response = self.session.get(url, params=params)
            
            if response.status_code == 200:
                data = response.json()
                if data.get('status') == 'OK':
                    return {
                        'indicator': indicator,
                        'values': data.get('results', {}).get('values', []),
                        'underlying': data.get('results', {}).get('underlying', {})
                    }
            
            return {}
            
        except Exception as e:
            logger.error(f"Error getting {indicator} for {symbol}: {e}")
            return {}

    def get_multiple_indicators(self, symbol: str) -> Dict:
        """Get multiple technical indicators at once"""
        indicators = {}
        
        # Key indicators to fetch
        indicator_configs = [
            ('sma', 20, 'close'),
            ('ema', 20, 'close'),
            ('rsi', 14, 'close'),
            ('macd', 12, 'close'),  # Will use default MACD settings
        ]
        
        for ind_type, window, series in indicator_configs:
            result = self.get_technical_indicators(symbol, ind_type, window, series)
            if result:
                indicators[ind_type] = result
        
        return indicators
    
    def get_options_chain(self, symbol: str, expiration: str = None) -> Dict:
        """Get options chain from Polygon"""
        try:
            # Get options contracts
            contracts_url = f"{self.base_url}/v3/reference/options/contracts"
            
            params = {
                'underlying_ticker': symbol,
                'limit': 250,
                'order': 'asc',
                'sort': 'strike_price'
            }
            
            if expiration:
                params['expiration_date'] = expiration
            else:
                # Get contracts expiring in next 45 days
                params['expiration_date.gte'] = datetime.now().strftime('%Y-%m-%d')
                params['expiration_date.lte'] = (datetime.now() + timedelta(days=45)).strftime('%Y-%m-%d')
            
            response = self.session.get(contracts_url, params=params)
            
            if response.status_code != 200:
                logger.error(f"Polygon API error: {response.status_code}")
                return {}
            
            data = response.json()
            
            if data.get('status') != 'OK' or not data.get('results'):
                return {}
            
            # Parse contracts
            calls_list = []
            puts_list = []
            
            for contract in data['results']:
                contract_details = self._parse_contract(contract)
                
                # Get latest quote for this contract
                quote = self.get_option_quote(contract['ticker'])
                if quote:
                    contract_details.update(quote)
                
                if contract['contract_type'] == 'call':
                    calls_list.append(contract_details)
                else:
                    puts_list.append(contract_details)
            
            return {
                'calls': pd.DataFrame(calls_list),
                'puts': pd.DataFrame(puts_list)
            }
            
        except Exception as e:
            logger.error(f"Error getting options chain for {symbol}: {e}")
            return {}
    
    def get_option_quote(self, option_ticker: str) -> Optional[Dict]:
        """Get latest quote for an option contract"""
        try:
            url = f"{self.base_url}/v3/quotes/{option_ticker}"
            params = {
                'order': 'desc',
                'limit': 1
            }
            
            response = self.session.get(url, params=params)
            
            if response.status_code != 200:
                return None
            
            data = response.json()
            
            if data.get('status') == 'OK' and data.get('results'):
                quote = data['results'][0]
                return {
                    'bid': quote.get('bid', 0),
                    'ask': quote.get('ask', 0),
                    'last': quote.get('last', (quote.get('bid', 0) + quote.get('ask', 0)) / 2),
                    'volume': quote.get('day_volume', 0),
                    'timestamp': quote.get('participant_timestamp')
                }
            
            return None
            
        except Exception as e:
            logger.error(f"Error getting quote for {option_ticker}: {e}")
            return None
    
    def get_option_trades(self, option_ticker: str, limit: int = 100) -> List[Dict]:
        """Get recent trades for an option"""
        try:
            url = f"{self.base_url}/v3/trades/{option_ticker}"
            params = {
                'order': 'desc',
                'limit': limit
            }
            
            response = self.session.get(url, params=params)
            
            if response.status_code != 200:
                return []
            
            data = response.json()
            
            if data.get('status') == 'OK' and data.get('results'):
                trades = []
                for trade in data['results']:
                    trades.append({
                        'price': trade.get('price', 0),
                        'size': trade.get('size', 0),
                        'timestamp': trade.get('participant_timestamp'),
                        'conditions': trade.get('conditions', [])
                    })
                return trades
            
            return []
            
        except Exception as e:
            logger.error(f"Error getting trades for {option_ticker}: {e}")
            return []
    
    def get_option_open_interest(self, option_ticker: str) -> Optional[int]:
        """Get open interest for an option"""
        try:
            # Get contract details which includes open interest
            url = f"{self.base_url}/v3/reference/options/contracts/{option_ticker}"
            
            response = self.session.get(url)
            
            if response.status_code != 200:
                return None
            
            data = response.json()
            
            if data.get('status') == 'OK' and data.get('results'):
                return data['results'].get('open_interest', 0)
            
            return None
            
        except Exception as e:
            logger.error(f"Error getting open interest for {option_ticker}: {e}")
            return None
    
    def get_options_snapshot(self, underlying_ticker: str) -> Dict:
        """Get snapshot of all options for an underlying"""
        try:
            url = f"{self.base_url}/v3/snapshot/options/{underlying_ticker}"
            
            response = self.session.get(url)
            
            if response.status_code != 200:
                return {}
            
            data = response.json()
            
            if data.get('status') == 'OK' and data.get('results'):
                return self._parse_snapshot(data['results'])
            
            return {}
            
        except Exception as e:
            logger.error(f"Error getting options snapshot for {underlying_ticker}: {e}")
            return {}
    
    def calculate_implied_volatility(self, option_ticker: str) -> Optional[float]:
        """Calculate IV for an option (if Greeks data available)"""
        try:
            url = f"{self.base_url}/v3/snapshot/options/{option_ticker}"
            
            response = self.session.get(url)
            
            if response.status_code != 200:
                return None
            
            data = response.json()
            
            if data.get('status') == 'OK' and data.get('results'):
                # Polygon provides implied volatility in the snapshot
                return data['results'].get('implied_volatility', 0.30)
            
            return 0.30  # Default IV
            
        except Exception as e:
            logger.error(f"Error calculating IV for {option_ticker}: {e}")
            return 0.30
    
    def _parse_contract(self, contract: Dict) -> Dict:
        """Parse Polygon contract data"""
        return {
            'symbol': contract['ticker'],
            'strike': contract['strike_price'],
            'expiry': contract['expiration_date'],
            'type': contract['contract_type'],
            'shares_per_contract': contract.get('shares_per_contract', 100),
            'open_interest': 0,  # Will be updated with snapshot data
            'iv': 0.30  # Default, will be updated
        }
    
    def _parse_snapshot(self, snapshot_data: List[Dict]) -> Dict:
        """Parse snapshot data"""
        parsed = {
            'calls': [],
            'puts': [],
            'total_volume': 0,
            'total_open_interest': 0
        }
        
        for contract in snapshot_data:
            details = {
                'symbol': contract['details']['ticker'],
                'strike': contract['details']['strike_price'],
                'expiry': contract['details']['expiration_date'],
                'bid': contract['last_quote'].get('bid', 0),
                'ask': contract['last_quote'].get('ask', 0),
                'last': contract['day'].get('close', 0),
                'volume': contract['day'].get('volume', 0),
                'open_interest': contract['open_interest'],
                'iv': contract['greeks'].get('iv', 0.30) if 'greeks' in contract else 0.30,
                'delta': contract['greeks'].get('delta', 0) if 'greeks' in contract else 0,
                'gamma': contract['greeks'].get('gamma', 0) if 'greeks' in contract else 0,
                'theta': contract['greeks'].get('theta', 0) if 'greeks' in contract else 0,
                'vega': contract['greeks'].get('vega', 0) if 'greeks' in contract else 0
            }
            
            if contract['details']['contract_type'] == 'call':
                parsed['calls'].append(details)
            else:
                parsed['puts'].append(details)
            
            parsed['total_volume'] += details['volume']
            parsed['total_open_interest'] += details['open_interest']
        
        parsed['calls'] = pd.DataFrame(parsed['calls'])
        parsed['puts'] = pd.DataFrame(parsed['puts'])
        
        return parsed