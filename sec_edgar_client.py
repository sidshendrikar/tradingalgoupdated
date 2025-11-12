"""
SEC EDGAR API Client - Free access to company filings
No API key required - uses SEC's public EDGAR API
"""

import requests
import pandas as pd
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional
import time
import json

logger = logging.getLogger(__name__)

class SECEdgarClient:
    """Client for SEC EDGAR data - completely free, no API key needed"""
    
    def __init__(self):
        self.base_url = "https://data.sec.gov"
        self.headers = {
            'User-Agent': 'Personal Use sidshendrikar@yahoo.com',  # Use your actual email
            'Accept': 'application/json'
        }
        self.rate_limit_delay = 0.1  # SEC allows 10 requests per second
        self.last_request_time = 0
        
    def _rate_limit(self):
        """Respect SEC rate limits"""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)
        self.last_request_time = time.time()
    
    def get_company_tickers(self) -> Dict:
        """Get mapping of tickers to CIKs"""
        try:
            url = "https://www.sec.gov/files/company_tickers.json"
            
            # Fix: Add proper headers
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
                'Accept': 'application/json'
            }
            
            response = requests.get(url, headers=headers, timeout=10)
            
            if response.status_code == 200:
                return response.json()
            else:
                # Try alternative URL
                alt_url = "https://www.sec.gov/Archives/edgar/cik-lookup-data.txt"
                response = requests.get(alt_url, headers=headers)
                # Parse the text file format...
                
            return {}
        except Exception as e:
            logger.error(f"Error fetching tickers: {e}")
            return {}
    
    def get_cik(self, ticker: str) -> Optional[str]:
        """Get CIK for a ticker symbol"""
        try:
            tickers_data = self.get_company_tickers()
            for item in tickers_data.values():
                if item['ticker'] == ticker.upper():
                    # Pad CIK to 10 digits
                    return str(item['cik_str']).zfill(10)
            return None
        except Exception as e:
            logger.error(f"Error getting CIK for {ticker}: {e}")
            return None
    
    def get_company_facts(self, ticker: str) -> Dict:
        """Get comprehensive company facts and financials"""
        try:
            cik = self.get_cik(ticker)
            if not cik:
                return {}
            
            self._rate_limit()
            url = f"{self.base_url}/api/xbrl/companyfacts/CIK{cik}.json"
            response = requests.get(url, headers=self.headers)
            
            if response.status_code == 200:
                return response.json()
            return {}
            
        except Exception as e:
            logger.error(f"Error getting company facts for {ticker}: {e}")
            return {}
    
    def get_recent_filings(self, ticker: str, form_type: str = None) -> List[Dict]:
        """Get recent filings for a company"""
        try:
            cik = self.get_cik(ticker)
            if not cik:
                return []
            
            self._rate_limit()
            url = f"{self.base_url}/submissions/CIK{cik}.json"
            response = requests.get(url, headers=self.headers)
            
            if response.status_code == 200:
                data = response.json()
                recent_filings = data.get('filings', {}).get('recent', {})
                
                # Convert to list of dicts
                filings = []
                if recent_filings:
                    num_filings = len(recent_filings.get('accessionNumber', []))
                    for i in range(min(50, num_filings)):  # Get last 50 filings
                        filing = {
                            'accessionNumber': recent_filings['accessionNumber'][i],
                            'filingDate': recent_filings['filingDate'][i],
                            'form': recent_filings['form'][i],
                            'primaryDocument': recent_filings.get('primaryDocument', [None])[i],
                            'reportDate': recent_filings.get('reportDate', [None])[i],
                        }
                        
                        # Filter by form type if specified
                        if form_type is None or filing['form'] == form_type:
                            filings.append(filing)
                
                return filings
            return []
            
        except Exception as e:
            logger.error(f"Error getting filings for {ticker}: {e}")
            return []
    
    def get_insider_transactions(self, ticker: str) -> List[Dict]:
        """Get insider transactions from Forms 3, 4, and 5"""
        try:
            # Get Forms 4 (insider trading reports)
            filings = self.get_recent_filings(ticker, '4')
            
            transactions = []
            for filing in filings[:20]:  # Process last 20 Form 4s
                trans_data = {
                    'filing_date': filing['filingDate'],
                    'accession_number': filing['accessionNumber'],
                    'form_type': '4',
                    'document': filing.get('primaryDocument', '')
                }
                transactions.append(trans_data)
            
            return transactions
            
        except Exception as e:
            logger.error(f"Error getting insider transactions: {e}")
            return []
    
    def analyze_fundamentals(self, ticker: str) -> Dict:
        """Analyze fundamental data from company facts"""
        try:
            facts = self.get_company_facts(ticker)
            if not facts:
                return {}
            
            fundamentals = {}
            
            # Extract key metrics from facts
            facts_data = facts.get('facts', {})
            
            # Get US GAAP data
            us_gaap = facts_data.get('us-gaap', {})
            
            # Revenue
            if 'Revenues' in us_gaap:
                revenue_data = us_gaap['Revenues']['units']['USD']
                recent_revenue = self._get_most_recent_value(revenue_data)
                fundamentals['revenue'] = recent_revenue
            
            # Net Income
            if 'NetIncomeLoss' in us_gaap:
                income_data = us_gaap['NetIncomeLoss']['units']['USD']
                recent_income = self._get_most_recent_value(income_data)
                fundamentals['net_income'] = recent_income
            
            # Assets
            if 'Assets' in us_gaap:
                assets_data = us_gaap['Assets']['units']['USD']
                recent_assets = self._get_most_recent_value(assets_data)
                fundamentals['total_assets'] = recent_assets
            
            # Liabilities
            if 'Liabilities' in us_gaap:
                liabilities_data = us_gaap['Liabilities']['units']['USD']
                recent_liabilities = self._get_most_recent_value(liabilities_data)
                fundamentals['total_liabilities'] = recent_liabilities
            
            # EPS
            if 'EarningsPerShareBasic' in us_gaap:
                eps_data = us_gaap['EarningsPerShareBasic']['units']['USD/shares']
                recent_eps = self._get_most_recent_value(eps_data)
                fundamentals['eps_basic'] = recent_eps
            
            # Calculate ratios
            if 'total_assets' in fundamentals and 'total_liabilities' in fundamentals:
                fundamentals['debt_to_equity'] = (
                    fundamentals['total_liabilities'] / 
                    (fundamentals['total_assets'] - fundamentals['total_liabilities'])
                    if fundamentals['total_assets'] > fundamentals['total_liabilities'] else 0
                )
            
            if 'net_income' in fundamentals and 'revenue' in fundamentals:
                fundamentals['profit_margin'] = (
                    fundamentals['net_income'] / fundamentals['revenue']
                    if fundamentals['revenue'] > 0 else 0
                )
            
            return fundamentals
            
        except Exception as e:
            logger.error(f"Error analyzing fundamentals: {e}")
            return {}
    
    def _get_most_recent_value(self, data_list: List[Dict]) -> float:
        """Get most recent value from XBRL data"""
        try:
            # Filter for 10-K and 10-Q forms
            annual_quarterly = [d for d in data_list if d.get('form') in ['10-K', '10-Q']]
            if not annual_quarterly:
                annual_quarterly = data_list
            
            # Sort by end date
            sorted_data = sorted(annual_quarterly, key=lambda x: x.get('end', ''), reverse=True)
            
            if sorted_data:
                return sorted_data[0].get('val', 0)
            return 0
            
        except Exception as e:
            logger.error(f"Error extracting value: {e}")
            return 0
        
    # Add these methods to SECEdgarClient class:

    def get_13f_filings(self, cik: str = None) -> List[Dict]:
        """Get 13F filings for institutional holdings"""
        try:
            if not cik:
                # Get 13F filings from multiple major institutions
                major_institutions = {
                    '0001067983': 'Berkshire Hathaway',
                    '0001336528': 'Bridgewater',
                    '0001037389': 'Renaissance',
                    '0000102909': 'Morgan Stanley'
                }
                
                all_filings = []
                for inst_cik, inst_name in major_institutions.items():
                    filings = self._get_institution_13f(inst_cik)
                    for filing in filings:
                        filing['institution'] = inst_name
                        all_filings.extend(filings)
                
                return all_filings
            
            return self._get_institution_13f(cik)
            
        except Exception as e:
            logger.error(f"Error getting 13F filings: {e}")
            return []

    def _get_institution_13f(self, cik: str) -> List[Dict]:
        """Get 13F filings for a specific institution"""
        try:
            self._rate_limit()
            
            url = f"{self.base_url}/submissions/CIK{cik.zfill(10)}.json"
            response = requests.get(url, headers=self.headers)
            
            if response.status_code == 200:
                data = response.json()
                filings = data.get('filings', {}).get('recent', {})
                
                thirteen_f_filings = []
                if filings:
                    forms = filings.get('form', [])
                    for i, form in enumerate(forms[:20]):  # Last 20 filings
                        if form == '13F-HR':
                            thirteen_f_filings.append({
                                'accessionNumber': filings['accessionNumber'][i],
                                'filingDate': filings['filingDate'][i],
                                'reportDate': filings.get('reportDate', [None])[i],
                                'cik': cik
                            })
                
                return thirteen_f_filings
            
            return []
            
        except Exception as e:
            logger.error(f"Error getting 13F for CIK {cik}: {e}")
            return []

    def parse_13f_holdings(self, symbol: str) -> Dict:
        """Parse 13F filings to find institutional positions in a stock"""
        try:
            # This would parse the actual 13F XML/HTML filings
            # For now, return structured data
            filings = self.get_13f_filings()
            
            holdings = {
                'total_institutions': 0,
                'total_shares': 0,
                'recent_changes': [],
                'major_holders': []
            }
            
            # Would parse actual 13F data here
            # For demonstration, return placeholder
            return holdings
            
        except Exception as e:
            logger.error(f"Error parsing 13F holdings for {symbol}: {e}")
            return {}
            
