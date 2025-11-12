# sec_analyzer.py
"""
SEC EDGAR Data Analyzer
Analyzes company filings for fundamental insights
"""

import logging
import requests
from typing import Dict, Optional, List, Any
from datetime import datetime, timedelta
import config

logger = logging.getLogger(__name__)

class SECAnalyzer:
    """Analyze SEC filings for fundamental data"""
    
    def __init__(self):
        """Initialize SEC analyzer"""
        self.base_url = "https://data.sec.gov"
        self.headers = {
            'User-Agent': config.SEC_USER_AGENT if hasattr(config, 'SEC_USER_AGENT') else 'User user@email.com'
        }
        logger.info("SEC analyzer initialized")
    
    def analyze(self, symbol: str) -> Dict:
        """
        Analyze SEC filings for a symbol
        Returns fundamental score 0-100
        """
        try:
            # Get CIK for symbol
            cik = self._get_cik(symbol)
            if not cik:
                return {'score': 50, 'confidence': 0}
            
            # Get recent filings
            filings = self._get_recent_filings(cik)
            
            # Analyze filing metrics
            score = self._calculate_sec_score(filings)
            
            return {
                'symbol': symbol,
                'score': score,
                'filings_count': len(filings) if filings else 0,
                'confidence': 70 if filings else 30
            }
            
        except Exception as e:
            logger.error(f"SEC analysis error for {symbol}: {str(e)}")
            return {'score': 50, 'confidence': 0}
    
    def _get_cik(self, symbol: str) -> Optional[str]:
        """Get CIK from ticker symbol"""
        try:
            # Use SEC's ticker mapping
            url = f"{self.base_url}/submissions/CIK{symbol.upper()}.json"
            response = requests.get(url, headers=self.headers, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                return data.get('cik')
                
        except Exception as e:
            logger.debug(f"Error getting CIK for {symbol}: {str(e)}")
        
        return None
    
    def _get_recent_filings(self, cik: str) -> List[Dict]:
        """Get recent filings for a CIK"""
        try:
            url = f"{self.base_url}/submissions/CIK{cik}.json"
            response = requests.get(url, headers=self.headers, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                recent_filings = data.get('filings', {}).get('recent', {})
                return recent_filings
                
        except Exception as e:
            logger.debug(f"Error getting filings for CIK {cik}: {str(e)}")
        
        return []
    
    def _calculate_sec_score(self, filings: Dict) -> float:
        """Calculate score based on filing data"""
        if not filings:
            return 50
        
        score = 50  # Base score
        
        # Check for recent 10-K or 10-Q
        forms = filings.get('form', [])[:20] if isinstance(filings, dict) else []
        
        if forms:
            if '10-K' in forms:
                score += 10  # Annual report filed
            if '10-Q' in forms[:5]:
                score += 10  # Recent quarterly report
            if '8-K' in forms[:10]:
                score += 5  # Recent material events
            
            # Check filing frequency (regular = good)
            filing_dates = filings.get('filingDate', [])[:20]
            if len(filing_dates) >= 4:
                score += 10  # Regular filer
        
        return min(score, 90)
