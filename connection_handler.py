import time
import logging
from typing import Any, Callable, Optional
from functools import wraps
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

class RobustAPIClient:
    """Wrapper for API clients with automatic retry and rate limiting"""
    
    def __init__(self, base_client, max_retries=3, backoff_factor=1.0):
        self.client = base_client
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.request_times = []
        self.rate_limit_delay = 0.2  # 200ms between requests
        
    def with_retry(self, func: Callable, *args, **kwargs) -> Any:
        """Execute function with retry logic"""
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                # Rate limiting
                self._rate_limit()
                
                # Try the function
                result = func(*args, **kwargs)
                return result
                
            except (requests.exceptions.ConnectionError, 
                    requests.exceptions.Timeout,
                    ConnectionResetError,
                    ConnectionAbortedError) as e:
                last_exception = e
                wait_time = self.backoff_factor * (2 ** attempt)
                logger.warning(f"Connection error (attempt {attempt + 1}/{self.max_retries}): {e}")
                logger.info(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
                
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 429:  # Rate limit
                    wait_time = int(e.response.headers.get('Retry-After', 60))
                    logger.warning(f"Rate limited. Waiting {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    raise
            
            except Exception as e:
                logger.error(f"Unexpected error: {e}")
                raise
        
        # All retries failed
        logger.error(f"All {self.max_retries} attempts failed")
        raise last_exception
    
    def _rate_limit(self):
        """Implement rate limiting"""
        current_time = time.time()
        
        # Clean old request times
        self.request_times = [t for t in self.request_times 
                            if current_time - t < 1.0]
        
        # If too many recent requests, wait
        if len(self.request_times) >= 5:  # Max 5 requests per second
            sleep_time = 1.0 - (current_time - self.request_times[0])
            if sleep_time > 0:
                time.sleep(sleep_time)
        
        # Always wait minimum delay
        time.sleep(self.rate_limit_delay)
        
        # Record this request
        self.request_times.append(time.time())

def create_robust_session() -> requests.Session:
    """Create a requests session with retry logic"""
    session = requests.Session()
    
    # Configure retry strategy
    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET", "PUT", "DELETE", "OPTIONS", "TRACE", "POST"]
    )
    
    adapter = HTTPAdapter(
        max_retries=retry_strategy,
        pool_connections=10,
        pool_maxsize=10
    )
    
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    return session

def retry_on_connection_error(max_retries=3, backoff_factor=1.0):
    """Decorator for retrying functions on connection errors"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                    
                except (ConnectionError, ConnectionResetError, 
                        ConnectionAbortedError, TimeoutError) as e:
                    last_exception = e
                    wait_time = backoff_factor * (2 ** attempt)
                    logger.warning(f"{func.__name__} failed (attempt {attempt + 1}/{max_retries}): {e}")
                    
                    if attempt < max_retries - 1:
                        logger.info(f"Retrying in {wait_time} seconds...")
                        time.sleep(wait_time)
                    
                except Exception as e:
                    logger.error(f"Non-connection error in {func.__name__}: {e}")
                    raise
            
            raise last_exception
        
        return wrapper
    return decorator

class AlpacaConnectionManager:
    """Manages Alpaca API connections with robust error handling"""
    
    def __init__(self, trading_client, data_client):
        self.trading_client = RobustAPIClient(trading_client)
        self.data_client = RobustAPIClient(data_client)
        self.last_reconnect = None
        
    @retry_on_connection_error(max_retries=3, backoff_factor=1.0)
    def get_account(self):
        """Get account with retry logic"""
        return self.trading_client.with_retry(
            self.trading_client.client.get_account
        )
    
    @retry_on_connection_error(max_retries=3, backoff_factor=0.5)
    def get_clock(self):
        """Get market clock with retry logic"""
        return self.trading_client.with_retry(
            self.trading_client.client.get_clock
        )
    
    @retry_on_connection_error(max_retries=3, backoff_factor=1.0)
    def get_snapshot(self, request):
        """Get snapshot with retry logic"""
        return self.data_client.with_retry(
            self.data_client.client.get_stock_snapshot,
            request
        )
    
    @retry_on_connection_error(max_retries=3, backoff_factor=1.0)
    def submit_order(self, order_request):
        """Submit order with retry logic"""
        return self.trading_client.with_retry(
            self.trading_client.client.submit_order,
            order_request
        )
    
    def reconnect_if_needed(self):
        """Check connection and reconnect if necessary"""
        try:
            # Try a simple request
            self.get_clock()
            return True
            
        except Exception as e:
            logger.warning(f"Connection test failed: {e}")
            
            # Wait before reconnecting
            time.sleep(5)
            
            try:
                # Try to reconnect by creating new clients
                logger.info("Attempting to reconnect...")
                self.get_clock()
                logger.info("✅ Reconnection successful")
                self.last_reconnect = time.time()
                return True
                
            except Exception as e:
                logger.error(f"Reconnection failed: {e}")
                return False

