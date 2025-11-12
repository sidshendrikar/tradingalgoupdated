#!/usr/bin/env python3
"""
shared_communication.py - Communication bridge between analyzer and executor
Handles inter-process communication for the two-tier system
"""

import json
import sqlite3
import threading
from datetime import datetime
from enum import Enum
from typing import Dict, List, Any, Optional
import logging
from queue import Queue, Empty
import pickle
import os

logger = logging.getLogger(__name__)

class MessageType(Enum):
    """Message types for inter-component communication"""
    # Analyzer -> Executor
    WATCHLIST_UPDATE = "watchlist_update"
    MARKET_ALERT = "market_alert"
    SIGNAL = "signal"
    RESEARCH_COMPLETE = "research_complete"
    
    # Executor -> Analyzer
    TRADE_EXECUTED = "trade_executed"
    POSITION_UPDATE = "position_update"
    PERFORMANCE_UPDATE = "performance_update"
    
    # Bidirectional
    FORCE_SCAN = "force_scan"
    SHUTDOWN = "shutdown"
    HEARTBEAT = "heartbeat"
    STATUS_REQUEST = "status_request"
    STATUS_RESPONSE = "status_response"

class CommunicationBridge:
    """
    Base communication bridge using database and files
    Allows analyzer and executor to run independently
    """
    
    def __init__(self, component_name: str):
        self.component_name = component_name
        self.db_path = 'unified_trading.db'
        self.message_queue = Queue()
        self.setup_database()
        
        # Start message polling thread
        self.running = True
        self.poll_thread = threading.Thread(target=self._poll_messages)
        self.poll_thread.daemon = True
        self.poll_thread.start()
    
    def setup_database(self):
        """Setup message queue table in database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS message_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sender TEXT,
                receiver TEXT,
                message_type TEXT,
                payload TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                processed BOOLEAN DEFAULT 0
            )
        ''')
        
        # Clean old messages (older than 1 day)
        cursor.execute('''
            DELETE FROM message_queue 
            WHERE timestamp < datetime('now', '-1 day')
        ''')
        
        conn.commit()
        conn.close()
    
    def send_message(self, msg_type: MessageType, data: Dict, 
                    receiver: str = None) -> bool:
        """Send a message to another component"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO message_queue (sender, receiver, message_type, payload)
                VALUES (?, ?, ?, ?)
            ''', (
                self.component_name,
                receiver or 'ALL',
                msg_type.value,
                json.dumps(data)
            ))
            
            conn.commit()
            conn.close()
            
            logger.debug(f"Sent {msg_type.value} message")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send message: {e}")
            return False
    
    def get_messages(self) -> List[Dict]:
        """Get pending messages for this component"""
        messages = []
        
        try:
            # Get from queue (non-blocking)
            while not self.message_queue.empty():
                try:
                    msg = self.message_queue.get_nowait()
                    messages.append(msg)
                except Empty:
                    break
            
        except Exception as e:
            logger.error(f"Failed to get messages: {e}")
        
        return messages
    
    def _poll_messages(self):
        """Background thread to poll for new messages"""
        while self.running:
            try:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                # Get unprocessed messages for this component
                cursor.execute('''
                    SELECT id, sender, message_type, payload, timestamp
                    FROM message_queue
                    WHERE (receiver = ? OR receiver = 'ALL')
                    AND processed = 0
                    ORDER BY timestamp
                ''', (self.component_name,))
                
                messages = cursor.fetchall()
                
                for msg_id, sender, msg_type, payload, timestamp in messages:
                    # Parse and queue message
                    try:
                        data = json.loads(payload)
                        
                        self.message_queue.put({
                            'id': msg_id,
                            'sender': sender,
                            'type': msg_type,
                            'data': data,
                            'timestamp': timestamp
                        })
                        
                        # Mark as processed
                        cursor.execute('''
                            UPDATE message_queue 
                            SET processed = 1 
                            WHERE id = ?
                        ''', (msg_id,))
                        
                    except Exception as e:
                        logger.error(f"Failed to process message {msg_id}: {e}")
                
                conn.commit()
                conn.close()
                
                # Poll every second
                import time
                time.sleep(1)
                
            except Exception as e:
                logger.error(f"Polling error: {e}")
                import time
                time.sleep(5)  # Wait longer on error
    
    def shutdown(self):
        """Shutdown the bridge"""
        self.running = False
        if self.poll_thread.is_alive():
            self.poll_thread.join(timeout=2)

class AnalyzerBridge(CommunicationBridge):
    """Bridge specifically for the Research Analyzer"""
    
    def __init__(self):
        super().__init__('analyzer')
    
    def notify_watchlist_update(self, stocks: List[str], scores: Dict):
        """Notify executor about watchlist update"""
        self.send_message(
            MessageType.WATCHLIST_UPDATE,
            {
                'timestamp': datetime.now().isoformat(),
                'count': len(stocks),
                'top_10': stocks[:10],
                'scores': {s: scores.get(s, 0) for s in stocks[:10]}
            },
            'executor'
        )
    
    def send_trading_signal(self, symbol: str, action: str, 
                           confidence: float, metadata: Dict):
        """Send trading signal to executor"""
        self.send_message(
            MessageType.SIGNAL,
            {
                'symbol': symbol,
                'action': action,
                'confidence': confidence,
                'metadata': metadata,
                'timestamp': datetime.now().isoformat()
            },
            'executor'
        )
    
    def alert_market_condition(self, condition: str, severity: str, 
                              details: Dict):
        """Alert about market conditions"""
        self.send_message(
            MessageType.MARKET_ALERT,
            {
                'condition': condition,
                'severity': severity,  # 'info', 'warning', 'critical'
                'details': details,
                'timestamp': datetime.now().isoformat()
            },
            'executor'
        )

class ExecutorBridge(CommunicationBridge):
    """Bridge specifically for the Fast Executor"""
    
    def __init__(self):
        super().__init__('executor')
    
    def report_trade(self, symbol: str, side: str, quantity: int, 
                    price: float, order_id: str):
        """Report trade execution to analyzer"""
        self.send_message(
            MessageType.TRADE_EXECUTED,
            {
                'symbol': symbol,
                'side': side,
                'quantity': quantity,
                'price': price,
                'order_id': order_id,
                'timestamp': datetime.now().isoformat()
            },
            'analyzer'
        )
    
    def update_position(self, positions: Dict):
        """Update analyzer about current positions"""
        position_data = {}
        
        for symbol, pos in positions.items():
            position_data[symbol] = {
                'quantity': pos.quantity,
                'entry_price': pos.entry_price,
                'current_price': pos.current_price,
                'unrealized_pnl': pos.unrealized_pnl,
                'entry_time': pos.entry_time.isoformat()
            }
        
        self.send_message(
            MessageType.POSITION_UPDATE,
            {
                'positions': position_data,
                'count': len(positions),
                'timestamp': datetime.now().isoformat()
            },
            'analyzer'
        )
    
    def report_performance(self, stats: Dict):
        """Report performance metrics to analyzer"""
        self.send_message(
            MessageType.PERFORMANCE_UPDATE,
            {
                'daily_pnl': stats.get('daily_pnl', 0),
                'total_pnl': stats.get('total_pnl', 0),
                'trades_today': stats.get('trades_today', 0),
                'win_rate': stats.get('win_rate', 0),
                'timestamp': datetime.now().isoformat()
            },
            'analyzer'
        )
    
    def request_scan(self, scan_type: str = 'comprehensive'):
        """Request analyzer to perform a scan"""
        self.send_message(
            MessageType.FORCE_SCAN,
            {
                'scan_type': scan_type,
                'requested_by': 'executor',
                'timestamp': datetime.now().isoformat()
            },
            'analyzer'
        )

class SharedState:
    """
    Shared state manager using file-based storage
    For data that needs to persist between restarts
    """
    
    def __init__(self):
        self.state_file = 'data/shared_state.pkl'
        self.lock = threading.Lock()
        self.state = self.load_state()
    
    def load_state(self) -> Dict:
        """Load shared state from file"""
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, 'rb') as f:
                    return pickle.load(f)
            except:
                pass
        
        # Default state
        return {
            'last_scan': None,
            'market_status': 'unknown',
            'system_status': 'initialized',
            'daily_stats': {},
            'alerts': []
        }
    
    def save_state(self):
        """Save shared state to file"""
        os.makedirs('data', exist_ok=True)
        
        with self.lock:
            with open(self.state_file, 'wb') as f:
                pickle.dump(self.state, f)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get value from shared state"""
        with self.lock:
            return self.state.get(key, default)
    
    def set(self, key: str, value: Any):
        """Set value in shared state"""
        with self.lock:
            self.state[key] = value
            self.save_state()
    
    def update(self, updates: Dict):
        """Update multiple values"""
        with self.lock:
            self.state.update(updates)
            self.save_state()

# Singleton instances
_shared_state = None

def get_shared_state() -> SharedState:
    """Get singleton shared state instance"""
    global _shared_state
    if _shared_state is None:
        _shared_state = SharedState()
    return _shared_state