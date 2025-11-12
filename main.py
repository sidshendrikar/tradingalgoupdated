#!/usr/bin/env python3
"""
main.py - SIMPLIFIED TRADING SYSTEM LAUNCHER
Starts the research analyzer and trade executor
"""

import os
import sys
import time
import signal
import subprocess
from datetime import datetime
import pytz

# ==================== DISPLAY BANNER ====================
def display_banner():
    """Display startup banner"""
    print("=" * 60)
    print("AUTONOMOUS TRADING SYSTEM v2.0")
    print("Simplified: Stocks Only")
    print("=" * 60)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Mode: Paper Trading")
    print("=" * 60)

# ==================== CHECK REQUIREMENTS ====================
def check_requirements():
    """Check if all requirements are met"""
    errors = []
    api = TradingClient(config.ALPACA_API_KEY, config.ALPACA_API_SECRET)
    account = api.get_account()
    capital = float(account.portfolio_value)
    
    if capital < 2000:
        print(f"⚠️ Warning: Account has ${capital:.2f}, minimum $2000 recommended")
    
    if capital < 25000:
        print("📊 Swing Trading Mode - PDT restrictions active")
        config.PDT_PROTECTION = True
    else:
        print("🚀 Day Trading Mode Available")

    
    # Check Python version
    if sys.version_info < (3, 8):
        errors.append("Python 3.8+ required")
    
    # Check required files
    required_files = [
        'analyzer_main.py',
        'executor_main.py',
        'config.py',
        'market_data.py',
        'market_universe.py',
        'advanced_technical.py',
        'quantitative_analysis.py',
        'ml_ensemble.py',
        'sentiment_aggregator.py',
        'lstm_predictor.py',
        'alternative_data.py',
        'shared_communication.py',
        'fast_scanner.py',
        'fast_executor.py'
    ]
    
    for file in required_files:
        if not os.path.exists(file):
            errors.append(f"Missing file: {file}")
    
    # Check directories
    required_dirs = ['logs', 'models', 'data', 'backups']
    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            os.makedirs(dir_name)
            print(f"  Created directory: {dir_name}")
    
    # Check database
    if not os.path.exists('unified_trading.db'):
        print("  Creating database...")
        # Will be created by analyzer on first run
    
    if errors:
        print("\n❌ ERRORS FOUND:")
        for error in errors:
            print(f"  - {error}")
        sys.exit(1)
    
    print("✅ All requirements met\n")

# ==================== MARKET STATUS ====================
def check_market_status():
    """Check if market is open"""
    et = pytz.timezone('US/Eastern')
    now = datetime.now(et)
    
    if now.weekday() >= 5:
        return False, "Weekend - Market Closed"
    
    current_time = now.time()
    
    if current_time < datetime.strptime('04:00', '%H:%M').time():
        return False, "Pre-market hasn't started"
    elif current_time < datetime.strptime('09:30', '%H:%M').time():
        return False, "Pre-market (opens at 9:30 AM ET)"
    elif current_time < datetime.strptime('16:00', '%H:%M').time():
        return True, "Market Open"
    elif current_time < datetime.strptime('20:00', '%H:%M').time():
        return False, "After-hours trading"
    else:
        return False, "Market Closed"

# ==================== PROCESS MANAGER ====================
class ProcessManager:
    def __init__(self):
        self.processes = {}
        self.running = True
    
    def start_component(self, name, script):
        """Start a component"""
        try:
            print(f"Starting {name}...")
            process = subprocess.Popen(
                [sys.executable, script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                bufsize=1
            )
            self.processes[name] = process
            print(f"  ✅ {name} started (PID: {process.pid})")
            return process
        except Exception as e:
            print(f"  ❌ Failed to start {name}: {e}")
            return None
    
    def stop_all(self):
        """Stop all components"""
        print("\nStopping all components...")
        for name, process in self.processes.items():
            try:
                process.terminate()
                process.wait(timeout=5)
                print(f"  ✅ {name} stopped")
            except:
                process.kill()
                print(f"  ⚠️  {name} force killed")
    
    def check_health(self):
        """Check if all processes are running"""
        for name, process in list(self.processes.items()):
            if process.poll() is not None:
                print(f"  ⚠️  {name} crashed - restarting...")
                if name == "Analyzer":
                    self.start_component("Analyzer", "analyzer_main.py")
                elif name == "Executor":
                    self.start_component("Executor", "executor_main.py")
    
    def show_status(self):
        """Show system status"""
        print("\n" + "=" * 60)
        print(f"SYSTEM STATUS - {datetime.now().strftime('%H:%M:%S')}")
        print("=" * 60)
        
        is_open, status = check_market_status()
        print(f"Market: {status}")
        
        for name, process in self.processes.items():
            if process.poll() is None:
                print(f"  ✅ {name}: Running (PID {process.pid})")
            else:
                print(f"  ❌ {name}: Stopped")
        
        # Show database stats
        try:
            import sqlite3
            conn = sqlite3.connect('unified_trading.db')
            cursor = conn.cursor()
            
            # Watchlist size
            cursor.execute("SELECT COUNT(*) FROM watchlist")
            watchlist_size = cursor.fetchone()[0]
            print(f"\nWatchlist: {watchlist_size} stocks")
            
            # Top 5 stocks
            cursor.execute("SELECT symbol, score FROM watchlist ORDER BY score DESC LIMIT 5")
            top_stocks = cursor.fetchall()
            if top_stocks:
                print("Top opportunities:")
                for symbol, score in top_stocks:
                    print(f"  {symbol}: {score:.2f}")
            
            conn.close()
        except:
            pass
        
        print("=" * 60)

# ==================== MAIN LAUNCHER ====================
def main():
    """Main launcher"""
    display_banner()
    check_requirements()
    
    # Create process manager
    manager = ProcessManager()
    
    # Signal handlers
    def signal_handler(sig, frame):
        print("\n\nShutdown requested...")
        manager.running = False
        manager.stop_all()
        print("\n✅ System stopped")
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Start components
    print("STARTING COMPONENTS")
    print("=" * 60)
    
    # Always start analyzer (runs 24/7)
    analyzer = manager.start_component("Analyzer", "analyzer_main.py")
    
    # Wait a bit for analyzer to initialize
    time.sleep(5)
    
    # Start executor
    executor = manager.start_component("Executor", "executor_main.py")
    
    if not analyzer or not executor:
        print("\n❌ Failed to start all components")
        manager.stop_all()
        sys.exit(1)
    
    print("\n✅ SYSTEM RUNNING")
    print("Press Ctrl+C to stop\n")
    
    # Monitor loop
    last_status = datetime.now()
    last_health = datetime.now()
    
    while manager.running:
        try:
            now = datetime.now()
            
            # Health check every 30 seconds
            if (now - last_health).seconds > 30:
                manager.check_health()
                last_health = now
            
            # Status display every 5 minutes
            if (now - last_status).seconds > 300:
                manager.show_status()
                last_status = now
            
            # Check for output from processes
            for name, process in manager.processes.items():
                try:
                    # Non-blocking read
                    line = process.stdout.readline()
                    if line and any(keyword in line for keyword in ['ERROR', 'SIGNAL', 'ENTRY', 'EXIT']):
                        print(f"[{name}] {line.strip()}")
                except:
                    pass
            
            time.sleep(1)
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Monitor error: {e}")
            time.sleep(5)
    
    # Cleanup
    manager.stop_all()
    print("\n✅ System shutdown complete")

if __name__ == "__main__":
    main()