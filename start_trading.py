#!/usr/bin/env python3
"""
start_trading.py - Quick Start Script for Swing Trading System
Run this to start your $1000 swing trading system
"""

import sys
import os
import time
import subprocess
from datetime import datetime
import sqlite3

# Color codes
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
RESET = '\033[0m'

def print_banner():
    """Display startup banner"""
    print("\n" + "=" * 70)
    print(f"{BLUE}🚀 SWING TRADING SYSTEM FOR $1000 🚀{RESET}")
    print("=" * 70)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("Mode: PAPER TRADING")
    print("=" * 70)

def check_prerequisites():
    """Quick check of prerequisites"""
    print(f"\n{YELLOW}Checking prerequisites...{RESET}")
    
    issues = []
    
    # Check config
    try:
        import config
        print(f"{GREEN}✓{RESET} Configuration loaded")
    except ImportError:
        issues.append("config.py not found")
    
    # Check database
    try:
        conn = sqlite3.connect('swing_trading.db')
        conn.close()
        print(f"{GREEN}✓{RESET} Database accessible")
    except:
        issues.append("Database not initialized")
    
    # Check Alpaca
    try:
        from alpaca.trading.client import TradingClient
        import config
        client = TradingClient(config.ALPACA_API_KEY, config.ALPACA_API_SECRET, paper=False)
        account = client.get_account()
        value = float(account.portfolio_value)
        print(f"{GREEN}✓{RESET} Alpaca connected (${value:,.2f})")
        
        if value < 1000:
            print(f"{YELLOW}⚠ Warning: Account has ${value:.2f}, recommended $1000+{RESET}")
    except Exception as e:
        issues.append(f"Alpaca connection failed: {e}")
    
    if issues:
        print(f"\n{RED}Issues found:{RESET}")
        for issue in issues:
            print(f"  - {issue}")
        return False
    
    return True

def run_test():
    """Run system test"""
    print(f"\n{YELLOW}Running system test...{RESET}\n")
    
    try:
        result = subprocess.run([sys.executable, 'test_system.py'], capture_output=False)
        return result.returncode == 0
    except FileNotFoundError:
        print(f"{YELLOW}test_system.py not found, skipping test{RESET}")
        return True

def menu():
    """Display menu options"""
    print("\n" + "=" * 70)
    print("SELECT OPERATION MODE:")
    print("=" * 70)
    print("1. 📊 Run Analysis Only (find opportunities)")
    print("2. 💰 Run Trading Only (execute trades from watchlist)")
    print("3. 🔄 Run Full System (analysis + trading)")
    print("4. 🧪 Test Components")
    print("5. 📈 Quick Market Scan (top 10 stocks)")
    print("6. 🛠️ Initialize Database")
    print("7. ❌ Exit")
    print("=" * 70)
    
    choice = input("\nEnter choice (1-7): ")
    return choice

def run_analysis_only():
    """Run analyzer only"""
    print(f"\n{BLUE}Starting Research Analyzer...{RESET}")
    print("This will scan markets and find opportunities")
    print("Press Ctrl+C to stop\n")
    
    try:
        subprocess.run([sys.executable, 'analyzer_main.py'])
    except KeyboardInterrupt:
        print(f"\n{YELLOW}Analyzer stopped{RESET}")
    except FileNotFoundError:
        print(f"{RED}analyzer_main.py not found!{RESET}")

def run_trading_only():
    """Run executor only"""
    print(f"\n{BLUE}Starting Trade Executor...{RESET}")
    print("This will trade stocks from the watchlist")
    print("Press Ctrl+C to stop\n")
    
    # Check if watchlist has stocks
    try:
        conn = sqlite3.connect('swing_trading.db')
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM watchlist WHERE score >= 7")
        count = cursor.fetchone()[0]
        conn.close()
        
        if count == 0:
            print(f"{YELLOW}⚠ No stocks in watchlist!{RESET}")
            print("Run analysis first to populate watchlist")
            return
        else:
            print(f"Found {count} stocks in watchlist\n")
    except:
        pass
    
    try:
        subprocess.run([sys.executable, 'executor_main.py'])
    except KeyboardInterrupt:
        print(f"\n{YELLOW}Executor stopped{RESET}")
    except FileNotFoundError:
        print(f"{RED}executor_main.py not found!{RESET}")

def run_full_system():
    """Run both analyzer and executor"""
    print(f"\n{BLUE}Starting Full Trading System...{RESET}")
    print("Press Ctrl+C to stop\n")
    
    try:
        # Start analyzer in background
        print("Starting analyzer...")
        analyzer = subprocess.Popen([sys.executable, 'analyzer_main.py'])
        
        # Wait a bit for initial analysis
        print("Waiting for initial analysis...")
        time.sleep(30)
        
        # Start executor
        print("Starting executor...")
        executor = subprocess.Popen([sys.executable, 'executor_main.py'])
        
        print(f"\n{GREEN}System running!{RESET}")
        print("Both analyzer and executor are active")
        print("Press Ctrl+C to stop both\n")
        
        # Wait for processes
        analyzer.wait()
        executor.wait()
        
    except KeyboardInterrupt:
        print(f"\n{YELLOW}Stopping system...{RESET}")
        analyzer.terminate()
        executor.terminate()
        print(f"{GREEN}System stopped{RESET}")

def quick_market_scan():
    """Do a quick market scan"""
    print(f"\n{BLUE}Quick Market Scan{RESET}")
    
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockSnapshotRequest
        import config
        
        client = StockHistoricalDataClient(
            config.ALPACA_API_KEY,
            config.ALPACA_API_SECRET
        )
        
        # Popular stocks to scan
        symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 
                  'TSLA', 'META', 'AMD', 'JPM', 'V']
        
        print(f"Scanning {len(symbols)} stocks...\n")
        
        snapshot = client.get_stock_snapshot(
            StockSnapshotRequest(symbol_or_symbols=symbols)
        )
        
        opportunities = []
        
        for symbol in symbols:
            if symbol in snapshot:
                price = snapshot[symbol].latest_trade.price
                volume = snapshot[symbol].daily_bar.volume if snapshot[symbol].daily_bar else 0
                prev_close = snapshot[symbol].prev_daily_bar.close if snapshot[symbol].prev_daily_bar else price
                
                change_pct = ((price - prev_close) / prev_close) * 100
                
                # Simple scoring
                score = 5.0
                if abs(change_pct) > 2:
                    score += 1
                if volume > 10_000_000:
                    score += 1
                if change_pct > 0:
                    score += 1
                
                opportunities.append({
                    'symbol': symbol,
                    'price': price,
                    'change': change_pct,
                    'volume': volume,
                    'score': score
                })
        
        # Sort by score
        opportunities.sort(key=lambda x: x['score'], reverse=True)
        
        print("TOP OPPORTUNITIES:")
        print("-" * 60)
        print(f"{'Symbol':<8} {'Price':<10} {'Change':<10} {'Volume':<15} {'Score'}")
        print("-" * 60)
        
        for opp in opportunities:
            color = GREEN if opp['change'] > 0 else RED
            print(f"{opp['symbol']:<8} ${opp['price']:<9.2f} "
                  f"{color}{opp['change']:+9.2f}%{RESET} "
                  f"{opp['volume']:<15,} {opp['score']:.1f}")
        
        print("-" * 60)
        
        # Recommend best one
        best = opportunities[0]
        print(f"\n{GREEN}Best opportunity: {best['symbol']} (Score: {best['score']:.1f}){RESET}")
        
        if best['score'] >= 7:
            print(f"Consider adding to watchlist!")
        
    except Exception as e:
        print(f"{RED}Error during scan: {e}{RESET}")

def initialize_database():
    """Initialize or reset database"""
    print(f"\n{YELLOW}Initializing database...{RESET}")
    
    try:
        conn = sqlite3.connect('swing_trading.db')
        cursor = conn.cursor()
        
        # Create tables
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS watchlist (
                symbol TEXT PRIMARY KEY,
                score REAL,
                confidence REAL,
                entry_price REAL,
                stop_loss REAL,
                take_profit REAL,
                position_size REAL,
                reasons TEXT,
                technical_score REAL,
                ml_score REAL,
                lstm_score REAL,
                sentiment_score REAL,
                reddit_score REAL,
                fundamental_score REAL,
                volume_score REAL,
                momentum_score REAL,
                market_cap REAL,
                sector TEXT,
                timestamp TIMESTAMP,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT,
                side TEXT,
                quantity REAL,
                price REAL,
                entry_time TIMESTAMP,
                exit_time TIMESTAMP,
                pnl REAL,
                status TEXT
            )
        ''')
        
        conn.commit()
        
        # Get counts
        cursor.execute("SELECT COUNT(*) FROM watchlist")
        watchlist_count = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM trades")
        trades_count = cursor.fetchone()[0]
        
        conn.close()
        
        print(f"{GREEN}✓{RESET} Database initialized")
        print(f"  Watchlist: {watchlist_count} stocks")
        print(f"  Trades: {trades_count} records")
        
    except Exception as e:
        print(f"{RED}Database error: {e}{RESET}")

def main():
    """Main function"""
    print_banner()
    
    # Check prerequisites
    if not check_prerequisites():
        print(f"\n{RED}Please fix issues before continuing{RESET}")
        response = input("\nContinue anyway? (y/n): ")
        if response.lower() != 'y':
            return
    
    while True:
        choice = menu()
        
        if choice == '1':
            run_analysis_only()
        elif choice == '2':
            run_trading_only()
        elif choice == '3':
            run_full_system()
        elif choice == '4':
            run_test()
        elif choice == '5':
            quick_market_scan()
        elif choice == '6':
            initialize_database()
        elif choice == '7':
            print(f"\n{GREEN}Thank you for using Swing Trading System!{RESET}")
            print("Happy trading! 🚀\n")
            break
        else:
            print(f"{RED}Invalid choice{RESET}")
        
        if choice in ['1', '2', '3', '4', '5', '6']:
            input("\nPress Enter to continue...")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\n{YELLOW}System stopped by user{RESET}")
    except Exception as e:
        print(f"\n{RED}Fatal error: {e}{RESET}")
        import traceback
        traceback.print_exc()