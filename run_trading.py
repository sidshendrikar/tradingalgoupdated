#!/usr/bin/env python3
"""
run_trading.py - SIMPLE STARTUP SCRIPT
Runs both analyzer and executor with proper error handling
"""

import subprocess
import sys
import time
import os
from pathlib import Path
from datetime import datetime

def check_requirements():
    """Check if all required packages are installed"""
    required = [
        'alpaca-py',
        'pandas',
        'numpy',
        'yfinance',
        'requests',
        'pytz',
        'scikit-learn'
    ]
    
    missing = []
    for package in required:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"Missing packages: {', '.join(missing)}")
        print("Installing...")
        for package in missing:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
        print("Installation complete")
    else:
        print("✓ All requirements satisfied")

def setup_directories():
    """Create required directories"""
    dirs = ['logs', 'backups', 'models']
    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)
    print(f"✓ Directories ready: {', '.join(dirs)}")

def clean_old_logs():
    """Clean logs older than 7 days"""
    from datetime import datetime, timedelta
    import glob
    
    cutoff = datetime.now() - timedelta(days=7)
    
    for log_file in glob.glob('logs/*.log'):
        try:
            file_time = datetime.fromtimestamp(os.path.getmtime(log_file))
            if file_time < cutoff:
                os.remove(log_file)
                print(f"Removed old log: {log_file}")
        except:
            pass

def run_component(script_name, component_name):
    """Run a component with error handling"""
    print(f"\nStarting {component_name}...")
    
    try:
        process = subprocess.Popen(
            [sys.executable, script_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        print(f"✓ {component_name} started (PID: {process.pid})")
        return process
        
    except Exception as e:
        print(f"✗ Failed to start {component_name}: {e}")
        return None

def monitor_processes(processes):
    """Monitor running processes and restart if needed"""
    while True:
        try:
            time.sleep(10)  # Check every 10 seconds
            
            for name, process in processes.items():
                if process and process.poll() is not None:
                    # Process died
                    print(f"\n⚠️ {name} stopped with code {process.returncode}")
                    print(f"Restarting {name}...")
                    
                    if name == "Analyzer":
                        new_process = run_component("analyzer_main.py", "Analyzer")
                    elif name == "Executor":
                        new_process = run_component("executor_main.py", "Executor")
                    else:
                        new_process = None
                    
                    if new_process:
                        processes[name] = new_process
                        print(f"✓ {name} restarted")
                        
        except KeyboardInterrupt:
            print("\n\nShutdown requested...")
            break
        except Exception as e:
            print(f"Monitor error: {e}")

def main():
    """Main startup function"""
    print("=" * 80)
    print("TRADING SYSTEM STARTUP")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    # Check Python version
    if sys.version_info < (3, 7):
        print("ERROR: Python 3.7+ required")
        sys.exit(1)
    
    # Setup
    print("\n1. CHECKING REQUIREMENTS")
    check_requirements()
    
    print("\n2. SETTING UP DIRECTORIES")
    setup_directories()
    
    print("\n3. CLEANING OLD LOGS")
    clean_old_logs()
    
    # Check if config exists
    print("\n4. CHECKING CONFIGURATION")
    if not os.path.exists('config.py'):
        print("ERROR: config.py not found!")
        sys.exit(1)
    
    try:
        import config
        print(f"✓ Configuration loaded")
        print(f"  Database: {config.DATABASE_PATH}")
        print(f"  Max Positions: {config.MAX_POSITIONS}")
        print(f"  Mode: {'PAPER' if 'paper' in config.ALPACA_BASE_URL else 'LIVE'}")
    except Exception as e:
        print(f"ERROR loading config: {e}")
        sys.exit(1)
    
    # Start components
    print("\n5. STARTING COMPONENTS")
    
    processes = {}
    
    # Start analyzer first (it populates the database)
    analyzer = run_component("analyzer_main.py", "Research Analyzer")
    if analyzer:
        processes["Analyzer"] = analyzer
        time.sleep(5)  # Give it time to initialize
    
    # Start executor
    executor = run_component("executor_main.py", "Trading Executor")
    if executor:
        processes["Executor"] = executor
    
    if not processes:
        print("\nERROR: No components started successfully")
        sys.exit(1)
    
    print("\n" + "=" * 80)
    print("SYSTEM RUNNING")
    print("Press Ctrl+C to stop")
    print("=" * 80)
    
    # Monitor processes
    try:
        monitor_processes(processes)
    except KeyboardInterrupt:
        pass
    
    # Shutdown
    print("\nShutting down components...")
    for name, process in processes.items():
        if process and process.poll() is None:
            print(f"Stopping {name}...")
            process.terminate()
            time.sleep(2)
            if process.poll() is None:
                process.kill()
    
    print("\n✓ System shutdown complete")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nFATAL ERROR: {e}")
        sys.exit(1)