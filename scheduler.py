#!/usr/bin/env python3
"""
scheduler.py - FULLY AUTOMATED trading system scheduler
Manages analyzer, executor, and LSTM training
"""

import schedule
import time
import subprocess
import os
import signal
from datetime import datetime
import logging
import psutil

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AutomatedTradingSystem:
    """Fully automated trading system with all components"""
    
    def __init__(self):
        self.analyzer_process = None
        self.executor_process = None
        self.running = True

        os.makedirs('logs', exist_ok=True)
        
        # Set up signal handlers
        signal.signal(signal.SIGINT, self.shutdown)
        signal.signal(signal.SIGTERM, self.shutdown)
        
        self.setup_schedule()
    
    def setup_schedule(self):
        """Configure all automated tasks"""

        # --- helper to DRY up weekday schedules ---
        weekdays = ('monday', 'tuesday', 'wednesday', 'thursday', 'friday')
        def on_weekdays(at_time, func, *args, **kwargs):
            for d in weekdays:
                getattr(schedule.every(), d).at(at_time).do(func, *args, **kwargs)

        # WEEKDAY TRADING SCHEDULE
        # Start executor at market open
        on_weekdays("09:25", self.start_executor)

        # Stop executor after market close
        on_weekdays("16:05", self.stop_executor)

        # ANALYZER RUNS
        # Pre-market analysis
        on_weekdays("08:30", self.run_analyzer, 'premarket')

        # Intraday analysis
        on_weekdays("10:00", self.run_analyzer, 'morning')
        on_weekdays("14:00", self.run_analyzer, 'afternoon')

        # End of day / nightly comprehensive
        on_weekdays("16:30", self.run_analyzer, 'full')
        on_weekdays("20:30", self.run_analyzer, 'full')
        on_weekdays("02:30", self.run_analyzer, 'full')  # zero-padded HH:MM

        # WEEKEND LSTM TRAINING
        schedule.every().sunday.at("10:00").do(self.run_lstm_training)

        # DATABASE MAINTENANCE (daily)
        schedule.every().day.at("23:00").do(self.cleanup_database)

        logger.info("Schedule configured successfully")

    
    def start_executor(self):
        """Start the trade executor"""
        if self.executor_process is None:
            logger.info("Starting trade executor...")
            self.executor_process = subprocess.Popen(
                ['python', 'executor_main.py'],
                stdout=open('logs/executor_output.log', 'a'),
                stderr=subprocess.STDOUT
            )
            logger.info(f"Executor started with PID: {self.executor_process.pid}")
        else:
            logger.info("Executor already running")
    
    def stop_executor(self):
        """Stop the trade executor gracefully"""
        if self.executor_process:
            logger.info("Stopping executor...")
            self.executor_process.terminate()
            try:
                self.executor_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.executor_process.kill()
            self.executor_process = None
            logger.info("Executor stopped")
    
    def run_analyzer(self, scan_type='full'):
        """Run analyzer with specified scan type"""
        logger.info(f"Running {scan_type} analysis...")
        
        # Stop any existing analyzer
        if self.analyzer_process:
            self.analyzer_process.terminate()
            self.analyzer_process.wait()
        
        # Start new analysis
        self.analyzer_process = subprocess.Popen(
            ['python', 'analyzer_main.py', f'--scan-type={scan_type}'],
            stdout=open(f'logs/analyzer_{scan_type}.log', 'a'),
            stderr=subprocess.STDOUT
        )
        
        # Wait for completion (timeout after 10 minutes)
        try:
            self.analyzer_process.wait(timeout=600)
            logger.info(f"{scan_type} analysis complete")
        except subprocess.TimeoutExpired:
            logger.warning(f"{scan_type} analysis timed out")
            self.analyzer_process.kill()
    
    def run_lstm_training(self):
        """Run weekend LSTM training"""
        logger.info("Starting weekend LSTM training...")
        
        process = subprocess.Popen(
            ['python', 'weekend_train.py', '--num-stocks=200'],
            stdout=open('logs/lstm_training.log', 'a'),
            stderr=subprocess.STDOUT
        )
        
        # Don't wait - let it run in background
        logger.info("LSTM training started in background")
    
    def cleanup_database(self):
        """Clean old database records"""
        logger.info("Cleaning database...")
        subprocess.run(['python', '-c', '''
import sqlite3
import config
conn = sqlite3.connect(config.DATABASE_PATH)
conn.execute("DELETE FROM watchlist WHERE timestamp < datetime('now', '-30 days')")
conn.execute("DELETE FROM analysis_history WHERE timestamp < datetime('now', '-7 days')")
conn.commit()
conn.close()
print("Database cleaned")
        '''])
    
    def check_system_health(self):
        """Monitor system health"""
        # Check CPU usage
        cpu_percent = psutil.cpu_percent(interval=1)
        if cpu_percent > 90:
            logger.warning(f"High CPU usage: {cpu_percent}%")
        
        # Check memory
        memory = psutil.virtual_memory()
        if memory.percent > 90:
            logger.warning(f"High memory usage: {memory.percent}%")
        
        # Check if executor crashed
        if self.executor_process and self.executor_process.poll() is not None:
            logger.error("Executor crashed! Restarting...")
            self.start_executor()
    
    def shutdown(self, signum=None, frame=None):
        """Graceful shutdown"""
        logger.info("Shutting down automated system...")
        self.running = False
        self.stop_executor()
        if self.analyzer_process:
            self.analyzer_process.terminate()
        exit(0)
    
    def run(self):
        """Main scheduler loop"""
        logger.info("="*60)
        logger.info("AUTOMATED TRADING SYSTEM STARTED")
        logger.info("="*60)
        logger.info("The system will run automatically according to schedule")
        logger.info("Press Ctrl+C to stop")
        
        while self.running:
            schedule.run_pending()
            
            # Health check every 5 minutes
            if datetime.now().minute % 5 == 0:
                self.check_system_health()
            
            time.sleep(60)  # Check every minute

if __name__ == "__main__":
    system = AutomatedTradingSystem()
    system.run()