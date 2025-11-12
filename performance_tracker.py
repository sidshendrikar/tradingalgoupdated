#!/usr/bin/env python3
"""
performance_tracker.py - COMPREHENSIVE PERFORMANCE TRACKING & REPORTING
Shows detailed returns, analytics, and generates reports
"""

import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import logging
from dataclasses import dataclass, asdict
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
import io
import base64

# Statistical analysis
from scipy import stats
from sklearn.metrics import accuracy_score, precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')

# ==================== LOGGING ====================
logger = logging.getLogger('PerformanceTracker')
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter('%(asctime)s | %(message)s'))
logger.addHandler(handler)

# ==================== PERFORMANCE ANALYZER ====================
class PerformanceAnalyzer:
    """Comprehensive performance tracking and analysis"""
    
    def __init__(self, db_path='unified_trading.db'):
        self.db = sqlite3.connect(db_path)
        self.initialize_tables()
        
        # Metrics cache
        self.metrics_cache = {}
        self.last_update = None
        
    def initialize_tables(self):
        """Create performance tracking tables"""
        cursor = self.db.cursor()
        
        # Detailed trade history
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trade_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP,
                symbol TEXT,
                action TEXT,
                quantity INTEGER,
                entry_price REAL,
                exit_price REAL,
                pnl REAL,
                pnl_percent REAL,
                holding_period INTEGER,
                strategy TEXT,
                market_condition TEXT,
                confidence REAL
            )
        """)
        
        # Daily performance
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS daily_performance (
                date TEXT PRIMARY KEY,
                starting_balance REAL,
                ending_balance REAL,
                trades_count INTEGER,
                winning_trades INTEGER,
                losing_trades INTEGER,
                gross_profit REAL,
                gross_loss REAL,
                net_pnl REAL,
                win_rate REAL,
                avg_win REAL,
                avg_loss REAL,
                largest_win REAL,
                largest_loss REAL,
                sharpe_ratio REAL,
                sortino_ratio REAL,
                calmar_ratio REAL,
                max_drawdown REAL,
                options_pnl REAL,
                market_making_pnl REAL
            )
        """)
        
        # Strategy performance
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS strategy_performance (
                strategy TEXT PRIMARY KEY,
                total_trades INTEGER,
                win_rate REAL,
                avg_return REAL,
                sharpe_ratio REAL,
                max_drawdown REAL,
                profit_factor REAL,
                expectancy REAL,
                last_updated TIMESTAMP
            )
        """)
        
        self.db.commit()
    
    def record_trade(self, trade_data: Dict):
        """Record a completed trade"""
        cursor = self.db.cursor()
        
        # Calculate P&L
        pnl = (trade_data['exit_price'] - trade_data['entry_price']) * trade_data['quantity']
        pnl_percent = ((trade_data['exit_price'] - trade_data['entry_price']) / 
                      trade_data['entry_price']) * 100
        
        cursor.execute("""
            INSERT INTO trade_history 
            (timestamp, symbol, action, quantity, entry_price, exit_price, 
             pnl, pnl_percent, holding_period, strategy, market_condition, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now(),
            trade_data['symbol'],
            trade_data['action'],
            trade_data['quantity'],
            trade_data['entry_price'],
            trade_data['exit_price'],
            pnl,
            pnl_percent,
            trade_data.get('holding_period', 0),
            trade_data.get('strategy', 'unknown'),
            trade_data.get('market_condition', 'normal'),
            trade_data.get('confidence', 0.5)
        ))
        
        self.db.commit()
        
        # Update daily performance
        self.update_daily_performance()
    
    def update_daily_performance(self):
        """Update today's performance metrics"""
        today = datetime.now().strftime('%Y-%m-%d')
        cursor = self.db.cursor()
        
        # Get today's trades
        cursor.execute("""
            SELECT * FROM trade_history 
            WHERE DATE(timestamp) = ?
        """, (today,))
        
        trades = cursor.fetchall()
        
        if trades:
            trades_df = pd.DataFrame(trades)
            
            # Calculate metrics
            metrics = {
                'date': today,
                'trades_count': len(trades),
                'winning_trades': len(trades_df[trades_df['pnl'] > 0]),
                'losing_trades': len(trades_df[trades_df['pnl'] <= 0]),
                'gross_profit': trades_df[trades_df['pnl'] > 0]['pnl'].sum() if len(trades_df[trades_df['pnl'] > 0]) > 0 else 0,
                'gross_loss': abs(trades_df[trades_df['pnl'] <= 0]['pnl'].sum()) if len(trades_df[trades_df['pnl'] <= 0]) > 0 else 0,
                'net_pnl': trades_df['pnl'].sum(),
                'win_rate': len(trades_df[trades_df['pnl'] > 0]) / len(trades) if len(trades) > 0 else 0,
                'avg_win': trades_df[trades_df['pnl'] > 0]['pnl'].mean() if len(trades_df[trades_df['pnl'] > 0]) > 0 else 0,
                'avg_loss': trades_df[trades_df['pnl'] <= 0]['pnl'].mean() if len(trades_df[trades_df['pnl'] <= 0]) > 0 else 0,
                'largest_win': trades_df['pnl'].max(),
                'largest_loss': trades_df['pnl'].min()
            }
            
            # Calculate advanced ratios
            metrics.update(self.calculate_advanced_metrics(trades_df))
            
            # Insert or update
            cursor.execute("""
                INSERT OR REPLACE INTO daily_performance VALUES 
                (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, tuple(metrics.values()))
            
            self.db.commit()
    
    def calculate_advanced_metrics(self, trades_df):
        """Calculate advanced performance metrics"""
        metrics = {}
        
        # Sharpe Ratio (annualized)
        if len(trades_df) > 1:
            returns = trades_df['pnl_percent'] / 100
            metrics['sharpe_ratio'] = np.sqrt(252) * (returns.mean() / returns.std()) if returns.std() > 0 else 0
        else:
            metrics['sharpe_ratio'] = 0
        
        # Sortino Ratio (downside deviation)
        downside_returns = trades_df[trades_df['pnl'] < 0]['pnl_percent'] / 100
        if len(downside_returns) > 0:
            downside_std = downside_returns.std()
            metrics['sortino_ratio'] = np.sqrt(252) * (returns.mean() / downside_std) if downside_std > 0 else 0
        else:
            metrics['sortino_ratio'] = metrics['sharpe_ratio']
        
        # Maximum Drawdown
        cumulative_returns = (1 + returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        metrics['max_drawdown'] = drawdown.min() * 100
        
        # Calmar Ratio (return / max drawdown)
        annual_return = returns.mean() * 252
        metrics['calmar_ratio'] = annual_return / abs(metrics['max_drawdown']) if metrics['max_drawdown'] != 0 else 0
        
        # Placeholder for options and market making
        metrics['options_pnl'] = 0
        metrics['market_making_pnl'] = 0
        metrics['starting_balance'] = 27500
        metrics['ending_balance'] = 27500 + trades_df['pnl'].sum()
        
        return metrics
    
    def get_performance_summary(self, period_days: int = 30) -> Dict:
        """Get comprehensive performance summary"""
        cursor = self.db.cursor()
        
        # Get trades for period
        start_date = (datetime.now() - timedelta(days=period_days)).strftime('%Y-%m-%d')
        
        cursor.execute("""
            SELECT * FROM trade_history 
            WHERE timestamp >= ?
            ORDER BY timestamp
        """, (start_date,))
        
        trades = cursor.fetchall()
        
        if not trades:
            return {'status': 'No trades in period'}
        
        trades_df = pd.DataFrame(trades)
        
        # Calculate comprehensive metrics
        summary = {
            'period': f'{period_days} days',
            'total_trades': len(trades),
            'total_pnl': trades_df['pnl'].sum(),
            'win_rate': len(trades_df[trades_df['pnl'] > 0]) / len(trades) * 100,
            'profit_factor': abs(trades_df[trades_df['pnl'] > 0]['pnl'].sum() / 
                               trades_df[trades_df['pnl'] <= 0]['pnl'].sum()) if len(trades_df[trades_df['pnl'] <= 0]) > 0 else float('inf'),
            'avg_trade': trades_df['pnl'].mean(),
            'best_trade': trades_df['pnl'].max(),
            'worst_trade': trades_df['pnl'].min(),
            'avg_win': trades_df[trades_df['pnl'] > 0]['pnl'].mean() if len(trades_df[trades_df['pnl'] > 0]) > 0 else 0,
            'avg_loss': trades_df[trades_df['pnl'] <= 0]['pnl'].mean() if len(trades_df[trades_df['pnl'] <= 0]) > 0 else 0,
            'largest_win_streak': self.calculate_win_streak(trades_df),
            'largest_loss_streak': self.calculate_loss_streak(trades_df),
            'expectancy': self.calculate_expectancy(trades_df),
            'kelly_criterion': self.calculate_kelly(trades_df),
            'recovery_factor': self.calculate_recovery_factor(trades_df),
            'risk_reward_ratio': self.calculate_risk_reward(trades_df)
        }
        
        # Add time-based analysis
        summary['by_hour'] = self.analyze_by_hour(trades_df)
        summary['by_day'] = self.analyze_by_day(trades_df)
        summary['by_symbol'] = self.analyze_by_symbol(trades_df)
        summary['by_strategy'] = self.analyze_by_strategy(trades_df)
        
        return summary
    
    def calculate_win_streak(self, trades_df):
        """Calculate maximum consecutive wins"""
        streak = 0
        max_streak = 0
        
        for pnl in trades_df['pnl']:
            if pnl > 0:
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0
        
        return max_streak
    
    def calculate_loss_streak(self, trades_df):
        """Calculate maximum consecutive losses"""
        streak = 0
        max_streak = 0
        
        for pnl in trades_df['pnl']:
            if pnl <= 0:
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0
        
        return max_streak
    
    def calculate_expectancy(self, trades_df):
        """Calculate mathematical expectancy"""
        wins = trades_df[trades_df['pnl'] > 0]
        losses = trades_df[trades_df['pnl'] <= 0]
        
        if len(trades_df) == 0:
            return 0
        
        win_rate = len(wins) / len(trades_df)
        loss_rate = 1 - win_rate
        
        avg_win = wins['pnl'].mean() if len(wins) > 0 else 0
        avg_loss = abs(losses['pnl'].mean()) if len(losses) > 0 else 0
        
        expectancy = (win_rate * avg_win) - (loss_rate * avg_loss)
        
        return expectancy
    
    def calculate_kelly(self, trades_df):
        """Calculate Kelly Criterion for optimal position sizing"""
        wins = trades_df[trades_df['pnl'] > 0]
        losses = trades_df[trades_df['pnl'] <= 0]
        
        if len(wins) == 0 or len(losses) == 0:
            return 0
        
        win_rate = len(wins) / len(trades_df)
        win_loss_ratio = abs(wins['pnl'].mean() / losses['pnl'].mean())
        
        kelly = (win_rate * win_loss_ratio - (1 - win_rate)) / win_loss_ratio
        
        # Apply Kelly fraction (never bet full Kelly)
        return min(kelly * 0.25, 0.25)  # Cap at 25% of capital
    
    def calculate_recovery_factor(self, trades_df):
        """Calculate recovery factor (net profit / max drawdown)"""
        net_profit = trades_df['pnl'].sum()
        
        cumulative_pnl = trades_df['pnl'].cumsum()
        running_max = cumulative_pnl.expanding().max()
        drawdown = running_max - cumulative_pnl
        max_drawdown = drawdown.max()
        
        if max_drawdown == 0:
            return float('inf')
        
        return net_profit / max_drawdown
    
    def calculate_risk_reward(self, trades_df):
        """Calculate average risk-reward ratio"""
        wins = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if len(trades_df[trades_df['pnl'] > 0]) > 0 else 0
        losses = abs(trades_df[trades_df['pnl'] <= 0]['pnl'].mean()) if len(trades_df[trades_df['pnl'] <= 0]) > 0 else 1
        
        return wins / losses if losses > 0 else 0
    
    def analyze_by_hour(self, trades_df):
        """Analyze performance by hour of day"""
        trades_df['hour'] = pd.to_datetime(trades_df['timestamp']).dt.hour
        return trades_df.groupby('hour')['pnl'].agg(['sum', 'mean', 'count']).to_dict()
    
    def analyze_by_day(self, trades_df):
        """Analyze performance by day of week"""
        trades_df['day'] = pd.to_datetime(trades_df['timestamp']).dt.day_name()
        return trades_df.groupby('day')['pnl'].agg(['sum', 'mean', 'count']).to_dict()
    
    def analyze_by_symbol(self, trades_df):
        """Analyze performance by symbol"""
        symbol_stats = trades_df.groupby('symbol').agg({
            'pnl': ['sum', 'mean', 'count'],
            'pnl_percent': 'mean'
        }).round(2)
        
        return symbol_stats.to_dict()
    
    def analyze_by_strategy(self, trades_df):
        """Analyze performance by strategy"""
        if 'strategy' in trades_df.columns:
            return trades_df.groupby('strategy')['pnl'].agg(['sum', 'mean', 'count']).to_dict()
        return {}
    
    def generate_report(self, output_format='html'):
        """Generate comprehensive performance report"""
        summary = self.get_performance_summary(30)
        
        if output_format == 'html':
            return self.generate_html_report(summary)
        elif output_format == 'json':
            return json.dumps(summary, indent=2)
        else:
            return self.generate_text_report(summary)
    
    def generate_html_report(self, summary):
        """Generate HTML performance report"""
        html = f"""
        <html>
        <head>
            <title>Trading Performance Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1 {{ color: #2e7d32; }}
                h2 {{ color: #1565c0; }}
                .metric {{ background: #f5f5f5; padding: 10px; margin: 10px 0; border-radius: 5px; }}
                .positive {{ color: #2e7d32; font-weight: bold; }}
                .negative {{ color: #c62828; font-weight: bold; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background: #e3f2fd; }}
            </style>
        </head>
        <body>
            <h1>Trading Performance Report</h1>
            <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            
            <h2>Summary ({summary['period']})</h2>
            <div class="metric">
                <strong>Total P&L:</strong> 
                <span class="{'positive' if summary['total_pnl'] > 0 else 'negative'}">
                    ${summary['total_pnl']:,.2f}
                </span>
            </div>
            <div class="metric">
                <strong>Win Rate:</strong> {summary['win_rate']:.1f}%
            </div>
            <div class="metric">
                <strong>Profit Factor:</strong> {summary['profit_factor']:.2f}
            </div>
            <div class="metric">
                <strong>Expectancy:</strong> ${summary['expectancy']:,.2f}
            </div>
            <div class="metric">
                <strong>Kelly Criterion:</strong> {summary['kelly_criterion']*100:.1f}%
            </div>
            
            <h2>Trade Statistics</h2>
            <table>
                <tr>
                    <th>Metric</th>
                    <th>Value</th>
                </tr>
                <tr>
                    <td>Total Trades</td>
                    <td>{summary['total_trades']}</td>
                </tr>
                <tr>
                    <td>Average Trade</td>
                    <td>${summary['avg_trade']:,.2f}</td>
                </tr>
                <tr>
                    <td>Best Trade</td>
                    <td class="positive">${summary['best_trade']:,.2f}</td>
                </tr>
                <tr>
                    <td>Worst Trade</td>
                    <td class="negative">${summary['worst_trade']:,.2f}</td>
                </tr>
                <tr>
                    <td>Risk/Reward Ratio</td>
                    <td>{summary['risk_reward_ratio']:.2f}</td>
                </tr>
            </table>
            
            <h2>Detailed Analysis</h2>
            <p>Performance metrics by various dimensions available in full report.</p>
        </body>
        </html>
        """
        
        return html
    
    def generate_text_report(self, summary):
        """Generate text performance report"""
        report = []
        report.append("=" * 60)
        report.append("TRADING PERFORMANCE REPORT")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("=" * 60)
        report.append("")
        
        report.append(f"PERIOD: {summary['period']}")
        report.append("")
        
        report.append("KEY METRICS:")
        report.append(f"  Total P&L:        ${summary['total_pnl']:>10,.2f}")
        report.append(f"  Win Rate:         {summary['win_rate']:>10.1f}%")
        report.append(f"  Profit Factor:    {summary['profit_factor']:>10.2f}")
        report.append(f"  Expectancy:       ${summary['expectancy']:>10,.2f}")
        report.append(f"  Kelly Optimal:    {summary['kelly_criterion']*100:>10.1f}%")
        report.append("")
        
        report.append("TRADE STATISTICS:")
        report.append(f"  Total Trades:     {summary['total_trades']:>10}")
        report.append(f"  Average Trade:    ${summary['avg_trade']:>10,.2f}")
        report.append(f"  Best Trade:       ${summary['best_trade']:>10,.2f}")
        report.append(f"  Worst Trade:      ${summary['worst_trade']:>10,.2f}")
        report.append(f"  Avg Win:          ${summary['avg_win']:>10,.2f}")
        report.append(f"  Avg Loss:         ${summary['avg_loss']:>10,.2f}")
        report.append("")
        
        report.append("RISK METRICS:")
        report.append(f"  Max Win Streak:   {summary['largest_win_streak']:>10}")
        report.append(f"  Max Loss Streak:  {summary['largest_loss_streak']:>10}")
        report.append(f"  Recovery Factor:  {summary['recovery_factor']:>10.2f}")
        report.append(f"  Risk/Reward:      {summary['risk_reward_ratio']:>10.2f}")
        
        return "\n".join(report)
    
    def plot_performance(self):
        """Generate performance charts"""
        cursor = self.db.cursor()
        
        # Get all trades
        cursor.execute("SELECT * FROM trade_history ORDER BY timestamp")
        trades = cursor.fetchall()
        
        if not trades:
            return None
        
        trades_df = pd.DataFrame(trades)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Cumulative P&L
        cumulative_pnl = trades_df['pnl'].cumsum()
        axes[0, 0].plot(cumulative_pnl, color='green' if cumulative_pnl.iloc[-1] > 0 else 'red')
        axes[0, 0].set_title('Cumulative P&L')
        axes[0, 0].set_xlabel('Trade Number')
        axes[0, 0].set_ylabel('P&L ($)')
        axes[0, 0].grid(True)
        
        # 2. Win/Loss Distribution
        wins = trades_df[trades_df['pnl'] > 0]['pnl']
        losses = trades_df[trades_df['pnl'] <= 0]['pnl']
        axes[0, 1].hist([wins, losses], bins=20, label=['Wins', 'Losses'], color=['green', 'red'])
        axes[0, 1].set_title('P&L Distribution')
        axes[0, 1].set_xlabel('P&L ($)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        
        # 3. Performance by Hour
        trades_df['hour'] = pd.to_datetime(trades_df['timestamp']).dt.hour
        hourly_pnl = trades_df.groupby('hour')['pnl'].sum()
        axes[1, 0].bar(hourly_pnl.index, hourly_pnl.values)
        axes[1, 0].set_title('Performance by Hour')
        axes[1, 0].set_xlabel('Hour of Day')
        axes[1, 0].set_ylabel('Total P&L ($)')
        
        # 4. Rolling Win Rate
        window = min(20, len(trades_df) // 4)
        trades_df['win'] = (trades_df['pnl'] > 0).astype(int)
        rolling_win_rate = trades_df['win'].rolling(window).mean() * 100
        axes[1, 1].plot(rolling_win_rate)
        axes[1, 1].axhline(y=50, color='r', linestyle='--', alpha=0.5)
        axes[1, 1].set_title(f'Rolling Win Rate ({window} trades)')
        axes[1, 1].set_xlabel('Trade Number')
        axes[1, 1].set_ylabel('Win Rate (%)')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        # Save to bytes
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png')
        img_buffer.seek(0)
        
        return img_buffer

# ==================== REAL-TIME DASHBOARD ====================
class PerformanceDashboard:
    """Real-time performance dashboard"""
    
    def __init__(self, analyzer: PerformanceAnalyzer):
        self.analyzer = analyzer
        self.update_interval = 60  # seconds
        
    def get_realtime_stats(self):
        """Get real-time statistics"""
        return {
            'timestamp': datetime.now().isoformat(),
            'today': self.get_today_stats(),
            'week': self.analyzer.get_performance_summary(7),
            'month': self.analyzer.get_performance_summary(30),
            'all_time': self.analyzer.get_performance_summary(365)
        }
    
    def get_today_stats(self):
        """Get today's statistics"""
        cursor = self.analyzer.db.cursor()
        today = datetime.now().strftime('%Y-%m-%d')
        
        cursor.execute("""
            SELECT * FROM daily_performance 
            WHERE date = ?
        """, (today,))
        
        result = cursor.fetchone()
        
        if result:
            return dict(zip([col[0] for col in cursor.description], result))
        else:
            return {'status': 'No trades today'}
    
    def generate_live_report(self):
        """Generate live performance report"""
        stats = self.get_realtime_stats()
        
        report = []
        report.append("\n" + "=" * 60)
        report.append("LIVE TRADING PERFORMANCE")
        report.append(f"Updated: {datetime.now().strftime('%H:%M:%S')}")
        report.append("=" * 60)
        
        # Today's performance
        today = stats['today']
        if 'net_pnl' in today:
            report.append(f"\nTODAY:")
            report.append(f"  P&L:         ${today['net_pnl']:>10,.2f}")
            report.append(f"  Trades:      {today['trades_count']:>10}")
            report.append(f"  Win Rate:    {today['win_rate']*100:>10.1f}%")
        
        # Week performance
        week = stats['week']
        report.append(f"\nTHIS WEEK:")
        report.append(f"  P&L:         ${week['total_pnl']:>10,.2f}")
        report.append(f"  Trades:      {week['total_trades']:>10}")
        report.append(f"  Win Rate:    {week['win_rate']:>10.1f}%")
        
        # Month performance  
        month = stats['month']
        report.append(f"\nTHIS MONTH:")
        report.append(f"  P&L:         ${month['total_pnl']:>10,.2f}")
        report.append(f"  Trades:      {month['total_trades']:>10}")
        report.append(f"  Expectancy:  ${month['expectancy']:>10,.2f}")
        
        return "\n".join(report)

# ==================== EMAIL REPORTER ====================
class EmailReporter:
    """Send performance reports via email"""
    
    def __init__(self, smtp_server='smtp.gmail.com', smtp_port=587):
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        
    def send_daily_report(self, analyzer: PerformanceAnalyzer, email_to: str, email_from: str, password: str):
        """Send daily performance report"""
        # Generate report
        report_html = analyzer.generate_report('html')
        report_text = analyzer.generate_report('text')
        
        # Create message
        msg = MIMEMultipart('alternative')
        msg['Subject'] = f"Trading Performance - {datetime.now().strftime('%Y-%m-%d')}"
        msg['From'] = email_from
        msg['To'] = email_to
        
        # Attach text and HTML versions
        part1 = MIMEText(report_text, 'plain')
        part2 = MIMEText(report_html, 'html')
        
        msg.attach(part1)
        msg.attach(part2)
        
        # Attach performance chart
        chart = analyzer.plot_performance()
        if chart:
            img = MIMEImage(chart.read())
            img.add_header('Content-ID', '<performance_chart>')
            msg.attach(img)
        
        # Send email
        try:
            server = smtplib.SMTP(self.smtp_server, self.smtp_port)
            server.starttls()
            server.login(email_from, password)
            server.send_message(msg)
            server.quit()
            logger.info(f"Report sent to {email_to}")
        except Exception as e:
            logger.error(f"Failed to send email: {e}")

# ==================== USAGE EXAMPLE ====================
if __name__ == "__main__":
    # Initialize analyzer
    analyzer = PerformanceAnalyzer()
    
    # Generate and print report
    print(analyzer.generate_text_report())
    
    # Create dashboard
    dashboard = PerformanceDashboard(analyzer)
    print(dashboard.generate_live_report())
    
    # Plot performance
    analyzer.plot_performance()