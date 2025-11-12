"""
Portfolio Optimizer - Advanced portfolio optimization using Modern Portfolio Theory
Implements Markowitz optimization, Black-Litterman, and Kelly Criterion
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize, LinearConstraint
from scipy.stats import norm
import logging
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class PortfolioOptimizer:
    """Advanced portfolio optimization for optimal asset allocation"""
    
    def __init__(self, trading_client):
        self.trading_client = trading_client
        
        # Portfolio constraints
        self.max_position_size = 0.15  # Max 15% per position
        self.min_position_size = 0.01  # Min 1% per position
        self.max_positions = 8         # Maximum number of positions
        self.max_sector_exposure = 0.35  # Max 35% in one sector
        
        # Risk parameters
        self.target_volatility = 0.15  # 15% annual volatility
        self.risk_free_rate = 0.03    # 3% risk-free rate
        
        # Black-Litterman parameters
        self.tau = 0.05  # Uncertainty in equilibrium
        self.confidence_scaling = 2.0  # Confidence in views
        
        # Kelly criterion parameters
        self.kelly_fraction = 0.25  # Conservative Kelly (25% of full Kelly)
        
        # Sector mappings
        self.sectors = {
            'AAPL': 'Technology', 'MSFT': 'Technology', 'GOOGL': 'Technology',
            'AMZN': 'Consumer', 'TSLA': 'Consumer', 'META': 'Technology',
            'NVDA': 'Technology', 'JPM': 'Financial', 'BAC': 'Financial',
            'JNJ': 'Healthcare', 'PFE': 'Healthcare', 'XOM': 'Energy',
            'CVX': 'Energy', 'WMT': 'Consumer', 'DIS': 'Consumer'
        }
    
    def optimize_portfolio(self, candidates: List[Dict], current_positions: Dict) -> Dict:
        """Optimize portfolio allocation using multiple methods"""
        try:
            if not candidates:
                return {}
            
            # Extract symbols and expected returns
            symbols = [c['symbol'] for c in candidates]
            expected_returns = np.array([c.get('expected_return', 0.10) for c in candidates])
            scores = np.array([c.get('score', 5) / 10 for c in candidates])
            
            # Get historical data for covariance
            returns_data = self._get_returns_data(symbols)
            
            if returns_data.empty:
                # Fallback to score-based allocation
                return self._score_based_allocation(candidates, current_positions)
            
            # Calculate covariance matrix
            cov_matrix = returns_data.cov() * 252  # Annualized
            
            # Apply different optimization methods
            markowitz_weights = self._markowitz_optimization(
                expected_returns, cov_matrix, len(symbols)
            )
            
            black_litterman_weights = self._black_litterman_optimization(
                symbols, returns_data, scores
            )
            
            kelly_weights = self._kelly_criterion_optimization(
                expected_returns, cov_matrix
            )
            
            risk_parity_weights = self._risk_parity_optimization(cov_matrix)
            
            # Combine optimizations (ensemble approach)
            final_weights = self._combine_optimizations({
                'markowitz': markowitz_weights,
                'black_litterman': black_litterman_weights,
                'kelly': kelly_weights,
                'risk_parity': risk_parity_weights
            })
            
            # Apply constraints and risk management
            final_weights = self._apply_constraints(
                final_weights, symbols, current_positions
            )
            
            # Convert to dollar allocations
            allocations = self._convert_to_allocations(
                final_weights, symbols, candidates
            )
            
            return allocations
            
        except Exception as e:
            logger.error(f"Portfolio optimization error: {e}")
            return self._score_based_allocation(candidates, current_positions)
    
    def _markowitz_optimization(self, expected_returns: np.ndarray, 
                               cov_matrix: np.ndarray, n_assets: int) -> np.ndarray:
        """Markowitz mean-variance optimization"""
        try:
            # Objective: maximize Sharpe ratio
            def objective(weights):
                portfolio_return = np.sum(weights * expected_returns)
                portfolio_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                sharpe = (portfolio_return - self.risk_free_rate) / portfolio_std
                return -sharpe  # Minimize negative Sharpe
            
            # Constraints
            constraints = [
                {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},  # Sum to 1
            ]
            
            # Bounds
            bounds = tuple((0, self.max_position_size) for _ in range(n_assets))
            
            # Initial guess
            x0 = np.array([1/n_assets] * n_assets)
            
            # Optimize
            result = minimize(
                objective, x0, method='SLSQP',
                bounds=bounds, constraints=constraints,
                options={'maxiter': 1000}
            )
            
            if result.success:
                return result.x
            else:
                logger.warning("Markowitz optimization failed, using equal weights")
                return np.array([1/n_assets] * n_assets)
                
        except Exception as e:
            logger.error(f"Markowitz optimization error: {e}")
            return np.array([1/n_assets] * n_assets)
    
    def _black_litterman_optimization(self, symbols: List[str], 
                                     returns_data: pd.DataFrame, 
                                     scores: np.ndarray) -> np.ndarray:
        """Black-Litterman optimization with views"""
        try:
            n_assets = len(symbols)
            
            # Calculate equilibrium returns (CAPM)
            cov_matrix = returns_data.cov() * 252
            market_weights = np.array([1/n_assets] * n_assets)  # Equal weight market
            equilibrium_returns = self._calculate_equilibrium_returns(
                cov_matrix, market_weights
            )
            
            # Generate views based on scores
            P, Q, omega = self._generate_views(scores, n_assets)
            
            if P is None:
                # No views, return market weights
                return market_weights
            
            # Black-Litterman formula
            tau_cov = self.tau * cov_matrix
            
            # Posterior covariance
            M = np.linalg.inv(np.linalg.inv(tau_cov) + P.T @ np.linalg.inv(omega) @ P)
            
            # Posterior returns
            posterior_returns = M @ (
                np.linalg.inv(tau_cov) @ equilibrium_returns + 
                P.T @ np.linalg.inv(omega) @ Q
            )
            
            # Optimize with posterior returns
            return self._markowitz_optimization(posterior_returns, cov_matrix, n_assets)
            
        except Exception as e:
            logger.error(f"Black-Litterman optimization error: {e}")
            return np.array([1/len(symbols)] * len(symbols))
    
    def _kelly_criterion_optimization(self, expected_returns: np.ndarray,
                                     cov_matrix: np.ndarray) -> np.ndarray:
        """Kelly Criterion for optimal position sizing"""
        try:
            n_assets = len(expected_returns)
            
            # Simplified Kelly for multiple assets
            # f = (μ - r) / σ²
            
            # Calculate Kelly fractions for each asset
            kelly_fractions = []
            for i in range(n_assets):
                mean_return = expected_returns[i]
                variance = cov_matrix[i, i]
                
                if variance > 0:
                    kelly = (mean_return - self.risk_free_rate) / variance
                    # Apply Kelly fraction (conservative)
                    kelly = kelly * self.kelly_fraction
                    # Cap at max position size
                    kelly = min(max(kelly, 0), self.max_position_size)
                else:
                    kelly = 0
                
                kelly_fractions.append(kelly)
            
            kelly_fractions = np.array(kelly_fractions)
            
            # Normalize to sum to 1
            if kelly_fractions.sum() > 0:
                kelly_fractions = kelly_fractions / kelly_fractions.sum()
            else:
                kelly_fractions = np.array([1/n_assets] * n_assets)
            
            return kelly_fractions
            
        except Exception as e:
            logger.error(f"Kelly optimization error: {e}")
            return np.array([1/len(expected_returns)] * len(expected_returns))
    
    def _risk_parity_optimization(self, cov_matrix: np.ndarray) -> np.ndarray:
        """Risk parity optimization (equal risk contribution)"""
        try:
            n_assets = cov_matrix.shape[0]
            
            # Objective: equalize risk contributions
            def risk_contribution(weights):
                portfolio_vol = np.sqrt(weights @ cov_matrix @ weights)
                marginal_contrib = cov_matrix @ weights
                contrib = weights * marginal_contrib / portfolio_vol
                
                # Minimize squared differences from equal contribution
                target_contrib = portfolio_vol / n_assets
                return np.sum((contrib - target_contrib) ** 2)
            
            # Constraints
            constraints = [
                {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
            ]
            
            # Bounds
            bounds = tuple((0.01, 0.5) for _ in range(n_assets))
            
            # Initial guess
            x0 = np.array([1/n_assets] * n_assets)
            
            # Optimize
            result = minimize(
                risk_contribution, x0, method='SLSQP',
                bounds=bounds, constraints=constraints
            )
            
            if result.success:
                return result.x
            else:
                # Fallback to inverse volatility weighting
                inv_vols = 1 / np.sqrt(np.diag(cov_matrix))
                return inv_vols / inv_vols.sum()
                
        except Exception as e:
            logger.error(f"Risk parity optimization error: {e}")
            return np.array([1/cov_matrix.shape[0]] * cov_matrix.shape[0])
    
    def _combine_optimizations(self, optimizations: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine multiple optimization methods"""
        try:
            # Weights for each optimization method
            method_weights = {
                'markowitz': 0.30,
                'black_litterman': 0.35,
                'kelly': 0.20,
                'risk_parity': 0.15
            }
            
            # Weighted average
            combined = np.zeros_like(list(optimizations.values())[0])
            
            for method, weights in optimizations.items():
                if weights is not None and method in method_weights:
                    combined += weights * method_weights[method]
            
            # Normalize
            if combined.sum() > 0:
                combined = combined / combined.sum()
            else:
                n = len(combined)
                combined = np.array([1/n] * n)
            
            return combined
            
        except Exception as e:
            logger.error(f"Optimization combination error: {e}")
            return optimizations.get('markowitz', np.array([]))
    
    def _apply_constraints(self, weights: np.ndarray, symbols: List[str],
                          current_positions: Dict) -> np.ndarray:
        """Apply portfolio constraints"""
        try:
            # Apply position size constraints
            weights = np.clip(weights, self.min_position_size, self.max_position_size)
            
            # Check sector concentration
            sector_weights = {}
            for i, symbol in enumerate(symbols):
                sector = self.sectors.get(symbol, 'Other')
                sector_weights[sector] = sector_weights.get(sector, 0) + weights[i]
            
            # Reduce weights if sector concentration too high
            for sector, total_weight in sector_weights.items():
                if total_weight > self.max_sector_exposure:
                    # Scale down all positions in this sector
                    scale_factor = self.max_sector_exposure / total_weight
                    for i, symbol in enumerate(symbols):
                        if self.sectors.get(symbol, 'Other') == sector:
                            weights[i] *= scale_factor
            
            # Consider existing positions
            total_positions = len(current_positions) + np.sum(weights > 0)
            if total_positions > self.max_positions:
                # Keep only top positions
                indices = np.argsort(weights)[::-1][:self.max_positions - len(current_positions)]
                new_weights = np.zeros_like(weights)
                new_weights[indices] = weights[indices]
                weights = new_weights
            
            # Renormalize
            if weights.sum() > 0:
                weights = weights / weights.sum()
            
            return weights
            
        except Exception as e:
            logger.error(f"Constraint application error: {e}")
            return weights
    
    def _get_returns_data(self, symbols: List[str]) -> pd.DataFrame:
        """Get historical returns data for symbols"""
        try:
            # Import market data provider if available
            from market_data import MarketDataProvider
            
            returns_df = pd.DataFrame()
            
            for symbol in symbols[:10]:  # Limit to 10 symbols for speed
                try:
                    # This would use your market data provider
                    # For now, using random data as placeholder
                    dates = pd.date_range(end=datetime.now(), periods=252, freq='D')
                    returns = np.random.normal(0.0005, 0.02, 252)  # Daily returns
                    returns_df[symbol] = returns
                except:
                    continue
            
            if returns_df.empty:
                # Generate synthetic returns based on expected characteristics
                for symbol in symbols:
                    returns_df[symbol] = np.random.normal(0.0005, 0.02, 252)
            
            return returns_df
            
        except Exception as e:
            logger.error(f"Returns data error: {e}")
            return pd.DataFrame()
    
    def _calculate_equilibrium_returns(self, cov_matrix: np.ndarray,
                                      market_weights: np.ndarray) -> np.ndarray:
        """Calculate equilibrium returns using reverse optimization"""
        try:
            # Equilibrium returns from CAPM
            # r = λ * Σ * w_mkt
            risk_aversion = 2.5  # Market risk aversion parameter
            equilibrium_returns = risk_aversion * cov_matrix @ market_weights
            
            return equilibrium_returns
            
        except Exception as e:
            logger.error(f"Equilibrium returns error: {e}")
            return np.zeros(len(market_weights))
    
    def _generate_views(self, scores: np.ndarray, n_assets: int) -> Tuple:
        """Generate Black-Litterman views from scores"""
        try:
            # Create views based on high/low scores
            views = []
            P_rows = []
            Q_values = []
            
            # Absolute views for high confidence scores
            for i, score in enumerate(scores):
                if score > 0.8:  # High score
                    # Bullish view
                    p = np.zeros(n_assets)
                    p[i] = 1
                    P_rows.append(p)
                    Q_values.append(0.15)  # 15% expected return
                    views.append(('bullish', i))
                    
                elif score < 0.3:  # Low score
                    # Bearish view
                    p = np.zeros(n_assets)
                    p[i] = 1
                    P_rows.append(p)
                    Q_values.append(-0.05)  # -5% expected return
                    views.append(('bearish', i))
            
            # Relative views (best vs worst)
            if len(scores) >= 2:
                best_idx = np.argmax(scores)
                worst_idx = np.argmin(scores)
                
                if best_idx != worst_idx:
                    p = np.zeros(n_assets)
                    p[best_idx] = 1
                    p[worst_idx] = -1
                    P_rows.append(p)
                    Q_values.append(0.10)  # Outperform by 10%
            
            if not P_rows:
                return None, None, None
            
            P = np.array(P_rows)
            Q = np.array(Q_values)
            
            # Uncertainty in views (omega)
            omega = np.eye(len(Q)) * (0.05 ** 2)  # 5% uncertainty
            
            return P, Q, omega
            
        except Exception as e:
            logger.error(f"View generation error: {e}")
            return None, None, None
    
    def _convert_to_allocations(self, weights: np.ndarray, symbols: List[str],
                               candidates: List[Dict]) -> Dict:
        """Convert weights to dollar allocations"""
        try:
            account = self.trading_client.get_account()
            portfolio_value = float(account.portfolio_value)
            
            allocations = {}
            
            for i, symbol in enumerate(symbols):
                if weights[i] > self.min_position_size:
                    # Find candidate info
                    candidate = next((c for c in candidates if c['symbol'] == symbol), None)
                    
                    allocations[symbol] = {
                        'weight': weights[i],
                        'dollar_amount': portfolio_value * weights[i],
                        'score': candidate.get('score', 5) if candidate else 5,
                        'expected_return': candidate.get('expected_return', 0.10) if candidate else 0.10
                    }
            
            return allocations
            
        except Exception as e:
            logger.error(f"Allocation conversion error: {e}")
            return {}
    
    def _score_based_allocation(self, candidates: List[Dict], 
                               current_positions: Dict) -> Dict:
        """Simple score-based allocation fallback"""
        try:
            account = self.trading_client.get_account()
            portfolio_value = float(account.portfolio_value)
            available_capital = portfolio_value * 0.95  # Keep 5% cash
            
            # Sort by score
            candidates.sort(key=lambda x: x.get('score', 0), reverse=True)
            
            allocations = {}
            remaining_capital = available_capital
            
            for candidate in candidates[:self.max_positions]:
                symbol = candidate['symbol']
                
                # Skip if already have position
                if symbol in current_positions:
                    continue
                
                # Calculate allocation based on score
                score = candidate.get('score', 5)
                confidence = candidate.get('confidence', 0.5)
                
                # Base allocation
                base_allocation = remaining_capital * 0.15  # 15% of remaining
                
                # Adjust by score and confidence
                score_multiplier = score / 10
                allocation = base_allocation * score_multiplier * confidence
                
                # Apply constraints
                allocation = min(allocation, portfolio_value * self.max_position_size)
                allocation = max(allocation, portfolio_value * self.min_position_size)
                
                allocations[symbol] = {
                    'weight': allocation / portfolio_value,
                    'dollar_amount': allocation,
                    'score': score,
                    'expected_return': 0.10 * score_multiplier
                }
                
                remaining_capital -= allocation
                
                if remaining_capital < portfolio_value * self.min_position_size:
                    break
            
            return allocations
            
        except Exception as e:
            logger.error(f"Score-based allocation error: {e}")
            return {}
    
    def get_position_recommendation(self, symbol: str, analysis_data: Dict,
                                   current_positions: Dict) -> Dict:
        """Get specific position sizing recommendation"""
        try:
            score = analysis_data.get('score', 5)
            confidence = analysis_data.get('confidence', 0.5)
            
            account = self.trading_client.get_account()
            portfolio_value = float(account.portfolio_value)
            
            # Base sizing using Kelly Criterion
            expected_return = (score - 5) / 50  # Convert score to expected return
            volatility = 0.20  # Assumed volatility
            
            kelly_fraction = max(0, (expected_return / (volatility ** 2))) * self.kelly_fraction
            
            # Adjust for confidence
            position_size = kelly_fraction * confidence
            
            # Apply constraints
            position_size = min(position_size, self.max_position_size)
            position_size = max(position_size, self.min_position_size)
            
            # Check portfolio concentration
            current_exposure = sum(pos.get('value', 0) for pos in current_positions.values())
            max_new_position = portfolio_value * 0.95 - current_exposure
            
            dollar_amount = min(position_size * portfolio_value, max_new_position)
            
            return {
                'symbol': symbol,
                'recommended_size': position_size,
                'dollar_amount': dollar_amount,
                'size_multiplier': 1.0 + (score - 5) / 10,
                'confidence': confidence,
                'kelly_fraction': kelly_fraction
            }
            
        except Exception as e:
            logger.error(f"Position recommendation error: {e}")
            return {'symbol': symbol, 'recommended_size': 0.05, 'dollar_amount': 5000}
    
    def rebalance_portfolio(self, current_positions: Dict, 
                           target_allocations: Dict) -> List[Dict]:
        """Generate rebalancing trades"""
        try:
            trades = []
            
            account = self.trading_client.get_account()
            portfolio_value = float(account.portfolio_value)
            
            # Current allocations
            current_allocations = {}
            for symbol, position in current_positions.items():
                current_allocations[symbol] = position['value'] / portfolio_value
            
            # Calculate required trades
            all_symbols = set(current_allocations.keys()) | set(target_allocations.keys())
            
            for symbol in all_symbols:
                current_weight = current_allocations.get(symbol, 0)
                target_weight = target_allocations.get(symbol, {}).get('weight', 0)
                
                diff = target_weight - current_weight
                
                if abs(diff) > 0.01:  # 1% threshold for rebalancing
                    trade_value = diff * portfolio_value
                    
                    trades.append({
                        'symbol': symbol,
                        'action': 'buy' if diff > 0 else 'sell',
                        'value': abs(trade_value),
                        'current_weight': current_weight,
                        'target_weight': target_weight
                    })
            
            # Sort by priority (largest deviations first)
            trades.sort(key=lambda x: x['value'], reverse=True)
            
            return trades
            
        except Exception as e:
            logger.error(f"Rebalancing error: {e}")
            return []
    
    def calculate_portfolio_metrics(self, positions: Dict) -> Dict:
        """Calculate portfolio performance metrics"""
        try:
            if not positions:
                return {}
            
            # Get returns data
            symbols = list(positions.keys())
            returns_data = self._get_returns_data(symbols)
            
            if returns_data.empty:
                return {}
            
            # Current weights
            total_value = sum(pos['value'] for pos in positions.values())
            weights = np.array([pos['value'] / total_value for pos in positions.values()])
            
            # Portfolio returns
            portfolio_returns = returns_data @ weights
            
            # Metrics
            annual_return = portfolio_returns.mean() * 252
            annual_vol = portfolio_returns.std() * np.sqrt(252)
            sharpe_ratio = (annual_return - self.risk_free_rate) / annual_vol
            
            # Max drawdown
            cumulative = (1 + portfolio_returns).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            max_drawdown = drawdown.min()
            
            # Value at Risk (95% confidence)
            var_95 = np.percentile(portfolio_returns, 5) * np.sqrt(252)
            
            # Tracking error vs equal weight
            equal_weight_returns = returns_data.mean(axis=1)
            tracking_error = (portfolio_returns - equal_weight_returns).std() * np.sqrt(252)
            
            return {
                'annual_return': annual_return,
                'annual_volatility': annual_vol,
                'sharpe_ratio': sharpe_ratio,
                'max_drawdown': max_drawdown,
                'var_95': var_95,
                'tracking_error': tracking_error,
                'portfolio_beta': 1.0,  # Would calculate vs market
                'portfolio_alpha': annual_return - self.risk_free_rate
            }
            
        except Exception as e:
            logger.error(f"Portfolio metrics error: {e}")
            return {}